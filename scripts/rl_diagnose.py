"""Round RD: frozen-policy support and post-solve capacity diagnostics, never training.

See docs/orders/rd-diagnose-order.md. Reads only explicitly allowed opened cells.
Every output directory is exclusive. The production game/search/surrogate are unchanged.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.special import logsumexp
import as1
import as_env as E
from assign_surrogate import FillLedger

SOURCES = ["scripts/rl_diagnose.py", "rl/as1.py", "rl/as_env.py", "rl/as_learn.py", "rl/as_gen.py",
           "rl/assign_methods.py", "rl/assign_sparse.py", "rl/assign_surrogate.py", "bench/ship/families.json"]
WEIGHT_SHA = ["23e5ab2eedaacc0e0cba52def75c17e12b06450cb0246257f4173394bbc4dd5c",
              "b7fbb3548b37dfa3fb9df005024e9099b002fb818f85af3d3e587fd1eb1eb2c9",
              "589ad29073292bd8f7649e4689addcf5bd5fd41522aa16c40a238ac5480f72df"]
REFERENCES = {
    "val64": ("build/as1", "build/as2/reads/val.sel.s64.json", 64,
              [f"f{f}-n{n}-s{s}" for n in (25, 100) for f in range(1, 6) for s in (6, 7)]),
    "dev250": ("build/m0b", "build/as2/reads/dev250.r1.json", 32,
               [f"f{f}-n250-s9" for f in range(1, 6)]),
    "dev500s8": ("build/m0b", "build/as2/reads/dev500.r1.json", 8,
                 [f"f{f}-n500-s9" for f in (1, 3, 5)]),
    "dev500s4": ("build/m0b", "build/as2/reads/dev500.s4.r1.json", 4,
                 [f"f{f}-n500-s9" for f in (1, 3, 5)]),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def jload(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def sha(path):
    return as1.sha_file(str(ROOT / path))


def hashes(paths):
    return {p: sha(p) for p in sorted(set(paths))}


def weight_path(r):
    return f"build/as2/EB/r{r}/w.json"


def policy_metrics(idx, logits, acts, probs):
    """Target support is the teacher's K actions, including zero-visit actions."""
    idx, acts = np.asarray(idx), np.asarray(acts)
    probs = np.asarray(probs, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    require(idx.ndim == 1 and (np.diff(idx) > 0).all(), "alive indices not strictly sorted")
    require(logits.shape == idx.shape and probs.shape == acts.shape and acts.ndim == 1, "policy array shapes")
    require(np.isfinite(logits).all() and np.isfinite(probs).all(), "nonfinite policy")
    require((probs >= 0).all() and abs(float(probs.sum()) - 1) < 1e-12, "target normalization")
    require(len(set(map(int, acts))) == len(acts), "duplicate teacher action")
    pos = np.searchsorted(idx, acts)
    require((pos < len(idx)).all() and np.array_equal(idx[pos], acts), "teacher action is not alive")
    subset = logits[pos]
    za, zt = float(logsumexp(logits)), float(logsumexp(subset))
    ce_k = float(-np.dot(probs, subset - zt))
    ce_all = float(-np.dot(probs, subset - za))
    log_mass = zt - za
    err = abs(ce_all - ce_k + log_mass)
    require(err <= 1e-10, "CE support identity")
    order = np.lexsort((idx, -logits))
    top = idx[order[:len(acts)]]
    capture = float(probs[np.isin(acts, top)].sum())
    # Tied target modes use the smallest candidate index, independently of storage order.
    mode = int(min(acts[probs == probs.max()]))
    rank = int(np.nonzero(idx[order] == mode)[0][0]) + 1
    entropy = float(-np.dot(probs[probs > 0], np.log(probs[probs > 0])))
    mass = float(np.exp(log_mass))
    uniform = len(acts) / len(idx)
    return {"n_alive": len(idx), "k": len(acts), "ce_k": ce_k, "ce_all": ce_all,
            "kl_k": ce_k - entropy, "log_mass": log_mass, "mass": mass, "uniform_mass": uniform,
            "mass_over_uniform": mass / uniform, "capture": capture,
            "argmax_out": int(idx[order[0]] not in set(acts)), "mode_rank": rank,
            "identity_error": err}


def restore_state(game, adjacency, sample, i):
    """Only dyn/logits may consume this state; its chosen tuple is a length placeholder."""
    g = game.g
    alive = np.unpackbits(sample["alive"][i])[:g.n].astype(bool)
    deg = np.asarray(adjacency @ alive.astype(np.int64)).ravel()
    glob = sample["glob"][i]
    n_chosen = round(float(glob[0]) * g.nr)
    require(0 <= n_chosen <= g.nr and alive.sum() >= 2, "sample state bounds")
    st = E.State(alive, deg, (None,) * n_chosen, int(alive.sum()))
    idx, dyn, glob_now = game.dyn(st)
    valid = sample["acts"][i] >= 0
    require(valid.sum() >= 2 and np.array_equal(valid, np.arange(len(valid)) < valid.sum()), "sample padding")
    acts, probs = sample["acts"][i, valid], sample["probs"][i, valid]
    require(len(acts) == min(8, len(idx)), "teacher action count is not K8")
    pos = np.searchsorted(idx, acts)
    require((pos < len(idx)).all() and np.array_equal(idx[pos], acts), "sample action is not alive")
    require(np.array_equal(dyn[pos], sample["dyn"][i, valid]), "saved dynamic features differ")
    require(np.array_equal(glob_now, glob), "saved global features differ")
    require((sample["probs"][i, ~valid] == 0).all(), "nonzero padding target")
    return st, idx, dyn, glob_now, acts, probs


def support_paths(names):
    paths = SOURCES + [weight_path(r) for r in range(3)]
    for name in names:
        as1.refuse(name)
        paths += [f"build/as1/{name}/{f}" for f in ("pool.l2.json", "table.n1.json")]
        paths += [f"build/as2/graphs/{name}.npz"]
        paths += [f"build/as2/EB/r{r}/samples/{name}.{ext}" for r in range(3) for ext in ("npz", "json")]
    return paths


def support(names, out, within_round=False):
    if within_round:
        training = jload("build/as2/EB/run.json")
        require(training["args"]["sharpen"] == 1 and not training["args"]["aggregate"], "RD-A target/training scope differs")
    for r in range(3):
        require(sha(weight_path(r)) == WEIGHT_SHA[r], "frozen round weight differs")
    models = [E.NetNP(E.load_weights(str(ROOT / weight_path(r)))) for r in range(3)]
    rows = []
    t0 = time.perf_counter()
    with open(out / "states.jsonl", "x", encoding="utf-8") as detail:
        for ci, name in enumerate(names):
            cell_start = len(rows)
            inst, _, _ = as1.load_cell(str(ROOT / "build/as1"), name)
            game = E.Game(inst)
            g = game.g
            with np.load(ROOT / f"build/as2/graphs/{name}.npz", allow_pickle=False) as frozen:
                for key in ("ids", "runk", "indptr", "indices"):
                    require(np.array_equal(getattr(g, key), frozen[key]), "frozen graph differs: " + key)
            adjacency = sp.csr_matrix((np.ones(len(g.indices), dtype=np.int64), g.indices, g.indptr), shape=(g.n, g.n))
            contexts = [m.prep(game) for m in models]
            for sr in ((1, 2) if within_round else range(3)):
                meta = jload(f"build/as2/EB/r{sr}/samples/{name}.json")
                with np.load(ROOT / f"build/as2/EB/r{sr}/samples/{name}.npz", allow_pickle=False) as f:
                    sample = {k: f[k] for k in f.files}
                require(str(sample["cell"]) == name and meta["cell"] == name, "sample cell name")
                ns = len(sample["acts"])
                require(sample["acts"].shape == (ns, 8), "teacher K8 shape")
                require(ns == sum(x["samples"] for x in meta["games"]), "sample metadata count")
                require(sample["alive"].shape == (ns, (g.n + 7) // 8), "alive shape")
                require(sample["dyn"].shape == (*sample["acts"].shape, E.F_DYN), "dyn shape")
                require(sample["probs"].shape == sample["acts"].shape and sample["glob"].shape == (ns, E.F_GLOB), "target/global shape")
                model_rounds = (sr-1, sr) if within_round else (range(3) if sr == 0 else (sr,))
                per_model = {r: [] for r in model_rounds}
                for i in range(ns):
                    st, idx, dyn, glob, acts, probs = restore_state(game, adjacency, sample, i)
                    for mr in model_rounds:
                        logits = models[mr].logits(contexts[mr], st, idx, dyn, glob)
                        metrics = policy_metrics(idx, logits, acts, probs)
                        per_model[mr].append(metrics)
                        detail.write(json.dumps({"cell": name, "sample_round": sr, "model_round": mr, "state": i, **metrics}, allow_nan=False) + "\n")
                for mr, metrics in per_model.items():
                    require(metrics, "empty sample cell")
                    means = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
                    rank_hist = Counter("1" if m["mode_rank"] == 1 else "2-8" if m["mode_rank"] <= 8 else "9-32" if m["mode_rank"] <= 32 else "33+" for m in metrics)
                    capture_hist = Counter("zero" if m["capture"] == 0 else "full" if m["capture"] >= 1 - 1e-12 else "partial" for m in metrics)
                    rows.append({"cell": name, "scale": as1.parse(name)[1], "sample_round": sr, "model_round": mr,
                                 "n": ns, "means": means, "rank_hist": dict(rank_hist), "capture_hist": dict(capture_hist)})
            print(f"support {ci + 1}/{len(names)} {name} samples={sum(r['n'] for r in rows[cell_start:])} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["scale"], r["sample_round"], r["model_round"])].append(r)
    summary = []
    for (scale, sr, mr), group in sorted(grouped.items()):
        means = {k: float(np.mean([r["means"][k] for r in group])) for k in group[0]["means"]}
        hist = {}
        for key in ("rank_hist", "capture_hist"):
            h = Counter()
            for r in group:
                h.update(r[key])
            hist[key] = dict(h)
        summary.append({"scale": scale, "sample_round": sr, "model_round": mr, "n_cells": len(group),
                        "n_states": sum(r["n"] for r in group), "cell_mean": means, **hist})
    if within_round:
        previous = jload("build/rd-diag-1117/support/report.json")
        by_key = {(r["cell"], r["sample_round"], r["model_round"]): r for r in previous["rows"]}
        for row in rows:
            if row["sample_round"] == row["model_round"]:
                require(row == by_key[(row["cell"], row["sample_round"], row["model_round"])], "RD-A repeated diagonal differs")
    result = {"kind": "rd-support-within-1" if within_round else "rd-support-1", "models": [E.model_id(str(ROOT / weight_path(r))) for r in range(3)],
              "n_rows": len(rows), "n_state_evaluations": sum(r["n"] for r in rows), "rows": rows, "summary": summary}
    write_json(out / "report.json", result)
    return {"rows": len(rows), "state_evaluations": result["n_state_evaluations"]}


class TraceGame(E.Game):
    def final(self, st):
        sol = super().final(st)
        # E.play's last call is the actual terminal state, after all simulation leaves.
        self.last_order = self.solution(st)
        self.last_sol = list(sol)
        return sol


def witness(sur, j, kept):
    spj = sur.spec_of(j)
    others = [x for x in kept if x != j]
    ok, why = sur.check(j, others)
    require(not ok and why == "C-FILL", "drop/first-prefix witness is not C-FILL")
    for en in sur.cands[j]["fill"]["own"]:
        contrib = [x for x in others if en["c"] in sur.cands[x]["fill"]["mem"][spj["ds"]]]
        total = spj["area"]
        for x in contrib:
            total += sur.spec_of(x)["area"]
        ratio, edge = total / en["A"], spj["limit"] + sur.eps
        if en["closed"] or ratio > edge:
            return {"candidate": j, "corridor": en["c"], "ds": spj["ds"], "ratio": ratio, "edge": edge,
                    "excess": ratio-edge, "closed": bool(en["closed"]), "contributors": contrib}
    raise RuntimeError("missing exact capacity witness")


def capacity_trace(inst, order, solution):
    require(len(set(order)) == len(order), "duplicate chosen candidate")
    require(len({inst.run_of[c] for c in order}) == len(order), "duplicate chosen run")
    require(inst.sur.pairs_clean(order), "raw path has pair conflicts")
    prefixes, first = [], None
    for step in range(1, len(order) + 1):
        kept = sorted(order[:step])  # Matches Game.final, not the temporal summation order.
        ledger = FillLedger(inst.sur, kept)
        bad = [j for j in kept if ledger.fails(j)]
        added = order[step - 1]
        row = {"step": step, "added": added, "bad": bad, "new_fails": added in bad,
               "old_fails": [j for j in bad if j != added]}
        prefixes.append(row)
        if bad and first is None:
            exact = inst.sur.recheck(kept)
            require(sorted(j for j, v in exact.items() if not v[0]) == bad, "first-prefix ledger disagreement")
            require(all(ok for ok, _ in inst.sur.recheck(sorted(order[:step-1])).values()), "previous prefix was invalid")
            first = {**row, "witnesses": [witness(inst.sur, j, kept) for j in bad]}
    raw = sorted(order)
    terminal = inst.sur.recheck(raw)
    raw_hist = Counter(why for ok, why in terminal.values() if not ok)
    require(sorted(j for j, v in terminal.items() if not v[0]) == prefixes[-1]["bad"] if prefixes else not terminal,
            "terminal ledger disagreement")
    require(set(raw_hist) <= {"C-FILL"}, "unexpected terminal failure")
    ledger = FillLedger(inst.sur, raw)
    drops = []
    while True:
        bad = [j for j in ledger.kept if ledger.fails(j)]
        if not bad:
            break
        victim = min(bad, key=lambda j: (-inst.score[j], j))
        drops.append({"candidate": victim, "bad_before": len(bad), "code": "C-FILL",
                      "witness": witness(inst.sur, victim, ledger.kept)})
        ledger.drop(victim)
    require(sorted(ledger.kept) == sorted(solution), "legalizer replay differs")
    require(all(ok for ok, _ in inst.sur.recheck(ledger.kept).values()), "final surrogate invalid")
    require(len(drops) == len(order) - len(solution), "drop count mismatch")
    return {"order": order, "solution": sorted(solution), "prefixes": prefixes, "first_invalid": first,
            "raw_failure_hist": dict(raw_hist), "drop_failure_hist": dict(Counter(x["code"] for x in drops)), "drops": drops}


def capacity_paths(groups, only_cell=None):
    paths = SOURCES + ["rl/data/as2/EB/model.json"]
    for tag in groups:
        root, ref, _, names = REFERENCES[tag]
        paths.append(ref)
        for name in names:
            if only_cell and name != only_cell:
                continue
            as1.refuse(name)
            paths += [f"{root}/{name}/{f}" for f in ("pool.l2.json", "table.n1.json")]
    return paths


def capacity(groups, out, only_cell=None):
    wp = ROOT / "rl/data/as2/EB/model.json"
    require(sha(wp) == WEIGHT_SHA[0], "selected model hash")
    weights = E.load_weights(str(wp))
    rows, summaries = [], []
    for tag in groups:
        root, ref_path, sims, names = REFERENCES[tag]
        ref = jload(ref_path)
        require(sorted(r["cell"] for r in ref["cells"]) == sorted(names), "reference cell list")
        require(ref["model"] == E.model_id(str(wp)) and ref["sims"] == sims and ref["k"] == 8, "reference configuration")
        group_rows = []
        for expected in ref["cells"]:
            name = expected["cell"]
            if only_cell and name != only_cell:
                continue
            t0 = time.perf_counter()
            inst, _, _ = as1.load_cell(str(ROOT / root), name)
            require(len(inst.runs) == expected["runs"], "reference run count differs")
            game = TraceGame(inst)
            pol = E.NetNP(weights)
            ctx = pol.prep(game)
            sol, samples, work = E.play(game, pol, ctx, sims, K=8)
            work.update(game.work)
            require(not samples and work == expected["work"], "observed search work differs: " + name)
            require(sorted(sol) == expected["sol"] and sorted(game.last_sol) == sorted(sol), "observed solution differs: " + name)
            require(len(game.last_order) == work["decisions"], "trace decision count")
            ev = inst.evaluate(sol)
            require(ev["valid"] == expected["valid"] and ev["routed"] == expected["routed"], "observed evaluation differs")
            solve_wall = time.perf_counter() - t0
            trace = capacity_trace(inst, game.last_order, sol)
            write_json(out / f"trace.{tag}.{name}.json", trace)
            first = trace["first_invalid"]
            row = {"group": tag, "cell": name, "sims": sims, "decisions": len(game.last_order), "routed": len(sol),
                   "drops": len(trace["drops"]), "raw_failure_hist": trace["raw_failure_hist"], "drop_failure_hist": trace["drop_failure_hist"],
                   "first_step": first["step"] if first else None,
                   "first_new_fails": first["new_fails"] if first else None,
                   "first_old_fail_count": len(first["old_fails"]) if first else 0,
                   "solve_including_load_s": solve_wall, "diagnose_s": time.perf_counter()-t0-solve_wall,
                   "work": work, "valid": ev["valid"]}
            rows.append(row)
            group_rows.append(row)
            print(f"capacity {tag} {name}: {row['decisions']} -> {row['routed']} drop={row['drops']} first={row['first_step']}", flush=True)
        require(group_rows, "no selected capacity cells")
        summary = {"group": tag, "n": len(group_rows)}
        for k in ("decisions", "routed", "drops"):
            summary[k] = sum(r[k] for r in group_rows)
        for k in ("raw_failure_hist", "drop_failure_hist"):
            h = Counter()
            for r in group_rows:
                h.update(r[k])
            summary[k] = dict(h)
        summary["first_old_only"] = sum(r["first_step"] is not None and not r["first_new_fails"] and r["first_old_fail_count"] > 0 for r in group_rows)
        summaries.append(summary)
    write_json(out / "report.json", {"kind": "rd-capacity-1", "rows": rows, "summary": summaries, "model": E.model_id(str(wp))})
    return {"rows": len(rows), "summary": summaries}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("mode", choices=("support", "capacity"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cell", help="one allowed cell, for the pre-registration pilot only")
    ap.add_argument("--groups", default=",".join(REFERENCES))
    ap.add_argument("--within-round", action="store_true", help="RD-A: compare each student's before/after on the same new teacher states")
    args = ap.parse_args()
    fit = [c["name"] for c in as1.cells() if c["split"] == "fit"]
    groups = args.groups.split(",")
    require(not args.within_round or args.mode == "support", "within-round requires support mode")
    require(len(set(groups)) == len(groups) and set(groups) <= set(REFERENCES), "unknown/repeated reference group")
    if args.cell:
        allowed = fit if args.mode == "support" else [n for g in groups for n in REFERENCES[g][3]]
        require(args.cell in allowed, "cell outside opened allowlist")
    names = [args.cell] if args.cell else fit
    paths = support_paths(names) if args.mode == "support" else capacity_paths(groups, args.cell)
    if args.within_round:
        paths += ["build/rd-diag-1117/support/report.json", "build/as2/EB/run.json"]
    before = hashes(paths)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "hashes.before.json", before)
    start = time.time()
    result, failure = None, None
    try:
        result = support(names, out, args.within_round) if args.mode == "support" else capacity(groups, out, args.cell)
        if not args.cell:
            support_rows = 180 if args.within_round else 225
            require(result["rows"] == (support_rows if args.mode == "support" else sum(len(REFERENCES[g][3]) for g in groups)), "incomplete rows")
            if args.mode == "support":
                require(result["state_evaluations"] == (33976 if args.within_round else 42401), "incomplete states")
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        after = hashes(paths)
        changed = [p for p in before if before[p] != after[p]]
        write_json(out / "hashes.after.json", after)
        write_json(out / "run.json", {"argv": sys.argv, "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "threads": 1,
                   "started_unix": start, "seconds": time.time()-start, "changed": changed, "failure": failure, "result": result})
        require(not changed, "inputs changed during diagnostic")


if __name__ == "__main__":
    main()
