"""RN: episode-level policy search (antithetic weighted-recombination ES) on a linear correction to U.

One official command runs every registered stage (docs/orders/rn-search-order.md):
  baselines  H/T4/PF-G/OM-G/OM-L on the ten N-4 fresh 100-run cells (T100)
  search     four ES runs (one per U seed) on the 13 TRAIN cells, lockstep generations
  controls   the matched-norm random displacement on TRAIN
  evaluate   U, EI2, the final center S, the best TRAIN center B and the control R on TEST
  gate       G0-G4 and the decision row
Each cell has its own process pool (an environment is 0.6-2 GB). Every CP-SAT call is
limited by deterministic time on one worker; the only wall limit (the 20 s repair
safety cut) raises instead of changing a result. Replay guards compare pooled results
with RM's serial records.
"""
import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_env as E
import gen_model as M
import gen_div as V
import gen_es as G
import rl_generation as R

RJ = ROOT / "build/rj-generation-1118"
RK = ROOT / "build/rk-generation-1118-recovery1"
RM = ROOT / "build/rm-diverse-1118"
SEEDS = (1, 2, 3, 4)
MODELS = {**{f"U-s{k}": RM / "models" / f"U-s{k}.model.json" for k in SEEDS}, "EI2": RJ / "ei2.model.json"}
DIGESTS = {"U-s1": "28bad7fe2207e45eebcd9e4b8b2b11ef9276fe398e16cef5be61b99553e1e78b",
           "U-s2": "c1bfc60843558f847efc1b75b950f7fb14454af457c673e19e654a615770b02a",
           "U-s3": "b6e5bd7bbcc1483469611418bfeb0b5348bc0856ba53cfbb855285f9a1fe0b70",
           "U-s4": "de9021f68c0a5b12b299471613cfebc4de13bbf16ad4e40da5ba0b33d9e3b74d",
           "EI2": "fef0fbce36fb7273be327236d59a18518de2a476ae94eaafca191c42087a93f9"}
FIT250, DEV250 = R.FIT, R.DEV
TRAIN100 = tuple(f"f{f}-n100-s{s}" for s in (9, 10) for f in range(1, 6))    # M-0b/N-1 dev cells
T100 = tuple(f"f{f}-n100-s{s}" for s in (21, 22) for f in range(1, 6))       # N-4 fresh cells
TRAIN, TEST = FIT250 + TRAIN100, DEV250 + T100
RIVALS = ("H", "T4", "PF-G", "OM-G", "OM-L")
TRAIN_RIVALS = ("H", "T4", "PF-G", "OM-G")
FAST = ("H", "T4", "PF-G")
WORKERS = {"f1-n250-s9": 3, "f2-n250-s9": 2, "f3-n250-s9": 3, "f4-n250-s9": 3, "f5-n250-s9": 4}
BASELINE_WORKERS = 2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


# ---------------------------------------------------------------- cells and pins
# Where each 100-run cell lives; fixed at import so that narrowing the round's sets never moves a cell.
DIRS100 = {**{c: (ROOT / "build/m0b" / c, ROOT / "build/n1" / c) for c in TRAIN100},
           **{c: (ROOT / "build/n4/m0b" / c, ROOT / "build/n4/n1" / c) for c in T100}}


def cell_dirs(cell):
    """(M-0b base directory, N-1 union directory) of a cell."""
    if cell in R.CELLS:
        return ROOT / "build/m0b" / cell, ROOT / "build/n7/n1" / cell
    if cell in DIRS100:
        return DIRS100[cell]
    raise ValueError(f"{cell} is not a cell of this round")


def env_of(cell):
    if cell in R.CELLS:
        return E.Environment(cell)
    base, union = cell_dirs(cell)
    D = E.D
    return E.Environment(cell, dc=D.DemandCell(cell, "real", D.U1Backend(cell, str(union)), base_dir=str(base)))


def pins():
    files = []
    for cell in TRAIN + TEST:
        base, union = cell_dirs(cell)
        files += [base / n for n in ("pool.l2.json", "table.n1.json", "m0b.m1.json",
                                     cell + ".scene.json", cell + ".obrussa.pairs.json", cell + ".groups.json")]
        files += [union / n for n in ("pool.u1.json", "table.v1.json")]
        scene = json.loads((base / (cell + ".scene.json")).read_text(encoding="utf-8"))
        files.append(Path(E.D.N3.PACKS) / (scene["pack"] + ".json"))
    files += [ROOT / "rl/data/n4" / n for n in ("model.json", "kind.json", "freeze.json", "goff.json")]
    files += list(MODELS.values())
    return {str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p) for p in dict.fromkeys(files)}


# ---------------------------------------------------------------- worker pools (one per cell)
_W = {}


def _init(cell, models):
    _W["env"] = env_of(cell)
    _W["models"] = {k: M.Model(p) for k, p in models.items()}
    _W["finish"] = {}


def episode(env, model, theta, finish_cache=None):
    st = env.initial
    while not env.terminal(st):
        obs = env.observation(st)
        st = env.step(st, G.act(obs, model.predict(obs)[0], theta))
    if finish_cache is not None and st in finish_cache:
        final, read_ = finish_cache[st]
        return st, final, dict(read_, cached=True)
    final, read_ = env.finish(st)
    if finish_cache is not None:
        finish_cache[st] = (final, read_)
    return st, final, read_


def _task(task):
    try:
        return _task_body(task)
    except SystemExit as e:  # a pool worker that exits never returns its result; the pool would hang
        raise RuntimeError(f"worker exit on {task}: {e}") from None


def _task_body(task):
    env = _W["env"]
    env.work = Counter()
    if len(env._transition_cache) > 20000:
        env._transition_cache.clear()  # pure cache: clearing never changes a result
    t0 = time.perf_counter()
    if task["type"] == "policy":
        st, final, read_ = episode(env, _W["models"][task["model"]], np.asarray(task["theta"], np.float64), _W["finish"])
    else:
        arm = task["arm"]
        if arm == "H":
            st = env.initial
            while not env.terminal(st):
                obs = env.observation(st)
                st = env.step(st, E.select(obs, E.heuristic(obs)))
        else:
            meta = E.D.N3.Meta(env.dc)
            qtab = E.D.q_table(env.dc, meta)[0] if arm == "OM-L" else None
            st = E.baseline(env, arm, meta, qtab)
        final, read_ = env.finish(st)
    out = dict(R.summary(env, st, final, read_, time.perf_counter() - t0), **task)
    out["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    return out


class Pools:
    def __init__(self, cells, workers, models):
        ctx = mp.get_context("spawn")
        spec = {k: str(v) for k, v in models.items()}
        self.pools = {c: ctx.Pool(workers(c), initializer=_init, initargs=(c, spec)) for c in cells}

    def run(self, tasks, log):
        t0 = time.perf_counter()
        handles = [self.pools[t["cell"]].apply_async(_task, (t,)) for t in tasks]
        out = []
        for i, h in enumerate(handles):
            out.append(h.get())
            if (i + 1) % 50 == 0 or i + 1 == len(handles):
                print(f"{log}: {i + 1}/{len(handles)} elapsed={time.perf_counter() - t0:.0f}s", flush=True)
        return out

    def close(self):
        for p in self.pools.values():
            p.close()
        for p in self.pools.values():
            p.join()

    def terminate(self):
        for p in self.pools.values():
            p.terminate()


def policy_task(cell, model, theta, **tags):
    return dict(type="policy", cell=cell, model=model, theta=[float(v) for v in theta], **tags)


def mechanical_ok(r):
    return (r["valid"] and not r["final_read"]["legalized"] and len(r["attempts"]) <= r["budget"]
            and len(set(r["attempts"])) == len(r["attempts"]))


def same_run(a, b):
    return a["attempts"] == b["attempts"] and a["sol"] == b["sol"]


# ---------------------------------------------------------------- stages
def baselines(out):
    """Rivals on T100 (all five) and on TRAIN100 (no OM-L: those cells trained N-4's model)."""
    rows = []
    for cells, arms, workers, tag in ((T100, RIVALS, BASELINE_WORKERS, "T100"), (TRAIN100, TRAIN_RIVALS, 1, "TRAIN100")):
        pools = Pools(cells, lambda c, w=workers: w, {})
        try:
            rows += pools.run([dict(type="baseline", cell=c, arm=a) for c in cells for a in arms], f"BASELINE {tag}")
        except BaseException:
            pools.terminate()
            raise
        pools.close()
    R.write(out / "baselines.json", rows)
    print("BASELINES DONE T100 " + " ".join(f"{a}={sum(r['routed'] for r in rows if r['arm'] == a and r['cell'] in T100)}"
                                           for a in RIVALS), flush=True)
    return rows


def best_generation(history):
    """The center with the highest TRAIN total; ties go to the earliest generation (closest to U)."""
    return max(history, key=lambda h: (h["center_train"], -h["gen"]))


def search(out, pools):
    (out / "search").mkdir()
    runs = {k: dict(seed=k, model=f"U-s{k}", center=np.zeros(G.DIM), history=[]) for k in SEEDS}
    for g in range(G.GENERATIONS + 1):
        tasks = []
        for k, r in runs.items():
            tasks += [policy_task(c, r["model"], r["center"], seed=k, gen=g, role="center", i=-1) for c in TRAIN]
            if g < G.GENERATIONS:
                r["cands"] = G.candidates(r["center"], G.directions(k, g))
                tasks += [policy_task(c, r["model"], th, seed=k, gen=g, role="cand", i=i)
                          for i, th in enumerate(r["cands"]) for c in TRAIN]
        rows = pools.run(tasks, f"SEARCH gen {g}")
        R.write(out / "search" / f"gen{g:02d}.json", rows)
        if not all(mechanical_ok(r) for r in rows):
            raise RuntimeError(f"an illegal or over-budget search row in generation {g}")
        if g == 0:
            for r in rows:
                if r["role"] == "center" and r["cell"] in FIT250:
                    old = read(RM / "eval" / f"eval.{r['cell']}.U-s{r['seed']}.json")
                    if not same_run(r, old):
                        raise RuntimeError(f"theta 0 does not reproduce RM's U-s{r['seed']} on {r['cell']}")
        for k, r in runs.items():
            mine = [x for x in rows if x["seed"] == k]
            cells = {x["cell"]: x["routed"] for x in mine if x["role"] == "center"}
            h = dict(gen=g, center=[float(v) for v in r["center"]], center_cells=cells,
                     center_train=sum(cells.values()), center_fit250=sum(cells[c] for c in FIT250),
                     center_train100=sum(cells[c] for c in TRAIN100))
            if g < G.GENERATIONS:
                fit = [sum(x["routed"] for x in mine if x["role"] == "cand" and x["i"] == i) for i in range(len(r["cands"]))]
                w = G.rank_weights(fit)
                h.update(cand_train=fit, weights=[float(v) for v in w])
                r["center"] = G.recombine(r["cands"], fit)
            r["history"].append(h)
        print(f"SEARCH DONE gen {g}: " + " ".join(f"s{k}={r['history'][-1]['center_train']}" for k, r in runs.items()), flush=True)
    result = {}
    for k, r in runs.items():
        last, best = r["history"][-1], best_generation(r["history"])
        result[k] = dict(seed=k, model=r["model"], history=r["history"], final=last["center"], final_gen=last["gen"],
                         best=best["center"], best_gen=best["gen"], control=[float(v) for v in G.control(k, last["center"])])
    R.write(out / "search.json", result)
    return result


def arms_of(found):
    """name -> (model, theta) for every TEST arm; B or R equal to another arm are evaluated once."""
    arms = {"EI2": ("EI2", np.zeros(G.DIM))}
    for k, s in found.items():
        arms[f"U-s{k}"] = (s["model"], np.zeros(G.DIM))
        arms[f"S-s{k}"] = (s["model"], np.asarray(s["final"]))
        arms[f"B-s{k}"] = (s["model"], np.asarray(s["best"]))
        arms[f"R-s{k}"] = (s["model"], np.asarray(s["control"]))
    return arms


def unique_arms(arms):
    seen, alias = {}, {}
    for name, (model, theta) in arms.items():
        key = (model, tuple(np.asarray(theta, np.float64).tolist()))
        alias[name] = seen.setdefault(key, name)
    return alias


def evaluate(out, pools, cells, arms, tag):
    alias = unique_arms(arms)
    tasks = [policy_task(c, arms[n][0], arms[n][1], arm=n) for c in cells for n in arms if alias[n] == n]
    rows = pools.run(tasks, f"EVAL {tag}")
    by = {(r["cell"], r["arm"]): r for r in rows}
    table = {c: {n: by[c, alias[n]]["routed"] for n in arms} for c in cells}
    R.write(out / f"eval.{tag}.json", dict(rows=rows, alias=alias, table=table))
    return rows, table, alias


def guard_dev(rows):
    for r in rows:
        if r["cell"] in DEV250 and (r["arm"] == "EI2" or r["arm"].startswith("U-s")):
            old = read(RM / "eval" / f"eval.{r['cell']}.{r['arm']}.json")
            if not same_run(r, old):
                raise RuntimeError(f"RM's {r['arm']} not reproduced on {r['cell']}")


# ---------------------------------------------------------------- gate
def seed_sum(table, prefix, cells):
    return [sum(table[c][f"{prefix}-s{k}"] for c in cells) for k in SEEDS]


def gate(train, test, base_rows, fast):
    """train/test: cell -> arm -> routed; base_rows: T100 rivals; fast: DEV250 cell -> H/T4/PF-G best."""
    rival = {a: sum(r["routed"] for r in base_rows if r["arm"] == a and r["cell"] in T100) for a in RIVALS}
    train100_rival = {a: sum(r["routed"] for r in base_rows if r["arm"] == a and r["cell"] in TRAIN100) for a in TRAIN_RIVALS}
    rival_cells = {c: {r["arm"]: r["routed"] for r in base_rows if r["cell"] == c} for c in T100}
    stats = {}
    for p in ("U", "S", "B", "R"):
        stats[p] = dict(train=seed_sum(train, p, TRAIN), dev=seed_sum(test, p, DEV250), t100=seed_sum(test, p, T100),
                        dev_cells={c: float(np.mean([test[c][f"{p}-s{k}"] for k in SEEDS])) for c in DEV250})
        for key in ("train", "dev", "t100"):
            stats[p][key + "_mean"] = float(np.mean(stats[p][key]))
    stats["EI2"] = dict(dev=sum(test[c]["EI2"] for c in DEV250), t100=sum(test[c]["EI2"] for c in T100))
    s, u = stats["S"], stats["U"]
    strongest = max(RIVALS, key=lambda a: (rival[a], -RIVALS.index(a)))
    fast_dev = sum(fast[c] for c in DEV250)
    checks = {
        "G0_train_above_U": s["train_mean"] - u["train_mean"] >= 2,
        "G1_dev_above_U": s["dev_mean"] - u["dev_mean"] >= 2,
        "G2_t100_above_U": s["t100_mean"] - u["t100_mean"] >= 2,
        "G3_above_rivals": all(s["dev_cells"][c] >= fast[c] for c in DEV250) and s["dev_mean"] - fast_dev >= 2
                           and s["t100_mean"] - rival[strongest] >= 2,
        "G4_every_seed_above_U_mean": min(s["dev"]) >= u["dev_mean"] and min(s["t100"]) >= u["t100_mean"],
    }
    c = checks
    if not c["G0_train_above_U"]:
        row = "no-train"
    elif not c["G1_dev_above_U"] and not c["G2_t100_above_U"]:
        row = "overfit"
    elif c["G1_dev_above_U"] != c["G2_t100_above_U"]:
        row = "dev-only" if c["G1_dev_above_U"] else "t100-only"
    elif not (c["G3_above_rivals"] and c["G4_every_seed_above_U_mean"]):
        row = "not-strong"
    else:
        row = "pass"
    readings = {"S_minus_R_dev": s["dev_mean"] - stats["R"]["dev_mean"],
                "S_minus_R_t100": s["t100_mean"] - stats["R"]["t100_mean"],
                "R_minus_U_train": stats["R"]["train_mean"] - u["train_mean"],
                "B_minus_U_dev": stats["B"]["dev_mean"] - u["dev_mean"],
                "B_minus_U_t100": stats["B"]["t100_mean"] - u["t100_mean"],
                "rival_cellbest_t100": sum(max(rival_cells[c].values()) for c in T100),
                "S_minus_rival_cellbest_t100": s["t100_mean"] - sum(max(rival_cells[c].values()) for c in T100)}
    stats["U"]["train100"] = [sum(train[c][f"U-s{k}"] for c in TRAIN100) for k in SEEDS]
    stats["S"]["train100"] = [sum(train[c][f"S-s{k}"] for c in TRAIN100) for k in SEEDS]
    return dict(stats=stats, rivals=rival, rival_cells=rival_cells, train100_rivals=train100_rival, strongest_rival=strongest, fast_dev_cells=fast,
                fast_dev=fast_dev, checks=checks, development_pass=row == "pass", decision=row, readings=readings,
                production_adoption=False, heldout_claim=False, kernel_checked=False)


def train_table(found, controls):
    table = {c: {} for c in TRAIN}
    for k, s in found.items():
        for c in TRAIN:
            table[c][f"U-s{k}"] = s["history"][0]["center_cells"][c]
            table[c][f"S-s{k}"] = s["history"][-1]["center_cells"][c]
            best = next(h for h in s["history"] if h["gen"] == s["best_gen"])
            table[c][f"B-s{k}"] = best["center_cells"][c]
    for r in controls:
        table[r["cell"]][r["arm"]] = r["routed"]
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rn-search-1118")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    for tag, path in MODELS.items():
        if R.sha(path) != DIGESTS[tag]:
            raise RuntimeError(f"frozen model changed: {tag}")
    E.D.model_files()  # N-5's pins and N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {str(q.relative_to(ROOT)).replace("\\", "/"): R.sha(q)
                 for d in (RJ, RK, RM) for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}}
    pools = None
    try:
        t = time.perf_counter(); base_rows = baselines(out); status["stages"]["baselines_s"] = time.perf_counter() - t
        pools = Pools(TRAIN, lambda c: WORKERS.get(c, 1), {k: MODELS[k] for k in MODELS if k != "EI2"})
        t = time.perf_counter(); found = search(out, pools); status["stages"]["search_s"] = time.perf_counter() - t
        t = time.perf_counter()
        ctrl = {f"R-s{k}": (s["model"], np.asarray(s["control"])) for k, s in found.items()}
        controls, _, _ = evaluate(out, pools, TRAIN, ctrl, "train-controls")
        status["stages"]["controls_s"] = time.perf_counter() - t
        pools.close()
        pools = Pools(TEST, lambda c: WORKERS.get(c, 1), MODELS)
        t = time.perf_counter()
        rows, test, _ = evaluate(out, pools, TEST, arms_of(found), "test")
        guard_dev(rows)
        status["stages"]["evaluate_s"] = time.perf_counter() - t
        pools.close()
        pools = None
        fast = {c: max(read(RJ / "screen/fast" / f"eval.{c}.{arm}.json")["routed"] for arm in FAST) for c in DEV250}
        g = gate(train_table(found, controls), test, base_rows, fast)
        every = base_rows + controls + rows
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(mechanical_ok(r) for r in every),
            "same_starts": all(len({tuple(r["start_ids"]) for r in every if r["cell"] == c}) <= 1 for c in TRAIN + TEST)}
        R.write(out / "gate.json", g)
        if not all(g["checks_mechanical"].values()):
            raise RuntimeError("mechanical check failed: " + json.dumps(g["checks_mechanical"]))
        print("GATE DONE", g["decision"], json.dumps(g["checks"]), flush=True)
    except BaseException:
        status["failure"] = traceback.format_exc()
        if pools is not None:
            pools.terminate()
        raise
    finally:
        status["changed"] = [q for q, d in before.items() if R.sha(ROOT / q) != d]
        status["preserved_changed"] = [q for q, d in preserved.items() if R.sha(ROOT / q) != d]
        if status["changed"] or status["preserved_changed"]:
            status["failure"] = (status["failure"] or "") + "\nPRESERVATION GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        R.write(out / "run.json", status)
        if status["changed"] or status["preserved_changed"]:
            raise RuntimeError("preservation guard failed")


if __name__ == "__main__":
    main()
