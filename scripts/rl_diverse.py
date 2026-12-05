"""RM: candidate diversity, rollout noise floor and a diverse averaged-return EI round.

One official command runs every registered stage in order (docs/orders/rm-diverse-order.md).
Rollouts and evaluations run in a per-cell process pool. That is safe for results:
every CP-SAT call is limited by deterministic time on one worker, and the only
wall limit (the 20 s repair safety cut) raises instead of changing a result.
Replay guards below fail the run if a parallel result differs from a serial record.
"""
import argparse
from collections import Counter, defaultdict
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
import gen_search as S
import gen_return as T
import gen_div as V
import rl_generation as R

RJ = ROOT / "build/rj-generation-1118"
RK = ROOT / "build/rk-generation-1118-recovery1"
EI2 = RJ / "ei2.model.json"
EI1 = RJ / "ei1.model.json"
SHORT = RK / "short.model.json"
DIGESTS = {"EI2": "fef0fbce36fb7273be327236d59a18518de2a476ae94eaafca191c42087a93f9",
           "EI1": "259f1dceb1c752a0aa5aac505804f91b8fbd4828ad7981dd071ab7c80d5eb2fa",
           "short": "21c7ef4d228dc80226cbec7cd8a07e8d92ec12b9d6d585b23699b516bfcf53c6"}
SEEDS = (1, 2, 3, 4)            # perturbed continuation / perturbed evaluation seeds
TRAIN_SEEDS = (1, 2, 3, 4)      # main arms
NOISE_SEEDS = (1, 2, 3, 4)      # retrained short / EI2; seed 1 must equal the frozen weights
# (arm, loss kind, anchor weight, sample folder). D4 is the primary arm; D4c is a secondary,
# conservative variant (10x trust region) and never gates.
ARMS = (("D4", "adv", .05, "D4"), ("D1", "adv", .05, "D1"), ("U", "uniform", .05, "U"), ("D4c", "adv", .5, "D4"))
SAMPLE_ARMS = ("D4", "D1", "U")
POSITIONS = 16
WIDTH = 10
WORKERS = 12
FAST = ("H", "T4", "PF-G")
BOOT, BOOT_SEED = 10000, 20261118


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def eval_record(cell, arm):
    return read(RJ / "screen/fast" / f"eval.{cell}.{arm}.json")


# ---------------------------------------------------------------- worker pool
_W = {}


def _init(cell, models):
    _W["env"] = E.Environment(cell)
    _W["models"] = {k: M.Model(p) for k, p in models.items()}
    _W["record"] = eval_record(cell, "EI2")


def _replay(t):
    env = _W["env"]
    st = env.initial
    for a in _W["record"]["attempts"][:t]:
        st = env.step(st, a)
    return st


def _task(task):
    env = _W["env"]
    env.work = Counter()
    if len(env._transition_cache) > 20000:
        env._transition_cache.clear()  # pure cache: clearing never changes a result
    t0 = time.perf_counter()
    if task["type"] == "rollout":
        st = _replay(task["t"])
        branch = env.step(st, task["action"])
        end, final, read_ = V.complete(env, branch, _W["models"]["EI2"], task["seed"])
        out = dict(task, start=len(st.sol), routed=len(final.sol), gain=len(final.sol) - len(st.sol),
                   before_final=len(end.sol), attempts=list(end.attempted), accepted=len(end.accepted),
                   refused=len(end.refused), sol=list(final.sol), status=read_["status"],
                   legalized=read_["legalized"], work=dict(env.work))
    else:
        model = _W["models"][task["model"]]
        st = env.initial
        while not env.terminal(st):
            obs = env.observation(st)
            st = env.step(st, V.choose(obs, model.predict(obs)[0], len(st.attempted), task["seed"]))
        final, read_ = env.finish(st)
        out = dict(R.summary(env, st, final, read_, 0.), **task)
        out["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    out["wall_s"] = time.perf_counter() - t0
    return out


def pool(cell, tasks, models, log):
    tasks = sorted(tasks, key=lambda d: (d.get("t", 0), d["id"]))
    done, t0 = [], time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(WORKERS, len(tasks)), initializer=_init,
                  initargs=(cell, {k: str(v) for k, v in models.items()})) as p:
        for r in p.imap_unordered(_task, tasks, chunksize=1):
            done.append(r)
            if len(done) % 25 == 0 or len(done) == len(tasks):
                print(f"{log} {cell}: {len(done)}/{len(tasks)} elapsed={time.perf_counter()-t0:.0f}s", flush=True)
    return sorted(done, key=lambda d: d["id"])


# ---------------------------------------------------------------- stage 1: description of saved runs
def describe(out):
    rows, teacher, persist = [], [], {}
    for cell in R.CELLS:
        env = E.Environment(cell)
        dc, start = env.dc, set(env.initial.sol)
        routed0 = {dc.run_of[c] for c in start}
        sources = [(p, "") for p in sorted((RJ / "screen/fast").glob(f"eval.{cell}.*.json"))]
        sources += [(p, "@RK") for p in sorted((RK / "eval").glob(f"eval.{cell}.*.json"))]
        for path, tag in sources:
            r = read(path)
            att, acc, sol = r["attempts"], set(r["accepted"]), set(r["sol"])
            new = sol - start
            per_run = Counter(dc.run_of[a] for a in att)
            rows.append(dict(cell=cell, arm=r["arm"] + tag, routed=r["routed"], gain=r["routed"] - len(start),
                             attempts=len(att), accepted=len(acc), refused=len(r["refused"]),
                             kinds=dict(Counter(V.kind_name(dc.K[a]) for a in att)),
                             kinds_used=dict(Counter(V.kind_name(dc.K[a]) for a in new)),
                             unique_runs=len(per_run), max_per_run=max(per_run.values()),
                             to_unrouted0=sum(dc.run_of[a] not in routed0 for a in att),
                             used_new=len(new), new_runs=len({dc.run_of[c] for c in sol} - routed0),
                             source=str(path.relative_to(ROOT)).replace("\\", "/")))
        if cell in R.FIT:
            groups = {"RJ-ei1": read(RJ / f"collect.ei1.{cell}.json")["records"],
                      "RJ-ei2": read(RJ / f"collect.ei2.{cell}.json")["records"],
                      "RK": [dict(read(p)["terminal"], step=read(p)["step"]) for p in sorted(RK.glob(f"label.{cell}.*.json"))]}
            for tag, recs in groups.items():
                seen = Counter(a for rec in recs for a in rec["actions"])
                persist[f"{tag}/{cell}"] = dict(states=len(recs), proposals=sum(len(r["actions"]) for r in recs),
                                                distinct=len(seen), top=[[int(a), n, V.kind_name(dc.K[a])] for a, n in seen.most_common(4)])
                for rec in recs:
                    teacher.append(dict(tag=tag, cell=cell, step=rec["step"], actions=rec["actions"],
                                        kinds=[V.kind_name(dc.K[a]) for a in rec["actions"]],
                                        unique_runs=len({int(dc.run_of[a]) for a in rec["actions"]})))
        del env
    R.write(out / "describe.json", dict(rows=rows, teacher=teacher, persist=persist, read_only=True))
    print("DESCRIBE DONE", len(rows), "trajectories", len(teacher), "teacher states", flush=True)


# ---------------------------------------------------------------- training
def train(out, tag, paths, init, kind, seed, anchor=.05):
    py = ROOT / ".deps/rl/python.exe"
    env = dict(os.environ)
    env["PATH"] = str(py.parent) + os.pathsep + str(py.parent / "Library/bin") + os.pathsep + env["PATH"]
    target = out / "models" / f"{tag}.model.json"
    cmd = [str(py), "-B", "rl/gen_model.py", "--samples", *map(str, paths), "--out", str(target),
           "--init", str(init), "--epochs", "24", "--kind", kind, "--seed", str(seed), "--anchor", repr(anchor)]
    with open(out / "models" / f"{tag}.train.log", "x", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"TRAIN DONE {tag}: {R.sha(target)}", flush=True)
    return target


def noise_models(out):
    """Order-of-samples seeds for the two frozen RL models; seed 1 must give the frozen weights."""
    models = {}
    short = sorted((RK / "short").glob("*.npz"))
    ei = sorted((RJ / "ei1").glob("*.npz")) + sorted((RJ / "ei2").glob("*.npz"))
    if len(short) != 12 or len(ei) != 96:
        raise RuntimeError("frozen training samples incomplete")
    for seed in NOISE_SEEDS:
        models[f"short-s{seed}"] = train(out, f"short-s{seed}", short, EI2, "adv", seed)
        models[f"EI2-s{seed}"] = train(out, f"EI2-s{seed}", ei, EI1, "ei", seed)
    for tag, frozen in (("short-s1", SHORT), ("EI2-s1", EI2)):
        if read(models[tag])["weights"] != read(frozen)["weights"]:
            raise RuntimeError(f"seed 1 does not reproduce the frozen weights: {tag}")
    return models


# ---------------------------------------------------------------- stage 2: collection
def collect(out):
    (out / "obs").mkdir()
    (out / "labels").mkdir()
    labels = []
    for cell in R.FIT:
        rk = {read(p)["step"]: read(p) for p in RK.glob(f"label.{cell}.*.json")}
        env = E.Environment(cell)
        model = M.Model(EI2)
        rec = eval_record(cell, "EI2")
        positions = sorted(set(np.linspace(0, env.budget - 1, POSITIONS, dtype=int).tolist()))
        if not set(rk) <= set(positions):
            raise RuntimeError("RK states are not collection positions")
        st, states = env.initial, []
        for t in range(env.budget):
            if t in positions:
                obs = env.observation(st)
                q, v = model.predict(obs)
                inc = E.select(obs, q)
                if inc != rec["attempts"][t]:
                    raise RuntimeError(f"EI2 replay differs at {cell} {t}")
                D, why = V.diverse(obs, q, E.heuristic(obs), env.dc.K, env.run_of, WIDTH)
                if D[0] != inc:
                    raise RuntimeError("diverse proposals must start with the incumbent")
                extra, rk6 = [], None
                if t in rk:
                    rk6 = S.shortlist(obs, q, offset=t)
                    if rk6 != rk[t]["terminal"]["actions"] or rk[t]["prefix"] != list(st.attempted):
                        raise RuntimeError(f"RK proposals differ at {cell} {t}")
                    extra = [a for a in rk6 if a not in D]
                index = len(states)
                with open(out / "obs" / f"{cell}.{index:02d}.npz", "xb") as f:
                    np.savez_compressed(f, **{k: obs[k] for k in ("x", "run", "adj")})
                states.append(dict(cell=cell, t=t, index=index, start=len(st.sol), D=D, why=why, extra=extra, rk6=rk6,
                                   kinds=[V.kind_name(env.dc.K[a]) for a in D + extra],
                                   runs=[int(env.run_of[a]) for a in D + extra],
                                   q=[float(q[a]) for a in D + extra], live=int(obs["mask"].sum()), V=float(v),
                                   unrouted=len(env.dc.runs) - len(st.sol)))
            st = env.step(st, rec["attempts"][t])
        final, _ = env.finish(st)
        if list(final.sol) != rec["sol"] or list(st.attempted) != rec["attempts"]:
            raise RuntimeError(f"EI2 trajectory replay differs: {cell}")
        del env
        tasks = []
        for s in states:
            for a in s["D"] + s["extra"]:
                for seed in (None,) + SEEDS:
                    tasks.append(dict(type="rollout", id=len(tasks), cell=cell, t=s["t"], index=s["index"], action=a, seed=seed))
        results = pool(cell, tasks, {"EI2": EI2}, "ROLLOUT")
        by = {(r["index"], r["action"], r["seed"]): r for r in results}
        for s in states:
            inc = by[s["index"], s["D"][0], None]
            # The incumbent continuation IS the frozen EI2 trajectory.
            if inc["attempts"] != rec["attempts"] or inc["sol"] != rec["sol"]:
                raise RuntimeError(f"incumbent continuation differs from EI2: {cell} {s['t']}")
            if s["rk6"] is not None:
                old = {b["action"]: b for b in rk[s["t"]]["terminal"]["rollouts"]}
                for a in s["rk6"]:
                    r = by[s["index"], a, None]
                    if r["routed"] != old[a]["routed"] or r["attempts"] != old[a]["attempts"] or r["sol"] != old[a]["sol"]:
                        raise RuntimeError(f"RK rollout not reproduced: {cell} {s['t']} {a}")
            s["det"] = {str(a): by[s["index"], a, None]["gain"] for a in s["D"] + s["extra"]}
            s["pert"] = {str(a): [by[s["index"], a, seed]["gain"] for seed in SEEDS] for a in s["D"] + s["extra"]}
            s["statuses"] = dict(Counter(by[s["index"], a, seed]["status"] for a in s["D"] + s["extra"] for seed in (None,) + SEEDS))
            if any(by[s["index"], a, seed]["legalized"] for a in s["D"] + s["extra"] for seed in (None,) + SEEDS):
                raise RuntimeError("final solve failed surrogate legality")
            R.write(out / "labels" / f"{cell}.{s['index']:02d}.json", s)
            labels.append(s)
        R.write(out / f"rollouts.{cell}.json", [{k: v for k, v in r.items() if k not in ("sol",)} for r in results])
        print(f"COLLECT DONE {cell}: {len(states)} states, {len(results)} rollouts", flush=True)
    return labels


def samples(out, labels):
    paths = {arm: [] for arm in SAMPLE_ARMS}
    for arm in paths:
        (out / arm).mkdir()
    for lab in labels:
        ids = np.asarray(lab["D"], np.int64)
        inc = lab["D"][0]
        det = np.asarray([lab["det"][str(a)] for a in lab["D"]], np.float32)
        mean = np.asarray([np.mean(lab["pert"][str(a)]) for a in lab["D"]], np.float32)
        ret = np.array(mean[0], np.float32)  # the same V target for every arm
        with np.load(out / "obs" / f"{lab['cell']}.{lab['index']:02d}.npz", allow_pickle=False) as z:
            obs = {k: z[k].copy() for k in ("x", "run", "adj")}
        for arm, target in (("D4", T.centered(ids, mean, inc)), ("D1", T.centered(ids, det, inc)),
                            ("U", np.zeros(len(ids), np.float32))):
            path = out / arm / f"{lab['cell']}.{lab['index']:02d}.npz"
            with open(path, "xb") as f:
                np.savez_compressed(f, **obs, ids=ids, target=target, incumbent=np.array(inc, np.int64), **{"return": ret})
            paths[arm].append(path)
    return paths


# ---------------------------------------------------------------- stage 3: evaluation
def evaluate(out, models):
    (out / "eval").mkdir()
    rows = []
    for cell in R.CELLS:
        tasks = [dict(type="eval", model="EI2", seed=None)]
        tasks += [dict(type="eval", model="EI2", seed=s) for s in SEEDS]
        tasks += [dict(type="eval", model=k, seed=None) for k in sorted(models) if k != "EI2-s1"]
        for i, t in enumerate(tasks):
            t.update(id=i, cell=cell, arm=t["model"] + ("" if t["seed"] is None else f"~g{t['seed']}"))
        results = pool(cell, tasks, dict(models, EI2=EI2), "EVAL")
        for r in results:
            r["split"] = "fit" if cell in R.FIT else "dev"
            R.write(out / "eval" / f"eval.{cell}.{r['arm']}.json", r)
        ei2 = next(r for r in results if r["arm"] == "EI2")
        old = eval_record(cell, "EI2")
        if ei2["attempts"] != old["attempts"] or ei2["sol"] != old["sol"]:
            raise RuntimeError(f"frozen EI2 evaluation not reproduced: {cell}")
        short = next(r for r in results if r["arm"] == "short-s1")
        old = read(RK / "eval" / f"eval.{cell}.short.json")
        if short["attempts"] != old["attempts"] or short["sol"] != old["sol"]:
            raise RuntimeError(f"RK short evaluation not reproduced: {cell}")
        rows += results
        print(f"EVAL CELL DONE {cell}: " + " ".join(f"{r['arm']}={r['routed']}" for r in results), flush=True)
    R.write(out / "evaluation.json", rows)
    return rows


# ---------------------------------------------------------------- stage 4: diagnosis and gate
def boot(values):
    v = np.asarray(values, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(1)
    return dict(n=len(v), mean=float(v.mean()), lo=float(np.quantile(means, .025)), hi=float(np.quantile(means, .975)))


def diagnose(labels):
    """Diagnosis only (no gate): rollout noise, common-random-number pairing, proposal sources."""
    sds, sds_long, paired, unpaired, strata, wins, best, snr, agree = [], [], [], [], defaultdict(list), Counter(), [], [], 0
    for lab in labels:
        acts = lab["D"] + lab["extra"]
        pert = {a: np.asarray(lab["pert"][str(a)], float) for a in acts}
        mean = {a: float(pert[a].mean()) for a in acts}
        sd = {a: float(pert[a].std(ddof=1)) for a in acts}
        inc = lab["D"][0]
        sds += [sd[a] for a in lab["D"]]
        if lab["budget_left"] >= 20:
            sds_long += [sd[a] for a in lab["D"]]
        for a, why in zip(lab["D"], lab["why"]):
            if why == "inc":
                continue
            strata[why].append(mean[a] - mean[inc])
            paired.append(float((pert[a] - pert[inc]).std(ddof=1)))
            unpaired.append(float(np.sqrt(sd[a] ** 2 + sd[inc] ** 2)))
        top = max(mean[a] for a in lab["D"])
        for a, why in zip(lab["D"], lab["why"]):
            if mean[a] == top:
                wins[why] += 1
        se = float(np.sqrt(np.mean([(pert[a] - pert[inc]).var(ddof=1) for a in lab["D"][1:]]) / len(SEEDS)))
        snr.append(dict(cell=lab["cell"], t=lab["t"], best_minus_inc=top - mean[inc], paired_se=se,
                        beyond_2se=bool(top - mean[inc] > 2 * se)))
        det_top = max(lab["det"][str(a)] for a in lab["D"])
        agree += bool({a for a in lab["D"] if lab["det"][str(a)] == det_top} & {a for a in lab["D"] if mean[a] == top})
        if lab["rk6"] is not None:
            mrk = max(mean[a] for a in lab["rk6"])
            best.append(dict(cell=lab["cell"], t=lab["t"], best_D=top, best_RK6=mrk, diff=top - mrk,
                             beyond_2se=bool(top - mrk > 2 * se), rk6_det=[lab["det"][str(a)] for a in lab["rk6"]],
                             rk6_mean=[mean[a] for a in lab["rk6"]]))
    return dict(states=len(labels), rollout_sd_median=float(np.median(sds)), rollout_sd_mean=float(np.mean(sds)),
                rollout_sd_mean_20plus=float(np.mean(sds_long)) if sds_long else None,
                paired_diff_sd_mean=float(np.mean(paired)), unpaired_diff_sd_mean=float(np.mean(unpaired)),
                strata={k: boot(v) for k, v in sorted(strata.items())}, argmax_source=dict(wins),
                states_best_beyond_2se=sum(s["beyond_2se"] for s in snr), snr=snr,
                det_and_mean_argmax_agree=agree, rk_states=best,
                rk_states_D_beyond_2se=sum(b["beyond_2se"] for b in best), diagnostic_only=True)


def table(rows):
    t = defaultdict(dict)
    for r in rows:
        t[r["cell"]][r["arm"]] = r["routed"]
    for cell in R.CELLS:
        for arm in FAST:
            t[cell][arm] = eval_record(cell, arm)["routed"]
    return t


def seeds_of(arm):
    """Four training seeds per arm; EI2's seed 1 is the frozen EI2 itself (checked equal)."""
    if arm == "EI2":
        return ["EI2"] + [f"EI2-s{s}" for s in NOISE_SEEDS[1:]]
    if arm == "EI2~g":
        return [f"EI2~g{s}" for s in SEEDS]
    return [f"{arm}-s{s}" for s in (NOISE_SEEDS if arm == "short" else TRAIN_SEEDS)]


def gate(rows):
    t = table(rows)
    tot = lambda name, cells: sum(t[c][name] for c in cells)
    group = {arm: seeds_of(arm) for arm in ("EI2", "EI2~g", "short") + tuple(a[0] for a in ARMS)}
    stats = {}
    for arm, names in group.items():
        dev = [tot(n, R.DEV) for n in names]
        stats[arm] = dict(members=names, dev=dev, dev_mean=float(np.mean(dev)), dev_min=min(dev), dev_max=max(dev),
                          total=[tot(n, R.CELLS) for n in names], fit=[tot(n, R.FIT) for n in names],
                          cells={c: float(np.mean([t[c][n] for n in names])) for c in R.CELLS})
        stats[arm]["total_mean"] = float(np.mean(stats[arm]["total"]))
    best = {c: max(t[c][a] for a in FAST) for c in R.CELLS}
    d4 = stats["D4"]
    checks = {
        "legal": all(r["valid"] and not r["final_read"]["legalized"] for r in rows),
        "budget": all(len(r["attempts"]) <= r["budget"] and len(set(r["attempts"])) == len(r["attempts"]) for r in rows),
        "same_starts": all(len({tuple(r["start_ids"]) for r in rows if r["cell"] == c}) == 1 for c in R.CELLS),
        "G1_dev_above_EI2_seeds": d4["dev_mean"] - stats["EI2"]["dev_mean"] >= 2,
        "G2_dev_above_uniform": d4["dev_mean"] - stats["U"]["dev_mean"] >= 2,
        "G3_dev_cells_and_sum_above_fast": all(d4["cells"][c] >= best[c] for c in R.DEV)
                                           and d4["dev_mean"] - sum(best[c] for c in R.DEV) >= 2,
        "G4_every_D4_seed_dev_above_EI2_mean": d4["dev_min"] >= stats["EI2"]["dev_mean"],
    }
    # Preregistered reading of RK's short (+10 total) against seed noise, not a gate.
    short_separates = min(stats["short"]["total"]) > max(stats["EI2"]["total"])
    return dict(table=t, fast_best=best, fast_dev=sum(best[c] for c in R.DEV), stats=stats, checks=checks,
                development_pass=all(checks.values()), short_total_separates_from_EI2_seeds=short_separates,
                production_adoption=False, heldout_claim=False, kernel_checked=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rm-diverse-1118")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    for tag, path in (("EI2", EI2), ("EI1", EI1), ("short", SHORT)):
        if R.sha(path) != DIGESTS[tag]:
            raise RuntimeError(f"frozen model changed: {tag}")
    out.mkdir(exist_ok=False)
    (out / "models").mkdir()
    before = R.pins()
    preserved = {str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p)
                 for d in (RJ, RK) for p in d.rglob("*") if p.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}}
    try:
        t = time.perf_counter(); describe(out); status["stages"]["describe_s"] = time.perf_counter() - t
        t = time.perf_counter(); models = noise_models(out); status["stages"]["noise_models_s"] = time.perf_counter() - t
        t = time.perf_counter(); labels = collect(out); status["stages"]["collect_s"] = time.perf_counter() - t
        budgets = {c: eval_record(c, "EI2")["budget"] for c in R.CELLS}
        for lab in labels:
            lab["budget_left"] = budgets[lab["cell"]] - lab["t"] - 1
        paths = samples(out, labels)
        t = time.perf_counter()
        for arm, kind, anchor, folder in ARMS:
            for seed in TRAIN_SEEDS:
                models[f"{arm}-s{seed}"] = train(out, f"{arm}-s{seed}", paths[folder], EI2, kind, seed, anchor)
        status["stages"]["train_s"] = time.perf_counter() - t
        R.write(out / "freeze.json", {k: R.sha(v) for k, v in sorted(models.items())})
        t = time.perf_counter(); rows = evaluate(out, models); status["stages"]["evaluate_s"] = time.perf_counter() - t
        R.write(out / "diagnosis.json", diagnose(labels))
        R.write(out / "gate.json", gate(rows))
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [p for p, d in before.items() if R.sha(ROOT / p) != d]
        status["preserved_changed"] = [p for p, d in preserved.items() if R.sha(ROOT / p) != d]
        if status["changed"] or status["preserved_changed"]:
            status["failure"] = (status["failure"] or "") + "\nPRESERVATION GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        R.write(out / "run.json", status)
        if status["changed"] or status["preserved_changed"]:
            raise RuntimeError("preservation guard failed")


if __name__ == "__main__":
    main()
