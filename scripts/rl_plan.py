"""RO: RN's episode-level ES again, from RN's S, with OM-G's optimistic plan as two more public features.

One official command runs every registered stage (docs/orders/ro-plan-order.md):
  prepare   on the 22 cells (TRAIN100, T100, DEV250): OM-G's first master on the start state (the plan,
            rl/gen_plan.initial_plan) and OM-G itself in the RJ environment. Guards: OM-G equals RN's rows on the
            20 100-run cells; OM-G's attempts start with the plan; OM-G's B solution is the start.
  search    eight ES runs on the 10 TRAIN100 cells in lockstep: O (theta and phi move) and N (phi held at 0, the
            same draws with the plan entries zeroed), each from RN's S-sk with model U-sk.
            Guard: generation 0 reproduces RN's generation-12 S centers on TRAIN100.
  controls  F (OM-G's plan in its order, then S) and R (S plus a random move as long as O's) on TRAIN100.
            Guard: F equals OM-G on every cell whose plan covers the budget.
  evaluate  S, O, B, N, F, R on T100 and DEV250. Guards: S equals RN's rows; F equals OM-G where the plan covers.
  gate      G0-G5 and the decision row.
RN's code (scripts/rl_search.py, rl/gen_es.py) is imported unchanged; phi = 0 is RN's policy.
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
import gen_es as GE
import gen_plan as P
import rl_generation as R
import rl_search as RS

RN = ROOT / "build/rn-search-1118"
RJ, RK, RM = RS.RJ, RS.RK, RS.RM
SEEDS = RS.SEEDS
MODELS = {f"U-s{k}": RS.MODELS[f"U-s{k}"] for k in SEEDS}
DEV250, TRAIN100, T100 = RS.DEV250, RS.TRAIN100, RS.T100
TRAIN = TRAIN100
TEST = T100 + DEV250
PREP = TRAIN + TEST
FAST = RS.FAST                                  # H/T4/PF-G
T100_RIVALS = ("H", "T4", "PF-G", "OM-G", "OM-L")
SEARCHES = ("O", "N")
ARMS = ("S", "O", "B", "N", "F", "R")
WORKERS = {**{c: 2 for c in TRAIN100}, **{c: 1 for c in T100}, **{c: RS.WORKERS[c] for c in DEV250}}
PREP_WORKERS = 11
RN_FINAL_GEN = 12                               # RN searched 12 generations; its S is the generation-12 center


def read(path):
    return RS.read(path)


def start_center(found_rn, k):
    """RN's S-sk with the plan weights at 0."""
    return P.join(found_rn[str(k)]["final"], np.zeros(P.NPLAN))


def search_directions(arm, seed, generation):
    d = P.directions(seed, generation)
    if arm == "N":
        d[:, GE.DIM:] = 0.
    return d


# ---------------------------------------------------------------- workers
_W = {}


def _prep(cell):
    try:
        return _prep_body(cell)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _prep_body(cell):
    t0 = time.perf_counter()
    env = RS.env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    t1 = time.perf_counter()
    plan = P.initial_plan(env, meta)
    plan.update(cell=cell, budget=env.budget, wall_s=time.perf_counter() - t1, env_s=t1 - t0)
    env.work = Counter()
    t = time.perf_counter()
    st = E.baseline(env, "OM-G", meta, None)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="baseline", cell=cell, arm="OM-G")
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    return plan, row


def _init(cell, models, order):
    _W["env"] = RS.env_of(cell)
    _W["models"] = {k: M.Model(p) for k, p in models.items()}
    _W["order"] = [int(c) for c in order]
    _W["finish"] = {}


def episode(env, model, center, order, finish_cache=None):
    st = env.initial
    while not env.terminal(st):
        obs = env.observation(st)
        st = env.step(st, P.act(obs, model.predict(obs)[0], center, order, set(st.attempted)))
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
    st, final, read_ = episode(env, _W["models"][task["model"]], np.asarray(task["center"], np.float64), _W["order"],
                               _W["finish"])
    out = dict(R.summary(env, st, final, read_, time.perf_counter() - t0), **task)
    out["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    out["plan_attempts"] = len(set(st.attempted) & set(_W["order"]))
    return out


class Pools:
    def __init__(self, cells, models, plans):
        ctx = mp.get_context("spawn")
        spec = {k: str(v) for k, v in models.items()}
        self.pools = {c: ctx.Pool(WORKERS[c], initializer=_init, initargs=(c, spec, plans[c]["order"])) for c in cells}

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


def policy_task(cell, model, center, **tags):
    return dict(type="policy", cell=cell, model=model, center=[float(v) for v in center], **tags)


# ---------------------------------------------------------------- guards
def prefix_ok(plan, row):
    """OM-G makes its first master's unmade slots in order: its attempts start with the plan
    (and an empty plan stops it before any attempt)."""
    n = min(len(plan["order"]), len(row["attempts"]))
    return row["attempts"][:n] == plan["order"][:n] and (n > 0 or not row["attempts"])


def covers(plan):
    return len(plan["order"]) >= plan["budget"]


def guard_follow(rows, plans, omg):
    """F-sk equals OM-G (attempts and final ids) on every cell whose plan covers the budget."""
    n = 0
    for r in rows:
        if r["arm"].startswith("F-s") and covers(plans[r["cell"]]):
            if not RS.same_run(r, omg[r["cell"]]):
                raise RuntimeError(f"{r['arm']} does not reproduce OM-G on {r['cell']}")
            n += 1
    return n


def guard_s(rows, rn_eval):
    """S-sk equals RN's S-sk evaluation (attempts and final ids) on every TEST cell."""
    old = {(r["cell"], r["arm"]): r for r in rn_eval["rows"]}
    n = 0
    for r in rows:
        if r["arm"].startswith("S-s"):
            if not RS.same_run(r, old[r["cell"], rn_eval["alias"][r["arm"]]]):
                raise RuntimeError(f"RN's {r['arm']} not reproduced on {r['cell']}")
            n += 1
    return n


def guard_start(rows, rn_gen12):
    """Generation-0 centers (O and N) equal RN's generation-12 S centers on TRAIN100."""
    old = {(r["cell"], r["seed"]): r for r in rn_gen12 if r["role"] == "center"}
    n = 0
    for r in rows:
        if r["role"] == "center":
            if not RS.same_run(r, old[r["cell"], r["seed"]]):
                raise RuntimeError(f"phi 0 does not reproduce RN's S-s{r['seed']} on {r['cell']}")
            n += 1
    return n


# ---------------------------------------------------------------- stages
def prepare(out, cells):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(PREP_WORKERS, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_prep, (c,))) for c in cells]
        got = {}
        for i, (c, h) in enumerate(handles):
            got[c] = h.get()
            print(f"PREPARE {c}: plan {len(got[c][0]['order'])}/{got[c][0]['budget']} OM-G {got[c][1]['routed']} "
                  f"({i + 1}/{len(cells)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    plans = {c: got[c][0] for c in cells}
    rows = [got[c][1] for c in cells]
    R.write(out / "plans.json", plans)
    R.write(out / "baselines.json", rows)
    rn = {r["cell"]: r for r in read(RN / "baselines.json") if r["arm"] == "OM-G"}
    for r in rows:
        c = r["cell"]
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget OM-G row on {c}")
        if c in rn and not RS.same_run(r, rn[c]):
            raise RuntimeError(f"OM-G does not reproduce RN's row on {c}")
        if not prefix_ok(plans[c], r):
            raise RuntimeError(f"OM-G's attempts do not start with the plan on {c}")
        if not plans[c]["sol_b_is_start"]:
            raise RuntimeError(f"OM-G's B solution is not the start on {c}")
    print("PREPARE DONE OM-G " + " ".join(f"{n}={sum(r['routed'] for r in rows if r['cell'] in s)}"
                                         for n, s in (("TRAIN100", TRAIN100), ("T100", T100), ("DEV250", DEV250))),
          flush=True)
    return plans, rows


def search(out, pools, found_rn):
    (out / "search").mkdir()
    rn_gen12 = read(RN / "search" / f"gen{RN_FINAL_GEN:02d}.json")
    runs = {(a, k): dict(arm=a, seed=k, model=f"U-s{k}", center=start_center(found_rn, k), history=[])
            for a in SEARCHES for k in SEEDS}
    for g in range(GE.GENERATIONS + 1):
        tasks = []
        for (a, k), r in runs.items():
            tasks += [policy_task(c, r["model"], r["center"], search=a, seed=k, gen=g, role="center", i=-1) for c in TRAIN]
            if g < GE.GENERATIONS:
                r["cands"] = GE.candidates(r["center"], search_directions(a, k, g))
                tasks += [policy_task(c, r["model"], th, search=a, seed=k, gen=g, role="cand", i=i)
                          for i, th in enumerate(r["cands"]) for c in TRAIN]
        rows = pools.run(tasks, f"SEARCH gen {g}")
        R.write(out / "search" / f"gen{g:02d}.json", rows)
        if not all(RS.mechanical_ok(r) for r in rows):
            raise RuntimeError(f"an illegal or over-budget search row in generation {g}")
        if g == 0:
            guard_start(rows, rn_gen12)
        for (a, k), r in runs.items():
            mine = [x for x in rows if x["search"] == a and x["seed"] == k]
            cells = {x["cell"]: x["routed"] for x in mine if x["role"] == "center"}
            h = dict(gen=g, center=[float(v) for v in r["center"]], center_cells=cells, center_train=sum(cells.values()),
                     center_plan_attempts=sum(x["plan_attempts"] for x in mine if x["role"] == "center"))
            if g < GE.GENERATIONS:
                fit = [sum(x["routed"] for x in mine if x["role"] == "cand" and x["i"] == i) for i in range(len(r["cands"]))]
                h.update(cand_train=fit, weights=[float(v) for v in GE.rank_weights(fit)])
                r["center"] = GE.recombine(r["cands"], fit)
            r["history"].append(h)
        print(f"SEARCH DONE gen {g}: " + " ".join(f"{a}{k}={r['history'][-1]['center_train']}"
                                                  for (a, k), r in runs.items()), flush=True)
    found = {a: {} for a in SEARCHES}
    for (a, k), r in runs.items():
        last, best = r["history"][-1], RS.best_generation(r["history"])
        found[a][str(k)] = dict(seed=k, model=r["model"], history=r["history"], start=r["history"][0]["center"],
                                final=last["center"], final_gen=last["gen"], best=best["center"], best_gen=best["gen"])
    for k in SEEDS:
        o = found["O"][str(k)]
        o["control"] = [float(v) for v in P.control(k, o["start"], o["final"])]
        o["follow"] = [float(v) for v in P.follow(P.split(o["start"])[0])]
    R.write(out / "search.json", found)
    return found


def arms_of(found, names=ARMS):
    """name -> (model, center)."""
    o, n = found["O"], found["N"]
    pick = {"S": lambda k: o[k]["start"], "O": lambda k: o[k]["final"], "B": lambda k: o[k]["best"],
            "N": lambda k: n[k]["final"], "F": lambda k: o[k]["follow"], "R": lambda k: o[k]["control"]}
    return {f"{a}-s{k}": (o[str(k)]["model"], np.asarray(pick[a](str(k)), np.float64)) for a in names for k in SEEDS}


def evaluate(out, pools, cells, arms, tag):
    alias = RS.unique_arms(arms)
    tasks = [policy_task(c, arms[n][0], arms[n][1], arm=n) for c in cells for n in arms if alias[n] == n]
    rows = pools.run(tasks, f"EVAL {tag}")
    by = {(r["cell"], r["arm"]): r for r in rows}
    table = {c: {n: by[c, alias[n]]["routed"] for n in arms} for c in cells}
    expanded = [dict(by[c, alias[n]], arm=n) for c in cells for n in arms]
    R.write(out / f"eval.{tag}.json", dict(rows=rows, alias=alias, table=table))
    return expanded, table


# ---------------------------------------------------------------- gate
def seed_sum(table, prefix, cells):
    return [sum(table[c][f"{prefix}-s{k}"] for c in cells) for k in SEEDS]


def gate(train, test, omg, rivals_t100, fast):
    """train: TRAIN100 cell -> arm -> routed; test: T100/DEV250 cell -> arm -> routed; omg: cell -> OM-G routed
    (22 cells); rivals_t100: RN's T100 rows of H/T4/PF-G/OM-L; fast: DEV250 cell -> {H, T4, PF-G: routed} (RJ)."""
    st = {}
    for p in ARMS:
        st[p] = dict(train100=seed_sum(train, p, TRAIN100), t100=seed_sum(test, p, T100), dev250=seed_sum(test, p, DEV250),
                     t100_cells={c: float(np.mean([test[c][f"{p}-s{k}"] for k in SEEDS])) for c in T100},
                     dev250_cells={c: float(np.mean([test[c][f"{p}-s{k}"] for k in SEEDS])) for c in DEV250})
        for key in ("train100", "t100", "dev250"):
            st[p][key + "_mean"] = float(np.mean(st[p][key]))
    og = {n: sum(omg[c] for c in s) for n, s in (("train100", TRAIN100), ("t100", T100), ("dev250", DEV250))}
    t100 = {a: sum(r["routed"] for r in rivals_t100 if r["arm"] == a and r["cell"] in T100) for a in T100_RIVALS if a != "OM-G"}
    t100["OM-G"] = og["t100"]
    strongest = max(T100_RIVALS, key=lambda a: (t100[a], -T100_RIVALS.index(a)))
    cellbest = {c: max([r["routed"] for r in rivals_t100 if r["cell"] == c] + [omg[c]]) for c in T100}
    dev_best = {c: max([fast[c][a] for a in FAST] + [omg[c]]) for c in DEV250}
    o, s, n = st["O"], st["S"], st["N"]
    checks = {
        "G0_train100_above_OMG": o["train100_mean"] - og["train100"] >= 2,
        "G1_t100_above_S": o["t100_mean"] - s["t100_mean"] >= 2,
        "G2_t100_above_OMG": o["t100_mean"] - og["t100"] >= 2,
        "G3_t100_above_strongest": o["t100_mean"] - t100[strongest] >= 2,
        "G4_every_seed_above_OMG": min(o["t100"]) >= og["t100"],
        "G5_plan_share": o["t100_mean"] - n["t100_mean"] >= 2,
    }
    c = checks
    if not c["G0_train100_above_OMG"]:
        row = "no-train"
    elif not c["G2_t100_above_OMG"]:
        row = "above-S" if c["G1_t100_above_S"] else "overfit"
    elif c["G3_t100_above_strongest"] and c["G4_every_seed_above_OMG"] and c["G5_plan_share"]:
        row = "pass"
    else:
        row = "above-OM-G"
    rd = {}
    for split in ("train100", "t100", "dev250"):
        rd[f"O_minus_N_{split}"] = o[split + "_mean"] - n[split + "_mean"]
        rd[f"O_minus_R_{split}"] = o[split + "_mean"] - st["R"][split + "_mean"]
        rd[f"O_minus_S_{split}"] = o[split + "_mean"] - s[split + "_mean"]
        rd[f"N_minus_S_{split}"] = n[split + "_mean"] - s[split + "_mean"]
        rd[f"F_minus_OMG_{split}"] = st["F"][split + "_mean"] - og[split]
        rd[f"F_minus_S_{split}"] = st["F"][split + "_mean"] - s[split + "_mean"]
        rd[f"B_minus_S_{split}"] = st["B"][split + "_mean"] - s[split + "_mean"]
        rd[f"O_minus_OMG_{split}"] = o[split + "_mean"] - og[split]
    rd["O_minus_OML_t100"] = o["t100_mean"] - t100["OM-L"]
    rd["O_minus_rival_cellbest_t100"] = o["t100_mean"] - sum(cellbest.values())
    rd["O_minus_dev_best_dev250"] = o["dev250_mean"] - sum(dev_best.values())
    return dict(stats=st, omg=og, t100_rivals=t100, strongest_t100=strongest, rival_cellbest_t100=cellbest,
                dev_best=dev_best, checks=checks, decision=row, development_pass=row == "pass", readings=rd,
                production_adoption=False, heldout_claim=False, kernel_checked=False)


def train_table(found, controls):
    table = {c: {} for c in TRAIN100}
    for k in SEEDS:
        o, n = found["O"][str(k)], found["N"][str(k)]
        best = next(h for h in o["history"] if h["gen"] == o["best_gen"])
        for c in TRAIN100:
            table[c][f"S-s{k}"] = o["history"][0]["center_cells"][c]
            table[c][f"O-s{k}"] = o["history"][-1]["center_cells"][c]
            table[c][f"B-s{k}"] = best["center_cells"][c]
            table[c][f"N-s{k}"] = n["history"][-1]["center_cells"][c]
    for r in controls:
        table[r["cell"]][r["arm"]] = r["routed"]
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/ro-plan-1119")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    for tag, path in MODELS.items():
        if R.sha(path) != RS.DIGESTS[tag]:
            raise RuntimeError(f"frozen model changed: {tag}")
    E.D.model_files()  # N-5's pins and N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = RS.pins()
    preserved = {str(q.relative_to(ROOT)).replace("\\", "/"): R.sha(q)
                 for d in (RJ, RK, RM, RN) for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    pools = None
    try:
        found_rn = read(RN / "search.json")
        rn_eval = read(RN / "eval.test.json")
        t = time.perf_counter(); plans, omg_rows = prepare(out, PREP); status["stages"]["prepare_s"] = time.perf_counter() - t
        omg = {r["cell"]: r for r in omg_rows}
        pools = Pools(TRAIN, MODELS, plans)
        t = time.perf_counter(); found = search(out, pools, found_rn); status["stages"]["search_s"] = time.perf_counter() - t
        status["guards"]["start_rows"] = len(SEARCHES) * len(SEEDS) * len(TRAIN)
        t = time.perf_counter()
        controls, _ = evaluate(out, pools, TRAIN, arms_of(found, ("F", "R")), "train-controls")
        status["guards"]["follow_train_rows"] = guard_follow(controls, plans, omg)
        status["stages"]["controls_s"] = time.perf_counter() - t
        pools.close()
        pools = Pools(TEST, MODELS, plans)
        t = time.perf_counter()
        rows, test = evaluate(out, pools, TEST, arms_of(found), "test")
        status["guards"]["s_test_rows"] = guard_s(rows, rn_eval)
        status["guards"]["follow_test_rows"] = guard_follow(rows, plans, omg)
        status["stages"]["evaluate_s"] = time.perf_counter() - t
        pools.close()
        pools = None
        fast = {c: {arm: read(RJ / "screen/fast" / f"eval.{c}.{arm}.json")["routed"] for arm in FAST} for c in DEV250}
        rivals = [r for r in read(RN / "baselines.json") if r["cell"] in T100 and r["arm"] != "OM-G"]
        g = gate(train_table(found, controls), test, {c: r["routed"] for c, r in omg.items()}, rivals, fast)
        every = omg_rows + controls + rows
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in every),
            "same_starts": all(len({tuple(r["start_ids"]) for r in every if r["cell"] == c}) <= 1 for c in PREP)}
        g["guards"] = status["guards"]
        g["plans"] = {c: dict(size=len(v["order"]), budget=v["budget"], covers=covers(v), status=v["status"],
                              master=v["master"], wall_s=v["wall_s"]) for c, v in plans.items()}
        g["phi"] = {a: {k: P.split(found[a][k]["final"])[1].tolist() for k in found[a]} for a in SEARCHES}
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
