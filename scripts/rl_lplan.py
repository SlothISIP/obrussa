"""RP: RO's ES again, from RN's S, with OM-L's optimistic plan as the two public features; trained on T100 (N-4's fresh
100-run cells) and read on N-5's twelve held-out 100-run cells (H12, families f6-f8).

One official command runs every registered stage (docs/orders/rp-lplan-order.md):
  prepare   on the 22 cells: OM-L's first master (the plan, rl/gen_lplan.initial_plan with N-4's frozen table) and
            OM-G's first master (RO's plan, for the arm G); OM-L itself in the RJ environment on all 22 cells and
            H/T4/PF-G/OM-G on H12. Guards: OM-L equals RN's rows on T100; OM-G's plan equals RO's on T100; OM-L's and
            OM-G's attempts start with their plans; the B solution is the start.
  search    four ES runs (O, theta and phi move) on T100 in lockstep, each from RN's S-sk with model U-sk.
            Guard: generation 0 reproduces RN's S-sk evaluation rows on T100.
  controls  on T100: F (OM-L's plan in its order, then S), R (S plus a random move as long as O's) and G (RO's O-sk with
            OM-G's plan). Guards: F equals OM-L where OM-L's plan covers the budget; G equals RO's O-sk rows on T100.
  evaluate  S, O, B, F, R, G on H12. Guard: F equals OM-L where OM-L's plan covers the budget.
  gate      G0-G4 and the decision row.
RN's and RO's code (scripts/rl_search.py, rl/gen_es.py, scripts/rl_plan.py, rl/gen_plan.py) is imported unchanged.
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
import gen_lplan as LP
import rl_generation as R
import rl_plan as RO_
import rl_search as RS

RN = ROOT / "build/rn-search-1118"
RO = ROOT / "build/ro-plan-1119"
RJ, RK, RM = RS.RJ, RS.RK, RS.RM
SEEDS = RS.SEEDS
MODELS = {f"U-s{k}": RS.MODELS[f"U-s{k}"] for k in SEEDS}
T100 = RS.T100                                                                   # N-4's fresh cells
H12 = tuple(f"f{f}-n100-s{s}" for s in (100, 101, 102, 103) for f in (6, 7, 8))  # N-5's held-out cells (opened)
TRAIN, TEST = T100, H12
PREP = TEST + TRAIN                     # the heavier held-out cells first
RIVALS = ("H", "T4", "PF-G", "OM-G", "OM-L")
TEST_RIVALS = RIVALS                    # on H12, run in prepare
ARMS = ("S", "O", "B", "F", "R", "G")
PLAN_OF = {"S": "L", "O": "L", "B": "L", "F": "L", "R": "L", "G": "G"}
WORKERS = {**{c: 2 for c in T100}, **{c: 1 for c in H12}}
PREP_WORKERS = 10                       # peak about 3.5 GB each (q table features), pilot
RN_FINAL_GEN = 12
DIRS = {c: (ROOT / "build/n5/m0b" / c, ROOT / "build/n5/n1" / c) for c in H12}


def read(path):
    return RS.read(path)


def cell_dirs(cell):
    """(M-0b base directory, N-1 union directory) of a cell."""
    if cell in DIRS:
        return DIRS[cell]
    if cell in T100:
        return RS.cell_dirs(cell)
    raise ValueError(f"{cell} is not a cell of this round")


def env_of(cell):
    if cell in T100:
        return RS.env_of(cell)
    base, union = cell_dirs(cell)
    D = E.D
    return E.Environment(cell, dc=D.DemandCell(cell, "real", D.U1Backend(cell, str(union)), base_dir=str(base)))


def pins():
    files = []
    for cell in PREP:
        base, union = cell_dirs(cell)
        files += [base / n for n in ("pool.l2.json", "table.n1.json", "m0b.m1.json",
                                     cell + ".scene.json", cell + ".obrussa.pairs.json", cell + ".groups.json")]
        files += [union / n for n in ("pool.u1.json", "table.v1.json")]
        scene = json.loads((base / (cell + ".scene.json")).read_text(encoding="utf-8"))
        files.append(Path(E.D.N3.PACKS) / (scene["pack"] + ".json"))
    files += [ROOT / "rl/data/n4" / n for n in ("model.json", "kind.json", "freeze.json", "goff.json")]
    files += list(MODELS.values())
    return {str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p) for p in dict.fromkeys(files)}


def start_center(found_rn, k):
    """RN's S-sk with the plan weights at 0."""
    return LP.join(found_rn[str(k)]["final"], np.zeros(LP.NPLAN))


# ---------------------------------------------------------------- workers
_W = {}


def _prep(cell, arms):
    try:
        return _prep_body(cell, arms)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _baseline_row(env, meta, arm, qtab=None):
    env.work = Counter()
    t = time.perf_counter()
    if arm == "H":
        st = env.initial
        while not env.terminal(st):
            obs = env.observation(st)
            st = env.step(st, E.select(obs, E.heuristic(obs)))
    else:
        st = E.baseline(env, arm, meta, qtab)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="baseline", cell=env.cell, arm=arm)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    return row


def _prep_body(cell, arms):
    """The two plans and the baseline rows of arms on one cell (arms decided by the parent: a spawned worker
    re-imports this module and would not see a caller's cell sets)."""
    t0 = time.perf_counter()
    env = env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    t1 = time.perf_counter()
    qtab, qinfo = E.D.q_table(env.dc, meta)
    t2 = time.perf_counter()
    plan_l = LP.initial_plan(env, meta, qtab)
    t3 = time.perf_counter()
    plan_l.update(cell=cell, budget=env.budget, wall_s=t3 - t2, q_s=t2 - t1, env_s=t1 - t0,
                  q_model=qinfo["model"]["id"], q_U=qinfo["U"])
    plan_g = LP.initial_plan(env, meta, None)
    plan_g.update(cell=cell, budget=env.budget, wall_s=time.perf_counter() - t3)
    rows = [_baseline_row(env, meta, a, qtab if a == "OM-L" else None) for a in arms]
    return plan_l, plan_g, rows


def _init(cell, models, orders):
    _W["env"] = env_of(cell)
    _W["models"] = {k: M.Model(p) for k, p in models.items()}
    _W["orders"] = {k: [int(c) for c in v] for k, v in orders.items()}
    _W["finish"] = {}


def episode(env, model, center, order, finish_cache=None):
    st = env.initial
    while not env.terminal(st):
        obs = env.observation(st)
        st = env.step(st, LP.act(obs, model.predict(obs)[0], center, order, set(st.attempted)))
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
    order = _W["orders"][task["plan"]]
    t0 = time.perf_counter()
    st, final, read_ = episode(env, _W["models"][task["model"]], np.asarray(task["center"], np.float64), order,
                               _W["finish"])
    out = dict(R.summary(env, st, final, read_, time.perf_counter() - t0), **task)
    out["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    out["plan_attempts"] = len(set(st.attempted) & set(order))
    return out


class Pools:
    def __init__(self, cells, models, plans_l, plans_g):
        ctx = mp.get_context("spawn")
        spec = {k: str(v) for k, v in models.items()}
        self.pools = {c: ctx.Pool(WORKERS[c], initializer=_init,
                                  initargs=(c, spec, {"L": plans_l[c]["order"], "G": plans_g[c]["order"]}))
                      for c in cells}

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


def policy_task(cell, model, center, plan="L", **tags):
    return dict(type="policy", cell=cell, model=model, center=[float(v) for v in center], plan=plan, **tags)


# ---------------------------------------------------------------- guards
prefix_ok, covers = RO_.prefix_ok, RO_.covers


def guard_follow(rows, plans_l, oml):
    """F-sk equals OM-L (attempts and final ids) on every cell whose OM-L plan covers the budget."""
    n = 0
    for r in rows:
        if r["arm"].startswith("F-s") and covers(plans_l[r["cell"]]):
            if not RS.same_run(r, oml[r["cell"]]):
                raise RuntimeError(f"{r['arm']} does not reproduce OM-L on {r['cell']}")
            n += 1
    return n


def guard_old(rows, old_eval, prefix, old_prefix):
    """Arm prefix-sk equals the old evaluation's old_prefix-sk rows (attempts and final ids) on every cell given."""
    old = {(r["cell"], r["arm"]): r for r in old_eval["rows"]}
    n = 0
    for r in rows:
        if r["arm"].startswith(prefix + "-s"):
            k = r["arm"].split("-s")[1]
            if not RS.same_run(r, old[r["cell"], old_eval["alias"][f"{old_prefix}-s{k}"]]):
                raise RuntimeError(f"{r['arm']} does not reproduce the old {old_prefix}-s{k} on {r['cell']}")
            n += 1
    return n


def guard_start(rows, rn_eval):
    """Generation-0 centers equal RN's S-sk evaluation rows on T100."""
    old = {(r["cell"], r["arm"]): r for r in rn_eval["rows"]}
    n = 0
    for r in rows:
        if r["role"] == "center":
            if not RS.same_run(r, old[r["cell"], rn_eval["alias"][f"S-s{r['seed']}"]]):
                raise RuntimeError(f"phi 0 does not reproduce RN's S-s{r['seed']} on {r['cell']}")
            n += 1
    return n


def unique_arms(arms):
    """name -> the first name with the same (model, center, plan)."""
    seen, alias = {}, {}
    for name, (model, center, plan) in arms.items():
        alias[name] = seen.setdefault((model, tuple(np.asarray(center, np.float64).tolist()), plan), name)
    return alias


# ---------------------------------------------------------------- stages
def prep_arms(cell):
    return TEST_RIVALS if cell in H12 else ("OM-L",)


def prepare(out, cells):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(PREP_WORKERS, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_prep, (c, prep_arms(c)))) for c in cells]
        got = {}
        for i, (c, h) in enumerate(handles):
            got[c] = h.get()
            oml = next(r for r in got[c][2] if r["arm"] == "OM-L")
            print(f"PREPARE {c}: OM-L plan {len(got[c][0]['order'])}/{got[c][0]['budget']} OM-G plan "
                  f"{len(got[c][1]['order'])} OM-L {oml['routed']} ({i + 1}/{len(cells)}) "
                  f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    plans_l = {c: got[c][0] for c in cells}
    plans_g = {c: got[c][1] for c in cells}
    rows = [r for c in cells for r in got[c][2]]
    R.write(out / "plans.json", dict(L=plans_l, G=plans_g))
    R.write(out / "baselines.json", rows)
    counts = check_prepare(cells, plans_l, plans_g, rows, [r for r in read(RN / "baselines.json") if r["arm"] == "OM-L"],
                           read(RO / "plans.json"))
    print("PREPARE DONE " + " ".join(f"{a}={sum(r['routed'] for r in rows if r['arm'] == a and r['cell'] in H12)}"
                                     for a in TEST_RIVALS) +
          f" | T100 OM-L={sum(r['routed'] for r in rows if r['arm'] == 'OM-L' and r['cell'] in T100)} | {counts}", flush=True)
    return plans_l, plans_g, rows, counts


def check_prepare(cells, plans_l, plans_g, rows, rn_oml, ro_plans):
    """Prepare's guards; raises on the first failure and returns what each guard covered."""
    rn = {r["cell"]: r for r in rn_oml}
    n = Counter()
    for r in rows:
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {r['cell']}")
        n["mechanical"] += 1
    for c in cells:
        oml = next(r for r in rows if r["cell"] == c and r["arm"] == "OM-L")
        if c in T100:
            if not RS.same_run(oml, rn[c]):
                raise RuntimeError(f"OM-L does not reproduce RN's row on {c}")
            n["oml_rn"] += 1
            if plans_g[c]["order"] != ro_plans[c]["order"]:
                raise RuntimeError(f"OM-G's plan differs from RO's on {c}")
            n["omg_plan_ro"] += 1
        if not prefix_ok(plans_l[c], oml):
            raise RuntimeError(f"OM-L's attempts do not start with its plan on {c}")
        n["oml_prefix"] += 1
        for r in rows:
            if r["cell"] == c and r["arm"] == "OM-G":
                if not prefix_ok(plans_g[c], r):
                    raise RuntimeError(f"OM-G's attempts do not start with its plan on {c}")
                n["omg_prefix"] += 1
        if not (plans_l[c]["sol_b_is_start"] and plans_g[c]["sol_b_is_start"]):
            raise RuntimeError(f"the B solution is not the start on {c}")
        n["start"] += 1
    return dict(n)


def search(out, pools, found_rn, rn_eval):
    (out / "search").mkdir()
    runs = {k: dict(arm="O", seed=k, model=f"U-s{k}", center=start_center(found_rn, k), history=[]) for k in SEEDS}
    for g in range(GE.GENERATIONS + 1):
        tasks = []
        for k, r in runs.items():
            tasks += [policy_task(c, r["model"], r["center"], search="O", seed=k, gen=g, role="center", i=-1)
                      for c in TRAIN]
            if g < GE.GENERATIONS:
                r["cands"] = GE.candidates(r["center"], LP.directions(k, g))
                tasks += [policy_task(c, r["model"], th, search="O", seed=k, gen=g, role="cand", i=i)
                          for i, th in enumerate(r["cands"]) for c in TRAIN]
        rows = pools.run(tasks, f"SEARCH gen {g}")
        R.write(out / "search" / f"gen{g:02d}.json", rows)
        if not all(RS.mechanical_ok(r) for r in rows):
            raise RuntimeError(f"an illegal or over-budget search row in generation {g}")
        if g == 0:
            guard_start(rows, rn_eval)
        for k, r in runs.items():
            mine = [x for x in rows if x["seed"] == k]
            cells = {x["cell"]: x["routed"] for x in mine if x["role"] == "center"}
            h = dict(gen=g, center=[float(v) for v in r["center"]], center_cells=cells, center_train=sum(cells.values()),
                     center_plan_attempts=sum(x["plan_attempts"] for x in mine if x["role"] == "center"))
            if g < GE.GENERATIONS:
                fit = [sum(x["routed"] for x in mine if x["role"] == "cand" and x["i"] == i) for i in range(len(r["cands"]))]
                h.update(cand_train=fit, weights=[float(v) for v in GE.rank_weights(fit)])
                r["center"] = GE.recombine(r["cands"], fit)
            r["history"].append(h)
        print(f"SEARCH DONE gen {g}: " + " ".join(f"O{k}={r['history'][-1]['center_train']}" for k, r in runs.items()),
              flush=True)
    found = {}
    for k, r in runs.items():
        last, best = r["history"][-1], RS.best_generation(r["history"])
        found[str(k)] = dict(seed=k, model=r["model"], history=r["history"], start=r["history"][0]["center"],
                             final=last["center"], final_gen=last["gen"], best=best["center"], best_gen=best["gen"])
        found[str(k)]["control"] = [float(v) for v in LP.control(k, found[str(k)]["start"], last["center"])]
        found[str(k)]["follow"] = [float(v) for v in LP.follow(LP.split(found[str(k)]["start"])[0])]
    R.write(out / "search.json", found)
    return found


def arms_of(found, found_ro, names=ARMS):
    """name -> (model, center, plan)."""
    pick = {"S": lambda k: found[k]["start"], "O": lambda k: found[k]["final"], "B": lambda k: found[k]["best"],
            "F": lambda k: found[k]["follow"], "R": lambda k: found[k]["control"], "G": lambda k: found_ro[k]["final"]}
    return {f"{a}-s{k}": (found[str(k)]["model"], np.asarray(pick[a](str(k)), np.float64), PLAN_OF[a])
            for a in names for k in SEEDS}


def evaluate(out, pools, cells, arms, tag):
    alias = unique_arms(arms)
    tasks = [policy_task(c, arms[n][0], arms[n][1], arms[n][2], arm=n) for c in cells for n in arms if alias[n] == n]
    rows = pools.run(tasks, f"EVAL {tag}")
    by = {(r["cell"], r["arm"]): r for r in rows}
    table = {c: {n: by[c, alias[n]]["routed"] for n in arms} for c in cells}
    expanded = [dict(by[c, alias[n]], arm=n) for c in cells for n in arms]
    R.write(out / f"eval.{tag}.json", dict(rows=rows, alias=alias, table=table))
    return expanded, table


# ---------------------------------------------------------------- gate
def family(cell):
    return cell.split("-")[0]


def seed_sum(table, prefix, cells):
    return [sum(table[c][f"{prefix}-s{k}"] for c in cells) for k in SEEDS]


def gate(train, test, oml_train, rivals_test):
    """train: T100 cell -> arm -> routed (S, O, B, F, R, G); test: H12 cell -> arm -> routed;
    oml_train: T100 cell -> OM-L routed (this round's rows); rivals_test: this round's H12 rows of H/T4/PF-G/OM-G/OM-L."""
    st = {}
    for p in ARMS:
        st[p] = dict(train=seed_sum(train, p, T100), h12=seed_sum(test, p, H12),
                     h12_cells={c: float(np.mean([test[c][f"{p}-s{k}"] for k in SEEDS])) for c in H12},
                     h12_family={f: float(np.mean(seed_sum(test, p, [c for c in H12 if family(c) == f])))
                                 for f in ("f6", "f7", "f8")})
        st[p]["train_mean"] = float(np.mean(st[p]["train"]))
        st[p]["h12_mean"] = float(np.mean(st[p]["h12"]))
    rv = {a: sum(r["routed"] for r in rivals_test if r["arm"] == a and r["cell"] in H12) for a in RIVALS}
    rv_family = {a: {f: sum(r["routed"] for r in rivals_test if r["arm"] == a and r["cell"] in H12 and family(r["cell"]) == f)
                     for f in ("f6", "f7", "f8")} for a in RIVALS}
    strongest = max(RIVALS, key=lambda a: (rv[a], -RIVALS.index(a)))
    cellbest = {c: max(r["routed"] for r in rivals_test if r["cell"] == c) for c in H12}
    oml_t = sum(oml_train[c] for c in T100)
    o, f = st["O"], st["F"]
    checks = {
        "G0_train_above_OML": o["train_mean"] - oml_t >= 2,
        "G1_h12_above_F": o["h12_mean"] - f["h12_mean"] >= 2,
        "G2_h12_above_OML": o["h12_mean"] - rv["OM-L"] >= 2,
        "G3_h12_above_strongest": o["h12_mean"] - rv[strongest] >= 2,
        "G4_every_seed_above_OML": min(o["h12"]) >= rv["OM-L"],
    }
    c = checks
    if not c["G0_train_above_OML"]:
        row = "no-train"
    elif not c["G1_h12_above_F"]:
        row = "plan-only"
    elif not c["G2_h12_above_OML"]:
        row = "above-F"
    elif c["G3_h12_above_strongest"] and c["G4_every_seed_above_OML"]:
        row = "pass"
    else:
        row = "above-OM-L"
    rd = {}
    for split, ref in (("train", oml_t), ("h12", rv["OM-L"])):
        m = {p: st[p][split + "_mean"] for p in ARMS}
        rd.update({f"O_minus_S_{split}": m["O"] - m["S"], f"O_minus_F_{split}": m["O"] - m["F"],
                   f"O_minus_R_{split}": m["O"] - m["R"], f"O_minus_G_{split}": m["O"] - m["G"],
                   f"B_minus_S_{split}": m["B"] - m["S"], f"F_minus_S_{split}": m["F"] - m["S"],
                   f"F_minus_OML_{split}": m["F"] - ref, f"O_minus_OML_{split}": m["O"] - ref,
                   f"G_minus_S_{split}": m["G"] - m["S"]})
    rd["G_minus_OMG_h12"] = st["G"]["h12_mean"] - rv["OM-G"]
    rd["O_minus_OMG_h12"] = o["h12_mean"] - rv["OM-G"]
    rd["O_minus_cellbest_h12"] = o["h12_mean"] - sum(cellbest.values())
    rd["O_minus_F_h12_family"] = {fm: o["h12_family"][fm] - f["h12_family"][fm] for fm in ("f6", "f7", "f8")}
    return dict(stats=st, oml_train=oml_t, h12_rivals=rv, h12_rivals_family=rv_family, strongest_h12=strongest,
                rival_cellbest_h12=cellbest, checks=checks, decision=row, development_pass=row == "pass", readings=rd,
                production_adoption=False, heldout_claim=False, kernel_checked=False)


def train_table(found, controls):
    table = {c: {} for c in T100}
    for k in SEEDS:
        o = found[str(k)]
        best = next(h for h in o["history"] if h["gen"] == o["best_gen"])
        for c in T100:
            table[c][f"S-s{k}"] = o["history"][0]["center_cells"][c]
            table[c][f"O-s{k}"] = o["history"][-1]["center_cells"][c]
            table[c][f"B-s{k}"] = best["center_cells"][c]
    for r in controls:
        table[r["cell"]][r["arm"]] = r["routed"]
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rp-lplan-1119")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    for tag, path in MODELS.items():
        if R.sha(path) != RS.DIGESTS[tag]:
            raise RuntimeError(f"frozen model changed: {tag}")
    E.D.model_files()  # N-5's pins and N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {str(q.relative_to(ROOT)).replace("\\", "/"): R.sha(q)
                 for d in (RJ, RK, RM, RN, RO) for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    pools = None
    try:
        found_rn = read(RN / "search.json")
        rn_eval = read(RN / "eval.test.json")
        ro_found = read(RO / "search.json")["O"]
        ro_eval = read(RO / "eval.test.json")
        t = time.perf_counter(); plans_l, plans_g, base, status["guards"]["prepare"] = prepare(out, PREP)
        status["stages"]["prepare_s"] = time.perf_counter() - t
        oml = {r["cell"]: r for r in base if r["arm"] == "OM-L"}
        pools = Pools(TRAIN, MODELS, plans_l, plans_g)
        t = time.perf_counter(); found = search(out, pools, found_rn, rn_eval); status["stages"]["search_s"] = time.perf_counter() - t
        status["guards"]["start_rows"] = len(SEEDS) * len(TRAIN)
        t = time.perf_counter()
        controls, _ = evaluate(out, pools, TRAIN, arms_of(found, ro_found, ("F", "R", "G")), "train-controls")
        status["guards"]["follow_train_rows"] = guard_follow(controls, plans_l, oml)
        status["guards"]["ro_train_rows"] = guard_old(controls, ro_eval, "G", "O")
        status["stages"]["controls_s"] = time.perf_counter() - t
        pools.close()
        pools = Pools(TEST, MODELS, plans_l, plans_g)
        t = time.perf_counter()
        rows, test = evaluate(out, pools, TEST, arms_of(found, ro_found), "test")
        status["guards"]["follow_test_rows"] = guard_follow(rows, plans_l, oml)
        status["stages"]["evaluate_s"] = time.perf_counter() - t
        pools.close()
        pools = None
        g = gate(train_table(found, controls), test, {c: oml[c]["routed"] for c in T100},
                 [r for r in base if r["cell"] in H12])
        every = base + controls + rows
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in every),
            "same_starts": all(len({tuple(r["start_ids"]) for r in every if r["cell"] == c}) <= 1 for c in PREP)}
        g["guards"] = status["guards"]
        g["plans"] = {c: dict(size=len(plans_l[c]["order"]), budget=plans_l[c]["budget"], covers=covers(plans_l[c]),
                              status=plans_l[c]["status"], master=plans_l[c]["master"], wall_s=plans_l[c]["wall_s"],
                              q_s=plans_l[c]["q_s"], omg_size=len(plans_g[c]["order"]),
                              omg_covers=covers(plans_g[c])) for c in PREP}
        g["phi"] = {k: LP.split(found[k]["final"])[1].tolist() for k in found}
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
