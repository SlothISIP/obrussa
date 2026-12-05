"""RS: RQ's measurement-only oracles on N-7's five open 250-run cells (docs/orders/rs-oracle250-order.md).

One official command runs every registered stage, as RQ's (scripts/rl_oracle.py, imported unchanged):
  prepare  one process per cell: OM-G (gen_env.baseline, RO's row), N-4's frozen table over U, then in the RJ
           environment RQ's OM-L, OM-T and OM-TA. Guards: OM-G equals RO's row on f4 and f5; the truth agrees with
           every revealed row at the end of OM-T; every arm shares the start.
  ceiling  CEIL_WORKERS at a time with eight CP-SAT workers each: the fewest new candidates that route ALL*, then OC
           makes them. N-7 proved b* on one cell only, so an OPTIMAL solve must use at most N-7's b* (exactly it where
           N-7 proved it); every solve must route ALL* within the budget.
  gate     I and Rr on the one set D250, the decision row, the visible-set reading and the scale reading against RQ.
None of these arms is a policy. RQ's worker bodies are repeated here with the 250-run environment (rl_search.env_of,
RJ's) in place of RP's, which knows 100-run cells only.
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
import gen_env as E
import gen_div as V
import gen_oracle as O
import rl_generation as R
import rl_oracle as Q
import rl_search as RS

RO_OUT = ROOT / "build/ro-plan-1119"
RQ_OUT = ROOT / "build/rq-oracle-1119"
PRESERVE = Q.PRESERVE + (RQ_OUT,)
D250 = R.CELLS                                           # f1..f5-n250-s9, RJ's FIT 3 + DEV 2 (all open)
CELLS = ("f5-n250-s9", "f3-n250-s9", "f1-n250-s9", "f4-n250-s9", "f2-n250-s9")   # largest u1 table first
assert sorted(CELLS) == sorted(D250)
ARMS = Q.ARMS                                            # OM-L, OM-T, OM-TA, OC
PREP_WORKERS = 5
CEIL_WORKERS = 2                                         # times eight CP-SAT workers
TH = Q.TH                                                # 1 % of the set's runs
DIFFS = Q.DIFFS
RQ_SETS = ("T100", "H12")


def read(path):
    return RS.read(path)


def union_of(cell):
    return RS.cell_dirs(cell)[1]


def pins():
    files = []
    for cell in CELLS:
        base, union = RS.cell_dirs(cell)
        files += [base / n for n in ("pool.l2.json", "table.n1.json", "m0b.m1.json",
                                     cell + ".scene.json", cell + ".obrussa.pairs.json", cell + ".groups.json")]
        files += [union / n for n in ("pool.u1.json", "table.v1.json", "n1.ceil.u1.json", "n1.tgen.u1.json")]
        scene = json.loads((base / (cell + ".scene.json")).read_text(encoding="utf-8"))
        files.append(Path(E.D.N3.PACKS) / (scene["pack"] + ".json"))
    files += [ROOT / "rl/data/n4" / n for n in ("model.json", "kind.json", "freeze.json", "goff.json")]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p) for p in dict.fromkeys(files)}


# ---------------------------------------------------------------- workers
def _omg(env, meta):
    """RO's OM-G row (rl_plan._prep_body's baseline) in this environment."""
    env.work = Counter()
    t = time.perf_counter()
    st = E.baseline(env, "OM-G", meta, None)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="baseline", cell=env.cell, arm="OM-G")
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    return row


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
    omg = _omg(env, meta)
    t2 = time.perf_counter()
    qtab, qinfo = E.D.q_table(env.dc, meta)
    t3 = time.perf_counter()
    gone = O.absent(env)
    oml, _ = Q._row(env, meta, "OM-L", qtab)
    truth = O.Truth(env, qtab)
    omt, st = Q._row(env, meta, "OM-T", truth)
    pairs, bad = O.truth_agrees(env, st, truth)
    truth_a = O.Truth(env, qtab)
    omta, _ = Q._row(env, meta, "OM-TA", truth_a, gone)
    info = dict(cell=cell, env_s=t1 - t0, omg_s=t2 - t1, q_s=t3 - t2, q_model=qinfo["model"]["id"], q_U=qinfo["U"],
                absent=len(gone), slots=len(env.slots), budget=env.budget, lookups_t=dict(truth.n),
                lookups_ta=dict(truth_a.n), agree_pairs=pairs, agree_bad=bad,
                t_absent_tried=len(set(omt["attempts"]) & set(gone)),
                ta_absent_tried=len(set(omta["attempts"]) & set(gone)))
    return info, [oml, omt, omta], omg


def _ceil(cell, replay):
    try:
        return _ceil_body(cell, replay)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _ceil_body(cell, replay):
    """RQ's _ceil_body with the 250-run environment and N-7's union directory."""
    env = RS.env_of(cell)
    ceil = read(union_of(cell) / "n1.ceil.u1.json")
    tg = read(union_of(cell) / "n1.tgen.u1.json")
    made, info = O.fewest(env, ceil["arms"]["ALL"]["routed"], ceil["sol_all"])
    env.work = Counter()
    t = time.perf_counter()
    st = O.follow(env, made)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="oracle", cell=cell, arm="OC")
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    vis = {a: Q.visible_of(env, x) for a, x in replay.items()}
    if read_["status"] == "OPTIMAL":
        vis["OC"] = dict(V=len(final.sol), by="finish", replay_same=None)
    else:
        v, vi = O.visible_best(env, final, info["sol"])
        vis["OC"] = dict(V=v, by=vi["status"], legalized=vi["legalized"], wall_s=vi["wall_s"], replay_same=None)
    return dict(cell=cell, budget=env.budget, fewest=info, made=made, b_star=tg["b_star"],
                b_star_status=tg["b_star_status"], ALL=ceil["arms"]["ALL"]["routed"],
                ALL_status=ceil["arms"]["ALL"]["status"], visible=vis), row


# ---------------------------------------------------------------- guards
def check_prepare(infos, rows, omg_rows, ro_rows):
    """Prepare's guards; raises on the first failure and returns what each guard covered."""
    n = Counter()
    for r in rows + omg_rows:
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {r['cell']}")
        n["mechanical"] += 1
    ro = {r["cell"]: r for r in ro_rows if r["arm"] == "OM-G" and r["cell"] in D250}
    if not ro:
        raise RuntimeError("RO's OM-G rows on the 250-run cells are missing")
    omg = {r["cell"]: r for r in omg_rows}
    for c, r in ro.items():
        if c in omg:
            if not RS.same_run(omg[c], r):
                raise RuntimeError(f"OM-G does not reproduce RO's row on {c}")
            n["omg_ro"] += 1
    if set(D250) <= set(infos) and n["omg_ro"] != len(ro):
        raise RuntimeError("an RO cell's OM-G row was not compared")
    for c, info in infos.items():
        if info["agree_bad"] or not info["agree_pairs"]:
            raise RuntimeError(f"the truth disagrees with revealed rows on {c}")
        n["truth_pairs"] += info["agree_pairs"]
        if not info["lookups_t"].get("truth") or not info["lookups_ta"].get("truth"):
            raise RuntimeError(f"OM-T or OM-TA never read the true table on {c}")
        if info["ta_absent_tried"]:
            raise RuntimeError(f"OM-TA tried a slot with no u1 candidate on {c}")
        if len({tuple(r["start_ids"]) for r in rows + omg_rows if r["cell"] == c}) != 1:
            raise RuntimeError(f"the arms do not share the start on {c}")
        n["start"] += 1
    return dict(n)


def check_ceiling(ceils, rows):
    n = Counter()
    for r in rows:
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget OC row on {r['cell']}")
        n["mechanical"] += 1
    routed = {(r["cell"], r["arm"]): r for r in rows}
    for c, x in ceils.items():
        f = x["fewest"]
        if x["ALL_status"] != "OPTIMAL":
            raise RuntimeError(f"ALL* is not proven on {c}")
        if f["routed"] < x["ALL"]:
            raise RuntimeError(f"the fewest solve does not route ALL* on {c}")
        if f["new"] > x["budget"]:
            raise RuntimeError(f"the fewest solution needs more new candidates than the budget on {c}")
        if f["status"] == "OPTIMAL":
            if f["new"] > x["b_star"] or (x["b_star_status"] == "OPTIMAL" and f["new"] != x["b_star"]):
                raise RuntimeError(f"an OPTIMAL fewest solve contradicts N-7's b* on {c}")
            n["optimal"] += 1
        else:
            n["not_optimal"] += 1
        n["new_eq_bstar"] += f["new"] == x["b_star"]
        n["new_lt_bstar"] += f["new"] < x["b_star"]
        n["new_gt_bstar"] += f["new"] > x["b_star"]
        for a, v in x["visible"].items():
            if v["replay_same"] is False:
                raise RuntimeError(f"replaying {a}'s attempts did not give its solution again on {c}")
            if v.get("legalized"):
                raise RuntimeError(f"a visible-set solve failed surrogate legality on {c}")
            if not v["V"] <= x["ALL"]:
                raise RuntimeError(f"{a}'s visible-set optimum is above ALL* on {c}")
            n["replayed"] += v["replay_same"] is True
            n["visible"] += 1
        oc = routed.get((c, "OC"))
        if oc is not None and not oc["refused"] and len(x["made"]) == len(oc["attempts"]):
            if x["visible"]["OC"]["V"] != x["ALL"]:
                raise RuntimeError(f"the environment's rows do not hold ALL*'s solution on {c}")
            n["oc_visible_all"] += 1
    return dict(n)


# ---------------------------------------------------------------- gate
def _diffs(val, runs, cells):
    n = [runs[c] for c in cells]
    out = {}
    for key, (hi, lo) in DIFFS.items():
        g = [val[(c, hi)] - val[(c, lo)] for c in cells]
        out[key] = dict(sum=sum(g), rel=sum(g) / sum(n), lower=E.A.lower(g, n), cells=g)
    return out


def gate(rows, ceils, omg_rows, rq_gate, cells=D250):
    by = Q.routed_of(rows, ceils)
    runs = {r["cell"]: r["runs"] for r in rows}
    s = dict(runs=sum(runs[c] for c in cells), sums={a: sum(by[(c, a)] for c in cells) for a in ARMS + ("ALL*",)},
             diffs=_diffs(by, runs, cells))
    out = {"threshold": TH, "sets": {"D250": s}}
    d = s["diffs"]

    def ok(key):
        return d[key]["rel"] >= TH and d[key]["lower"] > 0

    out["checks"] = {"I": ok("I"), "Rr": ok("Rr"), "close": d["I"]["rel"] < TH and d["Rr"]["rel"] < TH}
    c = out["checks"]
    out["decision"] = ("info" if c["I"] else "ceiling-only" if c["Rr"] else "close" if c["close"] else "mixed")
    out["cells"] = {x: {a: by[(x, a)] for a in ARMS + ("ALL*",)} for x in cells}
    if all("visible" in ceils[x] for x in cells):
        out["visible"] = visible_reading(by, runs, ceils, cells)
    out["omg"] = omg_reading(by, omg_rows, cells)
    out["scale"] = {**{name: {k: rq_gate["sets"][name]["diffs"][k]["rel"] for k in DIFFS} for name in RQ_SETS},
                    "D250": {k: d[k]["rel"] for k in DIFFS}}
    return out


def visible_reading(by, runs, ceils, cells):
    """Not a gate: the same differences on the visible-set optima V, and each arm's finish shortfall V - routed."""
    v = {(c, a): x["V"] for c in cells for a, x in ceils[c]["visible"].items()}
    for c in cells:
        v[(c, "ALL*")] = ceils[c]["ALL"]
    return dict(sums={a: sum(v[(c, a)] for c in cells) for a in ARMS + ("ALL*",)}, diffs=_diffs(v, runs, cells),
                shortfall={a: sum(v[(c, a)] - by[(c, a)] for c in cells) for a in ARMS})


def omg_reading(by, omg_rows, cells):
    """Not a gate: of the room from OM-G (geometric verdicts) to OM-T (true verdicts), the share N-4's learned table
    closes ((OM-L - OM-G) / (OM-T - OM-G))."""
    g = {r["cell"]: r["routed"] for r in omg_rows}
    s = sum(g[c] for c in cells)
    to_t = sum(by[(c, "OM-T")] for c in cells) - s
    to_l = sum(by[(c, "OM-L")] for c in cells) - s
    return dict(cells={c: g[c] for c in cells}, sum=s, to_omt=to_t, to_oml=to_l,
                learned_share=(to_l / to_t) if to_t else None)


# ---------------------------------------------------------------- stages
def prepare(out, cells, workers=PREP_WORKERS):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    infos, rows, omg = {}, [], []
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_prep, (c,))) for c in cells]
        for i, (c, h) in enumerate(handles):
            infos[c], got, g = h.get()
            rows += got
            omg.append(g)
            v = {r["arm"]: r["routed"] for r in got}
            print(f"PREPARE {c}: OM-G {g['routed']} OM-L {v['OM-L']} OM-T {v['OM-T']} OM-TA {v['OM-TA']} "
                  f"({i + 1}/{len(cells)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "prepare.json", infos)
    R.write(out / "rows.prepare.json", rows)
    R.write(out / "rows.omg.json", omg)
    counts = check_prepare(infos, rows, omg, read(RO_OUT / "baselines.json"))
    print("PREPARE DONE " + json.dumps(counts), flush=True)
    return infos, rows, omg, counts


def ceiling(out, cells, rows_p, workers=CEIL_WORKERS):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    ceils, rows = {}, []
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_ceil, (c, Q.replay_of([r for r in rows_p if r["cell"] == c]))))
                   for c in cells]
        for i, (c, h) in enumerate(handles):
            ceils[c], row = h.get()
            rows.append(row)
            f = ceils[c]["fewest"]
            v = {a: x["V"] for a, x in ceils[c]["visible"].items()}
            print(f"CEILING {c}: fewest {f['status']} new {f['new']} (b* {ceils[c]['b_star']} "
                  f"{ceils[c]['b_star_status']}) routed {f['routed']} OC {row['routed']} (ALL* {ceils[c]['ALL']}) "
                  f"visible {v} ({i + 1}/{len(cells)}) elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "ceiling.json", ceils)
    R.write(out / "rows.ceiling.json", rows)
    counts = check_ceiling(ceils, rows)
    print("CEILING DONE " + json.dumps(counts), flush=True)
    return ceils, rows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rs-oracle250-1120")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    E.D.model_files()  # N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
    out.mkdir(exist_ok=False)
    before = pins()
    preserved = {str(q.relative_to(ROOT)).replace("\\", "/"): R.sha(q)
                 for d in PRESERVE for q in d.rglob("*") if q.is_file()}
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "preserved_changed": [], "stages": {}, "guards": {}}
    try:
        t = time.perf_counter(); infos, rows_p, omg, status["guards"]["prepare"] = prepare(out, CELLS)
        status["stages"]["prepare_s"] = time.perf_counter() - t
        t = time.perf_counter(); ceils, rows_c, status["guards"]["ceiling"] = ceiling(out, CELLS, rows_p)
        status["stages"]["ceiling_s"] = time.perf_counter() - t
        rows = rows_p + rows_c
        g = gate(rows, ceils, omg, read(RQ_OUT / "gate.json"), cells=tuple(c for c in D250 if c in CELLS))
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in rows + omg),
            "same_starts": all(len({tuple(r["start_ids"]) for r in rows + omg if r["cell"] == c}) == 1 for c in CELLS),
            "every_arm": sorted(Counter(r["arm"] for r in rows).items()) == sorted((x, len(CELLS)) for x in ARMS),
            "below_ceiling": Q.below_ceiling(rows + omg, ceils)}
        g["guards"] = status["guards"]
        R.write(out / "gate.json", g)
        if not all(g["checks_mechanical"].values()):
            raise RuntimeError("mechanical check failed: " + json.dumps(g["checks_mechanical"]))
        print("GATE DONE", g["decision"], json.dumps(g["checks"]), flush=True)
    except BaseException:
        status["failure"] = traceback.format_exc()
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
