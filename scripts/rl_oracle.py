"""RQ: how much room is left above OM-L in the RJ environment, measured without learning (docs/orders/rq-oracle-order.md).

One official command runs every registered stage:
  prepare  on the 22 cells (H12 first), one process each: N-4's frozen table over U, then in the RJ environment OM-L
           (that table), OM-T (the true u1 table in its place) and OM-TA (OM-T told which slots have no u1
           candidate). Guards: OM-L equals RP's row; the truth agrees with every revealed row at the end of OM-T.
  ceiling  on the 22 cells, CEIL_WORKERS at a time with eight CP-SAT workers each: the fewest new candidates that route
           ALL* (N-1's b*), then OC makes them in the environment. Guard: an OPTIMAL solve has N-1's b* and ALL*.
  gate     I = OM-T - OM-L and Rr = OC - OM-T on T100 and H12, and the decision row.
None of these arms is a policy: OM-T, OM-TA and OC read the u1 table or pool. RP's code is imported unchanged.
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
import rl_lplan as RP
import rl_search as RS

RP_OUT = ROOT / "build/rp-lplan-1119"
PRESERVE = (RS.RJ, RS.RK, RS.RM, RP.RN, RP.RO, RP_OUT)
T100, H12 = RP.T100, RP.H12
CELLS = H12 + T100                       # the heavier held-out cells first
ARMS = ("OM-L", "OM-T", "OM-TA", "OC")
PREP_WORKERS = 10                        # peak about 3.5 GB each (q table features)
CEIL_WORKERS = 2                         # times eight CP-SAT workers
TH = 0.01                                # of the set's runs
DIFFS = {"I": ("OM-T", "OM-L"), "Rr": ("OC", "OM-T"), "R": ("OC", "OM-L"), "TA": ("OM-TA", "OM-T"),
         "ALL": ("ALL*", "OM-L")}
SETS = (("T100", T100), ("H12", H12))


def read(path):
    return RS.read(path)


def union_of(cell):
    return RP.cell_dirs(cell)[1]


def pins():
    files = dict(RP.pins())
    for cell in CELLS:
        for n in ("n1.ceil.u1.json", "n1.tgen.u1.json"):
            p = union_of(cell) / n
            files[str(p.relative_to(ROOT)).replace("\\", "/")] = R.sha(p)
    return files


# ---------------------------------------------------------------- workers
def _row(env, meta, arm, qtab, drop=()):
    env.work = Counter()
    t = time.perf_counter()
    st = O.om_run(env, meta, qtab, drop)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="oracle", cell=env.cell, arm=arm)
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    return row, st


def _prep(cell):
    try:
        return _prep_body(cell)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def _prep_body(cell):
    t0 = time.perf_counter()
    env = RP.env_of(cell)
    meta = E.D.N3.Meta(env.dc)
    t1 = time.perf_counter()
    qtab, qinfo = E.D.q_table(env.dc, meta)
    t2 = time.perf_counter()
    gone = O.absent(env)
    oml, _ = _row(env, meta, "OM-L", qtab)
    truth = O.Truth(env, qtab)
    omt, st = _row(env, meta, "OM-T", truth)
    pairs, bad = O.truth_agrees(env, st, truth)
    truth_a = O.Truth(env, qtab)
    omta, _ = _row(env, meta, "OM-TA", truth_a, gone)
    info = dict(cell=cell, env_s=t1 - t0, q_s=t2 - t1, q_model=qinfo["model"]["id"], q_U=qinfo["U"],
                absent=len(gone), slots=len(env.slots), lookups_t=dict(truth.n), lookups_ta=dict(truth_a.n),
                agree_pairs=pairs, agree_bad=bad)
    return info, [oml, omt, omta]


def _ceil(cell, replay):
    try:
        return _ceil_body(cell, replay)
    except SystemExit as e:
        raise RuntimeError(f"worker exit on {cell}: {e}") from None


def replay_of(rows):
    """What the ceiling stage needs of a cell's prepare rows: arm -> attempts, solution, finish status, routed."""
    return {r["arm"]: dict(attempts=[int(c) for c in r["attempts"]], sol=[int(c) for c in r["sol"]],
                           status=r["final_read"]["status"], routed=r["routed"]) for r in rows}


def visible_of(env, x):
    """The visible-set optimum of an arm's final state (a reading): the finish's own value when the finish proved
    it, else the attempts replayed (they must give the row's solution again) and solved longer."""
    if x["status"] == "OPTIMAL":
        return dict(V=x["routed"], by="finish", replay_same=None)
    st = O.follow(env, x["attempts"])
    final, _ = env.finish(st)
    same = list(st.attempted) == x["attempts"] and [int(c) for c in final.sol] == x["sol"]
    v, info = O.visible_best(env, final)
    return dict(V=v, by=info["status"], legalized=info["legalized"], wall_s=info["wall_s"], replay_same=same)


def _ceil_body(cell, replay):
    env = RP.env_of(cell)
    ceil = read(union_of(cell) / "n1.ceil.u1.json")
    tg = read(union_of(cell) / "n1.tgen.u1.json")
    made, info = O.fewest(env, ceil["arms"]["ALL"]["routed"], ceil["sol_all"])
    env.work = Counter()
    t = time.perf_counter()
    st = O.follow(env, made)
    final, read_ = env.finish(st)
    row = dict(R.summary(env, st, final, read_, time.perf_counter() - t), type="oracle", cell=cell, arm="OC")
    row["kinds"] = dict(Counter(V.kind_name(env.dc.K[a]) for a in st.attempted))
    vis = {a: visible_of(env, x) for a, x in replay.items()}
    if read_["status"] == "OPTIMAL":
        vis["OC"] = dict(V=len(final.sol), by="finish", replay_same=None)
    else:
        v, vi = O.visible_best(env, final, info["sol"])
        vis["OC"] = dict(V=v, by=vi["status"], legalized=vi["legalized"], wall_s=vi["wall_s"], replay_same=None)
    return dict(cell=cell, fewest=info, made=made, b_star=tg["b_star"], b_star_status=tg["b_star_status"],
                ALL=ceil["arms"]["ALL"]["routed"], ALL_status=ceil["arms"]["ALL"]["status"], visible=vis), row


# ---------------------------------------------------------------- guards
def check_prepare(infos, rows, rp_oml):
    """Prepare's guards; raises on the first failure and returns what each guard covered."""
    rp = {r["cell"]: r for r in rp_oml}
    n = Counter()
    for r in rows:
        if not RS.mechanical_ok(r):
            raise RuntimeError(f"an illegal or over-budget {r['arm']} row on {r['cell']}")
        n["mechanical"] += 1
    for c, info in infos.items():
        oml = next(r for r in rows if r["cell"] == c and r["arm"] == "OM-L")
        if not RS.same_run(oml, rp[c]):
            raise RuntimeError(f"OM-L does not reproduce RP's row on {c}")
        n["oml_rp"] += 1
        if info["agree_bad"] or not info["agree_pairs"]:
            raise RuntimeError(f"the truth disagrees with revealed rows on {c}")
        n["truth_pairs"] += info["agree_pairs"]
        if len({tuple(r["start_ids"]) for r in rows if r["cell"] == c}) != 1:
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
        if f["status"] == "OPTIMAL":
            if f["new"] != x["b_star"] or f["routed"] < x["ALL"]:
                raise RuntimeError(f"an OPTIMAL fewest solve differs from N-1's b* or ALL* on {c}")
            n["optimal_equal"] += 1
        else:
            n["not_optimal"] += 1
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
        if oc is not None and f["routed"] >= x["ALL"] and not oc["refused"] and len(x["made"]) == len(oc["attempts"]):
            if x["visible"]["OC"]["V"] != x["ALL"]:
                raise RuntimeError(f"the environment's rows do not hold ALL*'s solution on {c}")
            n["oc_visible_all"] += 1
    return dict(n)


def below_ceiling(rows, ceils):
    """The environment can only make u1 candidates and reads u1's rows, so no arm may route more than ALL*."""
    return all(r["routed"] <= ceils[r["cell"]]["ALL"] for r in rows)


# ---------------------------------------------------------------- gate
def routed_of(rows, ceils):
    by = {(r["cell"], r["arm"]): r["routed"] for r in rows}
    for c, x in ceils.items():
        by[(c, "ALL*")] = x["ALL"]
    return by


def gate(rows, ceils):
    by = routed_of(rows, ceils)
    runs = {r["cell"]: r["runs"] for r in rows}
    out = {"threshold": TH, "sets": {}}
    for name, cells in SETS:
        n = [runs[c] for c in cells]
        sums = {a: sum(by[(c, a)] for c in cells) for a in ARMS + ("ALL*",)}
        diffs = {}
        for key, (hi, lo) in DIFFS.items():
            g = [by[(c, hi)] - by[(c, lo)] for c in cells]
            diffs[key] = dict(sum=sum(g), rel=sum(g) / sum(n), lower=E.A.lower(g, n), cells=g)
        out["sets"][name] = dict(runs=sum(n), sums=sums, diffs=diffs)
    sets = out["sets"].values()

    def ok(key):
        return all(s["diffs"][key]["rel"] >= TH and s["diffs"][key]["lower"] > 0 for s in sets)

    out["checks"] = {"I": ok("I"), "Rr": ok("Rr"),
                     "close": all(s["diffs"]["I"]["rel"] < TH and s["diffs"]["Rr"]["rel"] < TH for s in sets)}
    c = out["checks"]
    out["decision"] = ("info" if c["I"] else "ceiling-only" if c["Rr"] else "close" if c["close"] else "mixed")
    out["families"] = {f"f{f}": {k: sum(by[(c_, hi)] - by[(c_, lo)] for c_ in H12 if c_.startswith(f"f{f}-"))
                                 for k, (hi, lo) in DIFFS.items()} for f in (6, 7, 8)}
    if all("visible" in x for x in ceils.values()):
        out["visible"] = visible_reading(by, runs, ceils)
    return out


def visible_reading(by, runs, ceils):
    """Not a gate: the same differences on the visible-set optima V (what a better finish would route with the same
    candidates made), and each arm's finish shortfall V - routed."""
    v = {(c, a): x["V"] for c, y in ceils.items() for a, x in y["visible"].items()}
    for c, y in ceils.items():
        v[(c, "ALL*")] = y["ALL"]
    out = {}
    for name, cells in SETS:
        n = [runs[c] for c in cells]
        diffs = {}
        for key, (hi, lo) in DIFFS.items():
            g = [v[(c, hi)] - v[(c, lo)] for c in cells]
            diffs[key] = dict(sum=sum(g), rel=sum(g) / sum(n), lower=E.A.lower(g, n), cells=g)
        out[name] = dict(sums={a: sum(v[(c, a)] for c in cells) for a in ARMS + ("ALL*",)}, diffs=diffs,
                         shortfall={a: sum(v[(c, a)] - by[(c, a)] for c in cells) for a in ARMS})
    return out


# ---------------------------------------------------------------- stages
def prepare(out, cells):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    infos, rows = {}, []
    with ctx.Pool(PREP_WORKERS, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_prep, (c,))) for c in cells]
        for i, (c, h) in enumerate(handles):
            infos[c], got = h.get()
            rows += got
            v = {r["arm"]: r["routed"] for r in got}
            print(f"PREPARE {c}: OM-L {v['OM-L']} OM-T {v['OM-T']} OM-TA {v['OM-TA']} ({i + 1}/{len(cells)}) "
                  f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "prepare.json", infos)
    R.write(out / "rows.prepare.json", rows)
    counts = check_prepare(infos, rows, [r for r in read(RP_OUT / "baselines.json") if r["arm"] == "OM-L"])
    print("PREPARE DONE " + json.dumps(counts), flush=True)
    return infos, rows, counts


def ceiling(out, cells, rows_p):
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    ceils, rows = {}, []
    with ctx.Pool(CEIL_WORKERS, maxtasksperchild=1) as pool:
        handles = [(c, pool.apply_async(_ceil, (c, replay_of([r for r in rows_p if r["cell"] == c]))))
                   for c in cells]
        for i, (c, h) in enumerate(handles):
            ceils[c], row = h.get()
            rows.append(row)
            f = ceils[c]["fewest"]
            v = {a: x["V"] for a, x in ceils[c]["visible"].items()}
            print(f"CEILING {c}: fewest {f['status']} new {f['new']} (b* {ceils[c]['b_star']}) routed {f['routed']} "
                  f"OC {row['routed']} (ALL* {ceils[c]['ALL']}) visible {v} ({i + 1}/{len(cells)}) "
                  f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
    R.write(out / "ceiling.json", ceils)
    R.write(out / "rows.ceiling.json", rows)
    counts = check_ceiling(ceils, rows)
    print("CEILING DONE " + json.dumps(counts), flush=True)
    return ceils, rows, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="build/rq-oracle-1119")
    a = p.parse_args()
    out = ROOT / a.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    E.D.model_files()  # N-5's pins and N-4's frozen OM-L files must hold before any stage (sys.exit otherwise)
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
        t = time.perf_counter(); infos, rows_p, status["guards"]["prepare"] = prepare(out, CELLS)
        status["stages"]["prepare_s"] = time.perf_counter() - t
        t = time.perf_counter(); ceils, rows_c, status["guards"]["ceiling"] = ceiling(out, CELLS, rows_p)
        status["stages"]["ceiling_s"] = time.perf_counter() - t
        rows = rows_p + rows_c
        g = gate(rows, ceils)
        g["checks_mechanical"] = {
            "legal_budget_no_repeat": all(RS.mechanical_ok(r) for r in rows),
            "same_starts": all(len({tuple(r["start_ids"]) for r in rows if r["cell"] == c}) == 1 for c in CELLS),
            "every_arm": sorted(Counter(r["arm"] for r in rows).items()) == sorted((x, len(CELLS)) for x in ARMS),
            "below_ceiling": below_ceiling(rows, ceils)}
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
