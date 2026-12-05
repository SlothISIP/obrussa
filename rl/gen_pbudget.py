"""SF: the non-learned OM planners under a planning line at 500 runs (docs/orders/sf-cheap500-order.md).

The RL goal (docs/rl-order.md §17, set on 2026-12-02) asks an RL-trained plan proposer to lay at least
1 % more runs than the best non-learned planner with planning compute held to about a fifth of X100's (X100's masters
were given det 1,040 over the three open 500-run cells, so 69.33 a cell). Goal round 1/4 fixes that opponent: the
planners below, run under LINE = 70 det per cell, charged in the unit the order's §2.1 sets:

  - a planner is charged the deterministic time limit of every CP-SAT solve it asks for, when the solve runs
    (gen_omcost.cost: det, plus det2 when the second stage ran), whether or not the solve used all of it;
  - the environment (making a candidate and its repair, the finishes), the L table and the bookkeeping every OM
    planner does (prices by n2_gen.exp_block, the model a master solves, the public pool) are charged to no planner;
  - a planner starts a master only when its largest charge (det + det2) fits in what is left of the line, and stops
    otherwise.

ARMS, each gen_omplan.gen_om_x's loop (with f, gen_ptight.gen_om_t's without h) under the line:
  S30     gen_omplan's base (det 30, no cap, no second stage): RV's L/base, two masters at most
  X30     gen_omcost's X30 (det 30, the cap, det2 30): RV's L/X30
  S70     det 70, no cap: one master
  C70     det 70, the cap, no second stage: X100's master at the line's det (with one plan left, a second stage would
          only drop candidates the plan makes)
  S70fe   S70 with f from the public estimate (gen_pfill.Source: SC's L/X100fe's C-FILL rows)
  C70fe   C70 with f from the public estimate
gen_om_b under a line that never binds is gen_omplan.gen_om_x (gen_ptight.gen_om_t with f and an estimate source) on
the same table and seed: the tests, and the guard rows of the official run. Nothing here learns and nothing here reads
the u1 truth.
"""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_omcost as C
import gen_pfill as PF

W = PF.W
P, E, G, L = W.P, W.E, W.G, W.L
TAU, SDET = P.TAU, P.SDET
LINE = 70.                            # det per cell: X100's 1,040 over three cells, a fifth, rounded up
STOPS = ("no-new", "line", "attempts")
ARMS = {"S30": dict(P.PLANNERS["base"], f=False),
        "X30": dict({k: C.ARMS["X30"][k] for k in ("det", "cap", "det2")}, f=False),
        "S70": dict(det=70., cap=False, det2=0., f=False),
        "C70": dict(det=70., cap=True, det2=0., f=False),
        "S70fe": dict(det=70., cap=False, det2=0., f=True),
        "C70fe": dict(det=70., cap=True, det2=0., f=True)}


def charge(spec):
    """The largest charge of a master of spec: both stages' det."""
    return spec["det"] + spec["det2"]


def gen_om_b(k, L_, tau, spec, sdet, line=LINE, src=None, path=None):
    """gen_omplan.gen_om_x with spec's master (gen_ptight.gen_om_t's with f: its master on the estimate's source, the
    hint each plan's runs) under the line: a master starts only when charge(spec) fits in what is left. Returns (the
    first L_ it made, its path, the stop): "no-new" when a plan used no unmade candidate, "line" when the next master
    would not fit, "attempts" when L_ candidates are made; gen_env.BudgetDone (the environment's attempts) passes
    through. A path entry adds its det, its cost (gen_omcost.cost), the line spent after it and its model's clauses
    (model_clauses: a plan the attempts end midway records no clauses)."""
    if spec["f"] != (src is not None):
        raise RuntimeError("f reads the estimate's source, and only f")
    det, cap, det2 = spec["det"], spec["cap"], spec["det2"]
    sol, hint = list(k.sol_b), list(k.sol_b)
    path = [] if path is None else path
    spent = 0.
    while len(k.order) < L_:
        if charge(spec) > line - spent:
            return k.order[:L_], path, "line"
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        left = L_ - len(k.order)
        t = time.perf_counter()
        if src is None:
            ux, uy, val, st, clauses, info = P.master(k, tau, hint, det, pen, left if cap else None, det2)
        else:
            ux, uy, val, st, clauses, info = W.master(k, tau, hint, det, pen, left if cap else None, det2, src,
                                                      True, False)
        cost = C.cost(det, det2, info)
        spent += cost
        rec = dict(made=len(k.order), left=left, master=val, used=len(uy), master_status=st,
                   master_s=round(time.perf_counter() - t, 2))
        if src is not None:
            rec["hint_n"] = len(hint)
        rec.update(info, det=det, cost=cost, spent=spent, model_clauses=clauses)
        path.append(rec)
        if not uy:
            rec["routed"] = len(sol)
            return k.order[:L_], path, "no-new"
        chosen = ux + uy
        cbp = G.by_parent(k, chosen)
        uy.sort(key=lambda c: (-G.exp_block(k, c, cbp)[0], c))
        for c in uy:
            k.make(c)
        s, sinfo = k.solve(sdet, sol)
        if len(s) >= len(sol):
            sol = s
        hint = chosen
        rec.update(routed=len(sol), status=sinfo["status"], clauses=clauses, legalized=sinfo["legalized"])
    return k.order[:L_], path, "attempts"


def plan_run(env, meta, qtab, arm, line=LINE):
    """An arm of ARMS on the table qtab under the line: (the last state, the path, the estimate's reads, the stop).
    The stop is gen_om_b's, or "attempts" when the environment ended a plan midway (gen_env.BudgetDone)."""
    spec = ARMS[arm]
    k = E.Known(env, meta, qtab)
    src = PF.Source(k) if spec["f"] else None
    path, stop = [], "attempts"
    try:
        with L.learned():
            _, _, stop = gen_om_b(k, env.budget, TAU, spec, SDET, line, src, path)
    except E.BudgetDone:
        pass
    return k.state, path, (dict(src.n) if src is not None else {}), stop


def cost(path):
    """The line a path spent: its entries' costs."""
    return sum(x["cost"] for x in path)
