"""RU: the cost curve of RT's stronger non-learned OM planner (docs/orders/ru-omcost-order.md).

RT's X (gen_omplan: det 300, the plan capped at the budget left, a second stage at det 30) lifted OM-L to within
8 runs of OC at 29.5 times OM-L's master time. RU measures runs against the master's cost:

  X30, X100  gen_omplan.gen_om_x with det 30 / 100, the cap and det2 30 (RT's X at a smaller det)
  X30E       X30 whose stop rule escalates: a plan that uses no unmade candidate while budget is left is solved
             again at the next det of LADDER (30 -> 100 -> 300) with the same hint and prices. OM stops only when
             the plan at the top uses none. The plan after one that used some is at det 30 again.
  X30H       X30 whose stop rule changes the hint: a plan that uses no unmade candidate while budget is left asks
             the uncapped first stage (same det, hint and prices). If that plan uses none OM stops; otherwise the
             capped master is solved once more with that plan as the hint, and OM stops if it uses none.

The plans are gen_omplan.master's; gen_om_r with rule None is gen_omplan.gen_om_x (a test), and a rule changes only
what happens after a plan that uses no unmade candidate. The cost of a master call is the deterministic time it was
given: det, plus det2 when the second stage ran. Nothing here learns.
"""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_omplan as P

E, G, L = P.E, P.G, P.L
TAU, SDET = P.TAU, P.SDET
LADDER = (30., 100., 300.)
ARMS = {"X30": dict(det=30., cap=True, det2=30., rule=None),
        "X100": dict(det=100., cap=True, det2=30., rule=None),
        "X30E": dict(det=30., cap=True, det2=30., rule="E"),
        "X30H": dict(det=30., cap=True, det2=30., rule="H")}
RELAX = "H-relax"                     # the uncapped first stage X30H asks; it is not a plan OM makes


def cost(det, det2, info):
    """The deterministic time a master() call was given: the first stage, and the second when it ran."""
    return det + (det2 if info["status2"] is not None else 0.)


def spec_cost(spec, rec):
    """cost() of a path entry of gen_omplan.gen_om_x run with spec (RT's planners and X30/X100 carry no cost key)."""
    return rec["cost"] if "cost" in rec else cost(spec["det"], spec["det2"], rec)


def escalate(det):
    """The next det of LADDER above det, or None at the top."""
    up = [d for d in LADDER if d > det]
    return up[0] if up else None


def gen_om_r(k, L_, tau, det, sdet, cap=False, det2=0., rule=None, path=None):
    """gen_omplan.gen_om_x with a stop rule (module doc). Returns (the first L_ it made, its path); every master call
    is a path entry with its det, cost and retry (None, "E", "H" or RELAX). The path is appended to `path` when given,
    so a caller keeps it when the environment ends the plan midway (gen_env.BudgetDone)."""
    sol, hint = list(k.sol_b), list(k.sol_b)
    path = [] if path is None else path
    while len(k.order) < L_:
        bp = G.by_parent(k, sol)
        pen = {c: -G.exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        left = L_ - len(k.order)
        d, h, retry = det, hint, None
        while True:
            t = time.perf_counter()
            ux, uy, val, st, clauses, info = P.master(k, tau, h, d, pen, left if cap else None, det2)
            rec = dict(made=len(k.order), left=left, master=val, used=len(uy), master_status=st,
                       master_s=round(time.perf_counter() - t, 2), **info, det=d, cost=cost(d, det2, info), retry=retry)
            path.append(rec)
            if uy:
                break
            rec["routed"] = len(sol)
            if rule == "E" and escalate(d) is not None:
                d, retry = escalate(d), "E"
                continue
            if rule == "H" and retry is None:
                t = time.perf_counter()
                rx, ry, rval, rst, _, rinfo = P.master(k, tau, h, d, pen, None, 0.)
                path.append(dict(made=len(k.order), left=left, master=rval, used=len(ry), master_status=rst,
                                 master_s=round(time.perf_counter() - t, 2), **rinfo, det=d, cost=cost(d, 0., rinfo),
                                 retry=RELAX, routed=len(sol)))
                if ry:
                    h, retry = rx + ry, "H"
                    continue
            return k.order[:L_], path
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
    return k.order[:L_], path


def plan_run(env, meta, qtab, arm):
    """gen_omplan.plan_run for an arm of ARMS on the L table: (the last state, the path). X30 and X100 run
    gen_omplan.gen_om_x itself; X30E and X30H run gen_om_r."""
    spec = ARMS[arm]
    k = E.Known(env, meta, qtab)
    path = []
    try:
        with L.learned():
            if spec["rule"] is None:
                P.gen_om_x(k, env.budget, TAU, spec["det"], SDET, spec["cap"], spec["det2"], path=path)
            else:
                gen_om_r(k, env.budget, TAU, spec["det"], SDET, spec["cap"], spec["det2"], spec["rule"], path=path)
    except E.BudgetDone:
        pass
    return k.state, path
