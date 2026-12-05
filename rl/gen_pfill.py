"""SC: the unmade candidates' C-FILL rows from a public estimate (docs/orders/sc-fill500-order.md).

SB (rl/gen_ptight.py) tightened gen_omplan.master's relaxations one at a time on X100 and found the structure share in
f: with an unmade candidate's C-FILL rows taken from its u1 data, TA's X100 rose 39.50 runs over h alone (two master
seeds on the three open 500-run cells), to within 3.50 runs of the oracle. f reads the u1 truth, so it ran on table TA
only. Here the data of an unmade slot can come from public information instead: the data of its parent, the candidate
of B of its run and corridor sequence at its lane clamped to B's lanes and layer 0 (the cell's P, n1_arms.parents). B
is made from the start, so the parent's data is in the planner's public pool (gen_env.Environment.public_pool) and in
the policy's features (gen_env's static features read it too). The estimate is exact for a cable's layer slot (its u1
fill is its parent's on all three cells) and misses or adds about a tray of the own C-FILL entries of a lane slot past
B's lanes and of a pipe's height lane (the order's §1.2).

PLANNERS on X100 (det 100, the cap, det2 30; gen_omcost.ARMS), each (tightenings, f's data):
  X100fe   f, the estimate
  X100hfe  h and f, the estimate
  X100hf   h and f, the u1 data of a slot with a u1 candidate and the estimate of a slot with none: gen_ptight's X100hf
           on table TA (whose master has no slot without a u1 candidate), and the L table's control (whose master keeps
           them: the estimate's error on the same table)
  X100f    f, the same data as X100hf (table TA's control: f without h)
  X100, X100h   gen_ptight's (no f)
Only the data of the C-FILL rows changes: the candidates, the clauses, the prices, the det, the seed, the order a plan
is made in, the stop rule and the environment are gen_ptight's and gen_omplan's. Nothing here learns.
"""
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_ptight as W

P, E, G, L = W.P, W.E, W.G, W.L
TAU, SDET, X100 = W.TAU, W.SDET, W.X100
PLANNERS = {"X100": ("", None), "X100h": ("h", None), "X100fe": ("f", "est"), "X100hfe": ("hf", "est"),
            "X100hf": ("hf", "u1"), "X100f": ("f", "u1")}
PUBLIC = tuple(p for p, (_t, s) in PLANNERS.items() if s != "u1")   # the planners that never read the u1 truth


class Source:
    """f's data of an unmade slot c (gen_ptight.build calls data(c) for every slot it has that the planner has not
    made): with no truth its parent's data from the planner's public pool; with a truth (gen_ptight.Truth) the u1 data
    of a slot that has a u1 candidate, its parent's otherwise. n["est"] counts the parent reads; the truth counts its
    own."""

    def __init__(self, k, truth=None):
        self.k, self.truth = k, truth
        self.n = Counter()

    def estimate(self, c):
        """The data of c's parent, a made candidate of B other than c (raises otherwise)."""
        p = self.k.P[c]
        if p is None or p == c or p not in self.k.made or self.k.K[p]:
            raise RuntimeError(f"slot {c} has no made parent of B to estimate from")
        self.n["est"] += 1
        return self.k._cell.union["cands"][p]

    def data(self, c):
        if c in self.k.made:
            raise RuntimeError(f"the data of a made candidate ({c}) is the pool's, not an estimate's")
        if self.truth is not None and c in self.truth.uid:
            return self.truth.data(c)
        return self.estimate(c)


def plan_run(env, meta, qtab, planner, drop=(), truth=None):
    """A planner of PLANNERS on the table qtab with the slots `drop` left out of the master: (the last state, the
    path, the estimate's reads). Without f it is gen_ptight.plan_run; with f the C-FILL data of an unmade slot comes
    from Source: a public planner (PUBLIC) must not be given the truth and one with the u1 data must be."""
    tight, source = PLANNERS[planner]
    if "f" not in tight:
        st, path = W.plan_run(env, meta, qtab, planner, drop, None)
        return st, path, {}
    if (source == "u1") != (truth is not None):
        raise RuntimeError(f"{planner} {'reads' if source == 'u1' else 'must not read'} the u1 truth")
    k = E.Known(env, meta, qtab)
    for c in drop:
        if c in k.X:
            k.X.remove(c)
            extra = k.extras_of.get(k.run_of[c])
            if extra and c in extra:
                extra.remove(c)
    src = Source(k, truth)
    path = []
    try:
        with L.learned():
            W.gen_om_t(k, env.budget, TAU, X100["det"], SDET, X100["cap"], X100["det2"], tight, src, path=path)
    except E.BudgetDone:
        pass
    return k.state, path, dict(src.n)
