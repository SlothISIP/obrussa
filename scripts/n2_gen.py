"""N-2: the rivals a learned generator would have to beat (docs/orders/n2-rivals-order.md). Three non-learned generators, one
of each class the N-1 record named, make new candidates of N-1's union pools from B under N-1's information model and are
read at N-1's budgets:
  PF  PathFinder with lazy slots: negotiated congestion over the runs' options. A made candidate costs its score, its
      history and its conflicts with the other runs' picks; an unmade one its parent's score and history, the prior's
      expected conflicts and a premium; a run that picks an unmade one makes it and picks again among what is made.
  CG  column generation: an LP master over the made candidates (run rows, the clique rows of a greedy cover of their
      conflicts, the C-FILL rows), its duals priced into every unmade candidate through the prior; make the best that
      price in, again, until none does or HiGHS stops an LP at its iteration limit (lp_maxiter).
  OM  an optimistic master: CP-SAT over the made candidates (their rows) and the unmade ones (the rows of their parents the
      prior keeps with probability >= tau), most runs first and then the unmade ones least likely to be free of the
      solution; make every unmade candidate its solution uses (the likeliest free first), solve the made set, again.
T4, N-1's strongest rule, is made again (n1_arms.run_rule) for its order: its path and its readings must be N-1's.

  python scripts/n2_gen.py make <cell>
  python scripts/n2_gen.py read <cell> [--tl 60] [--workers 8] [--seed 1]
  python scripts/n2_gen.py repeat <cell>
  python scripts/n2_gen.py gate <cell> [<cell> ...]
  python scripts/n2_gen.py prior <n1-root> <m0b-root> <cell> [<n1-root> <m0b-root> <cell> ...]

The information model (docs/orders/n1-slots-order.md §3.3): a generator knows every candidate's slot (run, sequence, slot,
layer), so its kind and its parent (the candidate of B of its run and sequence at the nearest slot of B, layer 0), and the
rows and data (score, tray fill) of the made candidates only; making a candidate shows its rows with every made one. Known
holds that and nothing else. The prior q(c, e): how often a new candidate c fails with e when c's parent fails with e's
parent, by (c's kind, e's kind, same layer); counted on the two prototype cells (PRIOR; `prior` counts it again). On both
prototypes every failing row between two candidates with parents has parents that fail (the subset property), so a new
candidate can only fail where its parent fails.
make    the orders of T4, PF, CG and OM (each stopped at 8 b*: what it makes first never depends on where it stops), their
        digests and paths, T4's path against N-1's -> $N2_ROOT/<cell>/n2.make.u1.json
read    CP-SAT on B and the first b of each order at b = b*, 2 b*, 4 b*, 8 b* (N-1's reading: --workers, the wall limit
        --tl, seed --seed, hinted with B's best, the better of the solve and the hint; its status and bound) and the kernel
        seconds of what each made by b (the pool's solve and verify seconds, the table rows between them and the made
        ones) -> n2.read.u1.json
repeat  make again without writing the orders: the same digests? -> n2.repeat.u1.json
gate    G-N3 per scale: the room ALL* - max(N-1's T1-T4, PF, CG, OM) at 2 b*, its share of the runs and a bootstrap lower
        bound; G-N3z the same for the room outside the pipe height lanes, max(0, L3Z - best) per cell (L3Z: N-1's
        ceiling without them); the room above L3Z, ALL* - max(best, L3Z), and the three at the other budgets reported
prior   the counts of the prior on the cells given, the failing rows that break the subset property, the new candidates
        without a parent
Reads $N1_ROOT/<cell> (default build/n1) and $M0B_ROOT/<cell> (default build/m0b), writes $N2_ROOT/<cell> (default build/n2)
only, never overwrites. Prints one JSON line."""
import glob
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import n1_arms as A  # noqa: E402

N2 = os.environ.get("N2_ROOT") or os.path.join(REPO, "build", "n2")
PTAG, TTAG = "u1", "v1"
NAME = {0: "B", 1: "W", 2: "Z", 3: "WZ", 4: "P"}
REF = "T4"
GENS = ("PF", "CG", "OM")
T4_DET, T4_ROUNDS, SEED = 30.0, 6, 1              # N-1's tgen (docs/orders/n1-slots-order.md §3.3)
PF_ARGS = {"pf0": 0.5, "growth": 1.3, "hist_gain": 0.2, "mu": 0.5, "iters": 200, "cap_it": 40}
CG_ARGS = {"m": 4, "eps": 1e-6, "lp_maxiter": 500000}    # lp_maxiter: §3.9 of the order (a stalled LP, 2026-11-04)
OM_ARGS = {"tau": 0.75, "det": 30.0, "sdet": 5.0}
G_N3_MIN = 0.02
# (c's kind, e's kind, same layer): (pairs whose parents fail, of them the pairs that fail), `prior` on the prototype
# cells build/n1-proto/f3-n25-s8 (M-0b root build/m0b) and build/n1-proto/f5-n100-s0 (build/as1)
PRIOR = {('P', 'B', False): (10457, 10202), ('P', 'P', False): (1552, 1350), ('P', 'P', True): (1552, 1552),
         ('P', 'W', False): (3622, 3487), ('P', 'WZ', False): (3622, 3360), ('P', 'WZ', True): (3622, 3519),
         ('P', 'Z', False): (8767, 8184), ('P', 'Z', True): (8767, 8767), ('W', 'B', True): (91712, 83669),
         ('W', 'P', False): (3622, 3487), ('W', 'W', True): (41434, 41434), ('W', 'WZ', False): (82868, 53788),
         ('W', 'Z', False): (176584, 82372), ('WZ', 'B', False): (183424, 87743), ('WZ', 'P', False): (3622, 3360),
         ('WZ', 'P', True): (3622, 3519), ('WZ', 'W', False): (82868, 53788), ('WZ', 'WZ', False): (82868, 53788),
         ('WZ', 'WZ', True): (82868, 82868), ('WZ', 'Z', False): (176584, 82372), ('WZ', 'Z', True): (176584, 160498),
         ('Z', 'B', False): (437088, 260406), ('Z', 'P', False): (8767, 8184), ('Z', 'P', True): (8767, 8767),
         ('Z', 'W', False): (176584, 82372), ('Z', 'WZ', False): (176584, 82372), ('Z', 'WZ', True): (176584, 160498),
         ('Z', 'Z', False): (420240, 247080), ('Z', 'Z', True): (420240, 420240)}


def q_table(prior):
    return {k: kept / n for k, (n, kept) in prior.items() if n}


Q = q_table(PRIOR)


def digest(xs):
    return hashlib.sha256(json.dumps(list(xs), separators=(",", ":")).encode()).hexdigest()[:16]


# -- the cell and what a generator knows of it ---------------------------------------------------------------------
class Cell:
    """A cell of N-1: the union pool and its table, B, every candidate's kind and parent, N-1's ceiling and rules."""

    def __init__(self, cell, n1=None, m0b=None, outputs=True):
        self.cell = cell
        self.d = os.path.join(n1 or A.N1, cell)
        self.files = {"pool": os.path.join(self.d, "pool.%s.json" % PTAG),
                      "table": os.path.join(self.d, "table.%s.json" % TTAG),
                      "base": os.path.join(m0b or A.M0B, cell, "pool.%s.json" % A.BASE_POOL)}
        if outputs:
            self.files["ceil"] = os.path.join(self.d, "n1.ceil.%s.json" % PTAG)
            self.files["tgen"] = os.path.join(self.d, "n1.tgen.%s.json" % PTAG)
        self.union, self.utab, self.ufail = A.pool_table(self.d, PTAG, TTAG)
        self.base = A.load(self.files["base"])
        self.K = A.kinds(self.union, self.base["lanes"])
        cands = self.union["cands"]
        if any(c["id"] != i for i, c in enumerate(cands)):
            sys.exit("the pool's ids are not its order")
        self.n = len(cands)
        self.run_of = [c["pair"] for c in cands]
        self.layer = [c.get("layer", 0) for c in cands]
        self.runs = list(range(len(self.union["pairs"])))
        self.base_ids = [c for c in range(self.n) if self.K[c] == 0]
        self.X = [c for c in range(self.n) if self.K[c] != 0]
        self.extras_of = defaultdict(list)
        for c in self.X:
            self.extras_of[self.run_of[c]].append(c)
        self.parent = A.parents(self.union, self.K, self.base["lanes"])
        self.P = [c if self.K[c] == 0 else self.parent.get(c) for c in range(self.n)]
        self.adj = A.adjacency(self.ufail)
        self.ceil = A.load(self.files["ceil"]) if outputs else None
        self.tgen = A.load(self.files["tgen"]) if outputs else None
        if outputs and (self.ceil["pool"], self.ceil["table"], self.tgen["pool"], self.tgen["table"]) != (PTAG, TTAG) * 2:
            sys.exit("N-1's outputs of %s were made from another pool or table" % cell)

    def inputs(self):
        return {k: A.sha16(p) for k, p in sorted(self.files.items())}


class Known:
    """What a generator knows (the information model): every candidate's slot facts (run, kind, layer, parent) and the
    rows, score and fill of the made ones. make(c) shows c's rows with the made candidates. B is made from the start, and
    B's best solution (N-1's ceiling) is known."""

    def __init__(self, cell):
        self._cell = cell
        self.runs, self.run_of, self.K, self.layer, self.P = cell.runs, cell.run_of, cell.K, cell.layer, cell.P
        self.base_ids, self.X, self.extras_of = cell.base_ids, cell.X, cell.extras_of
        self.sol_b = sorted(cell.ceil["sol_b"])
        self.made = set(self.base_ids)
        self.order = []
        self._rows = dict(sorted((k, w) for k, w in cell.ufail.items() if k[0] in self.made and k[1] in self.made))
        self._conf = {c: set() for c in self.base_ids}
        for a, b in self._rows:
            if self.run_of[a] != self.run_of[b]:
                self._conf[a].add(b)
                self._conf[b].add(a)

    def make(self, c):
        cell = self._cell
        if c in self.made or not self.K[c]:
            raise ValueError("not an unmade new candidate: %r" % c)
        self.made.add(c)
        self.order.append(c)
        mine = set()
        for e in sorted(cell.adj.get(c, ())):
            if e in self.made and e != c:
                for k in ((c, e), (e, c)):
                    if k in cell.ufail:
                        self._rows[k] = cell.ufail[k]
                if self.run_of[e] != self.run_of[c]:
                    mine.add(e)
                    self._conf[e].add(c)
        self._conf[c] = mine

    def conf(self, c):
        """The made candidates of other runs a made c has a failing row with."""
        if c not in self.made:
            raise KeyError("the rows of an unmade candidate: %d" % c)
        return self._conf[c]

    def score(self, c):
        if c not in self.made:
            raise KeyError("the score of an unmade candidate: %d" % c)
        return self._cell.union["cands"][c]["S"]

    def instance(self):
        """(SparseInstance of the made candidates with their rows, old id of each, new id of each)."""
        return A.sub_instance(self._cell.union, self._rows, self.made)

    def solve(self, det, hint):
        """The made set solved (one worker, deterministic limit det, hinted): (solution, info)."""
        inst, old, new_of = self.instance()
        h = [new_of[c] for c in hint if c in new_of]
        s, info = A.solve(inst, workers=1, seed=SEED, det=det, hint=h or None)
        return [old[c] for c in s], info


# -- the prior ---------------------------------------------------------------------------------------------------------
def q_of(k, c, e):
    """P(c fails with e | c's parent fails with e's parent) for a new c (1.0 when the prototypes never saw the key)."""
    return Q.get((NAME[k.K[c]], NAME[k.K[e]], k.layer[c] == k.layer[e]), 1.0)


def by_parent(k, sol):
    m = defaultdict(list)
    for e in sorted(sol):
        if k.P[e] is not None:
            m[k.P[e]].append(e)
    return m


def exp_block(k, c, chosen_by_parent):
    """(log P(c is free of the chosen candidates), their expected conflicts with c) under the prior for a new c with a
    parent: c can only fail with a chosen e whose parent fails with c's parent, each such row kept with probability
    q(c, e)."""
    lp = ek = 0.0
    for pe in sorted(k.conf(k.P[c])):
        for e in chosen_by_parent.get(pe, ()):          # pe is of another run than c (conf), and so is e
            q = q_of(k, c, e)
            ek += q
            lp += math.log(max(1e-12, 1.0 - q))
    return lp, ek


def wide(k, c):
    return 1 if k.K[c] & A.W else 0


# -- PF ----------------------------------------------------------------------------------------------------------------
def gen_pf(k, L, pf0, growth, hist_gain, mu, iters, cap_it):
    """PathFinder with lazy slots (module doc). Returns (the first L it made, its path)."""
    s0 = sum(k.score(c) for c in k.base_ids) / max(1, len(k.base_ids))
    hist = defaultdict(float)
    made_of = defaultdict(list)
    for c in k.base_ids:
        made_of[k.run_of[c]].append(c)
    pick = {k.run_of[c]: c for c in k.sol_b}
    for r in k.runs:
        if r not in pick and made_of[r]:
            pick[r] = min(made_of[r], key=lambda c: (k.score(c), c))
    path = []
    for it in range(iters if L > 0 else 0):
        pf = pf0 * growth ** min(it, cap_it)
        for r in k.runs:
            opts = [c for c in k.extras_of.get(r, ()) if c not in k.made and k.P[c] is not None]
            if not made_of[r] and not opts:
                continue
            others = {v for q, v in pick.items() if q != r}

            def cost_made(c):
                return (k.score(c) / s0) * (1.0 + hist[c]) * (1.0 + pf * len(k.conf(c) & others))
            bm = min(made_of[r], key=lambda c: (cost_made(c), c)) if made_of[r] else None
            cm = cost_made(bm) if bm is not None else math.inf
            if opts and len(k.order) < L:
                obp = by_parent(k, others)
                bu, cu = None, math.inf
                for c in opts:
                    p = k.P[c]
                    _, ek = exp_block(k, c, obp)
                    cc = (k.score(p) / s0) * (1.0 + hist[p]) * (1.0 + pf * ek) * (1.0 + mu)
                    if cc < cu - 1e-12:
                        bu, cu = c, cc
                if bu is not None and cu < cm - 1e-12:
                    k.make(bu)
                    if bu in k.made:   # demand generation can refuse the attempted slot
                        made_of[r].append(bu)
                        bm = min(made_of[r], key=lambda c: (cost_made(c), c))
            if bm is not None:
                pick[r] = bm
        chosen = set(pick.values())
        clash = {c: len(k.conf(c) & chosen) for c in sorted(chosen)}
        for c, n in clash.items():
            hist[c] += hist_gain * n
        path.append({"it": it, "made": len(k.order), "clashing": sum(1 for n in clash.values() if n)})
        if not any(clash.values()) or len(k.order) >= L:
            break
    return k.order[:L], path


# -- CG ----------------------------------------------------------------------------------------------------------------
def cover_star(k, c, covered):
    """Cliques (greedy) of made candidates covering the conflicts of a made c that `covered` does not hold yet."""
    out = []
    nb = k.conf(c)
    left = {e for e in nb if (min(c, e), max(c, e)) not in covered}
    while left:
        e0 = min(left)
        cl = [c, e0]
        cand = nb & k.conf(e0)
        while cand:
            def gain(v):
                return sum((min(v, w), max(v, w)) not in covered for w in cl)
            v = max(sorted(cand), key=gain)
            cl.append(v)
            cand = cand & k.conf(v)
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                a, b = cl[i], cl[j]
                covered.add((min(a, b), max(a, b)))
        left = {e for e in nb if (min(c, e), max(c, e)) not in covered}
        out.append(sorted(cl))
    return out


def lp_master(k, cliques, maxiter=None):
    """The LP over the made candidates: (LP value, its duals: {run: pi}, [sigma per clique], HiGHS's iterations), or None
    when HiGHS stops at maxiter iterations (a deterministic limit; there are then no duals to price with)."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    inst, old, new_of = k.instance()
    cols = sorted(k.made)
    idx = {c: i for i, c in enumerate(cols)}
    runs = sorted({k.run_of[c] for c in cols})
    ridx = {r: i for i, r in enumerate(runs)}
    rows, at, data, rhs = [], [], [], []
    for c in cols:
        rows.append(ridx[k.run_of[c]])
        at.append(idx[c])
        data.append(1.0)
    rhs.extend([1.0] * len(runs))
    for i, cl in enumerate(cliques):
        for c in cl:
            rows.append(len(runs) + i)
            at.append(idx[c])
            data.append(1.0)
    rhs.extend([1.0] * len(cliques))
    for (j, _tray, own, terms, capa, closed) in inst.fill_rows:
        r = len(rhs)
        if closed:
            rows.append(r)
            at.append(idx[old[j]])
            data.append(1.0)
            rhs.append(0.0)
            continue
        big = own + sum(terms.values())          # own x_j + sum a_i x_i <= capa when x_j = 1, free when x_j = 0
        rows.append(r)
        at.append(idx[old[j]])
        data.append(own + big)
        for i in sorted(terms):
            rows.append(r)
            at.append(idx[old[i]])
            data.append(terms[i])
        rhs.append(capa + big)
    a_ub = csr_matrix((data, (rows, at)), shape=(len(rhs), len(cols)))
    # no upper bounds: the run rows hold every x at 1 or less, and a bound would take the dual a run row has to price with
    opts = {} if maxiter is None else {"maxiter": int(maxiter)}
    lp = linprog(-np.ones(len(cols)), A_ub=a_ub, b_ub=np.array(rhs), bounds=(0, None), method="highs", options=opts)
    if lp.status == 1 and maxiter is not None:
        return None
    if lp.status != 0:
        raise RuntimeError("the LP master failed: %s" % lp.message)
    y = -lp.ineqlin.marginals
    return (-lp.fun, {r: float(y[ridx[r]]) for r in runs}, [float(v) for v in y[len(runs):len(runs) + len(cliques)]],
            int(lp.nit))


def gen_cg(k, L, m, eps, lp_maxiter):
    """Column generation over the slots (module doc). Returns (the first L it made, its path). An LP that HiGHS stops at
    lp_maxiter iterations stops it as an LP that prices nothing in does."""
    covered, cliques = set(), []
    for c in sorted(k.made):
        cliques.extend(cover_star(k, c, covered))
    path = []
    while len(k.order) < L:
        got = lp_master(k, cliques, lp_maxiter)
        if got is None:
            path.append({"made": len(k.order), "lp": None, "cliques": len(cliques), "priced": None, "best_rc": None,
                         "stopped": "lp_maxiter"})
            break
        val, pi, sigma, nit = got
        of = defaultdict(list)
        for i, cl in enumerate(cliques):
            if sigma[i] > 1e-12:
                for c in cl:
                    of[c].append(i)
        price = []
        for c in k.X:
            if c in k.made or k.P[c] is None:
                continue
            p = k.P[c]
            load = 0.0
            for i in of.get(p, ()):
                others = [e for e in cliques[i] if e != p]
                if others:
                    load += sigma[i] * sum(q_of(k, c, e) for e in others) / len(others)
            rc = 1.0 - pi.get(k.run_of[c], 0.0) - load
            if rc > eps:
                price.append((-rc, wide(k, c), c))
        path.append({"made": len(k.order), "lp": round(val, 4), "cliques": len(cliques), "priced": len(price),
                     "best_rc": round(-min(price)[0], 6) if price else None, "nit": nit})
        if not price:
            break
        price.sort()
        for _, _, c in price[:m]:
            k.make(c)
            if c in k.made:
                cliques.extend(cover_star(k, c, covered))
    return k.order[:L], path


# -- OM ----------------------------------------------------------------------------------------------------------------
def om_master(k, tau, hint, det, pen):
    """The optimistic master (module doc): (made candidates used, unmade candidates used, runs routed, status, clauses).
    Objective: M per routed run less the price round(10 (1 + pen[c])) per unmade c used, M = 1 + the sum over the runs of
    their dearest unmade candidate's price, so the most runs first and then the least price."""
    from ortools.sat.python import cp_model
    made = sorted(k.made)
    unmade = [c for c in k.X if c not in k.made and k.P[c] is not None]   # a candidate without a parent has no prior
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("x%d" % c) for c in made}
    y = {c: m.NewBoolVar("y%d" % c) for c in unmade}
    every = dict(x)
    every.update(y)
    by_run = defaultdict(list)
    for c in sorted(every):
        by_run[k.run_of[c]].append(every[c])
    for r in sorted(by_run):
        m.AddAtMostOne(by_run[r])
    clauses = 0
    for a in made:
        for b in sorted(k.conf(a)):
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
                clauses += 1
    kids = defaultdict(list)          # a candidate of B -> the candidates with it as parent (itself included)
    for c in sorted(every):
        if k.P[c] is not None:
            kids[k.P[c]].append(c)
    for c in unmade:
        for pe in sorted(k.conf(k.P[c])):
            if k.K[pe]:
                continue
            for e in kids.get(pe, ()):
                if e in y and e < c:
                    continue          # a pair of unmade candidates is added once, from the smaller id
                if q_of(k, c, e) >= tau:
                    m.AddBoolOr([y[c].Not(), every[e].Not()])
                    clauses += 1
    inst, old, new_of = k.instance()
    loads = {}
    for (j, tray, own, terms, capa, closed) in inst.fill_rows:
        if closed:
            m.Add(x[old[j]] == 0)
            continue
        ds = inst.sur.spec_of(j)["ds"]
        by = {}
        for i in sorted(terms):
            by.setdefault(inst.run_of[i], []).append(i)
        expr = []
        for r, cs in sorted(by.items()):
            if (r, tray, ds) not in loads:
                u = m.NewBoolVar("u")
                m.Add(u == sum(x[old[i]] for i in cs))
                loads[(r, tray, ds)] = u
            expr.append(int(round(terms[cs[0]] * 1000)) * loads[(r, tray, ds)])
        m.Add(int(round(own * 1000)) + sum(expr) <= int(capa * 1000 + 1e-6)).OnlyEnforceIf(x[old[j]])
    price = {c: int(round(10 * (1.0 + pen.get(c, 0.0)))) for c in unmade}
    top = defaultdict(int)            # a solution uses one unmade candidate per run at most: big outweighs any price
    for c in unmade:
        top[k.run_of[c]] = max(top[k.run_of[c]], price[c])
    big = 1 + sum(top.values())
    m.Maximize(big * sum(every.values()) - sum(price[c] * y[c] for c in unmade))
    hs = set(hint)
    for c in sorted(every):
        m.AddHint(every[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    s.parameters.max_deterministic_time = det
    s.parameters.num_workers = 1
    s.parameters.random_seed = SEED
    st = s.Solve(m)
    ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    ux = [c for c in made if ok and s.Value(x[c])]
    uy = [c for c in unmade if ok and s.Value(y[c])]
    return ux, uy, len(ux) + len(uy), s.StatusName(st), clauses


def gen_om(k, L, tau, det, sdet):
    """The optimistic master, again and again (module doc). Returns (the first L it made, its path)."""
    sol, hint, path = list(k.sol_b), list(k.sol_b), []
    while len(k.order) < L:
        bp = by_parent(k, sol)
        pen = {c: -exp_block(k, c, bp)[0] for c in k.X if c not in k.made and k.P[c] is not None}
        ux, uy, val, st, clauses = om_master(k, tau, hint, det, pen)
        if not uy:
            path.append({"made": len(k.order), "master": val, "used": 0, "routed": len(sol), "master_status": st})
            break
        chosen = ux + uy
        cbp = by_parent(k, chosen)
        uy.sort(key=lambda c: (-exp_block(k, c, cbp)[0], c))
        for c in uy:
            k.make(c)
        s, info = k.solve(sdet, sol)
        if len(s) >= len(sol):
            sol = s
        hint = chosen
        path.append({"made": len(k.order), "master": val, "used": len(uy), "routed": len(sol), "master_status": st,
                     "status": info["status"], "clauses": clauses, "legalized": info["legalized"]})
    return k.order[:L], path


GEN = {"PF": (gen_pf, PF_ARGS), "CG": (gen_cg, CG_ARGS), "OM": (gen_om, OM_ARGS)}


def run_gen(g, cell, L):
    k = Known(cell)
    fn, kw = GEN[g]
    t0 = time.perf_counter()
    order, path = fn(k, L, **kw)
    return {"order": order, "made": len(k.order), "digest": digest(order), "path": path,
            "wall_s": round(time.perf_counter() - t0, 1)}


def run_t4(cell):
    wide_ = frozenset(c for c in cell.X if cell.K[c] & A.W)
    t0 = time.perf_counter()
    path, order = A.run_rule(REF, cell.union, cell.ufail, cell.base_ids, cell.extras_of, T4_DET, T4_ROUNDS, SEED,
                             cell.adj, cell.parent, wide_)
    return path, order, round(time.perf_counter() - t0, 1)


# -- make, repeat, read ------------------------------------------------------------------------------------------------
def out_dir(cell):
    return os.path.join(N2, cell)


def cmd_make(cell):
    out_p = os.path.join(out_dir(cell), "n2.make.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    if not Q:
        sys.exit("no prior")
    c = Cell(cell)
    b = c.tgen["b_star"]
    L = 8 * b
    out = {"cell": cell, "runs": len(c.runs), "base": len(c.base_ids), "new": len(c.X), "b_star": b, "L": L,
           "inputs": c.inputs(), "no_parent": sum(1 for x in c.X if c.P[x] is None), "gens": {},
           "args": {"PF": PF_ARGS, "CG": CG_ARGS, "OM": OM_ARGS, "T4": {"det": T4_DET, "rounds": T4_ROUNDS, "seed": SEED}}}
    path, order, wall = run_t4(c)
    n1 = c.tgen["rules"].get(REF)
    out["gens"][REF] = {"order": order[:L], "made": len(order), "digest": digest(order[:L]), "path": path, "wall_s": wall,
                        "n1_path_same": None if n1 is None else path == n1["path"]}
    for g in GENS:
        out["gens"][g] = run_gen(g, c, L)
    os.makedirs(out_dir(cell), exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps({"cell": cell, "b_star": b, "L": L, "n1_path_same": out["gens"][REF]["n1_path_same"],
                      "made": {g: v["made"] for g, v in out["gens"].items()},
                      "wall_s": {g: v["wall_s"] for g, v in out["gens"].items()}}, sort_keys=True))
    return 0


def load_make(cell, c):
    mk = A.load(os.path.join(out_dir(cell), "n2.make.%s.json" % PTAG))
    if mk["inputs"] != c.inputs():
        sys.exit("the inputs of %s changed since make" % cell)
    return mk


def cmd_repeat(cell):
    out_p = os.path.join(out_dir(cell), "n2.repeat.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = Cell(cell)
    mk = load_make(cell, c)
    got = {g: run_gen(g, c, mk["L"]) for g in GENS}
    out = {"cell": cell, "L": mk["L"], "same": {g: got[g]["digest"] == mk["gens"][g]["digest"] for g in GENS},
           "digest": {g: got[g]["digest"] for g in GENS}, "wall_s": {g: got[g]["wall_s"] for g in GENS}}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if all(out["same"].values()) else 1


def budgets_of(b):
    return {"b*": b, "2b*": 2 * b, "4b*": 4 * b, "8b*": 8 * b}


def new_rows(c):
    """(a, b, tier, kernel seconds) of the table's rows with a new candidate at an end, from the shard files."""
    shards = sorted(glob.glob(os.path.join(c.d, "pairs.%s.s*.json" % TTAG)))
    if not shards:
        sys.exit("no shard files pairs.%s.s*.json" % TTAG)
    out = []
    for path in shards:
        for row in A.load(path)["rows"]:
            if c.K[row[0]] or c.K[row[1]]:
                out.append((row[0], row[1], row[3], row[5]))
    return out


def costs(c, order, budgets, rows):
    """Per budget b what making the first b of order costs: the pool's solve and verify seconds of those candidates, and
    the table rows (by tier) and their kernel seconds between them and the made candidates (B and the first b)."""
    pos = {x: i for i, x in enumerate(order)}
    ranked = []
    for a, b, tier, s in rows:
        ra = -1 if c.K[a] == 0 else pos.get(a)
        rb = -1 if c.K[b] == 0 else pos.get(b)
        if ra is not None and rb is not None:
            ranked.append((max(ra, rb), tier, s))
    out = {}
    for name, b in budgets.items():
        tiers = [0] * 5
        secs = 0.0
        for r, tier, s in ranked:
            if r < b:
                tiers[tier] += 1
                secs += s
        cands = c.union["cands"]
        out[name] = {"pool_s": round(sum(cands[x]["t_solve"] + cands[x]["t_verify"] for x in order[:b]), 1),
                     "rows": sum(tiers), "tiers": tiers, "row_s": round(secs, 1)}
    return out


def cmd_read(cell, tl, workers, seed):
    out_p = os.path.join(out_dir(cell), "n2.read.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = Cell(cell)
    mk = load_make(cell, c)
    budgets = budgets_of(mk["b_star"])
    rows = new_rows(c)
    t0 = time.perf_counter()
    gens = {}
    for g in (REF,) + GENS:
        order = mk["gens"][g]["order"]
        at = {}
        for name, b in budgets.items():
            keep = c.base_ids + order[:b]
            s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], tl, workers, seed)
            at[name] = {"budget": len(keep) - len(c.base_ids), "routed": len(s), "status": info["status"],
                        "bound": info["bound"], "legalized": info["legalized"], "wall": info["wall"],
                        "uses": {NAME[kk]: n for kk, n in sorted(Counter(c.K[x] for x in s if c.K[x]).items())}}
        gens[g] = {"at": at, "cost": costs(c, order, budgets, rows)}
    n1 = c.tgen["rules"].get(REF)
    all_known = c.tgen["all_known"]
    out = {"cell": cell, "runs": len(c.runs), "B": c.tgen["B"], "all_known": all_known, "b_star": mk["b_star"],
           "gens": gens, "inputs": mk["inputs"],
           "t4_same": None if n1 is None else all(gens[REF]["at"][x]["routed"] == n1["at"][x]["routed"]
                                                  and gens[REF]["at"][x]["budget"] == n1["at"][x]["budget"]
                                                  for x in budgets),
           "above_all": sorted("%s@%s" % (g, x) for g in gens for x in budgets if gens[g]["at"][x]["routed"] > all_known),
           "legalized": sum(v["legalized"] for g in gens for v in gens[g]["at"].values()),
           "unproved": sum(v["status"] != "OPTIMAL" for g in gens for v in gens[g]["at"].values()),
           "full": {"pool_s": round(c.ceil["arms"]["ALL"]["pool_s"] - c.ceil["arms"]["B"]["pool_s"], 1),
                    "rows": c.ceil["arms"]["ALL"]["rows"] - c.ceil["arms"]["B"]["rows"],
                    "row_s": round(c.ceil["arms"]["ALL"]["row_s"] - c.ceil["arms"]["B"]["row_s"], 1)},
           "wall_s": round(time.perf_counter() - t0, 1), "tl": tl, "workers": workers, "seed": seed}
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("gens", "inputs")} |
                     {"at2": {g: gens[g]["at"]["2b*"]["routed"] for g in gens}}, sort_keys=True))
    return 0


# -- gate ----------------------------------------------------------------------------------------------------------
def cmd_gate(cells):
    by = defaultdict(list)
    nop = {}                          # N-1's ceiling without the pipe height lanes (arm L3Z): the room of G-N3z
    for cell in cells:
        tg = A.load(os.path.join(A.N1, cell, "n1.tgen.%s.json" % PTAG))
        rd = A.load(os.path.join(out_dir(cell), "n2.read.%s.json" % PTAG))
        nop[cell] = A.load(os.path.join(A.N1, cell, "n1.ceil.%s.json" % PTAG))["arms"]["L3Z"]["routed"]
        by[A.scale_of(cell)].append((cell, tg, rd))
    out = {"pool": PTAG, "scales": {}}
    for n, rows in sorted(by.items()):
        runs = [tg["runs"] for _, tg, _ in rows]
        sc = {"cells": [c for c, _, _ in rows], "runs": sum(runs), "B": sum(tg["B"] for _, tg, _ in rows),
              "ALL*": sum(tg["all_known"] for _, tg, _ in rows), "b_star": sum(tg["b_star"] for _, tg, _ in rows),
              "L3Z*": sum(nop[c] for c, _, _ in rows), "at": {}, "room": {}, "best_at_2b*": {}, "cost_2b*": {}}
        for b in A.BUDGETS:
            old = [max(tg["rules"][r]["at"][b]["routed"] for r in A.RULES) for _, tg, _ in rows]
            new = [max(rd["gens"][g]["at"][b]["routed"] for g in GENS) for _, _, rd in rows]
            best = [max(o, w) for o, w in zip(old, new)]
            room = [tg["all_known"] - x for (_, tg, _), x in zip(rows, best)]
            room_z = [max(0, nop[cell] - x) for (cell, _, _), x in zip(rows, best)]       # under L3Z: outside P
            sc["at"][b] = {r: sum(tg["rules"][r]["at"][b]["routed"] for _, tg, _ in rows) for r in A.RULES}
            sc["at"][b].update({g: sum(rd["gens"][g]["at"][b]["routed"] for _, _, rd in rows) for g in GENS})
            sc["at"][b]["max T"] = sum(old)
            sc["at"][b]["max new"] = sum(new)
            sc["at"][b]["max"] = sum(best)
            sc["room"][b] = {"room": sum(room), "frac": round(sum(room) / sum(runs), 4), "room T": sum(
                tg["all_known"] - o for (_, tg, _), o in zip(rows, old)), "closed": sum(best) - sum(old),
                "room noP": sum(room_z), "room P": sum(
                    tg["all_known"] - max(x, nop[cell]) for (cell, tg, _), x in zip(rows, best))}
            if b == "2b*":
                s3, l3 = sum(room) / sum(runs), A.lower(room, runs)
                sc["G-N3"] = {"room": sum(room), "frac": round(s3, 4), "lower": round(l3, 4),
                              "pass": s3 >= G_N3_MIN and l3 > 0}
                sz, lz = sum(room_z) / sum(runs), A.lower(room_z, runs)
                sc["G-N3z"] = {"room": sum(room_z), "frac": round(sz, 4), "lower": round(lz, 4),
                               "pass": sz >= G_N3_MIN and lz > 0}
                for (cell, tg, rd), x in zip(rows, best):
                    names = [r for r in A.RULES if tg["rules"][r]["at"][b]["routed"] == x]
                    names += [g for g in GENS if rd["gens"][g]["at"][b]["routed"] == x]
                    sc["best_at_2b*"][cell] = names
        for g in (REF,) + GENS:
            sc["cost_2b*"][g] = {k: round(sum(rd["gens"][g]["cost"]["2b*"][k] for _, _, rd in rows), 1)
                                 for k in ("pool_s", "rows", "row_s")}
        sc["cost_full"] = {k: round(sum(rd["full"][k] for _, _, rd in rows), 1) for k in ("pool_s", "rows", "row_s")}
        sc["t4_same"] = all(rd["t4_same"] is True for _, _, rd in rows)
        sc["above_all"] = sum(len(rd["above_all"]) for _, _, rd in rows)
        sc["legalized"] = sum(rd["legalized"] for _, _, rd in rows)
        sc["unproved"] = sum(rd["unproved"] for _, _, rd in rows)
        out["scales"][str(n)] = sc
    print(json.dumps(out, sort_keys=True))
    return 0


# -- prior ---------------------------------------------------------------------------------------------------------
def prior_counts(c):
    """{(c's kind, e's kind, same layer): [pairs whose parents fail, of them failing]} over every new candidate c with a
    parent and every candidate e of another run with a parent that fails with c's parent; the failing rows (of two
    candidates of different runs with parents) whose parents do not fail; the new candidates without a parent."""
    st = defaultdict(lambda: [0, 0])
    kids = defaultdict(list)
    for e in range(c.n):
        if c.P[e] is not None:
            kids[c.P[e]].append(e)
    for x in c.X:
        p = c.P[x]
        if p is None:
            continue
        mine = c.adj.get(x, ())
        for pe in sorted(c.adj.get(p, ())):
            for e in kids.get(pe, ()):
                if c.run_of[e] == c.run_of[x]:
                    continue
                v = st[(NAME[c.K[x]], NAME[c.K[e]], c.layer[x] == c.layer[e])]
                v[0] += 1
                v[1] += e in mine
    broken = sum(1 for a, b in c.ufail if c.run_of[a] != c.run_of[b] and c.P[a] is not None and c.P[b] is not None
                 and c.P[b] not in c.adj.get(c.P[a], ()))
    return dict(st), broken, sum(1 for x in c.X if c.P[x] is None)


def cmd_prior(triples):
    total = defaultdict(lambda: [0, 0])
    cells = []
    for n1, m0b, cell in triples:
        c = Cell(cell, n1, m0b, outputs=False)
        st, broken, orphans = prior_counts(c)
        for key_, (n, kept) in st.items():
            total[key_][0] += n
            total[key_][1] += kept
        cells.append({"cell": cell, "n1": n1, "m0b": m0b, "rows": len(c.ufail), "broken": broken, "no_parent": orphans,
                      "new": len(c.X)})
    out = {"cells": cells, "prior": sorted([kc, ke, same, n, kept] for (kc, ke, same), (n, kept) in total.items()),
           "frozen": sorted([kc, ke, same, n, kept] for (kc, ke, same), (n, kept) in PRIOR.items())}
    out["same_as_frozen"] = out["prior"] == out["frozen"]
    print(json.dumps(out, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd in ("make", "repeat") and len(rest) == 1:
        return cmd_make(rest[0]) if cmd == "make" else cmd_repeat(rest[0])
    if cmd == "gate" and rest:
        return cmd_gate(rest)
    if cmd == "prior" and rest and len(rest) % 3 == 0:
        return cmd_prior([tuple(rest[i:i + 3]) for i in range(0, len(rest), 3)])
    if cmd == "read" and rest:
        cell, rest = rest[0], rest[1:]
        tl = A.opt(rest, "--tl", 60.0, float)
        workers = A.opt(rest, "--workers", 8, int)
        seed = A.opt(rest, "--seed", 1, int)
        if rest:
            sys.exit(__doc__)
        return cmd_read(cell, tl, workers, seed)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
