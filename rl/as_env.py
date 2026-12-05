"""The sequential assignment game and its agent (docs/orders/m2-agent-order.md). numpy and scipy.sparse only: this module
never imports torch (docs/rl-order.md 14.5: the process that searches is not the process that trains).

An instance is the SparseInstance of rl/assign_sparse.py: runs, candidates (each verified alone), the conflict graph between
candidates of different runs, and the C-FILL rows. The game:

  state     the alive candidates (a candidate is alive while no chosen candidate conflicts with it and its run is not routed),
            the alive degree of every candidate (its alive conflict neighbours), and the chosen candidates
  action    one alive candidate; choosing it kills its conflict neighbours and the other candidates of its run
  end       no candidate is alive
  result    the chosen candidates through the exact surrogate's whole-document recheck (`inst.legalize`): C-FILL can still
            reject a conflict-free choice, and the run the recheck blames is dropped. The reward is the number of runs left;
            the sum of the solver's own score S breaks a tie in the labels, not here.
  rollout   H, the min-kill heuristic of rl/assign_scale.py: take the alive candidate with the fewest alive conflicts
            (then the lowest S, then the lowest id) until the game ends. `Game.rollout_h` takes exactly the candidates
            `assign_scale.min_kill(inst, "mk")` takes.

The agent is a GNN over the conflict graph (static features, mean over conflict neighbours, mean over the run) that gives
every candidate an embedding once, a policy head that scores every alive candidate from its embedding and its dynamic
features, and a value head. PUCT with a fixed number of simulations picks the next candidate. Everything here is float64,
has no clock and no random draw unless the caller passes a generator (the teacher does, the evaluation never does), so
the same weights on the same instance give the same solution and the same work counters.

Nothing here draws a path or makes a coordinate: an action is the id of a candidate in the pool."""
import json
import math
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

WIDTH, LAYERS = 48, 3
F_STATIC, F_DYN, F_GLOB = 13, 5, 4
K_ACTIONS = 8
C_PUCT = 1.5
FORMAT = "as-weights-1"


def fnv64(data):
    h = 14695981039346656037
    for c in data:
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


# -- graph and static features ----------------------------------------------------------------------------------
class Graph:
    """Arrays of an instance: candidate index i = position in inst.ids. Built once per instance."""

    def __init__(self, inst):
        self.inst = inst
        ids = list(inst.ids)
        self.ids = np.array(ids, dtype=np.int64)
        n = self.n = len(ids)
        ix = {c: i for i, c in enumerate(ids)}
        self.runs = sorted(inst.runs)
        rk = {r: k for k, r in enumerate(self.runs)}
        self.nr = len(self.runs)
        self.runk = np.array([rk[inst.run_of[c]] for c in ids], dtype=np.int64)
        self.cnt = np.bincount(self.runk, minlength=self.nr)
        order = np.argsort(self.runk, kind="stable")
        bounds = np.concatenate([[0], np.cumsum(self.cnt)])
        self.sib = [order[bounds[k]:bounds[k + 1]] for k in range(self.nr)]
        rows, cols = [], []
        for c in ids:
            i = ix[c]
            for y in sorted(inst.conf[c]):
                rows.append(i)
                cols.append(ix[y])
        rows = np.array(rows, dtype=np.int64)
        cols = np.array(cols, dtype=np.int64)
        o = np.lexsort((cols, rows))
        rows, cols = rows[o], cols[o]
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        self.indptr = np.cumsum(indptr)
        self.indices = cols
        self.deg0 = np.diff(self.indptr)
        self.md = max(float(self.deg0.mean()) if n else 1.0, 1.0)
        self.score = np.array([inst.score[c] for c in ids], dtype=np.float64)
        inv = np.where(self.deg0 > 0, 1.0 / np.maximum(self.deg0, 1), 0.0)
        self.Am = sp.csr_matrix((np.repeat(inv, self.deg0), self.indices, self.indptr), shape=(n, n))
        self.Gm = sp.csr_matrix((np.ones(n), (self.runk, np.arange(n))), shape=(self.nr, n))
        self.X = static_features(inst, self, ix)

    def nbrs(self, i):
        return self.indices[self.indptr[i]:self.indptr[i + 1]]


def static_features(inst, g, ix):
    """(n, F_STATIC) float64. Everything is a function of the instance: the candidate against its run's other candidates
    (score, length, bends), the conflict degree, the fill rows that can bind it, the lane slot."""
    n, nr, runk = g.n, g.nr, g.runk
    ids = g.ids
    sc = g.score
    length = np.array([inst.length[c] for c in ids], dtype=np.float64)
    bends = np.array([inst.bends[c] for c in ids], dtype=np.float64)
    deg = g.deg0.astype(np.float64)

    def run_min(v):
        m = np.full(nr, np.inf)
        np.minimum.at(m, runk, v)
        return m[runk]

    def run_mean(v):
        s = np.zeros(nr)
        np.add.at(s, runk, v)
        return (s / np.maximum(g.cnt, 1))[runk]

    rank = np.zeros(n)
    for k in range(nr):
        idx = g.sib[k]
        o = idx[np.argsort(sc[idx], kind="stable")]
        rank[o] = np.arange(len(o)) / max(len(o) - 1, 1)
    nfill = np.zeros(n)
    worst = np.zeros(n)
    own = np.zeros(n)
    for (j, _tray, a, terms, cap, closed) in inst.fill_rows:
        i = ix[j]
        nfill[i] += 1
        if closed:
            worst[i] = 3.0
            continue
        worst[i] = max(worst[i], min(3.0, (a + sum(terms.values())) / cap))
        own[i] = max(own[i], a / cap)
    cands = inst.pool["cands"]
    seq = np.array([cands[c]["seq"] for c in ids], dtype=np.float64)
    slot = np.array([cands[c]["slot"] for c in ids], dtype=np.float64)
    k_seq = max(float(inst.pool.get("k", 1)) - 1.0, 1.0)
    lanes = max(float(inst.pool.get("lanes", 1)), 1.0)
    X = np.stack([
        np.log(sc / run_min(sc)), rank, np.log1p(deg), deg / np.maximum(run_mean(deg), 1e-9) - 1.0,
        length / run_min(length) - 1.0, (bends - run_min(bends)) / 10.0, g.cnt[runk] / 10.0, nfill / 4.0, worst, own,
        np.log1p(run_mean(deg)), seq / k_seq, slot / lanes,
    ], 1)
    assert X.shape[1] == F_STATIC
    return X


# -- the game ---------------------------------------------------------------------------------------------------
class CapacityMask:
    """Incremental conditional C-FILL rows. Both a new owner's rows and already chosen owners bind.

    Totals exclude alternatives of the owner's run (which cannot coexist). Positive areas make rejection monotone.
    Near a numeric boundary, use the surrogate's exact sum in sorted final-assignment order.
    """
    def __init__(self, inst, g):
        self.inst, self.g = inst, g
        ix = {int(c): i for i, c in enumerate(g.ids)}
        self.owner, self.base, self.cap, self.closed, self.tol = [], [], [], [], []
        self.cols = [[] for _ in range(g.n)]
        self.own_rows = [[] for _ in range(g.n)]
        self.members, self.coeff = [], []
        holders = {}
        for c in inst.ids:
            area = inst.sur.spec_of(c)["area"]
            for ds, trays in inst.pool["cands"][c]["fill"]["mem"].items():
                for tray in set(trays):
                    holders.setdefault((ds, tray), {})[c] = area
        rows = []
        for j in inst.ids:
            spec = inst.sur.spec_of(j)
            for en in inst.pool["cands"][j]["fill"]["own"]:
                terms = {c: a for c, a in holders.get((spec["ds"], en["c"]), {}).items() if inst.run_of[c] != inst.run_of[j]}
                maxima = {}
                for c, area in terms.items():
                    maxima[inst.run_of[c]] = max(maxima.get(inst.run_of[c], 0.), area)
                cap = (spec["limit"] + inst.sur.eps) * en["A"]
                # Retain the rounding neighbourhood omitted by static fill_rows.
                if en["closed"] or spec["area"] + sum(maxima.values()) >= cap - 1e-9 * en["A"]:
                    rows.append((j, en, spec["area"], terms, cap))
        for r, (j, en, area, terms, cap) in enumerate(rows):
            self.owner.append(ix[j])
            self.base.append(area)
            self.cap.append(cap)
            self.closed.append(en["closed"])
            self.tol.append(1e-9 * en["A"])
            self.own_rows[ix[j]].append(r)
            entries = sorted((ix[c], a) for c, a in terms.items())
            self.members.append(np.array([i for i, a in entries], dtype=np.int64))
            self.coeff.append(np.array([a for i, a in entries], dtype=np.float64))
            for i, a in entries:
                self.cols[i].append((r, a))
        self.owner = np.array(self.owner, dtype=np.int64)
        self.base, self.cap, self.tol = (np.array(x, dtype=np.float64) for x in (self.base, self.cap, self.tol))
        self.col_rows = [np.array([r for r, a in col], dtype=np.int64) for col in self.cols]
        self.col_area = [np.array([a for r, a in col], dtype=np.float64) for col in self.cols]

    def filter(self, alive, totals, chosen, rows):
        selected = set(chosen)

        def exact_fails(owner, extra):
            final = sorted(int(self.g.ids[i]) for i in (*chosen, extra))
            j = int(self.g.ids[owner])
            return not self.inst.sur.fill_ok(j, [c for c in final if c != j])[0]

        for r in rows:
            owner, slack, tol = self.owner[r], self.cap[r] - totals[r], self.tol[r]
            if alive[owner]:
                if self.closed[r] or slack < -tol or (abs(slack) <= tol and exact_fails(owner, owner)):
                    alive[owner] = False
            elif owner in selected:
                ids, coeff = self.members[r], self.coeff[r]
                suspect = alive[ids] & (coeff >= slack - tol)
                for i, area in zip(ids[suspect], coeff[suspect]):
                    if area > slack + tol or exact_fails(owner, int(i)):
                        alive[i] = False


class State:
    __slots__ = ("alive", "deg", "chosen", "n_alive", "fill")

    def __init__(self, alive, deg, chosen, n_alive, fill=None):
        self.alive, self.deg, self.chosen, self.n_alive = alive, deg, chosen, n_alive
        self.fill = fill


class Game:
    def __init__(self, inst, graph=None, capacity_mask=False):
        self.inst = inst
        self.g = graph or Graph(inst)
        self.capacity = CapacityMask(inst, self.g) if capacity_mask else None
        self.work = {"steps": 0, "rollouts": 0, "finals": 0}

    def init(self):
        alive = np.ones(self.g.n, dtype=bool)
        fill = self.capacity.base.copy() if self.capacity else None
        if self.capacity:
            self.capacity.filter(alive, fill, (), range(len(fill)))
        deg = self.g.deg0.copy()
        for i in np.flatnonzero(~alive):
            deg[self.g.nbrs(i)] -= 1
        return State(alive, deg, (), int(alive.sum()), fill)

    def done(self, st):
        return st.n_alive == 0

    def step(self, st, i):
        """Choose candidate i (alive): kill its alive conflict neighbours and its alive run-mates, lower the alive degree of
        their neighbours."""
        g = self.g
        if not st.alive[i]:
            raise ValueError("candidate is not alive")
        self.work["steps"] += 1
        nb = g.nbrs(i)
        sb = g.sib[g.runk[i]]
        killed = np.concatenate([nb[st.alive[nb]], sb[st.alive[sb]]])
        killed = np.unique(killed)
        alive = st.alive.copy()
        alive[killed] = False
        fill = None
        chosen = st.chosen + (int(i),)
        if self.capacity:
            cap = self.capacity
            fill = st.fill.copy()
            affected = cap.col_rows[i]
            fill[affected] += cap.col_area[i]
            rows = np.union1d(affected, cap.own_rows[i]).astype(np.int64)
            cap.filter(alive, fill, chosen, rows)
            killed = np.flatnonzero(st.alive & ~alive)
        parts = [g.indices[g.indptr[k]:g.indptr[k + 1]] for k in killed]
        deg = st.deg - np.bincount(np.concatenate(parts), minlength=g.n) if parts else st.deg.copy()
        return State(alive, deg, chosen, st.n_alive - len(killed), fill)

    def pick_h(self, st):
        """The min-kill choice: fewest alive conflicts, then lowest S, then lowest id."""
        idx = np.nonzero(st.alive)[0]
        d = st.deg[idx]
        c = idx[d == d.min()]
        return int(c[np.argmin(self.g.score[c])])

    def rollout_h(self, st):
        self.work["rollouts"] += 1
        while not self.done(st):
            st = self.step(st, self.pick_h(st))
        return st

    def solution(self, st):
        return [int(self.g.ids[i]) for i in st.chosen]

    def final(self, st):
        """The legal assignment of a finished or unfinished state: the chosen candidates through the whole-document recheck."""
        self.work["finals"] += 1
        return self.inst.legalize(sorted(self.solution(st)))

    def dyn(self, st):
        """(idx, D (len(idx), F_DYN), G (F_GLOB,)) for every alive candidate."""
        g = self.g
        idx = np.nonzero(st.alive)[0]
        ad = st.deg[idx].astype(np.float64)
        run_alive = np.bincount(g.runk[idx], minlength=g.nr)
        order = np.argsort(ad, kind="stable")
        rank = np.empty(len(idx))
        rank[order] = np.arange(len(idx)) / max(len(idx) - 1, 1)
        D = np.stack([ad / g.md, ad / (g.deg0[idx] + 1.0), (run_alive[g.runk[idx]] - 1.0) / 10.0, (ad - ad.min()) / g.md, rank], 1)
        G = np.array([len(st.chosen) / g.nr, np.count_nonzero(run_alive) / g.nr, len(idx) / g.n, ad.mean() / g.md])
        return idx, D, G


# -- weights ----------------------------------------------------------------------------------------------------
def arch():
    return {"width": WIDTH, "layers": LAYERS, "f_static": F_STATIC, "f_dyn": F_DYN, "f_glob": F_GLOB}


def tensor_shapes():
    """name -> shape of every tensor of the network (torch Linear layout: (out, in))."""
    W = WIDTH
    s = {"inp.weight": (W, F_STATIC), "inp.bias": (W,)}
    for i in range(LAYERS):
        s["ws.%d.weight" % i], s["ws.%d.bias" % i] = (W, W), (W,)
        s["wn.%d.weight" % i] = (W, W)
        s["wg.%d.weight" % i] = (W, W)
    s.update({"pol1.weight": (W, W + F_DYN + F_GLOB), "pol1.bias": (W,), "pol2.weight": (1, W), "pol2.bias": (1,),
              "val1.weight": (W, W + F_GLOB), "val1.bias": (W,), "val2.weight": (1, W), "val2.bias": (1,),
              "aux.weight": (1, W), "aux.bias": (1,)})
    return s


def canonical_weights(tensors):
    """The bytes of a weight file: canonical JSON, float32 values written as the float64 they equal."""
    shapes = tensor_shapes()
    assert sorted(tensors) == sorted(shapes), "tensor names"
    body = {}
    for k in sorted(tensors):
        a = np.asarray(tensors[k])
        assert tuple(a.shape) == shapes[k], (k, a.shape, shapes[k])
        body[k] = {"shape": list(a.shape), "data": [float(x) for x in a.reshape(-1)]}
    return json.dumps({"format": FORMAT, "arch": arch(), "tensors": body}, sort_keys=True, separators=(",", ":")).encode("utf-8")


def save_weights(path, tensors):
    data = canonical_weights(tensors)
    with open(path, "wb") as f:
        f.write(data)
    return model_id_of(data)


def model_id_of(data):
    return "as-%016x" % fnv64(data)


def model_id(path):
    with open(path, "rb") as f:
        return model_id_of(f.read())


def load_weights(path):
    with open(path, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    assert d["format"] == FORMAT and d["arch"] == arch(), "weight file of another architecture"
    shapes = tensor_shapes()
    out = {}
    for k, v in d["tensors"].items():
        a = np.array(v["data"], dtype=np.float64).reshape(v["shape"])
        assert tuple(a.shape) == shapes[k], k
        out[k] = a
    assert sorted(out) == sorted(shapes)
    return out


# -- policies ---------------------------------------------------------------------------------------------------
def _relu(x):
    return np.maximum(x, 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


class HPolicy:
    """Round 0: the min-kill preference as a prior (logit = -(alive degree - smallest alive degree)), no value head."""
    has_value = False

    def prep(self, game):
        return None

    def logits(self, ctx, st, idx, D, G):
        ad = st.deg[idx].astype(np.float64)
        return -(ad - ad.min())

    def value(self, ctx, st, idx, G):
        raise RuntimeError("the H policy has no value head")


class NetNP:
    """The trained network in numpy float64."""
    has_value = True

    def __init__(self, w):
        self.w = w

    def prep(self, game):
        """The embedding of every candidate once (the static part), and the static half of the policy's first layer."""
        w, g = self.w, game.g
        h = _relu(g.X @ w["inp.weight"].T + w["inp.bias"])
        for i in range(LAYERS):
            nb = g.Am @ h
            gm = (g.Gm @ h) / g.cnt[:, None]
            h = h + _relu(h @ w["ws.%d.weight" % i].T + w["ws.%d.bias" % i] + nb @ w["wn.%d.weight" % i].T
                          + gm[g.runk] @ w["wg.%d.weight" % i].T)
        p1 = w["pol1.weight"]
        return {"h": h, "Hp": h @ p1[:, :WIDTH].T + w["pol1.bias"], "Pd": p1[:, WIDTH:WIDTH + F_DYN].T, "Pg": p1[:, WIDTH + F_DYN:].T}

    def logits(self, ctx, st, idx, D, G):
        w = self.w
        z = _relu(ctx["Hp"][idx] + D @ ctx["Pd"] + G @ ctx["Pg"])
        return (z @ w["pol2.weight"].T + w["pol2.bias"])[:, 0]

    def value(self, ctx, st, idx, G):
        w = self.w
        x = np.concatenate([ctx["h"][idx].mean(0), G])
        z = _relu(x @ w["val1.weight"].T + w["val1.bias"])
        return _sigmoid(float((z @ w["val2.weight"].T + w["val2.bias"])[0]))


# -- PUCT -------------------------------------------------------------------------------------------------------
class Node:
    __slots__ = ("st", "act", "P", "N", "W", "kids", "expanded", "idx", "D", "G", "order", "terminal", "v")

    def __init__(self, st, act=-1, P=0.0):
        self.st, self.act, self.P = st, act, P
        self.N, self.W = 0, 0.0
        self.kids = []
        self.expanded = self.terminal = False
        self.idx = self.D = self.G = self.order = None
        self.v = 0.0


class Search:
    """One decision: `sims` PUCT simulations from `root_state`. The leaf value is the network's (evaluation) or, for the
    teacher, lam * network + (1 - lam) * the routed fraction of the H rollout from the leaf (rollout only when the policy
    has no value head). The result is the visit counts of the root's K actions."""

    def __init__(self, game, pol, ctx, sims, K=K_ACTIONS, cpuct=C_PUCT, teacher=False, lam=0.5, rng=None, dir_alpha=0.3, dir_eps=0.25, anchor=False,
                 proposal="policy", visit_once=False):
        if proposal not in ("policy", "diverse"):
            raise ValueError("unknown proposal")
        if proposal != "policy" and not teacher:
            raise ValueError("diverse proposals are a teacher option")
        self.game, self.pol, self.ctx = game, pol, ctx
        self.anchor = anchor
        self.proposal, self.visit_once = proposal, visit_once
        self.sims, self.K, self.cpuct = sims, K, cpuct
        self.teacher, self.lam = teacher, lam
        self.rng, self.dir_alpha, self.dir_eps = rng, dir_alpha, dir_eps
        self.qmin, self.qmax = math.inf, -math.inf
        self.work = {"expansions": 0, "sims": 0}

    def _value(self, st, idx, G):
        game, nr = self.game, self.game.g.nr
        if game.done(st):
            return len(game.final(st)) / nr
        if self.teacher:
            r = len(game.final(game.rollout_h(st))) / nr
            if not self.pol.has_value:
                return r
            return self.lam * self.pol.value(self.ctx, st, idx, G) + (1.0 - self.lam) * r
        return self.pol.value(self.ctx, st, idx, G)

    def _expand(self, node, value=True):
        game = self.game
        self.work["expansions"] += 1
        st = node.st
        if game.done(st):
            node.terminal = node.expanded = True
            node.v = self._value(st, None, None)
            return node.v
        idx, D, G = game.dyn(st)
        lg = self.pol.logits(self.ctx, st, idx, D, G)
        order = np.lexsort((idx, -lg))[:self.K]
        if self.proposal == "diverse":
            # Positions in idx, not candidate indices. Each action remains an independent branch.
            heuristic = np.lexsort((idx, game.g.score[idx], st.deg[idx]))[:self.K]
            spread = np.linspace(0, len(idx) - 1, min(64, len(idx)), dtype=np.int64)
            pool = np.unique(np.concatenate([order, heuristic, spread]))
            order = pool[np.lexsort((idx[pool], -lg[pool]))]
        if self.anchor:                                  # the min-kill choice is always one of the actions (the teacher's safety net)
            h = int(np.nonzero(idx == game.pick_h(st))[0][0])
            if h not in order:
                order[-1] = h
        z = lg[order] - lg[order].max()
        p = np.exp(z)
        p /= p.sum()
        node.idx, node.D, node.G, node.order = idx, D, G, order
        node.kids = [Node(None, int(idx[o]), float(pp)) for o, pp in zip(order, p)]
        node.expanded = True
        if value:
            node.v = self._value(st, idx, G)
        return node.v

    def _qn(self, w, n):
        if n == 0 or self.qmax <= self.qmin:
            return 0.5
        return (w / n - self.qmin) / (self.qmax - self.qmin)

    def run(self, root_state):
        game = self.game
        root = Node(root_state)
        self._expand(root, value=False)
        if self.visit_once and len(root.kids) > 1 and self.sims < len(root.kids):
            raise ValueError("simulation budget cannot visit every root proposal")
        if self.rng is not None and self.dir_eps > 0 and len(root.kids) > 1:
            noise = self.rng.dirichlet([self.dir_alpha] * len(root.kids))
            for c, nz in zip(root.kids, noise):
                c.P = (1.0 - self.dir_eps) * c.P + self.dir_eps * float(nz)
        if len(root.kids) > 1:
            for simulation in range(self.sims):
                self.work["sims"] += 1
                node, path = root, [root]
                if self.visit_once and simulation < len(root.kids):
                    node = root.kids[simulation]
                    if node.st is None:
                        node.st = game.step(root_state, node.act)
                    path.append(node)
                while node.expanded and not node.terminal and node.kids:
                    pn = max(node.N, 1)
                    base = self._qn(node.W, node.N)
                    best, bk = None, None
                    for c in node.kids:
                        q = self._qn(c.W, c.N) if c.N else base
                        k = (q + self.cpuct * c.P * math.sqrt(pn) / (1 + c.N), c.P, -c.act)
                        if bk is None or k > bk:
                            best, bk = c, k
                    node = best
                    path.append(node)
                    if node.st is None:
                        node.st = game.step(path[-2].st, node.act)
                if not node.expanded:
                    self._expand(node)
                v = node.v
                self.qmin, self.qmax = min(self.qmin, v), max(self.qmax, v)
                for n in path:
                    n.N += 1
                    n.W += v
        return root

    @staticmethod
    def pick(root):
        """The most visited child; a tie goes to the larger prior, then the lower candidate index."""
        return max(root.kids, key=lambda c: (c.N, c.P, -c.act))


def play(game, pol, ctx, sims, K=K_ACTIONS, cpuct=C_PUCT, teacher=False, lam=0.5, rng=None, sample_moves=0, dir_alpha=0.3, dir_eps=0.25, anchor=False,
         proposal="policy", visit_once=False):
    """One game from the empty assignment. Returns (final solution as candidate ids, samples, work). With `rng` (the teacher)
    the root gets Dirichlet noise and the first `sample_moves` decisions are drawn from the visit counts; without it every
    choice is the most visited child and nothing is random. A sample is one decision with at least two actions: the alive
    mask, the K actions (candidate indices), their visit fractions and dynamic features, the global features, and the search value
    of the root (the mean leaf value of its simulations: the routed fraction the search expects from this state)."""
    st = game.init()
    samples = []
    work = {"expansions": 0, "sims": 0, "decisions": 0}
    move = 0
    while not game.done(st):
        s = Search(game, pol, ctx, sims, K, cpuct, teacher, lam, rng, dir_alpha, dir_eps, anchor, proposal, visit_once)
        root = s.run(st)
        for k in work:
            if k in s.work:
                work[k] += s.work[k]
        work["decisions"] += 1
        if len(root.kids) > 1:
            visits = np.array([c.N for c in root.kids], dtype=np.float64)
            probs = visits / max(visits.sum(), 1.0)
            if teacher:
                samples.append({"alive": np.packbits(st.alive), "acts": np.array([c.act for c in root.kids], dtype=np.int64),
                                "probs": probs, "dyn": root.D[root.order], "glob": root.G, "q": root.W / max(root.N, 1)})
            if rng is not None and move < sample_moves:
                choice = root.kids[int(rng.choice(len(root.kids), p=probs))]
            else:
                choice = Search.pick(root)
        else:
            choice = root.kids[0]
        st = game.step(st, choice.act)
        move += 1
    sol = game.final(st)
    return sol, samples, work


def agent_solve(inst, weights, sims, K=K_ACTIONS, cpuct=C_PUCT, graph=None, capacity_mask=False):
    """The evaluation: net-only PUCT, deterministic. weights = dict from load_weights. Returns (solution ids, {"work": counters})."""
    game = Game(inst, graph, capacity_mask=capacity_mask)
    pol = NetNP(weights)
    ctx = pol.prep(game)
    sol, _s, work = play(game, pol, ctx, sims, K, cpuct)
    work.update(game.work)
    return sol, {"work": work}
