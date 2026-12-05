"""The learned neighbourhood scorer L of M-3b (docs/orders/m3b-ladder-order.md section 1.4; docs/rl-order.md 14.6). numpy float64 and
scipy only: this module never imports torch (the trainer, rl/ls_train.py, is another process; docs/rl-order.md 14.5).

The scorer ranks the random neighbourhoods that rl/assign_lns2.lns2 draws; it does not draw a path or make a coordinate, and the
exact sub-solve and the recheck decide what is kept. It reads the instance and the current picks and nothing else (no clock, no seed,
no cell name).

State -> graph. Node = run (index in inst.runs). Node features x (6): routed, unrouted, log(1 + candidates), for an unrouted run the
fewest blocking picks of any of its candidates / 5, the fraction of its candidates with at most one blocking pick (the last two are 0
for a routed run), static degree / 50. Three row-normalised operators:
  A_s    static: runs r1, r2 are adjacent when a candidate of one conflicts with a candidate of the other (fixed for the instance)
  A_in   block, into an unrouted run u: its blockers b (the runs of the picks that conflict with a candidate of u), weight = the share
         of u's candidates that b blocks
  A_out  block, out of a routed run b: the unrouted runs it blocks, the same weights transposed
Node input (decoupled message passing, the neighbour means are taken on the raw features once, so a state costs a few sparse
products and not a dense network pass): T = 1: [x, A_s x, A_in x, A_out x] (24); T = 2 adds A_p A_q x for the nine pairs (78).
Node embedding z = relu(relu(input W1 + b1) W2 + b2) (width d). A neighbourhood F of k runs: the mean of z over F, plus the coverage
score / 10 (the B2 rule's number) and the fraction of unrouted runs in F, through a head (16 relu units) to one logit. The logit is
the score; the learned part is how those are combined.

Weights: a canonical JSON file (float32 values written as the float64 they equal); the model id is "ls-" + FNV-1a64 of the file's bytes
(the claim stands on this file, not on a run being repeatable)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from scipy import sparse  # noqa: E402
import assign_lns2 as L2  # noqa: E402

FORMAT = "ls-weights-1"
F_NODE = 6
HIDDEN = 16
BLOCKS = {1: 4, 2: 13}                     # input blocks of F_NODE columns for T


def in_dim(T):
    return BLOCKS[T] * F_NODE


def fnv64(data):
    h = 14695981039346656037
    for c in data:
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def arch(d, T):
    return {"d": d, "T": T, "f_node": F_NODE, "in_dim": in_dim(T), "hidden": HIDDEN}


def tensor_shapes(d, T):
    """name -> shape of every tensor (torch Linear layout: (out, in))."""
    return {"node1.weight": (d, in_dim(T)), "node1.bias": (d,), "node2.weight": (d, d), "node2.bias": (d,),
            "head1.weight": (HIDDEN, d + 2), "head1.bias": (HIDDEN,), "head2.weight": (1, HIDDEN), "head2.bias": (1,)}


def canonical_weights(tensors, d, T):
    shapes = tensor_shapes(d, T)
    assert sorted(tensors) == sorted(shapes), "tensor names"
    body = {}
    for k in sorted(tensors):
        a = np.asarray(tensors[k])
        assert tuple(a.shape) == shapes[k], (k, a.shape, shapes[k])
        body[k] = {"shape": list(a.shape), "data": [float(x) for x in a.reshape(-1)]}
    return json.dumps({"format": FORMAT, "arch": arch(d, T), "tensors": body}, sort_keys=True, separators=(",", ":")).encode("utf-8")


def model_id_of(data):
    return "ls-%016x" % fnv64(data)


def save_weights(path, tensors, d, T):
    data = canonical_weights(tensors, d, T)
    with open(path, "wb") as f:
        f.write(data)
    return model_id_of(data)


def model_id(path):
    with open(path, "rb") as f:
        return model_id_of(f.read())


def load_weights(path):
    """(tensors as float64 arrays, d, T)."""
    with open(path, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    if d.get("format") != FORMAT:
        raise ValueError("not an ls weight file: %s" % path)
    a = d["arch"]
    dd, T = a["d"], a["T"]
    if T not in BLOCKS or a != arch(dd, T):
        raise ValueError("weight file of another architecture: %s" % (a,))
    shapes = tensor_shapes(dd, T)
    out = {}
    for k, v in d["tensors"].items():
        t = np.array(v["data"], dtype=np.float64).reshape(v["shape"])
        if k not in shapes or tuple(t.shape) != shapes[k]:
            raise ValueError("tensor %s" % k)
        out[k] = t
    if sorted(out) != sorted(shapes):
        raise ValueError("tensor names")
    return out, dd, T


def random_tensors(d, T, rng, scale=0.3):
    return {k: (rng.standard_normal(s) * scale).astype(np.float32) for k, s in tensor_shapes(d, T).items()}


def _relu(x):
    return np.maximum(x, 0.0)


class LsModel:
    """The weights in numpy float64: node embedding and head."""

    def __init__(self, tensors, d, T):
        self.t = {k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()}
        self.d, self.T = d, T
        self.W1, self.b1 = self.t["node1.weight"].T.copy(), self.t["node1.bias"]
        self.W2, self.b2 = self.t["node2.weight"].T.copy(), self.t["node2.bias"]
        self.H1, self.c1 = self.t["head1.weight"].T.copy(), self.t["head1.bias"]
        self.H2, self.c2 = self.t["head2.weight"].T.copy(), self.t["head2.bias"]

    @classmethod
    def load(cls, path):
        t, d, T = load_weights(path)
        m = cls(t, d, T)
        m.id = model_id(path)
        return m

    def embed(self, X):
        """X (n, in_dim) -> node embeddings (n, d)."""
        return _relu(_relu(X @ self.W1 + self.b1) @ self.W2 + self.b2)

    def head(self, zbar, covn, frac):
        """zbar (N, d), covn (N,), frac (N,) -> logits (N,)."""
        u = np.concatenate([zbar, covn[:, None], frac[:, None]], axis=1)
        return (_relu(u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]


def _row_normalise(M):
    s = np.asarray(M.sum(axis=1)).reshape(-1)
    inv = np.zeros_like(s)
    nz = s > 0
    inv[nz] = 1.0 / s[nz]
    return sparse.diags(inv) @ M


class LsScorer:
    """A scorer for rl/assign_lns2.lns2 (rebuild, score, score_many) around an LsModel (or, with model None, only the state arrays
    the data collection and the trainer need)."""

    def __init__(self, inst, model=None, T=None):
        self.inst = inst
        self.model = model
        self.T = T if T is not None else (model.T if model is not None else 2)
        self.runs = list(inst.runs)
        self.n = n = len(self.runs)
        self.ri = {r: i for i, r in enumerate(self.runs)}
        self.cov = L2.Cover(inst)
        ri, run_of = self.ri, inst.run_of
        rows, cols = [], []
        for c in inst.ids:
            i = ri[run_of[c]]
            for b in inst.conf[c]:
                rows.append(i)
                cols.append(ri[run_of[b]])
        S = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
        S.data[:] = 1.0                                          # a pair of runs once, however many candidate pairs conflict
        self.deg = np.asarray(S.sum(axis=1)).reshape(-1)
        self.A_s = _row_normalise(S).tocsr()
        self.logc = np.log1p(np.array([len(inst.by_run[r]) for r in self.runs], dtype=np.float64))
        self.Xagg = None

    def rebuild(self, cur):
        inst, ri, n = self.inst, self.ri, self.n
        cov = self.cov
        cov.rebuild(cur)
        routed = np.zeros(n)
        for c in cur:
            routed[ri[inst.run_of[c]]] = 1.0
        x = np.zeros((n, F_NODE))
        x[:, 0] = routed
        x[:, 1] = 1.0 - routed
        x[:, 2] = self.logc
        x[:, 5] = self.deg / 50.0
        wr, wc, wv = [], [], []
        min1 = np.zeros(n)
        min2 = np.zeros(n)
        for u, bls in cov.blk.items():
            i = ri[u]
            nb = [len(b) for b in bls]
            m = min(nb)
            x[i, 3] = m / 5.0
            x[i, 4] = sum(1 for v in nb if v <= 1) / len(nb)
            min1[i] = 1.0 if m <= 1 else 0.0
            min2[i] = 1.0 if m <= 2 else 0.0
            w = 1.0 / len(bls)
            for bl in bls:
                for r in bl:
                    wr.append(i)
                    wc.append(ri[r])
                    wv.append(w)
        W = sparse.coo_matrix((wv, (wr, wc)), shape=(n, n)).tocsr()
        A_in = _row_normalise(W).tocsr()
        A_out = _row_normalise(W.T.tocsr()).tocsr()
        ops = (self.A_s, A_in, A_out)
        y1 = [A @ x for A in ops]
        blocks = [x] + y1
        if self.T == 2:
            for yq in y1:
                for A in ops:
                    blocks.append(A @ yq)
        self.x = x
        self.Xagg = np.concatenate(blocks, axis=1)
        self.unr = x[:, 1]
        self.min1, self.min2 = min1, min2
        self.blocker = np.asarray((W.sum(axis=0) > 0)).reshape(-1).astype(np.float64) * routed      # a routed run that blocks an unrouted one
        if self.model is not None:
            self.Z = self.model.embed(self.Xagg)

    # -- the selection matrix of a list of neighbourhoods: row j averages the runs of frees[j]
    def _sel(self, frees):
        ri = self.ri
        lens = np.array([len(f) for f in frees])
        cols = np.fromiter((ri[r] for f in frees for r in f), dtype=np.int64, count=int(lens.sum()))
        rows = np.repeat(np.arange(len(frees)), lens)
        vals = np.repeat(1.0 / np.maximum(lens, 1), lens)
        return sparse.coo_matrix((vals, (rows, cols)), shape=(len(frees), self.n)).tocsr(), lens

    def score_many(self, frees):
        sel, lens = self._sel(frees)
        zbar = sel @ self.Z
        covn = np.array([self.cov.score(f) for f in frees], dtype=np.float64) / 10.0
        frac = sel @ self.unr
        return [float(v) for v in self.model.head(zbar, covn, frac)]

    def score(self, free):
        return self.score_many([free])[0]

    # -- inputs of the trainer and the hand-made baseline
    def sample_inputs(self, frees):
        """(X (N, k, in_dim) float32 node inputs of the runs of each neighbourhood, covn (N,), frac (N,), hand (N, 5)); all the
        neighbourhoods have the same size."""
        k = len(frees[0])
        assert all(len(f) == k for f in frees)
        idx = np.array([[self.ri[r] for r in sorted(f)] for f in frees], dtype=np.int64)
        X = self.Xagg[idx].astype(np.float32)
        cov = np.array([self.cov.score(f) for f in frees], dtype=np.float64)
        unr = self.unr[idx].sum(1)
        hand = np.stack([cov, self.min1[idx].sum(1), self.min2[idx].sum(1), self.blocker[idx].sum(1), unr], axis=1)
        return X, cov / 10.0, unr / k, hand
