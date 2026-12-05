"""The scorers of M-3c (docs/orders/m3c-learning-order.md section 4.4): L2 (the GNN of rl/ls_model.py, T = 1, with a cover-profile head) and H2
(a linear score of nine hand-made features). numpy float64 and scipy only: this module never imports torch (the trainer, rl/ls2_train.py, is
another process; docs/rl-order.md 14.5).

Both rank the random neighbourhoods that rl/assign_lns2.lns2 draws; neither draws a path or makes a coordinate, and the exact sub-solve and
the recheck decide what is kept. They read the instance and the current picks and nothing else (no clock, no seed, no cell name).

Cover profile of a neighbourhood F. The coverage score counts the unrouted runs u of F that have a candidate whose blocking picks all belong
to runs of F. For such a u let m(u) be the fewest distinct blocking runs of any such candidate; p0, p1, p2, p3 count the u with m(u) = 0,
1, 2, >= 3. cov = p0 + p1 + p2 + p3.

Hand features (nine, in this order): cov, the number of runs of F whose fewest blocking picks is <= 1, <= 2 (unrouted runs only), the number of
routed runs of F that block an unrouted run, the number of unrouted runs of F, p0, p1, p2, p3.

L2: the node input and the node embedding of rl/ls_model.py (T = 1, 24 columns, width d), the head input is
[mean of z over F (d), cov / 10, unrouted share of F, p0 / 10, p1 / 10, p2 / 10, p3 / 10] -> 16 relu units -> one logit. `cp = 0` multiplies
the last four by 0 (the variant without the profile). H2: ((features - mean) / std) . w.

Weights: a canonical JSON file (float32 values written as the float64 they equal); the id is "ls2-" / "h2-" + FNV-1a64 of the file's bytes."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls_model as M  # noqa: E402

FORMAT_L = "ls2-weights-1"
FORMAT_H = "h2-weights-1"
HIDDEN = M.HIDDEN
N_PROF = 4
N_HAND = 9
IN_DIM = M.in_dim(1)
HAND_NAMES = ["cov", "min1", "min2", "blocker", "unr", "p0", "p1", "p2", "p3"]


# ---------------------------------------------------------------------------------------------------------------------- weight files
def l2_shapes(d):
    return {"node1.weight": (d, IN_DIM), "node1.bias": (d,), "node2.weight": (d, d), "node2.bias": (d,),
            "head1.weight": (HIDDEN, d + 2 + N_PROF), "head1.bias": (HIDDEN,), "head2.weight": (1, HIDDEN), "head2.bias": (1,)}


def l2_arch(d, cp):
    return {"d": d, "T": 1, "f_node": M.F_NODE, "in_dim": IN_DIM, "hidden": HIDDEN, "head_in": d + 2 + N_PROF, "cp": cp}


def h2_shapes():
    return {"mean": (N_HAND,), "std": (N_HAND,), "w": (N_HAND,)}


def _body(tensors, shapes):
    assert sorted(tensors) == sorted(shapes), "tensor names"
    body = {}
    for k in sorted(tensors):
        a = np.asarray(tensors[k])
        assert tuple(a.shape) == shapes[k], (k, a.shape, shapes[k])
        body[k] = {"shape": list(a.shape), "data": [float(x) for x in a.reshape(-1)]}
    return body


def canonical_l2(tensors, d, cp):
    return json.dumps({"format": FORMAT_L, "arch": l2_arch(d, cp), "tensors": _body(tensors, l2_shapes(d))}, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def canonical_h2(tensors):
    return json.dumps({"format": FORMAT_H, "arch": {"features": HAND_NAMES}, "tensors": _body(tensors, h2_shapes())}, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def id_of(data, prefix):
    return "%s-%016x" % (prefix, M.fnv64(data))


def _write(path, data, prefix):
    with open(path, "wb") as f:
        f.write(data)
    return id_of(data, prefix)


def save_l2(path, tensors, d, cp):
    return _write(path, canonical_l2(tensors, d, cp), "ls2")


def save_h2(path, tensors):
    return _write(path, canonical_h2(tensors), "h2")


def file_id(path):
    with open(path, "rb") as f:
        data = f.read()
    fmt = json.loads(data.decode("utf-8")).get("format")
    return id_of(data, {FORMAT_L: "ls2", FORMAT_H: "h2"}[fmt])


def _read(path, fmt, shapes_of):
    with open(path, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    if d.get("format") != fmt:
        raise ValueError("not a %s file: %s" % (fmt, path))
    shapes = shapes_of(d["arch"])
    out = {}
    for k, v in d["tensors"].items():
        t = np.array(v["data"], dtype=np.float64).reshape(v["shape"])
        if k not in shapes or tuple(t.shape) != shapes[k]:
            raise ValueError("tensor %s" % k)
        out[k] = t
    if sorted(out) != sorted(shapes):
        raise ValueError("tensor names")
    return out, d["arch"]


def load_l2_weights(path):
    """(tensors as float64 arrays, d, cp)."""
    def shapes_of(a):
        d, cp = a["d"], a["cp"]
        if a != l2_arch(d, cp) or cp not in (0, 1):
            raise ValueError("weight file of another architecture: %s" % (a,))
        return l2_shapes(d)
    t, a = _read(path, FORMAT_L, shapes_of)
    return t, a["d"], a["cp"]


def load_h2_weights(path):
    def shapes_of(a):
        if a != {"features": HAND_NAMES}:
            raise ValueError("weight file of other features: %s" % (a,))
        return h2_shapes()
    return _read(path, FORMAT_H, shapes_of)[0]


def _relu(x):
    return np.maximum(x, 0.0)


# ---------------------------------------------------------------------------------------------------------------------- models
class L2Model:
    """The weights of L2 in numpy float64."""

    def __init__(self, tensors, d, cp):
        self.t = {k: np.asarray(v, dtype=np.float64) for k, v in tensors.items()}
        self.d, self.cp = d, cp
        self.W1, self.b1 = self.t["node1.weight"].T.copy(), self.t["node1.bias"]
        self.W2, self.b2 = self.t["node2.weight"].T.copy(), self.t["node2.bias"]
        self.H1, self.c1 = self.t["head1.weight"].T.copy(), self.t["head1.bias"]
        self.H2, self.c2 = self.t["head2.weight"].T.copy(), self.t["head2.bias"]

    @classmethod
    def load(cls, path):
        t, d, cp = load_l2_weights(path)
        m = cls(t, d, cp)
        m.id = file_id(path)
        return m

    def embed(self, X):
        """X (n, 24) -> node embeddings (n, d)."""
        return _relu(_relu(X @ self.W1 + self.b1) @ self.W2 + self.b2)

    def head(self, zbar, covn, frac, prof):
        """zbar (N, d), covn (N,), frac (N,), prof (N, 4) already divided by 10 -> logits (N,)."""
        u = np.concatenate([zbar, covn[:, None], frac[:, None], prof * float(self.cp)], axis=1)
        return (_relu(u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]

    def score_from_embedding(self, Z, idx, hand):
        """Z (n, d) node embeddings of one state, idx (N, k) run indices of the neighbourhoods, hand (N, 9) -> logits (N,)."""
        k = idx.shape[1]
        return self.head(Z[idx].mean(axis=1), hand[:, 0] / 10.0, hand[:, 4] / k, hand[:, 5:9] / 10.0)

    def score_group(self, Xagg, idx, hand):
        return self.score_from_embedding(self.embed(Xagg), idx, hand)


class H2Model:
    def __init__(self, tensors):
        self.mean = np.asarray(tensors["mean"], dtype=np.float64)
        self.std = np.asarray(tensors["std"], dtype=np.float64)
        self.w = np.asarray(tensors["w"], dtype=np.float64)

    @classmethod
    def load(cls, path):
        m = cls(load_h2_weights(path))
        m.id = file_id(path)
        return m

    def score_group(self, hand):
        return ((np.asarray(hand, dtype=np.float64) - self.mean) / self.std) @ self.w


# ---------------------------------------------------------------------------------------------------------------------- scorer
class Cover2(L2.Cover):
    """The coverage mask with the profile of the neighbourhoods."""

    def profile(self, free):
        """[cov, p0, p1, p2, p3]."""
        bit = self.bit
        fm = 0
        for r in free:
            fm |= bit[r]
        nf = ~fm
        out = [0, 0, 0, 0, 0]
        masks = self.masks
        for r in free:
            ms = masks.get(r)
            if not ms:
                continue
            best = None
            for m in ms:
                if not (m & nf):
                    c = m.bit_count()
                    if best is None or c < best:
                        best = c
                        if c == 0:
                            break
            if best is not None:
                out[0] += 1
                out[1 + min(best, 3)] += 1
        return out


class Ls2Scorer(M.LsScorer):
    """A scorer for rl/assign_lns2.lns2 (rebuild, score, score_many) around an L2Model or an H2Model (or, with neither, only the state arrays
    the data collection needs: Xagg, group_features)."""

    def __init__(self, inst, model=None, hmodel=None):
        if model is not None and hmodel is not None:
            raise ValueError("one model")
        super().__init__(inst, None, T=1)
        self.cov = Cover2(inst)
        self.m2, self.h2 = model, hmodel

    def rebuild(self, cur):
        super().rebuild(cur)
        if self.m2 is not None:
            self.Z = self.m2.embed(self.Xagg)

    def group_features(self, frees):
        """(idx (N, k) int64, hand (N, 9) float64) of the neighbourhoods `frees` (all of one size) in the current state."""
        k = len(frees[0])
        assert all(len(f) == k for f in frees), "one size"
        idx = np.array([[self.ri[r] for r in sorted(f)] for f in frees], dtype=np.int64)
        prof = np.array([self.cov.profile(f) for f in frees], dtype=np.float64)
        hand = np.stack([prof[:, 0], self.min1[idx].sum(1), self.min2[idx].sum(1), self.blocker[idx].sum(1), self.unr[idx].sum(1),
                         prof[:, 1], prof[:, 2], prof[:, 3], prof[:, 4]], axis=1)
        return idx, hand

    def score_many(self, frees):
        idx, hand = self.group_features(frees)
        if self.m2 is not None:
            return [float(v) for v in self.m2.score_from_embedding(self.Z, idx, hand)]
        if self.h2 is not None:
            return [float(v) for v in self.h2.score_group(hand)]
        raise ValueError("no model")

    def score(self, free):
        return self.score_many([free])[0]
