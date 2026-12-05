"""The cascade scorer of M-3d (docs/orders/m3d-screen-order.md sections 4.2-4.4): the greedy packing of a neighbourhood's sub-problem, the linear
score H3 and the scorer that rl/assign_lns2.lns2 calls. numpy float64 only: this module never imports torch.

The scorer ranks the random neighbourhoods that lns2 draws; it draws no path and makes no coordinate, and the exact sub-solve and the recheck
decide what is kept. It reads the instance and the current picks and nothing else (no clock, no seed, no cell name).

Greedy packing (section 4.3). State `cur` (picked candidates), neighbourhood F (runs). fixed = the picks of the runs outside F. cand[r] for r in F =
the candidates of r that conflict with no fixed pick; live = the runs with a candidate. Repeat: take the run r of live with the fewest candidates
(ties: the smaller run id), take its candidate c that conflicts with the fewest candidates of the other live runs (ties: the smaller id), remove
the candidates in conflict with c from every live run, drop the runs left without a candidate. packed = the number of runs taken.
g_gain = packed - (the runs of F that cur routes). The C-FILL capacity rows are not looked at (they are 92 % of the cost of the exact sub-solve).

Cascade (section 4.2). Of the N neighbourhoods drawn, the M with the largest coverage score survive (ties: the draw order); the others score
minus infinity. The survivors are scored by the hand rule (B3: the largest g_gain, ties the coverage, then the draw order) or by H3 (L3), and
lns2 takes the first maximum.

H3 (section 4.4): ((features - mean) / std) . w over ten columns, the nine hand features of rl/ls2_model.py and g_gain. Weights: a canonical JSON
file (the values as the float64 they are, so the scorer a read runs is the one the offline fit scored); the id is "h3-" + FNV-1a64 of the file's
bytes."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import ls2_model as M2  # noqa: E402

FORMAT_H3 = "h3-weights-1"
H3_NAMES = M2.HAND_NAMES + ["g_gain"]
N_H3 = len(H3_NAMES)
M_CASCADE = 16
HAND_SCALE = 4096                                     # the hand rule is g_gain * HAND_SCALE + coverage; the coverage of a neighbourhood is < k


# ---------------------------------------------------------------------------------------------------------------------- the packing
def packing(inst, cur, free):
    """(packed, chosen): the greedy packing of the conflict-only sub-problem of (cur, free)."""
    fixed = {c for c in cur if inst.run_of[c] not in free}
    conf = inst.conf
    live = {}
    for r in sorted(free):
        cl = [c for c in inst.by_run[r] if conf[c].isdisjoint(fixed)]
        if cl:
            live[r] = cl
    chosen = []
    while live:
        r = min(live, key=lambda q: (len(live[q]), q))
        cl = live.pop(r)
        rest = {c for q in live for c in live[q]}
        c = min(cl, key=lambda a: (len(conf[a] & rest), a))
        chosen.append(c)
        dead = conf[c]
        for q in list(live):
            nl = [a for a in live[q] if a not in dead]
            if nl:
                live[q] = nl
            else:
                del live[q]
    return len(chosen), chosen


def g_gain(inst, cur, free):
    """packed - (the runs of `free` that `cur` routes)."""
    run_of = inst.run_of
    return packing(inst, cur, free)[0] - sum(1 for c in cur if run_of[c] in free)


# ---------------------------------------------------------------------------------------------------------------------- weight files
def h3_shapes():
    return {"mean": (N_H3,), "std": (N_H3,), "w": (N_H3,)}


def canonical_h3(tensors):
    return json.dumps({"format": FORMAT_H3, "arch": {"features": H3_NAMES}, "tensors": M2._body(tensors, h3_shapes())}, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def save_h3(path, tensors):
    return M2._write(path, canonical_h3(tensors), "h3")


def file_id(path):
    with open(path, "rb") as f:
        data = f.read()
    if json.loads(data.decode("utf-8")).get("format") != FORMAT_H3:
        raise ValueError("not a %s file: %s" % (FORMAT_H3, path))
    return M2.id_of(data, "h3")


def load_h3_weights(path):
    def shapes_of(a):
        if a != {"features": H3_NAMES}:
            raise ValueError("weight file of other features: %s" % (a,))
        return h3_shapes()
    t = M2._read(path, FORMAT_H3, shapes_of)[0]
    if not (t["std"] > 0).all():
        raise ValueError("a standard deviation that is not positive")
    return t


class H3Model:
    def __init__(self, tensors):
        self.mean = np.asarray(tensors["mean"], dtype=np.float64)
        self.std = np.asarray(tensors["std"], dtype=np.float64)
        self.w = np.asarray(tensors["w"], dtype=np.float64)

    @classmethod
    def load(cls, path):
        m = cls(load_h3_weights(path))
        m.id = file_id(path)
        return m

    def score_group(self, feat):
        """feat (N, 10) -> scores (N,)."""
        return ((np.asarray(feat, dtype=np.float64) - self.mean) / self.std) @ self.w


# ---------------------------------------------------------------------------------------------------------------------- the scorer
class CascadeScorer:
    """A scorer for rl/assign_lns2.lns2 (rebuild, score, score_many): B3 with `h3` None, L3 with an H3Model."""

    def __init__(self, inst, h3=None, m=M_CASCADE):
        if m < 1:
            raise ValueError("m %r" % (m,))
        self.inst = inst
        self.h3, self.m = h3, m
        self.runs = list(inst.runs)
        self.n = len(self.runs)
        self.ri = {r: i for i, r in enumerate(self.runs)}
        self.cov = M2.Cover2(inst)
        self.cur = []

    def rebuild(self, cur):
        """The state arrays of the hand features (the values of rl/ls_model.LsScorer.rebuild, without the graph arrays the cascade does not read)."""
        inst, ri, n = self.inst, self.ri, self.n
        cov = self.cov
        cov.rebuild(cur)
        routed = np.zeros(n)
        for c in cur:
            routed[ri[inst.run_of[c]]] = 1.0
        min1 = np.zeros(n)
        min2 = np.zeros(n)
        blocks = np.zeros(n)
        for u, bls in cov.blk.items():
            i = ri[u]
            m = min(len(b) for b in bls)
            min1[i] = 1.0 if m <= 1 else 0.0
            min2[i] = 1.0 if m <= 2 else 0.0
            for bl in bls:
                for r in bl:
                    blocks[ri[r]] = 1.0
        self.unr = 1.0 - routed
        self.min1, self.min2 = min1, min2
        self.blocker = blocks * routed                                  # a routed run that blocks an unrouted one
        self.cur = list(cur)

    def group_features(self, frees):
        """(idx (N, k) int64, hand (N, 9) float64) of the neighbourhoods `frees` (all of one size) in the current state."""
        k = len(frees[0])
        assert all(len(f) == k for f in frees), "one size"
        idx = np.array([[self.ri[r] for r in sorted(f)] for f in frees], dtype=np.int64)
        prof = np.array([self.cov.profile(f) for f in frees], dtype=np.float64)
        hand = np.stack([prof[:, 0], self.min1[idx].sum(1), self.min2[idx].sum(1), self.blocker[idx].sum(1), self.unr[idx].sum(1),
                         prof[:, 1], prof[:, 2], prof[:, 3], prof[:, 4]], axis=1)
        return idx, hand

    def survivors(self, frees):
        """The indices of the m neighbourhoods with the largest coverage score, the draw order among equals."""
        cov = np.array([self.cov.score(f) for f in frees], dtype=np.float64)
        return [int(i) for i in np.argsort(-cov, kind="stable")[:self.m]]

    def score_many(self, frees):
        sur = self.survivors(frees)
        kept = [frees[i] for i in sur]
        idx, hand = self.group_features(kept)
        gg = np.array([g_gain(self.inst, self.cur, f) for f in kept], dtype=np.float64)
        if self.h3 is None:
            assert hand[:, 0].max() < HAND_SCALE, "coverage beyond the hand rule's scale"
            s = gg * HAND_SCALE + hand[:, 0]
        else:
            s = self.h3.score_group(np.concatenate([hand, gg[:, None]], axis=1))
        out = [float("-inf")] * len(frees)
        for j, i in enumerate(sur):
            out[i] = float(s[j])
        return out

    def score(self, free):
        return self.score_many([free])[0]
