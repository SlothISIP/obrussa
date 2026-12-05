"""N-3: the P-only rule a P-generation learner would have to beat (docs/orders/n3-geo-order.md). No learning, no kernel.

The geometric verdict. A candidate of the pipe height lanes (P) is its parent's path with every inner vertex moved in z by
layer x (od + the pool's pipe_lane_gap_mm); the first and the last vertex stay (the kernel's lane construction). So a
generator that knows the parent's path knows the candidate's path before it makes it, and it can compute the candidate's
rows with every candidate whose path it knows (a made candidate, or another P candidate) by the verifier's own pair checks
on the capsules of the paths' pieces: C-CLASH, C-SEG's clearance and its waste-over-potable rule (verifier.cpp
cross_run_checks; seg_pieces with kPieceSag and segment_segment_dist as the kernel writes them). The verdict is "fails"
when the gap is below the threshold (the pack's clearance less eps) by more than M, "passes" when it is above it by M or
more, and unknown inside the band (the table's verdicts there come from the BRep sweeps) and for a pair of one redundancy
group (C-SEP reads the trays). M = 1 mm, the kernel's far margin kPairFarMm.
  PF-G, CG-G, OM-G  N-2's PF, CG and OM (scripts/n2_gen.py, not changed) with N-2's arguments, the prior q(c, e) replaced
                    by the verdict where it is known (1: fails, 0: passes). A pair without it keeps the prior: an unknown
                    verdict, or a cable candidate not made yet (its path is not its parent's moved).

  python scripts/n3_geo.py make <cell>
  python scripts/n3_geo.py read <cell> [--tl 60] [--workers 8] [--seed 1]
  python scripts/n3_geo.py repeat <cell>
  python scripts/n3_geo.py check <cell>
  python scripts/n3_geo.py gate <cell> [<cell> ...]

The information model is N-2's (docs/orders/n1-slots-order.md §3.3) with one more datum of a made candidate, its path, and
the cell's rules: the pack's eps and clearances, each run's system, size and redundancy group, the pool's pipe lane gap.
KnownG holds that and nothing else.
make    the orders of PF-G, CG-G and OM-G (each stopped at 8 b*), their digests and paths, the verdicts they asked for, the
        made P candidates' paths against their predicted ones -> $N3_ROOT/<cell>/n3.make.u1.json
read    N-2's reading of each order: CP-SAT on B and the first b at b*, 2 b*, 4 b*, 8 b* (--workers, the wall limit --tl,
        seed --seed, hinted with B's best), the kernel seconds of what it made -> n3.read.u1.json
repeat  make again: the same digests? With the verdict switched off, N-2's digests ($N2_ROOT/<cell>/n2.make.u1.json)?
        -> n3.repeat.u1.json
check   the verdict of every P candidate with a parent against every candidate of another run (the P one's path
        predicted, the other's the pool's, a P one's predicted) against N-1's table; the predicted paths against the
        pool's -> n3.check.u1.json
gate    G-N4: the room ALL* - the best of the ten generators (N-1's T1-T4, N-2's PF, CG, OM and PF-G, CG-G, OM-G) at 2 b*,
        its share and a bootstrap lower bound; G-N4p the room above L3Z, ALL* - max(best, L3Z); G-N4z the room under it,
        max(0, L3Z - best); G-geo over the checks: the wrong verdicts and the unknown ones
Reads $N1_ROOT/<cell> (default build/n1), $M0B_ROOT/<cell> (default build/m0b) and $N2_ROOT/<cell> (N-2's outputs, default
build/n2), writes $N3_ROOT/<cell> (default build/n3) only, never overwrites. Prints one JSON line."""
import contextlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import n1_arms as A  # noqa: E402
import n2_gen as G  # noqa: E402

N3 = os.environ.get("N3_ROOT") or os.path.join(REPO, "build", "n3")
PACKS = os.path.join(REPO, "packs")
PTAG = G.PTAG
NAME = G.NAME
GENS = ("PF-G", "CG-G", "OM-G")
BASE = {"PF-G": "PF", "CG-G": "CG", "OM-G": "OM"}
TEN = A.RULES + G.GENS + GENS
M_MM = 1.0             # the band around each threshold: the kernel's far margin kPairFarMm (session.cpp)
SAG_MM = 0.01          # kPieceSag (geom.h): the sagitta bound of an arc's pieces
EPS_GEOM = 1e-9        # kEpsGeom (vec.h)
PAD_MM = 0.5           # a segment box's pad over its pieces (rl/assign_near.py PAD_MM)
G_N4_MIN = 0.02
GEO_WRONG_MAX = 0.001  # G-geo: wrong verdicts at most 0.1 % of the failing rows ...
GEO_UNKNOWN_MAX = 0.02  # ... and unknown ones at most 2 % of them
WASTE, POTABLE = "water_waste", "water_potable"
FLAT = np.array([1.0, 1.0, 0.0])
q_prior = G.q_of       # N-2's prior, kept before any swap
_MISS = object()


def vname(v):
    return "none" if v is _MISS else "unknown" if v is None else "fails" if v else "passes"


# -- the kernel's geometry ---------------------------------------------------------------------------------------------
def seg_dist(p1, q1, p2, q2):
    """segment_segment_dist (geom.cpp) of every pair of segments p1q1 (m, 3) and p2q2 (n, 3): (m, n)."""
    d1 = (q1 - p1)[:, None, :]
    d2 = (q2 - p2)[None, :, :]
    r = p1[:, None, :] - p2[None, :, :]
    shape = r.shape[:2]
    a = np.broadcast_to((d1 * d1).sum(-1), shape)
    e = np.broadcast_to((d2 * d2).sum(-1), shape)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    pa, pe = a <= EPS_GEOM, e <= EPS_GEOM
    sa, se = np.where(pa, 1.0, a), np.where(pe, 1.0, e)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den != 0, np.clip((b * f - c * e) / np.where(den != 0, den, 1.0), 0.0, 1.0), 0.0)
        t = (b * s + f) / se
        lo, hi = t < 0, t > 1
        s = np.where(lo, np.clip(-c / sa, 0.0, 1.0), np.where(hi, np.clip((b - c) / sa, 0.0, 1.0), s))
        t = np.where(lo, 0.0, np.where(hi, 1.0, t))
        s = np.where(pa, 0.0, np.where(pe, np.clip(-c / sa, 0.0, 1.0), s))
        t = np.where(pa, np.where(pe, 0.0, np.clip(f / se, 0.0, 1.0)), np.where(pe, 0.0, t))
    w = r + d1 * s[..., None] - d2 * t[..., None]
    return np.sqrt((w * w).sum(-1))


def arc_frame(s):
    """arc_frame (geom.cpp): (centre, u, unit normal, rho, theta) of an arc segment, or None (a line to the kernel)."""
    if s["kind"] != "arc":
        return None
    a, b, c = s["a"], s["b"], s["arc_center"]
    u = (a[0] - c[0], a[1] - c[1], a[2] - c[2])
    w = (b[0] - c[0], b[1] - c[1], b[2] - c[2])
    lu = math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
    lw = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    cr = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
    lc = math.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
    if lu < 1e-9 or lw < 1e-9 or lc < 1e-12 * lu * lw or abs(lu - lw) > 1e-6 * max(1.0, lu):
        return None
    return c, u, (cr[0] / lc, cr[1] / lc, cr[2] / lc), lu, math.atan2(lc, u[0] * w[0] + u[1] * w[1] + u[2] * w[2])


def pieces(s):
    """seg_pieces and seg_piece_sag (geom.cpp) of one segment: (p (k, 3), q (k, 3), sag)."""
    g = arc_frame(s)
    if g is None:
        return np.array([s["a"]], float), np.array([s["b"]], float), 0.0
    c, u, n, rho, th = g
    k = 1
    if rho > 1e-12 and th > 0 and rho * (1.0 - math.cos(th * 0.5)) > SAG_MM:
        half = math.acos(min(1.0, max(-1.0, 1.0 - SAG_MM / rho)))
        if half > 1e-18:
            k = max(1, int(math.ceil(th / (2.0 * half))))
    ang = (np.arange(k + 1) / float(k)) * th
    co, si = np.cos(ang), np.sin(ang)
    u_, n_ = np.array(u), np.array(n)
    kxv = np.cross(n_, u_)
    pts = np.array(c) + co[:, None] * u_ + si[:, None] * kxv + ((1.0 - co) * float(n_ @ u_))[:, None] * n_
    return pts[:-1], pts[1:], SAG_MM


class Shape:
    """A path's segments as the pair checks read them: radius r; per segment its box (the chord's, grown by the chord's
    sagitta, r and PAD_MM, so it holds the segment's capsule) and its midpoint z; its pieces when asked for."""

    def __init__(self, segs, r):
        self.segs, self.r = segs, r
        lo, hi, z = [], [], []
        for s in segs:
            a, b = s["a"], s["b"]
            g = arc_frame(s)
            m = r + PAD_MM + (0.0 if g is None else g[3] * (1.0 - math.cos(0.5 * g[4])))
            lo.append((min(a[0], b[0]) - m, min(a[1], b[1]) - m, min(a[2], b[2]) - m))
            hi.append((max(a[0], b[0]) + m, max(a[1], b[1]) + m, max(a[2], b[2]) + m))
            z.append(0.5 * (a[2] + b[2]))
        self.lo, self.hi, self.z = np.array(lo, float), np.array(hi, float), np.array(z, float)
        self.blo, self.bhi = self.lo.min(0), self.hi.max(0)
        self._pc = {}

    def at(self, idx):
        """The pieces of segments idx: (p, q, sag per piece, segment per piece)."""
        ps, qs, sg, sd = [], [], [], []
        for i in idx:
            got = self._pc.get(i)
            if got is None:
                got = self._pc[i] = pieces(self.segs[i])
            p, q, sag = got
            ps.append(p)
            qs.append(q)
            sg.append(np.full(len(p), sag))
            sd.append(np.full(len(p), i))
        return np.concatenate(ps), np.concatenate(qs), np.concatenate(sg), np.concatenate(sd)


def box_gap(lo1, hi1, lo2, hi2):
    d = np.maximum(0.0, np.maximum(lo2 - hi1, lo1 - hi2))
    return np.sqrt((d * d).sum(-1))


def min_gap(x, e, hi):
    """The pair's capsule gap (the minimum of piece_gap over the two paths' segments) when it is below hi, else hi; hi > 0.
    A segment box gap is at most the larger of 0 and the gap of the two segments' pieces, so the pairs it puts at hi or
    beyond are skipped."""
    if not hi > 0:
        raise ValueError("min_gap needs hi > 0: %r" % hi)
    if float(box_gap(x.blo, x.bhi, e.blo, e.bhi)) >= hi:
        return hi
    bg = box_gap(x.lo[:, None, :], x.hi[:, None, :], e.lo[None, :, :], e.hi[None, :, :])
    ii, jj = np.nonzero(bg < hi)
    if not len(ii):
        return hi
    p1, q1, s1, _ = x.at(sorted(set(ii.tolist())))
    p2, q2, s2, _ = e.at(sorted(set(jj.tolist())))
    d = seg_dist(p1, q1, p2, q2) - s1[:, None] - s2[None, :] - x.r - e.r
    return min(hi, float(d.min()))


def waste_rule(x, e, x_waste, reach, eps):
    """C-SEG's waste-over-potable rule (verifier.cpp waste_over_potable) over the pairs of segments: 'fails' when a pair
    certainly breaks it (the waste midpoint higher by more than eps + M, the plan gap at most reach + eps - M), 'edge' when
    one may (inside the band), 'none' when none can."""
    dz = (x.z[:, None] - e.z[None, :]) if x_waste else (e.z[None, :] - x.z[:, None])     # waste z - potable z
    maybe = dz > eps - M_MM
    if not maybe.any():
        return "none"
    ii, jj = np.nonzero(maybe)
    p1, q1, s1, d1 = x.at(sorted(set(ii.tolist())))
    p2, q2, s2, d2 = e.at(sorted(set(jj.tolist())))
    d = seg_dist(p1 * FLAT, q1 * FLAT, p2 * FLAT, q2 * FLAT) - s1[:, None] - s2[None, :] - x.r - e.r
    plan = np.full(dz.shape, np.inf)
    np.minimum.at(plan, (np.repeat(d1, len(d2)), np.tile(d2, len(d1))), d.ravel())
    if ((dz > eps + M_MM) & (plan <= reach + eps - M_MM)).any():
        return "fails"
    return "edge" if (maybe & (plan <= reach + eps + M_MM)).any() else "none"


# -- the cell's rules and the verdict ----------------------------------------------------------------------------------
class Meta:
    """The rules of a cell a generator knows: the pack's eps and clearances, each run's system, radius and redundancy group
    (the scene, N-1's sidecar and groups, the pool, which must agree), the pool's pipe lane gap."""

    def __init__(self, cell):
        d, name = cell.d, cell.cell
        self.files = {"scene": os.path.join(d, name + ".scene.json"),
                      "sidecar": os.path.join(d, name + ".obrussa.pairs.json"),
                      "groups": os.path.join(d, name + ".groups.json")}
        scene = A.load(self.files["scene"])
        self.files["pack"] = os.path.join(PACKS, scene["pack"] + ".json")
        pack = A.load(self.files["pack"])
        side = A.load(self.files["sidecar"])["pairs"]
        tag_group = {t: g for g, tags in A.load(self.files["groups"])["groups"].items() for t in tags}
        pairs, pspec = cell.union["pairs"], cell.union["specs"]
        if not len(side) == len(pairs) == len(scene["cables"]):
            sys.exit("%s: the scene, the sidecar and the pool have other runs" % name)
        specs = {s["name"]: s for s in scene["specs"]}
        self.sys, self.od, self.group = [], [], []
        for i, (pr, sd, cb) in enumerate(zip(pairs, side, scene["cables"])):
            sp = specs[cb["spec"]]
            if (sd["tag"] != cb["tag"] or sd["spec_id"] != pr["spec"] or (sd["a"], sd["b"]) != (pr["a"], pr["b"])
                    or abs(sp["od_mm"] - pspec[pr["spec"]]["od"]) > 1e-9
                    or (pr.get("kind") == "pipe") != (sp["solver"] == "pipe")):
                sys.exit("%s run %d: the scene, the sidecar and the pool disagree" % (name, i))
            self.sys.append(sp["sys"])
            self.od.append(float(pspec[pr["spec"]]["od"]))
            self.group.append(tag_group.get(cb["tag"]))
        self.eps, self.seg = float(pack["eps_mm"]), pack["segregation_mm"]
        for a in set(self.sys):
            for b in set(self.sys):
                if self.clearance(a, b) != self.clearance(b, a):
                    sys.exit("%s: the pack's clearance of %s and %s depends on the order" % (name, a, b))
        self.gap_mm = float(cell.union["pipe_lane_gap_mm"])
        self.run_of, self.layer = cell.run_of, cell.layer

    def clearance(self, a, b):
        """RulePack::clearance: the pack's segregation, 0 for a pair it does not name."""
        return float(self.seg.get(a, {}).get(b, 0))

    def moved(self, c, psegs):
        """The predicted path of P candidate c from its parent's path psegs: every inner vertex moved in z by layer x (od +
        gap); None for a parent path with an arc (a pipe has none)."""
        if any(s["kind"] == "arc" for s in psegs):
            return None
        dz = self.layer[c] * (self.od[self.run_of[c]] + self.gap_mm)
        out, n = [], len(psegs)
        for i, s in enumerate(psegs):
            t = dict(s)
            t["a"], t["b"] = list(s["a"]), list(s["b"])
            if i > 0:
                t["a"][2] += dz
            if i < n - 1:
                t["b"][2] += dz
            out.append(t)
        return out

    def judge(self, c, x, e, y):
        """The verdict of candidates c (path x) and e (path y) of two runs: 1.0 fails, 0.0 passes, None unknown."""
        rc, re = self.run_of[c], self.run_of[e]
        if self.group[rc] is not None and self.group[rc] == self.group[re]:
            return None
        s1, s2 = self.sys[rc], self.sys[re]
        need = self.clearance(s1, s2)
        thr = need - self.eps                     # C-CLASH (surf < -eps) and C-SEG (surf + eps < need) fail below it
        g = min_gap(x, y, thr + M_MM)
        w = waste_rule(x, y, s1 == WASTE, need, self.eps) if {s1, s2} == {WASTE, POTABLE} else "none"
        if g < thr - M_MM or w == "fails":
            return 1.0
        if g >= thr + M_MM and w == "none":
            return 0.0
        return None


class Geo:
    """The verdict of pairs of candidates on their paths as shape(c) gives them ((key, Shape) or (None, None) for a path
    the asker does not know), cached by the two keys; asked counts the answers."""

    def __init__(self, meta, shape):
        self.meta, self.shape = meta, shape
        self.cache = {}
        self.asked = Counter()

    def verdict(self, c, e):
        kc, x = self.shape(c)
        ke, y = self.shape(e)
        if x is None or y is None:
            self.asked["none"] += 1
            return None
        key = (kc, ke) if kc <= ke else (ke, kc)
        v = self.cache.get(key, _MISS)
        if v is _MISS:
            v = self.cache[key] = self.meta.judge(c, x, e, y) if kc <= ke else self.meta.judge(e, y, c, x)
        self.asked[vname(v)] += 1
        return v


class KnownG(G.Known):
    """N-2's Known and one more datum of a made candidate, its path. shape(c): the path of c as the generator knows it (a
    made candidate's own, a P candidate's parent's moved) or none. geo: the verdict on those paths; on=False switches it
    off (every pair keeps the prior: N-2's generators)."""

    def __init__(self, cell, meta, on=True):
        super().__init__(cell)
        self.meta, self.on = meta, on
        self._shapes = {}
        self.geo = Geo(meta, self.shape)

    def segs(self, c):
        if c not in self.made:
            raise KeyError("the path of an unmade candidate: %d" % c)
        return self._cell.union["cands"][c]["segs"]

    def shape(self, c):
        if c in self.made:
            key = ("m", c)
        elif self.K[c] == A.P and self.P[c] is not None:
            key = ("p", c)
        else:
            return None, None
        if key not in self._shapes:
            segs = self.segs(c) if key[0] == "m" else self.meta.moved(c, self.segs(self.P[c]))
            self._shapes[key] = None if segs is None else Shape(segs, 0.5 * self.meta.od[self.run_of[c]])
        s = self._shapes[key]
        return (key, s) if s is not None else (None, None)


def q_geo(k, c, e):
    """The verdict where the generator knows it (1 fails, 0 passes), else N-2's prior."""
    v = k.geo.verdict(c, e) if getattr(k, "on", False) else None
    return q_prior(k, c, e) if v is None else v


@contextlib.contextmanager
def geometric():
    """Inside the block N-2's generators read q_geo for their prior (n2_gen looks q_of up when it calls it)."""
    old = G.q_of
    G.q_of = q_geo
    try:
        yield
    finally:
        G.q_of = old


def run_gen(g, cell, meta, L, on=True):
    k = KnownG(cell, meta, on)
    fn, kw = G.GEN[BASE[g]]
    t0 = time.perf_counter()
    with geometric():
        order, path = fn(k, L, **kw)
    return {"order": order, "made": len(k.order), "digest": G.digest(order), "path": path,
            "wall_s": round(time.perf_counter() - t0, 1), "asked": dict(sorted(k.geo.asked.items())),
            "pairs": dict(sorted(Counter(vname(v) for v in k.geo.cache.values()).items())),
            "kinds": {NAME[kk]: n for kk, n in sorted(Counter(cell.K[x] for x in order).items())}}


def moved_check(cell, meta, xs):
    """The P candidates xs: how far their predicted paths are from the pool's (the largest coordinate difference, mm)."""
    cands = cell.union["cands"]
    worst, n_off = 0.0, 0
    for x in sorted(xs):
        pred = meta.moved(x, cands[cell.P[x]]["segs"])
        segs = cands[x]["segs"]
        if pred is None or len(pred) != len(segs):
            n_off += 1
            continue
        d = max(abs(u - v) for s, t in zip(pred, segs) for k in ("a", "b") for u, v in zip(s[k], t[k]))
        worst = max(worst, d)
        n_off += d > 1e-6
    return {"n": len(xs), "max_mm": worst, "off": n_off}


# -- make, repeat, read, check -----------------------------------------------------------------------------------------
def out_dir(cell):
    return os.path.join(N3, cell)


def inputs(c, meta):
    files = dict(c.files)
    files.update(meta.files)
    return {k: A.sha16(p) for k, p in sorted(files.items())}


def p_with_parent(c):
    return [x for x in c.X if c.K[x] == A.P and c.P[x] is not None]


def cmd_make(cell):
    out_p = os.path.join(out_dir(cell), "n3.make.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = Meta(c)
    b = c.tgen["b_star"]
    L = 8 * b
    out = {"cell": cell, "runs": len(c.runs), "base": len(c.base_ids), "new": len(c.X), "P": len(p_with_parent(c)),
           "b_star": b, "L": L, "inputs": inputs(c, meta), "gens": {},
           "args": {"PF": G.PF_ARGS, "CG": G.CG_ARGS, "OM": G.OM_ARGS, "M_mm": M_MM, "sag_mm": SAG_MM}}
    for g in GENS:
        out["gens"][g] = run_gen(g, c, meta, L)
    out["moved"] = moved_check(c, meta, {x for g in GENS for x in out["gens"][g]["order"] if c.K[x] == A.P})
    os.makedirs(out_dir(cell), exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps({"cell": cell, "b_star": b, "L": L, "moved": out["moved"],
                      "made": {g: v["made"] for g, v in out["gens"].items()},
                      "kinds": {g: v["kinds"] for g, v in out["gens"].items()},
                      "wall_s": {g: v["wall_s"] for g, v in out["gens"].items()}}, sort_keys=True))
    return 0


def load_make(cell, c, meta):
    mk = A.load(os.path.join(out_dir(cell), "n3.make.%s.json" % PTAG))
    if mk["inputs"] != inputs(c, meta):
        sys.exit("the inputs of %s changed since make" % cell)
    return mk


def cmd_repeat(cell):
    out_p = os.path.join(out_dir(cell), "n3.repeat.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = Meta(c)
    mk = load_make(cell, c, meta)
    n2 = A.load(os.path.join(G.N2, cell, "n2.make.%s.json" % PTAG))
    if n2["inputs"] != c.inputs() or n2["L"] != mk["L"]:
        sys.exit("N-2's make of %s was made from other inputs" % cell)
    got = {g: run_gen(g, c, meta, mk["L"]) for g in GENS}
    off = {g: run_gen(g, c, meta, mk["L"], on=False) for g in GENS}
    out = {"cell": cell, "L": mk["L"], "same": {g: got[g]["digest"] == mk["gens"][g]["digest"] for g in GENS},
           "off_is_n2": {g: off[g]["digest"] == n2["gens"][BASE[g]]["digest"] for g in GENS},
           "digest": {g: got[g]["digest"] for g in GENS}, "digest_off": {g: off[g]["digest"] for g in GENS},
           "wall_s": {g: got[g]["wall_s"] for g in GENS}, "wall_off_s": {g: off[g]["wall_s"] for g in GENS}}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if all(out["same"].values()) and all(out["off_is_n2"].values()) else 1


def cmd_read(cell, tl, workers, seed):
    out_p = os.path.join(out_dir(cell), "n3.read.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = Meta(c)
    mk = load_make(cell, c, meta)
    budgets = G.budgets_of(mk["b_star"])
    rows = G.new_rows(c)
    t0 = time.perf_counter()
    gens = {}
    for g in GENS:
        order = mk["gens"][g]["order"]
        at = {}
        for name, b in budgets.items():
            keep = c.base_ids + order[:b]
            s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], tl, workers, seed)
            at[name] = {"budget": len(keep) - len(c.base_ids), "routed": len(s), "status": info["status"],
                        "bound": info["bound"], "legalized": info["legalized"], "wall": info["wall"],
                        "uses": {NAME[kk]: n for kk, n in sorted(Counter(c.K[x] for x in s if c.K[x]).items())}}
        gens[g] = {"at": at, "cost": G.costs(c, order, budgets, rows)}
    all_known = c.tgen["all_known"]
    out = {"cell": cell, "runs": len(c.runs), "B": c.tgen["B"], "all_known": all_known, "b_star": mk["b_star"],
           "gens": gens, "inputs": mk["inputs"],
           "above_all": sorted("%s@%s" % (g, x) for g in gens for x in budgets if gens[g]["at"][x]["routed"] > all_known),
           "legalized": sum(v["legalized"] for g in gens for v in gens[g]["at"].values()),
           "unproved": sum(v["status"] != "OPTIMAL" for g in gens for v in gens[g]["at"].values()),
           "wall_s": round(time.perf_counter() - t0, 1), "tl": tl, "workers": workers, "seed": seed}
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("gens", "inputs")} |
                     {"at2": {g: gens[g]["at"]["2b*"]["routed"] for g in gens}}, sort_keys=True))
    return 0


def cmd_check(cell):
    out_p = os.path.join(out_dir(cell), "n3.check.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    t0 = time.perf_counter()
    c = G.Cell(cell, outputs=False)
    meta = Meta(c)
    cands = c.union["cands"]
    shapes = {}

    def shape(x):
        """Every path as a generator would know it once every other candidate is made: a P one predicted."""
        if x not in shapes:
            pred = c.K[x] == A.P and c.P[x] is not None
            segs = meta.moved(x, cands[c.P[x]]["segs"]) if pred else cands[x]["segs"]
            shapes[x] = (None, None) if segs is None else (("p" if pred else "m", x),
                                                            Shape(segs, 0.5 * meta.od[c.run_of[x]]))
        return shapes[x]

    geo = Geo(meta, shape)
    xs = p_with_parent(c)
    ids = list(range(c.n))
    for x in ids:
        shape(x)
    blo = np.array([shapes[x][1].blo if shapes[x][1] is not None else np.full(3, np.inf) for x in ids])
    bhi = np.array([shapes[x][1].bhi if shapes[x][1] is not None else np.full(3, -np.inf) for x in ids])
    run = np.array(c.run_of)
    sysn = sorted(set(meta.sys))
    hi_of = {(a, b): meta.clearance(a, b) - meta.eps + M_MM for a in sysn for b in sysn}
    water = {WASTE, POTABLE}
    conf = Counter()       # (e's kind, the table fails, the verdict) -> pairs
    wrong = []
    for x in xs:
        sx = meta.sys[c.run_of[x]]
        _, X = shape(x)
        if X is None:
            continue
        gap = box_gap(X.blo[None, :], X.bhi[None, :], blo, bhi)
        hi = np.array([hi_of[(sx, s)] for s in meta.sys])[run]
        wat = np.array([sx in water and s in water and s != sx for s in meta.sys])[run]
        near = ((gap < hi) | wat) & (run != c.run_of[x])
        fails = c.adj.get(x, set())
        for e in np.nonzero(near)[0].tolist():
            v = geo.verdict(x, e)
            f = e in fails
            conf[(NAME[c.K[e]], f, vname(v))] += 1
            if (f and v == 0.0) or (not f and v == 1.0):
                wrong.append([x, e, NAME[c.K[e]], c.ufail.get((x, e)), v])
        far = (~near) & (run != c.run_of[x])
        for e in np.nonzero(far)[0].tolist():
            f = e in fails
            conf[(NAME[c.K[e]], f, "passes")] += 1
            if f:
                wrong.append([x, e, NAME[c.K[e]], c.ufail.get((x, e)), 0.0])
    tab = sorted([k, f, v, n] for (k, f, v), n in conf.items())
    fail_rows = sum(n for k, f, v, n in tab if f)
    out = {"cell": cell, "P": len(xs), "inputs": inputs(c, meta), "moved": moved_check(c, meta, xs),
           "pairs": sum(n for *_, n in tab), "fail_rows": fail_rows,
           "wrong": len(wrong), "unknown_fail": sum(n for k, f, v, n in tab if f and v == "unknown"),
           "unknown": sum(n for k, f, v, n in tab if v == "unknown"), "table": tab, "wrong_rows": wrong[:200],
           "M_mm": M_MM, "sag_mm": SAG_MM, "wall_s": round(time.perf_counter() - t0, 1)}
    os.makedirs(out_dir(cell), exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("table", "wrong_rows", "inputs")}, sort_keys=True))
    return 0


# -- gate ----------------------------------------------------------------------------------------------------------
def cmd_gate(cells):
    by = defaultdict(list)
    for cell in cells:
        tg = A.load(os.path.join(A.N1, cell, "n1.tgen.%s.json" % PTAG))
        r2 = A.load(os.path.join(G.N2, cell, "n2.read.%s.json" % PTAG))
        r3 = A.load(os.path.join(out_dir(cell), "n3.read.%s.json" % PTAG))
        ck = A.load(os.path.join(out_dir(cell), "n3.check.%s.json" % PTAG))
        l3z = A.load(os.path.join(A.N1, cell, "n1.ceil.%s.json" % PTAG))["arms"]["L3Z"]["routed"]
        by[A.scale_of(cell)].append((cell, tg, r2, r3, ck, l3z))
    out = {"pool": PTAG, "scales": {}}
    for n, rows in sorted(by.items()):
        runs = [tg["runs"] for _, tg, *_ in rows]
        sc = {"cells": [r[0] for r in rows], "runs": sum(runs), "B": sum(r[1]["B"] for r in rows),
              "ALL*": sum(r[1]["all_known"] for r in rows), "b_star": sum(r[1]["b_star"] for r in rows),
              "L3Z*": sum(r[5] for r in rows), "at": {}, "room": {}, "best_at_2b*": {}, "cost_2b*": {}}

        def got(r, g, b):
            tg, r2, r3 = r[1], r[2], r[3]
            if g in A.RULES:
                return tg["rules"][g]["at"][b]["routed"]
            return (r2 if g in G.GENS else r3)["gens"][g]["at"][b]["routed"]
        for b in A.BUDGETS:
            old = [max(got(r, g, b) for g in A.RULES + G.GENS) for r in rows]          # the best before N-3
            new = [max(got(r, g, b) for g in GENS) for r in rows]
            best = [max(o, w) for o, w in zip(old, new)]
            room = [r[1]["all_known"] - x for r, x in zip(rows, best)]
            room_z = [max(0, r[5] - x) for r, x in zip(rows, best)]
            room_p = [r[1]["all_known"] - max(x, r[5]) for r, x in zip(rows, best)]
            sc["at"][b] = {g: sum(got(r, g, b) for r in rows) for g in TEN}
            sc["at"][b].update({"max before": sum(old), "max G": sum(new), "max": sum(best)})
            sc["room"][b] = {"room": sum(room), "frac": round(sum(room) / sum(runs), 4), "closed": sum(best) - sum(old),
                             "room before": sum(r[1]["all_known"] - o for r, o in zip(rows, old)),
                             "room noP": sum(room_z), "room P": sum(room_p),
                             "room P before": sum(r[1]["all_known"] - max(o, r[5]) for r, o in zip(rows, old))}
            if b == "2b*":
                for key, xs in (("G-N4", room), ("G-N4p", room_p), ("G-N4z", room_z)):
                    s, lo = sum(xs) / sum(runs), A.lower(xs, runs)
                    sc[key] = {"room": sum(xs), "frac": round(s, 4), "lower": round(lo, 4),
                               "pass": s >= G_N4_MIN and lo > 0}
                for r, x in zip(rows, best):
                    sc["best_at_2b*"][r[0]] = [g for g in TEN if got(r, g, b) == x]
        for g in GENS:
            sc["cost_2b*"][g] = {k: round(sum(r[3]["gens"][g]["cost"]["2b*"][k] for r in rows), 1)
                                 for k in ("pool_s", "rows", "row_s")}
        fr = sum(r[4]["fail_rows"] for r in rows)
        wr = sum(r[4]["wrong"] for r in rows)
        uk = sum(r[4]["unknown_fail"] for r in rows)
        sc["G-geo"] = {"fail_rows": fr, "wrong": wr, "unknown_fail": uk, "pairs": sum(r[4]["pairs"] for r in rows),
                       "unknown": sum(r[4]["unknown"] for r in rows),
                       "moved_off": sum(r[4]["moved"]["off"] for r in rows),
                       "pass": fr > 0 and wr <= GEO_WRONG_MAX * fr and uk <= GEO_UNKNOWN_MAX * fr
                       and all(r[4]["moved"]["off"] == 0 for r in rows)}
        sc["above_all"] = sum(len(r[3]["above_all"]) for r in rows)
        sc["legalized"] = sum(r[3]["legalized"] for r in rows)
        sc["unproved"] = sum(r[3]["unproved"] for r in rows)
        out["scales"][str(n)] = sc
    print(json.dumps(out, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd in ("make", "repeat", "check") and len(rest) == 1:
        return {"make": cmd_make, "repeat": cmd_repeat, "check": cmd_check}[cmd](rest[0])
    if cmd == "gate" and rest:
        return cmd_gate(rest)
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
