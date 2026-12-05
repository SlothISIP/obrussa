"""N-4: a generator led by a learned pair-verdict model (docs/orders/n4-learn-order.md). Numpy and scipy; no sklearn.

The three arms are N-3's OM-G (scripts/n3_geo.py, not changed): N-2's optimistic master (scripts/n2_gen.py gen_om, not
changed) with N-2's arguments on N-3's KnownG (the geometric verdict switched on). Only the q of a pair whose verdict the
generator does not know changes (N-3's judge None: one end's path unknown, the band, a redundancy group):
  OM-L  q_theta(c, e): the learned model (a gradient-boosted tree ensemble trained by scripts/n4_train.py)
  OM-K  the kind table: N-2's prior's keys (c's kind, e's kind, same layer) counted again on the training cells' whole U
  OM-A  the hand rule: 1 when g_approx < -1 mm, 0 when g_approx >= +1 mm, else N-2's prior
q is fixed per pair: computed once over the cell's U before the first make and looked up while making. A question
outside U takes N-2's prior and counts in `outside` (0 by construction, order §2.2; stop S8 when not).

U (order §2.2): the ordered pairs (c, e) where c is a new candidate with a parent, its parent P[c] and a candidate pe of B
of another run have a failing row, and e is pe or a new candidate with parent pe. om_master and exp_block ask inside U.

The features F01-F40 (order §3.3) read only what the generator knows: the parents' paths (B is made from the start),
every candidate's slot facts (run, sequence, slot, layer, kind, parent), the cell's rules (N-3's Meta), the pool's head keys
pitch_mm, layer_pitch_mm and pipe_lane_gap_mm, and the check names of the failing rows of B. A path is its parent's, coarse:
a line whole, an arc in pieces of sagitta <= SAG_C (N-3's pieces with SAG_C, every piece carrying SAG_C as its sag). The
closest points of two parents: the first piece pair (c's parent's pieces first, row-major) with the least segment distance
(N-3's seg_dist). Geometry is computed once per failing pair of B and spread over its rows. The label of a row (training
only) is N-1's union table: 1 when it holds (c, e) or (e, c) as a failing row.

  python scripts/n4_learn.py pairs <cell>              dev only: features and labels of a sample of U
  python scripts/n4_learn.py loco                      the held-out log loss of n4_train's fold models; the grid
  python scripts/n4_learn.py make <cell>               the three arms' orders (to 8 b*)
  python scripts/n4_learn.py repeat <cell>             make again: the same digests? q off: N-3's OM-G?
  python scripts/n4_learn.py read <cell> [--tl 60] [--workers 8] [--seed 1]
  python scripts/n4_learn.py gate <cell> [<cell> ...]  G-off / G-N5 over the cells' outputs
  python scripts/n4_learn.py goff                      G-off on dev and the freeze: the four files of rl/data/n4
  python scripts/n4_learn.py ready <gate.n3.json>      0 only when stage B may make on the fresh cells
  python scripts/n4_learn.py verify <cell>             the kernel's AssignCheck on OM-L's 2 b* solution and best10's

pairs   -> $N4_ROOT/<cell>/n4.pairs.npz (X, y, c, e, idx of the sample) and n4.pairs.json (U, the kind counts over all of
        U, the B-B pairs, feature statistics, the npz's sha256)
loco    for each dev 100-run cell h: the log loss, Brier and AUC on h's sample of the fold models of both grids
        ($N4_ROOT/loco/<h>.l15.json, .l63.json, trained without h and its 25-run twin), of the fold's kind table (written
        here: $N4_ROOT/loco/<h>.kind.json) and of N-2's prior -> $N4_ROOT/loco.json (the grid: 63 when its mean is less)
make    -> $N4_ROOT/<cell>/n4.make.u1.json: per arm the order, digest, path, wall, verdicts asked, outside, q's mean
read    N-3's reading of each arm's order (CP-SAT on B and the first b at b*, 2 b*, 4 b*, 8 b*), the solution ids
        -> n4.read.u1.json
repeat  -> n4.repeat.u1.json: same (each arm's digest as make's), off_is_n3 (OM-L with q_theta replaced by the prior is
        N-3's OM-G of $N3_ROOT/<cell>)
gate    per cell d = OM-L@2b* - best10@2b* (best10: the most of N-1's T1-T4, N-2's PF, CG, OM, N-3's PF-G, CG-G, OM-G);
        pass when sum(d)/runs >= 0.005 and the bootstrap lower bound > 0; with unproved rival readings a second gate on
        min(bound, ALL*) for them, both must pass; the attribution a = OM-L - max(OM-K, OM-A) and its lower bound
goff    the gate on the ten dev 100-run cells (their best10 must be the order's §2.1) -> rl/data/n4/goff.json, and the
        freeze: model.json (a byte copy of $N4_ROOT/final/model.json), kind.json (the 25 dev cells' U), freeze.json
ready   the fresh cells' G-N4p (recounted from the files, with the second gate) as gate.n3.json says and passing, G-geo
        passing, goff passing, freeze.json's sha256 those of the files, the four files committed and as in the tree
Roots: $N1_ROOT, $M0B_ROOT, $N2_ROOT, $N3_ROOT as N-3 reads them, $N4_ROOT (default build/n4/n4) for this round's outputs;
$N4_REPO the repository (default the parent of this file's folder; scripts/n4_mutants.py runs copies from elsewhere).
Never overwrites. Prints one JSON line."""
import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("N4_REPO") or os.path.dirname(HERE)     # N4_REPO: the mutation table's copies live outside it
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import n1_arms as A  # noqa: E402
import n2_gen as G  # noqa: E402
import n3_geo as N3  # noqa: E402

N4 = os.environ.get("N4_ROOT") or os.path.join(REPO, "build", "n4", "n4")
FROZEN = os.path.join(REPO, "rl", "data", "n4")
PTAG = G.PTAG
NAME = G.NAME
ARMS = ("OM-L", "OM-K", "OM-A")
TEN = N3.TEN
FAM = ("f1", "f2", "f3", "f4", "f5")
DEV100 = tuple("%s-n100-s%d" % (f, s) for s in (9, 10) for f in FAM)
DEV25 = tuple("%s-n25-s%d" % (f, s) for s in (9, 10, 11) for f in FAM) + DEV100
FRESH = tuple("%s-n100-s%d" % (f, s) for s in (21, 22) for f in FAM)
# best10 at 2 b* on the dev 100-run cells (order §2.1), the check of goff's roots
DEV_BEST10 = {"f1-n100-s9": 77, "f2-n100-s9": 87, "f3-n100-s9": 73, "f4-n100-s9": 74, "f5-n100-s9": 73,
              "f1-n100-s10": 80, "f2-n100-s10": 84, "f3-n100-s10": 77, "f4-n100-s10": 68, "f5-n100-s10": 68}
GRID = (15, 63)
SAMPLE = 300000        # rows per cell at most (order §3.3)
SAG_C = 1.0            # the coarse path: an arc's pieces of sagitta <= 1 mm
STEP_MM = 25.0         # len_*: one sample per 25 mm at most
NEAR_MM = 50.0         # len_*: within r_c + r_e + thr + 50 mm
G_CLIP = 200.0         # g_par is cut to +-200 mm
A_MM = 1.0             # OM-A: fails below -1 mm, passes from +1 mm
G_MIN = 0.005          # G-off and G-N5: sum(d) / runs >= 0.5 %
TIE_MM = 1e-6          # the slack of a box gap against a segment distance
CHECKS = ("C-CLASH", "C-SEG", "C-SEP")
KC = (A.W, A.Z, A.W | A.Z, A.P)
KE = (0,) + KC
FEATURES = ("kc_W", "kc_Z", "kc_WZ", "kc_P", "ke_B", "ke_W", "ke_Z", "ke_WZ", "ke_P", "layer_c", "layer_e", "same_layer",
            "dslot_c", "dslot_e", "pipe_c", "pipe_e", "od_c", "od_e", "need", "same_sys", "water", "group",
            "chk_C-CLASH", "chk_C-SEG", "chk_C-SEP", "g_par", "vz", "vxy", "vlat", "tz_c", "tz_e", "cos", "len_c", "len_e",
            "frac_c", "frac_e", "port_c", "port_e", "g_approx", "dz_new")
F_ = {f: i for i, f in enumerate(FEATURES)}
q_prior = G.q_of       # N-2's prior, kept before any swap


def fnv1a64(data):
    h = 0xcbf29ce484222325
    for b in data:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rel(path):
    """A path relative to the repository, with forward slashes (the absolute one on another drive)."""
    try:
        return os.path.relpath(path, REPO).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def twin(cell):
    """The 25-run cell of a 100-run cell's family and seed (their scenes may overlap)."""
    f, n, s = cell.split("-")
    return "%s-n25-%s" % (f, s) if n == "n100" else None


def loco_cells(h):
    """The training cells of the fold that holds out the dev 100-run cell h: DEV25 less h and its twin."""
    if h not in DEV100:
        sys.exit("not a dev 100-run cell: %s" % h)
    return [x for x in DEV25 if x not in (h, twin(h))]


def sample_seed(cell):
    return fnv1a64(cell.encode("utf-8")) % (1 << 32)


def sample_of(cell, n):
    """The rows of U a cell's training sample holds: all of them, or SAMPLE drawn without replacement, sorted."""
    if n <= SAMPLE:
        return np.arange(n, dtype=np.int64)
    return np.sort(np.random.default_rng(sample_seed(cell)).choice(n, SAMPLE, replace=False)).astype(np.int64)


# -- the coarse paths and their geometry -------------------------------------------------------------------------------
def coarse(segs):
    """(p (k, 3), q (k, 3), sag (k,)): a line whole, an arc in N-3's pieces with sagitta bound SAG_C."""
    ps, qs, sg = [], [], []
    for s in segs:
        g = N3.arc_frame(s)
        if g is None:
            ps.append(np.array([s["a"]], float))
            qs.append(np.array([s["b"]], float))
            sg.append(np.zeros(1))
            continue
        c, u, n, rho, th = g
        k = 1
        if rho > 1e-12 and th > 0 and rho * (1.0 - math.cos(th * 0.5)) > SAG_C:
            half = math.acos(min(1.0, max(-1.0, 1.0 - SAG_C / rho)))
            if half > 1e-18:
                k = max(1, int(math.ceil(th / (2.0 * half))))
        ang = (np.arange(k + 1) / float(k)) * th
        co, si = np.cos(ang), np.sin(ang)
        u_, n_ = np.array(u), np.array(n)
        kxv = np.cross(n_, u_)
        pts = np.array(c) + co[:, None] * u_ + si[:, None] * kxv + ((1.0 - co) * float(n_ @ u_))[:, None] * n_
        ps.append(pts[:-1])
        qs.append(pts[1:])
        sg.append(np.full(k, SAG_C))
    return np.concatenate(ps), np.concatenate(qs), np.concatenate(sg)


class Path:
    """A parent's coarse path: pieces p q, their sags, lengths, unit tangents t (0 for a piece of no length) and left
    horizontal normals nl (z x t normalised; 0 for a vertical tangent), the arc length at each piece's start cum, its boxes,
    and its samples sp (one per STEP_MM at most, at the middles of equal steps) on pieces si."""

    def __init__(self, segs):
        self.p, self.q, self.sag = coarse(segs)
        d = self.q - self.p
        self.ln = np.sqrt((d * d).sum(-1))
        ok = self.ln > 1e-12
        self.t = np.where(ok[:, None], d / np.where(ok, self.ln, 1.0)[:, None], 0.0)
        hz = np.sqrt(self.t[:, 0] * self.t[:, 0] + self.t[:, 1] * self.t[:, 1])
        okz = hz > 1e-9
        hs = np.where(okz, hz, 1.0)
        self.nl = np.stack([np.where(okz, -self.t[:, 1] / hs, 0.0), np.where(okz, self.t[:, 0] / hs, 0.0),
                            np.zeros(len(hz))], 1)
        self.cum = np.concatenate(([0.0], np.cumsum(self.ln)))
        self.L = float(self.cum[-1])
        self.lo, self.hi = np.minimum(self.p, self.q), np.maximum(self.p, self.q)
        self.ns = max(1, int(math.ceil(self.L / STEP_MM)))
        self.step = self.L / self.ns
        s = (np.arange(self.ns) + 0.5) * self.step
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.p) - 1)
        f = np.clip((s - self.cum[i]) / np.where(ok[i], self.ln[i], 1.0), 0.0, 1.0)
        self.sp = self.p[i] + d[i] * f[:, None]
        self.si = i


def seg_pair(p1, q1, p2, q2):
    """N-3's seg_dist (the kernel's segment_segment_dist) of the segments p1q1 and p2q2 element by element (numpy
    broadcasting over the leading axes; the last is xyz): (distance, s, t), the closest points p1 + s (q1 - p1) and
    p2 + t (q2 - p2)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    shape = np.broadcast_shapes(a.shape, e.shape, f.shape, c.shape, b.shape)
    a, e = np.broadcast_to(a, shape), np.broadcast_to(e, shape)
    pa, pe = a <= N3.EPS_GEOM, e <= N3.EPS_GEOM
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
    return np.sqrt((w * w).sum(-1)), s, t


def box_gaps(X, Y):
    """The gaps of every piece box of X to every piece box of Y: (len X, len Y). A lower bound of the pieces' distance."""
    return N3.box_gap(X.lo[:, None, :], X.hi[:, None, :], Y.lo[None, :, :], Y.hi[None, :, :])


def orient(X, Y, bg):
    """The closest points of X and Y: (i, s, j, t, d) of the first piece pair (X's pieces first, row-major) with the least
    segment distance d. bg: box_gaps(X, Y); a pair whose box gap is above the distance at the closest boxes cannot be it."""
    my = bg.shape[1]
    i0, j0 = divmod(int(np.argmin(bg)), my)
    d0 = float(seg_pair(X.p[i0], X.q[i0], Y.p[j0], Y.q[j0])[0])
    cand = np.flatnonzero(bg <= d0 + TIE_MM)
    ii, jj = cand // my, cand % my
    d, s, t = seg_pair(X.p[ii], X.q[ii], Y.p[jj], Y.q[jj])
    m = int(np.argmin(d))
    return int(ii[m]), float(s[m]), int(jj[m]), float(t[m]), float(d[m])


def cap_gap(X, Y, bg, o):
    """The least of (segment distance - the two pieces' sags) over the piece pairs of X and Y; o = orient(X, Y, bg)."""
    i, _, j, _, d = o
    g0 = d - X.sag[i] - Y.sag[j]
    cand = np.flatnonzero((bg - X.sag[:, None] - Y.sag[None, :]) <= g0 + TIE_MM)
    my = bg.shape[1]
    ii, jj = cand // my, cand % my
    dd = seg_pair(X.p[ii], X.q[ii], Y.p[jj], Y.q[jj])[0]
    return float((dd - X.sag[ii] - Y.sag[jj]).min())


def near_count(X, Y, bg, h):
    """The samples of X whose distance to Y's pieces is at most h. bg: box_gaps(X, Y); a sample on a piece whose boxes are
    all farther than h from Y's cannot be, and the pieces of Y no near piece of X comes within h of cannot hold its least."""
    rows = np.flatnonzero((bg <= h + TIE_MM).any(1))
    if not len(rows):
        return 0
    cols = np.flatnonzero((bg[rows] <= h + TIE_MM).any(0))
    sel = np.flatnonzero(np.isin(X.si, rows))
    if not len(sel):
        return 0
    pts = X.sp[sel][:, None, :]
    d = seg_pair(pts, pts, Y.p[cols][None, :, :], Y.q[cols][None, :, :])[0]
    return int((d.min(1) <= h).sum())


def side_geo(X, Y, o, nx, ny, gpar):
    """The 19 numbers of one side of a pair (c's parent X, e's parent Y): v (3), nl_c (3), nl_e (3), tz_c, tz_e, cos,
    len_c, len_e, frac_c, frac_e, port_c, port_e, g_par."""
    i, s, j, t, _ = o
    pc = X.p[i] + s * (X.q[i] - X.p[i])
    pe = Y.p[j] + t * (Y.q[j] - Y.p[j])
    v = pe - pc
    tc, te = X.t[i], Y.t[j]
    sc = X.cum[i] + s * X.ln[i]
    se = Y.cum[j] + t * Y.ln[j]
    return (v[0], v[1], v[2], X.nl[i, 0], X.nl[i, 1], X.nl[i, 2], Y.nl[j, 0], Y.nl[j, 1], Y.nl[j, 2],
            abs(tc[2]), abs(te[2]), abs(float(tc @ te)), nx * X.step, ny * Y.step, nx / X.ns, ny / Y.ns,
            min(sc, X.L - sc), min(se, Y.L - se), gpar)


# -- U and its features ------------------------------------------------------------------------------------------------
def bb_pairs(c):
    """The failing rows of two candidates of B of different runs: [((a, b), check)] for a < b, sorted; the check is
    the table's name of (a, b), else of (b, a)."""
    keys = set()
    for a in c.base_ids:
        for b in c.adj.get(a, ()):
            if c.K[b] == 0 and c.run_of[a] != c.run_of[b]:
                keys.add((a, b) if a < b else (b, a))
    return [((a, b), c.ufail.get((a, b)) or c.ufail.get((b, a))) for a, b in sorted(keys)]


def kids_of(c):
    kids = defaultdict(list)
    for x in c.X:
        if c.P[x] is not None:
            kids[c.P[x]].append(x)
    return kids


class Feat:
    """The rows of U of a cell in their order (the failing pairs of B sorted, for each c's parent the smaller first, then
    c ascending, then e ascending) and their features: c, e (int64), X (rows x 40, float64), and per row its side g."""

    def __init__(self, c, meta):
        t0 = time.perf_counter()
        bad = sorted(set(c.K) - set(KE))
        if bad:
            sys.exit("%s: kinds outside B, W, Z, WZ, P: %s" % (c.cell, bad))
        hdr, cands = c.union, c.union["cands"]
        pitch, lpitch, gap = float(hdr["pitch_mm"]), float(hdr["layer_pitch_mm"]), float(hdr["pipe_lane_gap_mm"])
        n = c.n
        run = np.array(c.run_of, np.int64)
        pipe_run = np.array([p.get("kind") == "pipe" for p in hdr["pairs"]])
        od_run = np.array(meta.od, float)
        sysn = sorted(set(meta.sys))
        sys_run = np.array([sysn.index(s) for s in meta.sys], np.int64)
        need = np.array([[meta.clearance(a, b) for b in sysn] for a in sysn], float)
        water = np.array([[{a, b} == {N3.WASTE, N3.POTABLE} for b in sysn] for a in sysn])
        gname = sorted({g for g in meta.group if g is not None})
        grp_run = np.array([-1 if g is None else gname.index(g) for g in meta.group], np.int64)
        K = np.array(c.K, np.int64)
        layer = np.array(c.layer, float)
        slot = np.array([x["slot"] for x in cands], float)
        par = np.array([-1 if p is None else p for p in c.P], np.int64)
        dslot = np.where((K > 0) & (par >= 0), slot - slot[np.maximum(par, 0)], 0.0)
        eps = meta.eps
        kids = kids_of(c)
        bb = bb_pairs(c)
        paths = {}

        def path(b):
            if b not in paths:
                paths[b] = Path(cands[b]["segs"])
            return paths[b]

        geo, chk, gi, ci, ei = [], [], [], [], []
        n_side = 0
        for (a, b), why in bb:
            ka, kb = kids.get(a), kids.get(b)
            if not ka and not kb:
                continue
            X, Y = path(a), path(b)
            ra, rb = run[a], run[b]
            thr = need[sys_run[ra], sys_run[rb]] - eps
            rad = 0.5 * (od_run[ra] + od_run[rb])
            bg = box_gaps(X, Y)
            o = orient(X, Y, bg)
            gpar = min(G_CLIP, max(-G_CLIP, cap_gap(X, Y, bg, o) - rad - thr))
            h = rad + thr + NEAR_MM
            nx, ny = near_count(X, Y, bg, h), near_count(Y, X, bg.T, h)
            k = CHECKS.index(why) if why in CHECKS else len(CHECKS)
            for C, pe, row in ((ka, b, (X, Y, o, nx, ny)), (kb, a, None)):
                if not C:
                    continue
                if row is None:
                    row = (Y, X, orient(Y, X, bg.T), ny, nx)
                geo.append(side_geo(*row, gpar))
                chk.append(k)
                E = np.array(sorted([pe] + kids.get(pe, [])), np.int64)
                Cs = np.array(C, np.int64)
                gi.append(np.full(len(Cs) * len(E), n_side, np.int64))
                ci.append(np.repeat(Cs, len(E)))
                ei.append(np.tile(E, len(Cs)))
                n_side += 1
        self.n_bb, self.n_side = len(bb), n_side
        self.geo_s = round(time.perf_counter() - t0, 1)
        if not n_side:
            self.c = self.e = self.g = np.zeros(0, np.int64)
            self.X = np.zeros((0, len(FEATURES)))
            self.wall_s = self.geo_s
            return
        g = np.concatenate(gi)
        cc, ee = np.concatenate(ci), np.concatenate(ei)
        geo = np.array(geo, float)
        chk = np.array(chk, np.int64)[g]
        gg = geo[g]
        F = np.zeros((len(cc), len(FEATURES)))
        kc, ke = K[cc], K[ee]
        for i, k in enumerate(KC):
            F[:, i] = kc == k
        for i, k in enumerate(KE):
            F[:, 4 + i] = ke == k
        lc, le = layer[cc], layer[ee]
        rc, re_ = run[cc], run[ee]
        sc, se = sys_run[rc], sys_run[re_]
        nd = need[sc, se]
        F[:, F_["layer_c"]], F[:, F_["layer_e"]], F[:, F_["same_layer"]] = lc, le, lc == le
        F[:, F_["dslot_c"]], F[:, F_["dslot_e"]] = dslot[cc], dslot[ee]
        F[:, F_["pipe_c"]], F[:, F_["pipe_e"]] = pipe_run[rc], pipe_run[re_]
        F[:, F_["od_c"]], F[:, F_["od_e"]] = od_run[rc], od_run[re_]
        F[:, F_["need"]], F[:, F_["same_sys"]], F[:, F_["water"]] = nd, sc == se, water[sc, se]
        F[:, F_["group"]] = (grp_run[rc] >= 0) & (grp_run[rc] == grp_run[re_])
        for i in range(len(CHECKS)):
            F[:, F_["chk_C-CLASH"] + i] = chk == i
        v, nlc, nle = gg[:, 0:3], gg[:, 3:6], gg[:, 6:9]
        F[:, F_["g_par"]] = gg[:, 18]
        F[:, F_["vz"]] = v[:, 2]
        F[:, F_["vxy"]] = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1])
        F[:, F_["vlat"]] = v[:, 0] * nlc[:, 0] + v[:, 1] * nlc[:, 1] + v[:, 2] * nlc[:, 2]
        for i, f in enumerate(("tz_c", "tz_e", "cos", "len_c", "len_e", "frac_c", "frac_e", "port_c", "port_e")):
            F[:, F_[f]] = gg[:, 9 + i]
        pz = np.where(pipe_run, od_run + gap, lpitch)                 # a layer's height, per run
        lane = np.where(pipe_run, 0.0, pitch)                          # a slot's width, per run
        zc, ze = lc * pz[rc], le * pz[re_]
        mc, me = dslot[cc] * lane[rc], dslot[ee] * lane[re_]
        w = v.copy()
        w[:, 0] += -me * nle[:, 0] + mc * nlc[:, 0]
        w[:, 1] += -me * nle[:, 1] + mc * nlc[:, 1]
        w[:, 2] += ze - zc
        F[:, F_["g_approx"]] = (np.sqrt(w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1] + w[:, 2] * w[:, 2])
                                - 0.5 * od_run[rc] - 0.5 * od_run[re_] - (nd - eps))
        F[:, F_["dz_new"]] = w[:, 2]
        self.c, self.e, self.g, self.X = cc, ee, g, F
        self.wall_s = round(time.perf_counter() - t0, 1)

    def keys(self, n):
        return self.c * n + self.e


def kind_codes(X):
    """(kc, ke, same) of rows, read back from their one-hot and same_layer columns."""
    kc = np.zeros(len(X), np.int64)
    ke = np.zeros(len(X), np.int64)
    for i, k in enumerate(KC):
        kc[X[:, i] == 1] = k
    for i, k in enumerate(KE):
        ke[X[:, 4 + i] == 1] = k
    return kc, ke, X[:, F_["same_layer"]] == 1


def kind_key(kc, ke, same):
    return "%s|%s|%d" % (NAME[kc], NAME[ke], 1 if same else 0)


def kind_counts(X, y):
    """{kind key: [rows, failing rows]} of rows X with labels y."""
    kc, ke, same = kind_codes(X)
    code = kc * 10 + ke * 2 + same
    out = {}
    for v in np.unique(code):
        m = code == v
        out[kind_key(int(v) // 10, (int(v) % 10) // 2, int(v) % 2)] = [int(m.sum()), int(y[m].sum())]
    return dict(sorted(out.items()))


def q_rows(X, table):
    """q of rows X from a table {kind key: q} (1.0 for a key it does not hold, as N-2's prior)."""
    kc, ke, same = kind_codes(X)
    code = kc * 10 + ke * 2 + same
    q = np.empty(len(X))
    for v in np.unique(code):
        q[code == v] = table.get(kind_key(int(v) // 10, (int(v) % 10) // 2, int(v) % 2), 1.0)
    return q


def prior_table():
    return {"%s|%s|%d" % (kc, ke, 1 if s else 0): q for (kc, ke, s), q in G.Q.items()}


def q_rule(X):
    """OM-A: 1 below -A_MM, 0 from +A_MM, N-2's prior between."""
    g = X[:, F_["g_approx"]]
    return np.where(g < -A_MM, 1.0, np.where(g >= A_MM, 0.0, q_rows(X, prior_table())))


def kind_table(cells, root=None):
    """{"cells", "counts", "q"}: the kind counts of the cells' whole U (their n4.pairs.json) summed, and their ratios."""
    tot = defaultdict(lambda: [0, 0])
    for cell in cells:
        pj = A.load(os.path.join(root or N4, cell, "n4.pairs.json"))
        for k, (n, f) in pj["kinds"].items():
            tot[k][0] += n
            tot[k][1] += f
    counts = {k: v for k, v in sorted(tot.items())}
    return {"cells": list(cells), "counts": counts, "q": {k: f / n for k, (n, f) in counts.items() if n}}


# -- the model ---------------------------------------------------------------------------------------------------------
class Model:
    """A tree ensemble written by n4_train.py: raw = baseline + the trees' values in order (a NaN goes the way its node
    says, else x <= threshold goes left), q = expit(raw), as sklearn's HistGradientBoostingClassifier predicts it."""

    def __init__(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        m = json.loads(raw)
        if m.get("format") != "n4-pq" or tuple(m["features"]) != FEATURES or m["classes"] != [0, 1]:
            sys.exit("%s is not a pair model of these features" % path)
        self.path, self.meta = path, {k: v for k, v in m.items() if k != "trees"}
        self.id = "pq-%016x" % fnv1a64(raw)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.base = float(m["baseline"])
        self.trees = [(np.array(t["feature_idx"], np.intp), np.array(t["num_threshold"], float),
                       np.array(t["missing_go_to_left"], bool), np.array(t["left"], np.intp),
                       np.array(t["right"], np.intp), np.array(t["is_leaf"], bool), np.array(t["value"], float))
                      for t in m["trees"]]

    def raw(self, X):
        out = np.zeros(len(X))
        out += self.base
        for f, thr, mgl, left, right, leaf, val in self.trees:
            node = np.zeros(len(X), np.intp)
            act = np.flatnonzero(~leaf[node])
            while len(act):
                nd = node[act]
                x = X[act, f[nd]]
                node[act] = np.where(np.where(np.isnan(x), mgl[nd], x <= thr[nd]), left[nd], right[nd])
                act = act[~leaf[node[act]]]
            out += val[node]
        return out

    def proba(self, X, chunk=200000):
        return np.concatenate([expit(self.raw(X[i:i + chunk])) for i in range(0, len(X), chunk)] or [np.zeros(0)])


def metrics(q, y):
    """Log loss (q clipped to [1e-15, 1 - 1e-15]), Brier and AUC (average ranks for ties) of q against labels y."""
    from scipy.stats import rankdata
    y = np.asarray(y, float)
    p = np.clip(q, 1e-15, 1 - 1e-15)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    n1 = float(y.sum())
    n0 = len(y) - n1
    auc = float((rankdata(q)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None
    return {"logloss": ll, "brier": float(np.mean((q - y) ** 2)), "auc": auc, "rows": len(y), "fails": int(n1)}


# -- pairs and loco ----------------------------------------------------------------------------------------------------
def labels(c, F):
    adj = c.adj
    return np.fromiter((e in adj.get(x, ()) for x, e in zip(F.c.tolist(), F.e.tolist())), np.int8, len(F.c))


def inputs(c, meta, extra=None):
    out = N3.inputs(c, meta)
    for k, p in sorted((extra or {}).items()):
        out[k] = A.sha16(p)
    return out


def cmd_pairs(cell):
    if cell not in DEV25:
        sys.exit("pairs is for the dev cells only: %s" % cell)
    d = os.path.join(N4, cell)
    npz_p, js_p = os.path.join(d, "n4.pairs.npz"), os.path.join(d, "n4.pairs.json")
    if os.path.exists(npz_p) or os.path.exists(js_p):
        sys.exit("exists: %s" % (npz_p if os.path.exists(npz_p) else js_p))
    t0 = time.perf_counter()
    c = G.Cell(cell, outputs=False)
    meta = N3.Meta(c)
    F = Feat(c, meta)
    y = labels(c, F)
    idx = sample_of(cell, len(y))
    X = F.X[idx]
    os.makedirs(d, exist_ok=True)
    with open(npz_p, "xb") as f:
        np.savez(f, X=X, y=y[idx], c=F.c[idx], e=F.e[idx], idx=idx)
    st = {f: [round(float(X[:, i].min()), 4), round(float(X[:, i].mean()), 4), round(float(X[:, i].max()), 4)]
          for i, f in enumerate(FEATURES)} if len(X) else {}
    out = {"cell": cell, "inputs": inputs(c, meta), "U": len(y), "fails": int(y.sum()), "sampled": len(idx),
           "sample_fails": int(y[idx].sum()), "seed": sample_seed(cell), "bb": F.n_bb, "sides": F.n_side,
           "kinds": kind_counts(F.X, y), "features": list(FEATURES), "stats": st, "npz_sha256": sha256(npz_p),
           "geo_s": F.geo_s, "feat_s": F.wall_s, "wall_s": round(time.perf_counter() - t0, 1),
           "numpy": np.__version__}
    A.write_new(js_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("kinds", "stats", "features", "inputs")}, sort_keys=True))
    return 0


def load_pairs(cell, root=None):
    """(X, y) of a dev cell's sample, its npz checked against n4.pairs.json."""
    d = os.path.join(root or N4, cell)
    pj = A.load(os.path.join(d, "n4.pairs.json"))
    p = os.path.join(d, "n4.pairs.npz")
    if sha256(p) != pj["npz_sha256"]:
        sys.exit("%s changed since pairs" % p)
    with np.load(p) as z:                         # closed again: Windows keeps an open file from being removed
        return z["X"], z["y"]


def cmd_loco():
    out_p = os.path.join(N4, "loco.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    t0 = time.perf_counter()
    table, models = {}, {}
    prior = prior_table()
    for h in DEV100:
        X, y = load_pairs(h)
        cells = loco_cells(h)
        kp = os.path.join(N4, "loco", "%s.kind.json" % h)
        kt = kind_table(cells)
        if os.path.exists(kp):
            if A.load(kp) != json.loads(json.dumps(kt)):
                sys.exit("%s is not the fold's kind table" % kp)
        else:
            A.write_new(kp, kt)
        row = {"kind": metrics(q_rows(X, kt["q"]), y), "prior": metrics(q_rows(X, prior), y)}
        models[h] = {}
        for g in GRID:
            m = Model(os.path.join(N4, "loco", "%s.l%d.json" % (h, g)))
            if m.meta["cells"] != cells or m.meta["leaves"] != g:
                sys.exit("%s was not trained on the fold of %s with %d leaves" % (m.path, h, g))
            row["l%d" % g] = metrics(m.proba(X), y)
            models[h]["l%d" % g] = {"id": m.id, "sha256": m.sha256, "trees": len(m.trees)}
        table[h] = row
    mean = {k: sum(table[h][k]["logloss"] for h in DEV100) / len(DEV100) for k in ["l%d" % g for g in GRID] + ["kind", "prior"]}
    grid = 63 if mean["l63"] < mean["l15"] else 15          # a tie is 15 (order §3.3)
    out = {"cells": list(DEV100), "table": table, "mean": mean, "grid": grid, "models": models,
           "below_kind": sum(table[h]["l%d" % grid]["logloss"] < table[h]["kind"]["logloss"] for h in DEV100),
           "wall_s": round(time.perf_counter() - t0, 1)}
    A.write_new(out_p, out)
    print(json.dumps({k: out[k] for k in ("mean", "grid", "below_kind", "wall_s")}, sort_keys=True))
    return 0


# -- the arms ----------------------------------------------------------------------------------------------------------
class KnownL(N3.KnownG):
    """N-3's KnownG (the verdict on) and one more datum: the q of every pair of U, fixed before the first make (qtab
    {c * n + e: q}); qtab None: N-2's prior for every pair without a verdict (N-3's OM-G)."""

    def __init__(self, cell, meta, qtab):
        super().__init__(cell, meta, True)
        self.qtab, self.nn = qtab, cell.n
        self.outside = self.looked = 0


def q_learn(k, c, e):
    """The verdict where the generator knows it, else the pair's q in the table (N-2's prior outside U, counted)."""
    v = k.geo.verdict(c, e)
    if v is not None:
        return v
    if k.qtab is None:
        return q_prior(k, c, e)
    q = k.qtab.get(c * k.nn + e)
    if q is None:
        k.outside += 1
        return q_prior(k, c, e)
    k.looked += 1
    return q


@contextlib.contextmanager
def learned():
    """Inside the block N-2's generators read q_learn for their prior (n2_gen looks q_of up when it calls it)."""
    old = G.q_of
    G.q_of = q_learn
    try:
        yield
    finally:
        G.q_of = old


def run_arm(cell, meta, L, qtab):
    k = KnownL(cell, meta, qtab)
    t0 = time.perf_counter()
    with learned():
        order, path = G.gen_om(k, L, **G.OM_ARGS)
    return {"order": order, "made": len(k.order), "digest": G.digest(order), "path": path,
            "wall_s": round(time.perf_counter() - t0, 1), "asked": dict(sorted(k.geo.asked.items())),
            "pairs": dict(sorted(Counter(N3.vname(v) for v in k.geo.cache.values()).items())),
            "kinds": {NAME[kk]: n for kk, n in sorted(Counter(cell.K[x] for x in order).items())},
            "outside": k.outside, "looked": k.looked}


def committed(paths):
    """The paths are tracked and the tree and the index hold them as HEAD does."""
    rels = [rel(p) for p in paths]
    if any(r.startswith("../") or os.path.isabs(r) for r in rels):
        return False
    for r in rels:
        if subprocess.run(["git", "-C", REPO, "ls-files", "--error-unmatch", r], capture_output=True).returncode:
            return False
    st = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--"] + rels, capture_output=True, text=True)
    return st.returncode == 0 and not st.stdout.strip()


def frozen_files():
    return {k: os.path.join(FROZEN, k + ".json") for k in ("model", "kind", "freeze", "goff")}


def frozen_ok():
    """Why the frozen files may not be used (an empty list when they may)."""
    fz = frozen_files()
    why = [k + ".json missing" for k, p in fz.items() if not os.path.exists(p)]
    if why:
        return why
    f = A.load(fz["freeze"])
    if sha256(fz["model"]) != f["model_sha256"] or sha256(fz["kind"]) != f["kind_sha256"]:
        why.append("freeze.json's sha256 is not the files'")
    g = A.load(fz["goff"])
    if not g.get("pass"):
        why.append("G-off did not pass")
    if not committed(list(fz.values())):
        why.append("rl/data/n4 is not committed as in the tree")
    return why


def sources(cell):
    """(model file, kind file) an arm of cell reads: a dev 100-run cell its fold's (LOCO, the grid loco.json chose), a fresh
    cell the frozen ones (only when frozen_ok)."""
    if cell in DEV100:
        grid = A.load(os.path.join(N4, "loco.json"))["grid"]
        return (os.path.join(N4, "loco", "%s.l%d.json" % (cell, grid)), os.path.join(N4, "loco", "%s.kind.json" % cell))
    if cell in FRESH:
        why = frozen_ok()
        if why:
            sys.exit("the frozen model may not be used: %s" % "; ".join(why))
        return os.path.join(FROZEN, "model.json"), os.path.join(FROZEN, "kind.json")
    sys.exit("%s is neither a dev 100-run cell nor a fresh one" % cell)


def tables(c, meta, model, kind):
    """The features of U and each arm's q table {c * n + e: q}, and their statistics."""
    F = Feat(c, meta)
    key = F.keys(c.n).tolist()
    t0 = time.perf_counter()
    q = {"OM-L": model.proba(F.X), "OM-K": q_rows(F.X, kind["q"]), "OM-A": q_rule(F.X)}
    pred_s = round(time.perf_counter() - t0, 1)
    tau = G.OM_ARGS["tau"]
    st = {a: {"mean": round(float(v.mean()), 6) if len(v) else None,
              "ge_tau": round(float((v >= tau).mean()), 6) if len(v) else None} for a, v in q.items()}
    st["prior"] = {"mean": round(float(q_rows(F.X, prior_table()).mean()), 6) if len(key) else None}
    return F, {a: dict(zip(key, v.tolist())) for a, v in q.items()}, st, pred_s


def model_cells_ok(cell, model, kind):
    bad = {cell, twin(cell)} - {None}
    if bad & set(model.meta["cells"]) or bad & set(kind["cells"]):
        sys.exit("%s or its twin is a training cell of %s or of the kind table" % (cell, model.path))


def cmd_make(cell):
    out_p = os.path.join(N4, cell, "n4.make.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    t0 = time.perf_counter()
    mp, kp = sources(cell)
    c = G.Cell(cell)
    meta = N3.Meta(c)
    model, kind = Model(mp), A.load(kp)
    model_cells_ok(cell, model, kind)
    b = c.tgen["b_star"]
    L = 8 * b
    F, qt, qst, pred_s = tables(c, meta, model, kind)
    arms = {}
    for a in ARMS:
        arms[a] = run_arm(c, meta, L, qt.pop(a))
        arms[a]["q"] = qst[a]
    out = {"cell": cell, "runs": len(c.runs), "base": len(c.base_ids), "new": len(c.X), "b_star": b, "L": L,
           "inputs": inputs(c, meta, {"model": mp, "kind": kp}), "arms": arms, "q_prior": qst["prior"],
           "model": {"id": model.id, "sha256": model.sha256, "cells": model.meta["cells"], "leaves": model.meta["leaves"],
                     "trees": len(model.trees), "file": rel(mp)},
           "kind": {"sha256": sha256(kp), "cells": kind["cells"], "file": rel(kp)},
           "U": len(F.c), "bb": F.n_bb, "sides": F.n_side, "geo_s": F.geo_s, "feat_s": F.wall_s, "pred_s": pred_s,
           "outside": sum(v["outside"] for v in arms.values()), "args": {"OM": G.OM_ARGS, "A_mm": A_MM},
           "wall_s": round(time.perf_counter() - t0, 1)}
    os.makedirs(os.path.join(N4, cell), exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps({"cell": cell, "b_star": b, "L": L, "U": out["U"], "outside": out["outside"], "model": model.id,
                      "made": {a: v["made"] for a, v in arms.items()}, "kinds": {a: v["kinds"] for a, v in arms.items()},
                      "wall_s": {a: v["wall_s"] for a, v in arms.items()}, "feat_s": F.wall_s}, sort_keys=True))
    return 1 if out["outside"] else 0


def load_make(cell, c, meta):
    mk = A.load(os.path.join(N4, cell, "n4.make.%s.json" % PTAG))
    mp, kp = sources(cell)
    if mk["inputs"] != inputs(c, meta, {"model": mp, "kind": kp}):
        sys.exit("the inputs of %s changed since make" % cell)
    return mk, mp, kp


def cmd_repeat(cell):
    out_p = os.path.join(N4, cell, "n4.repeat.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = N3.Meta(c)
    mk, mp, kp = load_make(cell, c, meta)
    n3 = A.load(os.path.join(N3.N3, cell, "n3.make.%s.json" % PTAG))
    if n3["inputs"] != N3.inputs(c, meta) or n3["L"] != mk["L"]:
        sys.exit("N-3's make of %s was made from other inputs" % cell)
    model, kind = Model(mp), A.load(kp)
    _, qt, _, _ = tables(c, meta, model, kind)
    got = {a: run_arm(c, meta, mk["L"], qt.pop(a)) for a in ARMS}
    off = run_arm(c, meta, mk["L"], None)
    out = {"cell": cell, "L": mk["L"], "same": {a: got[a]["digest"] == mk["arms"][a]["digest"] for a in ARMS},
           "off_is_n3": off["digest"] == n3["gens"]["OM-G"]["digest"], "digest": {a: got[a]["digest"] for a in ARMS},
           "digest_off": off["digest"], "outside": {a: got[a]["outside"] for a in ARMS},
           "wall_s": {a: got[a]["wall_s"] for a in ARMS}, "wall_off_s": off["wall_s"]}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if all(out["same"].values()) and out["off_is_n3"] and not any(out["outside"].values()) else 1


def cmd_read(cell, tl, workers, seed):
    out_p = os.path.join(N4, cell, "n4.read.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = N3.Meta(c)
    mk, _, _ = load_make(cell, c, meta)
    budgets = G.budgets_of(mk["b_star"])
    rows = G.new_rows(c)
    t0 = time.perf_counter()
    arms = {}
    for a in ARMS:
        order = mk["arms"][a]["order"]
        at = {}
        for name, b in budgets.items():
            keep = c.base_ids + order[:b]
            s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], tl, workers, seed)
            at[name] = {"budget": len(keep) - len(c.base_ids), "routed": len(s), "status": info["status"],
                        "bound": info["bound"], "legalized": info["legalized"], "wall": info["wall"],
                        "uses": {NAME[kk]: n for kk, n in sorted(Counter(c.K[x] for x in s if c.K[x]).items())},
                        "sol": sorted(s)}
        arms[a] = {"at": at, "cost": G.costs(c, order, budgets, rows)}
    all_known = c.tgen["all_known"]
    out = {"cell": cell, "runs": len(c.runs), "B": c.tgen["B"], "all_known": all_known, "b_star": mk["b_star"],
           "arms": arms, "inputs": mk["inputs"],
           "above_all": sorted("%s@%s" % (a, x) for a in arms for x in budgets if arms[a]["at"][x]["routed"] > all_known),
           "legalized": sum(v["legalized"] for a in arms for v in arms[a]["at"].values()),
           "unproved": sum(v["status"] != "OPTIMAL" for a in arms for v in arms[a]["at"].values()),
           "wall_s": round(time.perf_counter() - t0, 1), "tl": tl, "workers": workers, "seed": seed}
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("arms", "inputs")} |
                     {"at2": {a: arms[a]["at"]["2b*"]["routed"] for a in arms}}, sort_keys=True))
    return 0


# -- the gates ---------------------------------------------------------------------------------------------------------
def cell_row(cell, arms=True):
    r = {"cell": cell, "tg": A.load(os.path.join(A.N1, cell, "n1.tgen.%s.json" % PTAG)),
         "r2": A.load(os.path.join(G.N2, cell, "n2.read.%s.json" % PTAG)),
         "r3": A.load(os.path.join(N3.N3, cell, "n3.read.%s.json" % PTAG)),
         "l3z": A.load(os.path.join(A.N1, cell, "n1.ceil.%s.json" % PTAG))["arms"]["L3Z"]["routed"]}
    if arms:
        r["r4"] = A.load(os.path.join(N4, cell, "n4.read.%s.json" % PTAG))
    r["runs"], r["all"] = r["tg"]["runs"], r["tg"]["all_known"]
    return r


def got(r, g, b):
    """(routed, status, bound) of generator or arm g's reading at budget b in a cell's outputs (a rule has no bound)."""
    if g in A.RULES:
        x = r["tg"]["rules"][g]["at"][b]
        return x["routed"], x["status"], None
    x = (r["r2"]["gens"] if g in G.GENS else r["r3"]["gens"] if g in N3.GENS else r["r4"]["arms"])[g]["at"][b]
    return x["routed"], x["status"], x["bound"]


def optimistic(r, g, b):
    """A reading as found when proved, else min(its bound, ALL*) (ALL* for a rule's, which has no bound)."""
    v, st, bound = got(r, g, b)
    if st == "OPTIMAL":
        return v
    return max(v, r["all"] if bound is None else min(int(math.floor(bound + 1e-6)), r["all"]))


def gate_of(xs, runs):
    s, lo = sum(xs) / sum(runs), A.lower(xs, runs)
    return {"sum": sum(xs), "frac": round(s, 6), "lower": round(lo, 6), "pass": s >= G_MIN and lo > 0,
            "need": int(math.ceil(G_MIN * sum(runs) - 1e-9))}


def gate(cells):
    if len({A.scale_of(x) for x in cells}) != 1:
        sys.exit("one scale per gate")
    rows = [cell_row(x) for x in cells]
    runs = [r["runs"] for r in rows]
    out = {"cells": list(cells), "runs": sum(runs), "B": sum(r["tg"]["B"] for r in rows),
           "ALL*": sum(r["all"] for r in rows), "b_star": sum(r["tg"]["b_star"] for r in rows),
           "L3Z*": sum(r["l3z"] for r in rows), "at": {}, "cell": {}}
    for b in A.BUDGETS:
        best = [max(got(r, g, b)[0] for g in TEN) for r in rows]
        at = {g: sum(got(r, g, b)[0] for r in rows) for g in TEN + ARMS}
        at["best10"] = sum(best)
        at["best11"] = sum(max(x, got(r, "OM-L", b)[0]) for r, x in zip(rows, best))
        out["at"][b] = at
    b = "2b*"
    d, d2, a, vg = [], [], [], []
    rooms = defaultdict(int)
    unproved_rivals = 0
    for r in rows:
        oml = got(r, "OM-L", b)[0]
        vals = {g: got(r, g, b)[0] for g in TEN}
        best = max(vals.values())
        best2 = max(optimistic(r, g, b) for g in TEN)
        unproved_rivals += sum(got(r, g, b)[1] != "OPTIMAL" for g in TEN)
        d.append(oml - best)
        d2.append(oml - best2)
        a.append(oml - max(got(r, "OM-K", b)[0], got(r, "OM-A", b)[0]))
        vg.append(oml - vals["OM-G"])
        b11 = max(best, oml)
        for tag, x in (("10", best), ("11", b11)):
            rooms["room " + tag] += r["all"] - x
            rooms["room P " + tag] += r["all"] - max(x, r["l3z"])
            rooms["room noP " + tag] += max(0, r["l3z"] - x)
        out["cell"][r["cell"]] = {"runs": r["runs"], "ALL*": r["all"], "L3Z": r["l3z"], "B": r["tg"]["B"],
                                  "b_star": r["tg"]["b_star"], "best10": best,
                                  "by": [g for g in TEN if vals[g] == best], "best10_opt": best2,
                                  "arms": {x: got(r, x, b)[0] for x in ARMS}, "OM-G": vals["OM-G"],
                                  "d": d[-1], "d2": d2[-1], "a": a[-1]}
    out["G"] = gate_of(d, runs)
    out["G2"] = gate_of(d2, runs) if unproved_rivals else None
    out["pass"] = out["G"]["pass"] and (out["G2"] is None or out["G2"]["pass"])
    lo = A.lower(a, runs)
    out["attribution"] = {"sum": sum(a), "lower": round(lo, 6), "positive": lo > 0}
    out["vs_OM-G"] = {"sum": sum(vg), "lower": round(A.lower(vg, runs), 6)}
    out["split"] = dict(rooms)
    out["split"].update({"closed": rooms["room 10"] - rooms["room 11"],
                         "closed P": rooms["room P 10"] - rooms["room P 11"],
                         "closed noP": rooms["room noP 10"] - rooms["room noP 11"]})
    out["cost_2b*"] = {x: {k: round(sum(r["r4"]["arms"][x]["cost"]["2b*"][k] for r in rows), 1)
                           for k in ("pool_s", "rows", "row_s")} for x in ARMS}
    out["above_all"] = sum(len(r["r4"]["above_all"]) for r in rows)
    out["legalized"] = sum(r["r4"]["legalized"] for r in rows)
    out["unproved"] = {"arms": sum(r["r4"]["unproved"] for r in rows), "rivals@2b*": unproved_rivals}
    return out


def cmd_gate(cells):
    print(json.dumps(gate(cells), sort_keys=True))
    return 0


def g_n4p(cells):
    """N-3's G-N4p of the cells recounted from their files (the room above L3Z at 2 b* left by the best of the ten), and the
    second gate on min(bound, ALL*) for the unproved readings when there are any."""
    rows = [cell_row(x, arms=False) for x in cells]
    runs = [r["runs"] for r in rows]
    b = "2b*"
    found = [r["all"] - max(max(got(r, g, b)[0] for g in TEN), r["l3z"]) for r in rows]
    opt = [r["all"] - max(max(optimistic(r, g, b) for g in TEN), r["l3z"]) for r in rows]
    unproved = sum(got(r, g, b)[1] != "OPTIMAL" for r in rows for g in TEN)

    def one(xs):
        s, lo = sum(xs) / sum(runs), A.lower(xs, runs)
        return {"room": sum(xs), "frac": round(s, 4), "lower": round(lo, 4), "pass": s >= N3.G_N4_MIN and lo > 0}
    first = one(found)
    second = one(opt) if unproved else None
    return {"first": first, "second": second, "unproved@2b*": unproved,
            "pass": first["pass"] and (second is None or second["pass"])}


def g_geo(cells):
    cks = [A.load(os.path.join(N3.N3, x, "n3.check.%s.json" % PTAG)) for x in cells]
    fr, wr, uk = (sum(k[f] for k in cks) for f in ("fail_rows", "wrong", "unknown_fail"))
    return {"fail_rows": fr, "wrong": wr, "unknown_fail": uk,
            "pass": fr > 0 and wr <= N3.GEO_WRONG_MAX * fr and uk <= N3.GEO_UNKNOWN_MAX * fr
            and all(k["moved"]["off"] == 0 for k in cks)}


def cmd_goff():
    fz = frozen_files()
    for p in fz.values():
        if os.path.exists(p):
            sys.exit("exists: %s" % p)
    final = os.path.join(N4, "final", "model.json")
    model = Model(final)
    if model.meta["cells"] != list(DEV25):
        sys.exit("%s was not trained on the 25 dev cells" % final)
    lo = A.load(os.path.join(N4, "loco.json"))
    if model.meta["leaves"] != lo["grid"]:
        sys.exit("%s is not of the grid loco chose" % final)
    out = gate(DEV100)
    off = {x: v["best10"] for x, v in out["cell"].items() if v["best10"] != DEV_BEST10[x]}
    if off:
        sys.exit("best10 of the dev cells is not the order's: %s" % off)
    out["model_ids"] = {x: A.load(os.path.join(N4, x, "n4.make.%s.json" % PTAG))["model"]["id"] for x in DEV100}
    kt = kind_table(DEV25)
    os.makedirs(FROZEN, exist_ok=True)
    A.write_new(fz["goff"], out)
    shutil.copyfile(final, fz["model"])
    A.write_new(fz["kind"], kt)
    pj = {x: A.load(os.path.join(N4, x, "n4.pairs.json")) for x in DEV25}
    A.write_new(fz["freeze"], {
        "model_sha256": sha256(fz["model"]), "model_id": model.id, "kind_sha256": sha256(fz["kind"]),
        "grid": lo["grid"], "loco_mean": lo["mean"], "loco_below_kind": lo["below_kind"], "loco_table": lo["table"],
        "cells": list(DEV25), "rows": model.meta["rows"], "fails": model.meta["fails"], "trees": len(model.trees),
        "params": model.meta["params"],
        "sample": {x: {"U": v["U"], "sampled": v["sampled"], "seed": v["seed"]} for x, v in pj.items()},
        "sklearn": model.meta["sklearn"], "numpy": model.meta["numpy"], "threads": model.meta["threads"],
        "goff_pass": out["pass"]})
    print(json.dumps({"pass": out["pass"], "G": out["G"], "G2": out["G2"], "attribution": out["attribution"],
                      "vs_OM-G": out["vs_OM-G"], "model": model.id}, sort_keys=True))
    return 0


def cmd_ready(gate_p):
    why = []
    g3 = A.load(gate_p)
    sc = g3["scales"].get("100", {})
    if sc.get("cells") != list(FRESH):
        why.append("gate.n3.json is not of the fresh cells")
    mine = g_n4p(FRESH)
    if any(mine["first"][k] != sc.get("G-N4p", {}).get(k) for k in ("room", "frac", "lower", "pass")):
        why.append("G-N4p recounted is not gate.n3.json's")
    if not mine["pass"]:
        why.append("G-N4p fails")
    geo = g_geo(FRESH)
    if not (geo["pass"] and sc.get("G-geo", {}).get("pass")):
        why.append("G-geo fails")
    why += frozen_ok()
    print(json.dumps({"ready": not why, "why": why, "G-N4p": mine, "G-geo": geo}, sort_keys=True))
    return 0 if not why else 1


# -- the kernel ----------------------------------------------------------------------------------------------------
def order_of(c, cell, g):
    """The order generator g made in a cell: a rule's again (its path must be N-1's), else its make's."""
    if g in A.RULES:
        if g == G.REF:
            return A.load(os.path.join(G.N2, cell, "n2.make.%s.json" % PTAG))["gens"][g]["order"]
        wide = frozenset(x for x in c.X if c.K[x] & A.W)
        path, order = A.run_rule(g, c.union, c.ufail, c.base_ids, c.extras_of, G.T4_DET, G.T4_ROUNDS, G.SEED, c.adj,
                                 c.parent, wide)
        if path != c.tgen["rules"][g]["path"]:
            sys.exit("%s of %s does not repeat N-1's path" % (g, cell))
        return order
    if g in G.GENS:
        return A.load(os.path.join(G.N2, cell, "n2.make.%s.json" % PTAG))["gens"][g]["order"]
    return A.load(os.path.join(N3.N3, cell, "n3.make.%s.json" % PTAG))["gens"][g]["order"]


def cmd_verify(cell):
    import assign_sparse
    import m0b_run
    import ship_run
    out_p = os.path.join(N4, cell, "n4.verify.%s.json" % PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    c = G.Cell(cell)
    meta = N3.Meta(c)
    mk, _, _ = load_make(cell, c, meta)
    r = cell_row(cell)
    b = "2b*"
    best = max(got(r, g, b)[0] for g in TEN)
    g_best = next(g for g in TEN if got(r, g, b)[0] == best)
    order = order_of(c, cell, g_best)
    keep = c.base_ids + order[:c.tgen["b_star"] * 2]
    s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], 600.0, 8, 1)
    oml = r["r4"]["arms"]["OM-L"]["at"][b]["sol"]
    inst = assign_sparse.SparseInstance(c.union, c.ufail)
    res = {"methods": {"oml": {"sol": oml}, "best": {"sol": s}}, "bk": {"method": "oml"}, "b_star": {"method": "best"}}
    was = ship_run.SHIP
    ship_run.SHIP = A.N1
    try:
        v = m0b_run.verify(cell, c.files["pool"], c.union, inst, res, 0, 1)
    finally:
        ship_run.SHIP = was
    v.update({"cell": cell, "names": ["OM-L", g_best], "routed": [len(oml), len(s)], "best10": best,
              "best_again": len(s), "best_status": info["status"], "make_digest": mk["arms"]["OM-L"]["digest"]})
    A.write_new(out_p, v)
    print(json.dumps({x: y for x, y in v.items() if x != "files"}, sort_keys=True))
    return 0 if all(v["kernel_clean"]) and not v["disagreements"] else 1


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    one = {"pairs": cmd_pairs, "make": cmd_make, "repeat": cmd_repeat, "ready": cmd_ready, "verify": cmd_verify}
    if cmd in one and len(rest) == 1:
        return one[cmd](rest[0])
    if cmd in ("loco", "goff") and not rest:
        return {"loco": cmd_loco, "goff": cmd_goff}[cmd]()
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
