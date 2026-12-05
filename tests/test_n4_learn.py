"""Tests of scripts/n4_learn.py and scripts/n4_train.py (docs/orders/n4-learn-order.md): the coarse paths and their geometry
(N-3's segment distance element by element, N-3's pieces at a 1 mm sagitta, the first least piece pair, the capsule gap,
the samples near the other path), the features of U on hand-made cells whose numbers are known (a candidate moved from its
parent: a slot to the right of travel, a layer up), U as what the optimistic master and exp_block ask, the information model
(nothing of a candidate an arm never made changes its order), the model file (numpy's inference is sklearn's
predict_proba bit for bit; n4_learn imports no sklearn), the sample, the folds, make, repeat (q off is N-3's OM-G), read,
the gates G-off and G-N5 and their second gate, the freeze and ready. No kernel; toy cells in a temporary directory.
Standard library, numpy, ortools, scipy and sklearn (here and in n4_train only).
  python tests/test_n4_learn.py"""
import contextlib
import copy
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N4_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(1, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "tests"))
import n4_learn as L  # noqa: E402
sys.path.insert(0, SCRIPTS)        # n2_gen and n3_geo, which n4_learn imports, put scripts/ first; n4_train is SCRIPTS'
import n4_train as TR  # noqa: E402
import n3_geo as N  # noqa: E402
import n2_gen as G  # noqa: E402
import n1_arms as A  # noqa: E402
import test_n2_gen as T2  # noqa: E402
import test_n3_geo as T3  # noqa: E402

quiet = T2.quiet
line = T3.line
WORKERS = 2          # CP-SAT's workers in the toys: two threads while the fresh cells build (order §3.11)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")


@contextlib.contextmanager
def swapped(obj, **kw):
    was = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(obj, k, v)


# -- the geometry ------------------------------------------------------------------------------------------------------
def rand_segs(rnd, n, lo=-300.0, hi=300.0):
    p = np.array([[rnd.uniform(lo, hi) for _ in range(3)] for _ in range(n)])
    q = p + np.array([[rnd.uniform(-200, 200) for _ in range(3)] for _ in range(n)])
    for i in range(n):                    # some of no length, some parallel or on one line with the one before
        u = rnd.random()
        if u < 0.1:
            q[i] = p[i]
        elif u < 0.2 and i:
            q[i] = p[i] + (q[i - 1] - p[i - 1]) * rnd.choice((1.0, -2.0, 0.5))
        elif u < 0.25 and i:
            p[i], q[i] = p[i - 1] + (q[i - 1] - p[i - 1]) * 1.5, q[i - 1] + (q[i - 1] - p[i - 1]) * 3.0
    return p, q


def rand_path(rnd, x0=0.0, n=4, arcs=True):
    """A connected path of n segments, lines and (when arcs) arcs about a normal perpendicular to their start."""
    out, a = [], np.array([x0, 0.0, 0.0]) + np.array([rnd.uniform(-50, 50) for _ in range(3)])
    for _ in range(n):
        if arcs and rnd.random() < 0.4:
            u = T3.unit([rnd.uniform(-1, 1) for _ in range(3)]) * rnd.uniform(30, 400)
            m = np.cross(u, np.array([rnd.uniform(-1, 1) for _ in range(3)]))
            c = a - u
            s = T3.arc(c, u, m, rnd.uniform(0.05, 2.0))
        else:
            s = line(a, a + np.array([rnd.uniform(-400, 400) for _ in range(3)]))
        out.append(s)
        a = np.array(s["b"])
    return out


def first_min(D):
    """The first (row-major) index pair of the least value of D."""
    best, at = math.inf, None
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            if D[i, j] < best:
                best, at = D[i, j], (i, j)
    return at


def pair_table(X, Y):
    """Every piece pair's (d, s, t) one at a time with L.seg_pair."""
    m, n = len(X.p), len(Y.p)
    D, S, T = np.zeros((m, n)), np.zeros((m, n)), np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            d, s, t = L.seg_pair(X.p[i], X.q[i], Y.p[j], Y.q[j])
            D[i, j], S[i, j], T[i, j] = float(d), float(s), float(t)
    return D, S, T


def brute_near(X, Y, h):
    n = 0
    for k in range(len(X.sp)):
        best = min(float(L.seg_pair(X.sp[k], X.sp[k], Y.p[j], Y.q[j])[0]) for j in range(len(Y.p)))
        n += best <= h
    return n


class Geometry(unittest.TestCase):
    def test_the_segment_distance_is_n3s_bit_for_bit_with_its_closest_points(self):
        rnd = random.Random(3)
        for _ in range(20):
            p1, q1 = rand_segs(rnd, 9)
            p2, q2 = rand_segs(rnd, 7)
            want = N.seg_dist(p1, q1, p2, q2)
            d, s, t = L.seg_pair(p1[:, None, :], q1[:, None, :], p2[None, :, :], q2[None, :, :])
            self.assertTrue(np.array_equal(d, want))
            self.assertTrue(((s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)).all())
            x = p1[:, None, :] + (q1 - p1)[:, None, :] * s[..., None]
            y = p2[None, :, :] + (q2 - p2)[None, :, :] * t[..., None]
            self.assertLess(float(np.abs(np.sqrt(((x - y) ** 2).sum(-1)) - d).max()), 1e-9)
            for i in range(9):                          # one pair at a time is the same as all at once
                for j in range(7):
                    self.assertEqual(float(L.seg_pair(p1[i], q1[i], p2[j], q2[j])[0]), float(want[i, j]))

    def test_a_coarse_path_is_n3s_pieces_at_a_1_mm_sagitta_a_line_whole(self):
        rnd = random.Random(5)
        segs = rand_path(rnd, n=12)
        self.assertTrue(any(s["kind"] == "arc" for s in segs) and any(s["kind"] == "line" for s in segs))
        p, q, sg = L.coarse(segs)
        with swapped(N, SAG_MM=1.0):
            want = [N.pieces(s) for s in segs]
        self.assertTrue(np.array_equal(p, np.concatenate([w[0] for w in want])))
        self.assertTrue(np.array_equal(q, np.concatenate([w[1] for w in want])))
        self.assertTrue(np.array_equal(sg, np.concatenate([np.full(len(w[0]), w[2]) for w in want])))
        self.assertEqual(set(sg.tolist()), {0.0, 1.0})
        self.assertGreater(len(p), len(segs) + 3)
        with swapped(N, SAG_MM=0.01):
            self.assertGreater(sum(len(N.pieces(s)[0]) for s in segs), len(p))

    def test_a_path_has_unit_tangents_left_normals_and_a_sample_every_25_mm_at_the_middles(self):
        P = L.Path([line((0, -1000, 0), (0, 0, 0)), line((0, 0, 0), (0, 1000, 0)), line((0, 1000, 0), (0, 1000, 37)),
                    line((0, 1000, 37), (0, 1000, 37))])
        self.assertEqual(P.L, 2037.0)
        self.assertEqual(P.ns, 82)
        self.assertAlmostEqual(P.step, 2037.0 / 82)
        self.assertEqual(P.t.tolist(), [[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
        self.assertEqual(P.nl.tolist(), [[-1, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0]])     # left of +y is -x
        self.assertTrue(np.allclose(L.Path([line((0, 0, 0), (-3, 4, 0))]).nl, [[-0.8, -0.6, 0.0]], rtol=0, atol=1e-15))
        self.assertAlmostEqual(float(P.sp[0][1]), -1000 + 0.5 * P.step)
        self.assertEqual(P.si.tolist(), [0] * 40 + [1] * 41 + [2])          # sample 80 at 1999.7 mm, 81 at 2024.6 mm
        self.assertLess(float(np.abs(np.diff(P.sp[:80, 1]) - P.step).max()), 1e-9)
        self.assertEqual(P.cum.tolist(), [0.0, 1000.0, 2000.0, 2037.0, 2037.0])

    def test_the_closest_pair_is_the_first_least_one_and_the_boxes_lose_none(self):
        rnd = random.Random(7)
        n_tie = 0
        for k in range(30):
            X, Y = L.Path(rand_path(rnd, n=5)), L.Path(rand_path(rnd, x0=rnd.uniform(0, 300), n=4))
            if k % 3 == 0:                            # ties at 0: Y holds X's last piece twice
                Y = L.Path([line(X.p[-1], X.q[-1]), line(X.p[-1], X.q[-1])] + rand_path(rnd, n=2, arcs=False))
            for A_, B_ in ((X, Y), (Y, X)):
                D, S, T = pair_table(A_, B_)
                i, j = first_min(D)
                got = L.orient(A_, B_, L.box_gaps(A_, B_))
                self.assertEqual(got, (i, S[i, j], j, T[i, j], D[i, j]))
                n_tie += int((D == D[i, j]).sum() > 1)
                self.assertEqual(L.cap_gap(A_, B_, L.box_gaps(A_, B_), got),
                                 float((D - A_.sag[:, None] - B_.sag[None, :]).min()))
                for h in (5.0, 60.0, 150.0, 400.0):
                    self.assertEqual(L.near_count(A_, B_, L.box_gaps(A_, B_), h), brute_near(A_, B_, h))
        self.assertGreaterEqual(n_tie, 10)
        bt = L.box_gaps(X, Y).T                          # the other way round takes the transposed boxes
        self.assertTrue(np.array_equal(bt, L.box_gaps(Y, X)))


# -- hand-made cells ---------------------------------------------------------------------------------------------------
def shifted(segs, v):
    out = []
    for s in segs:
        t = copy.deepcopy(s)
        t["a"] = [a + b for a, b in zip(s["a"], v)]
        t["b"] = [a + b for a, b in zip(s["b"], v)]
        if s["kind"] == "arc":
            t["arc_center"] = [a + b for a, b in zip(s["arc_center"], v)]
        out.append(t)
    return out


def right_of(segs):
    """The unit right of travel of a path straight in plan (minus Path's left normal), one for all its pieces that are not
    vertical."""
    out = None
    for s in segs:
        d = np.array(s["b"], float) - np.array(s["a"], float)
        hz = math.hypot(d[0], d[1])
        if hz < 1e-9:
            continue
        r = np.array([d[1] / hz, -d[0] / hz, 0.0])
        if out is None:
            out = r
        elif float(np.abs(r - out).max()) > 1e-12:
            raise ValueError("a path that turns in plan")
    return out


def made_cell(runs, paths, slots, groups=None, group_rows=()):
    """(base, union, fails, runs, groups, move) of runs whose candidates are exact moves of their parents: run r's
    candidates at (seq, slot, layer) in slots[r] on the path paths[r][seq]. A cable's path is moved whole, slot x 40 mm to
    the right of travel (the path is straight in plan) and layer x 30 mm up; a pipe's (slot 0) has its inner vertices moved
    layer x (od + 10) mm up, its ports kept (N-3's Meta.moved). move[id]: the candidate's move from its parent (a pipe's at
    its inner pieces). The rows are the truth of the paths, C-SEP for the failing rows of the run pairs in group_rows."""
    cands, off = [], {}
    for r, ru in enumerate(runs):
        for seq, slot, layer in slots[r]:
            segs = paths[r][seq]
            c = T2.c_(len(cands), r, seq, slot, layer, S=100.0 + len(cands))
            if ru["pipe"]:
                if slot:
                    raise ValueError("a pipe's slot is 0")
                v = np.array([0.0, 0.0, layer * (ru["od"] + 10.0)])
                c["segs"] = [dict(s, a=list(s["a"]), b=list(s["b"])) for s in segs]
                for i, s in enumerate(c["segs"]):
                    if i > 0:
                        s["a"][2] += v[2]
                    if i < len(segs) - 1:
                        s["b"][2] += v[2]
            else:
                v = 40.0 * slot * right_of(segs) + np.array([0.0, 0.0, 30.0 * layer])
                c["segs"] = shifted(segs, v)
            cands.append(c)
            off[(r, seq, slot, layer)] = (c["id"], v)
    move = {}
    for (r, seq, slot, layer), (i, v) in off.items():
        par = off.get((r, seq, max(-2, min(2, slot)), 0))
        move[i] = None if par is None else v - par[1]
    fails = {}
    for a, b in itertools.combinations(cands, 2):
        ra, rb = a["pair"], b["pair"]
        if ra == rb:
            continue
        w = T3.truth(a["segs"], 0.5 * runs[ra]["od"], runs[ra]["sys"], b["segs"], 0.5 * runs[rb]["od"], runs[rb]["sys"])
        if w and {ra, rb} in [set(x) for x in group_rows]:
            w = "C-SEP"
        if w:
            fails[(a["id"], b["id"])] = fails[(b["id"], a["id"])] = w
    base, union = T3.union_of(runs, cands)
    return base, union, fails, runs, groups or {}, move


def crossing():
    """Cable 0 (lv_power, od 20) along +y at x 0 in two pieces, B at slots 0 and 2 (x +80: the right of +y is +x), its
    children Z (slot 0, layer +1), W (slot 3) and WZ (slot 3, layer -1); cable 1 (lv_signal, od 12) along +x at z 10, B at
    slot 0, children Z at layers -1 and +1. Ids 0-4 and 5-7."""
    runs = [T3.cable("lv_power", 20.0), T3.cable("lv_signal", 12.0)]
    p0 = [line((0, -1000, 0), (0, 0, 0)), line((0, 0, 0), (0, 1000, 0))]
    p1 = [line((-1000, 0, 10), (1000, 0, 10))]
    return made_cell(runs, [{0: p0}, {0: p1}], [[(0, 0, 0), (0, 2, 0), (0, 0, 1), (0, 3, 0), (0, 3, -1)],
                                                 [(0, 0, 0), (0, 0, -1), (0, 0, 1)]])


def lanes():
    """Five runs whose candidates are exact moves of their parents (made_cell). Cable 0 (lv_power, od 20) along +y at z 0,
    rising to z 150 over its last 300 mm, a second sequence 140 mm to its right; cable 1 (lv_signal, od 12) at z 20 along -y
    drifting 40 mm to +x (its right is about -x); a potable pipe (od 30) and a waste pipe (od 20) whose inner pieces run
    along x at y 200, z -40 and y 240, z 60 (the waste above the potable within reach in plan: C-SEG); cable 4 (lv_power,
    od 12) along +x at y -300, z 5, across cable 0 (one system: C-CLASH) and cable 1 (C-SEG). Every failing pair of B with a
    pipe has its closest points on the pipe's inner piece. Cables 0 and 1 are one redundancy group (C-SEP)."""
    runs = [T3.cable("lv_power", 20.0), T3.cable("lv_signal", 12.0), T3.pipe("water_potable", 30.0),
            T3.pipe("water_waste", 20.0), T3.cable("lv_power", 12.0)]

    def p0(x):
        return [line((x, -800, 0), (x, 0, 0)), line((x, 0, 0), (x, 600, 0)), line((x, 600, 0), (x, 900, 150))]
    paths = [{0: p0(0.0), 1: p0(140.0)},
             {0: [line((50, 900, 20), (90, -700, 20))]},
             {0: [line((-500, -400, -900), (-500, 200, -40)), line((-500, 200, -40), (600, 200, -40)),
                  line((600, 200, -40), (600, -400, -900))]},
             {0: [line((-600, 840, 900), (-600, 240, 60)), line((-600, 240, 60), (500, 240, 60)),
                  line((500, 240, 60), (500, 840, 900))]},
             {0: [line((-400, -300, 5), (400, -300, 5))]}]
    slots = [[(0, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 1), (0, 3, 0), (0, -3, -1), (1, 0, 0), (1, 0, -1)],
             [(0, 0, 0), (0, 2, 0), (0, 3, 0), (0, 0, -1)],
             [(0, 0, 0), (0, 0, 1), (0, 0, -1)],
             [(0, 0, 0), (0, 0, 1), (0, 0, -1)],
             [(0, 0, 0), (0, 2, 0), (0, 3, 0), (0, 0, 1)]]
    return made_cell(runs, paths, slots, {"RED": ["T0", "T1"]}, [(0, 1)])


def two(fn, at):
    """fn with its argument at (CP-SAT's workers) cut to WORKERS."""
    def g(*a):
        a = list(a)
        a[at] = min(a[at], WORKERS)
        return fn(*a)
    return g


class Toy(T3.GeoToy):
    """N-3's GeoToy without N-2's make and read (N-1's ceiling and rules with two workers) and the root of N-4 (N4 in the
    temporary directory); N-3's make when n3."""

    def __init__(self, tmp, made, cell="f9-n25-s0", n3=False, **kw):
        self.n4 = os.path.join(tmp, "n4")
        self.was4 = L.N4
        L.N4 = self.n4
        with swapped(A, cmd_ceil=two(A.cmd_ceil, 4), cmd_tgen=two(A.cmd_tgen, 4)):
            super().__init__(tmp, made[:5], cell=cell, n2=False, **kw)
        if n3:
            quiet(N.cmd_make, cell)

    def close(self):
        super().close()
        L.N4 = self.was4


@contextlib.contextmanager
def toy(made, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        t = Toy(tmp, made, **kw)
        try:
            yield t
        finally:
            t.close()


def cell_meta(t, outputs=True):
    c = G.Cell(t.cell, outputs=outputs)
    return c, N.Meta(c)


def brute_rows(c, meta, move):
    """Every row of U and its 40 numbers again, one pair at a time; a candidate's move is the true one (move)."""
    cands = c.union["cands"]
    kids = defaultdict(list)
    for x in c.X:
        if c.P[x] is not None:
            kids[c.P[x]].append(x)
    paths = {}

    def path(b):
        if b not in paths:
            paths[b] = L.Path(cands[b]["segs"])
        return paths[b]
    bb = sorted({(min(a, b), max(a, b)) for a, b in c.ufail
                 if c.K[a] == 0 and c.K[b] == 0 and c.run_of[a] != c.run_of[b]})
    rows = []
    for a, b in bb:
        why = c.ufail.get((a, b)) or c.ufail.get((b, a))
        X, Y = path(a), path(b)
        ra, rb = c.run_of[a], c.run_of[b]
        need = meta.clearance(meta.sys[ra], meta.sys[rb])
        thr = need - meta.eps
        rad = 0.5 * (meta.od[ra] + meta.od[rb])
        D = pair_table(X, Y)[0]
        gpar = min(200.0, max(-200.0, float((D - X.sag[:, None] - Y.sag[None, :]).min()) - rad - thr))
        h = rad + thr + 50.0
        n_a, n_b = brute_near(X, Y, h), brute_near(Y, X, h)
        for pc, pe, P_, Q_, nc, ne in ((a, b, X, Y, n_a, n_b), (b, a, Y, X, n_b, n_a)):
            if not kids[pc]:
                continue
            D_, S_, T_ = pair_table(P_, Q_)          # c's parent's pieces first, as orient(Y, X, bg.T) reads them
            i, j = first_min(D_)
            x0 = P_.p[i] + S_[i, j] * (P_.q[i] - P_.p[i])
            y0 = Q_.p[j] + T_[i, j] * (Q_.q[j] - Q_.p[j])
            v = y0 - x0
            tc, te = P_.t[i], Q_.t[j]
            hz = math.hypot(tc[0], tc[1])
            nlc = np.array([-tc[1] / hz, tc[0] / hz, 0.0]) if hz > 1e-9 else np.zeros(3)
            sc, se = P_.cum[i] + S_[i, j] * P_.ln[i], Q_.cum[j] + T_[i, j] * Q_.ln[j]
            for x in kids[pc]:
                for e in sorted([pe] + kids[pe]):
                    rx, re_ = c.run_of[x], c.run_of[e]
                    f = dict.fromkeys(L.FEATURES, 0.0)
                    f["kc_" + G.NAME[c.K[x]]] = 1.0
                    f["ke_" + G.NAME[c.K[e]]] = 1.0
                    f["layer_c"], f["layer_e"] = c.layer[x], c.layer[e]
                    f["same_layer"] = float(c.layer[x] == c.layer[e])
                    f["dslot_c"] = cands[x]["slot"] - cands[c.P[x]]["slot"]
                    f["dslot_e"] = 0.0 if c.K[e] == 0 else cands[e]["slot"] - cands[c.P[e]]["slot"]
                    f["pipe_c"] = float(c.union["pairs"][rx].get("kind") == "pipe")
                    f["pipe_e"] = float(c.union["pairs"][re_].get("kind") == "pipe")
                    f["od_c"], f["od_e"], f["need"] = meta.od[rx], meta.od[re_], need
                    f["same_sys"] = float(meta.sys[rx] == meta.sys[re_])
                    f["water"] = float({meta.sys[rx], meta.sys[re_]} == {"water_waste", "water_potable"})
                    f["group"] = float(meta.group[rx] is not None and meta.group[rx] == meta.group[re_])
                    if why in L.CHECKS:
                        f["chk_" + why] = 1.0
                    f["g_par"] = gpar
                    f["vz"], f["vxy"], f["vlat"] = v[2], math.hypot(v[0], v[1]), float(v @ nlc)
                    f["tz_c"], f["tz_e"], f["cos"] = abs(tc[2]), abs(te[2]), abs(float(tc @ te))
                    f["len_c"], f["len_e"] = nc * P_.step, ne * Q_.step
                    f["frac_c"], f["frac_e"] = nc / P_.ns, ne / Q_.ns
                    f["port_c"], f["port_e"] = min(sc, P_.L - sc), min(se, Q_.L - se)
                    w = v + (move[e] if c.K[e] else 0.0) - move[x]
                    f["g_approx"] = float(np.linalg.norm(w)) - 0.5 * meta.od[rx] - 0.5 * meta.od[re_] - thr
                    f["dz_new"] = float(w[2])
                    rows.append((x, e, [float(f[k]) for k in L.FEATURES]))
    return rows


class Features(unittest.TestCase):
    def test_the_rows_of_a_crossing_and_their_numbers_by_hand(self):
        with toy(crossing(), n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            self.assertEqual([G.NAME[k] for k in c.K], ["B", "B", "Z", "W", "WZ", "B", "Z", "Z"])
            F = L.Feat(c, meta)
            self.assertEqual((F.n_bb, F.n_side), (2, 4))
            got = list(zip(F.c.tolist(), F.e.tolist()))
            self.assertEqual(got, [(2, 5), (2, 6), (2, 7), (6, 0), (6, 2), (7, 0), (7, 2),
                                   (3, 5), (3, 6), (3, 7), (4, 5), (4, 6), (4, 7), (6, 1), (6, 3), (6, 4), (7, 1), (7, 3),
                                   (7, 4)])
            row = {k: dict(zip(L.FEATURES, F.X[i].tolist())) for i, k in enumerate(got)}
            thr = 50.0 - 0.05
            r25 = row[(2, 5)]
            self.assertEqual({k: r25[k] for k in ("kc_Z", "ke_B", "layer_c", "layer_e", "same_layer", "dslot_c", "od_c",
                                                  "od_e", "need", "same_sys", "water", "group", "chk_C-CLASH", "vz",
                                                  "vxy", "vlat", "tz_c", "tz_e", "cos", "len_c", "len_e", "frac_c",
                                                  "frac_e", "port_c", "port_e", "dz_new")},
                             {"kc_Z": 1.0, "ke_B": 1.0, "layer_c": 1.0, "layer_e": 0.0, "same_layer": 0.0, "dslot_c": 0.0,
                              "od_c": 20.0, "od_e": 12.0, "need": 50.0, "same_sys": 0.0, "water": 0.0, "group": 0.0,
                              "chk_C-CLASH": 1.0, "vz": 10.0, "vxy": 0.0, "vlat": 0.0, "tz_c": 0.0, "tz_e": 0.0,
                              "cos": 0.0, "len_c": 250.0, "len_e": 250.0, "frac_c": 0.125, "frac_e": 0.125,
                              "port_c": 1000.0, "port_e": 1000.0, "dz_new": -20.0})
            self.assertAlmostEqual(r25["g_par"], 10.0 - 16.0 - thr)
            self.assertAlmostEqual(r25["g_approx"], 20.0 - 16.0 - thr)          # Z up 30 mm: 10 - 30
            self.assertAlmostEqual(row[(2, 6)]["g_approx"], 50.0 - 16.0 - thr)   # e down 30: 10 - 30 - 30
            self.assertAlmostEqual(row[(2, 7)]["g_approx"], 10.0 - 16.0 - thr)
            self.assertEqual((row[(6, 0)]["vz"], row[(6, 0)]["dz_new"], row[(7, 2)]["dz_new"]), (-10.0, 20.0, -10.0))
            r35 = row[(3, 5)]                       # W: slot 3 of a parent at slot 2 moves 40 mm right of +y, to +x
            self.assertEqual((r35["dslot_c"], r35["kc_W"], r35["port_e"], r35["len_e"]), (1.0, 1.0, 920.0, 225.0))
            self.assertAlmostEqual(r35["g_approx"], math.hypot(40.0, 10.0) - 16.0 - thr)
            r63 = row[(6, 3)]
            self.assertEqual((r63["dslot_e"], r63["ke_W"], r63["vlat"]), (1.0, 1.0, 0.0))
            self.assertAlmostEqual(r63["g_approx"], math.hypot(40.0, 20.0) - 16.0 - thr)
            r44 = row[(4, 6)]
            self.assertEqual((r44["kc_WZ"], r44["ke_Z"], r44["same_layer"]), (1.0, 1.0, 1.0))
            self.assertAlmostEqual(r44["g_approx"], math.hypot(40.0, 10.0) - 16.0 - thr)
            y = L.labels(c, F)
            self.assertEqual(y.tolist(), [int(e in c.adj.get(x, ())) for x, e in got])
            self.assertEqual(sorted(set(y.tolist())), [0, 1])

    def test_every_number_of_every_row_is_the_brute_force_with_the_true_move(self):
        made = lanes()
        with toy(made, n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            self.assertEqual(sorted(G.NAME[k] for k in set(c.K)), ["B", "P", "W", "WZ", "Z"])
            F = L.Feat(c, meta)
            want = brute_rows(c, meta, made[5])
            self.assertEqual(list(zip(F.c.tolist(), F.e.tolist())), [(x, e) for x, e, _ in want])
            W = np.array([w for _, _, w in want])
            self.assertEqual(F.X.shape, (len(want), 40))
            self.assertLess(float(np.abs(F.X - W).max()), 1e-9)
            seen = {f: set(F.X[:, i].tolist()) for i, f in enumerate(L.FEATURES)}
            for f in ("kc_W", "kc_Z", "kc_WZ", "kc_P", "ke_B", "ke_W", "ke_Z", "ke_WZ", "ke_P", "same_layer", "pipe_c",
                      "pipe_e", "same_sys", "water", "group", "chk_C-CLASH", "chk_C-SEP"):
                self.assertEqual(seen[f], {0.0, 1.0}, f)
            self.assertEqual(seen["dslot_c"], {-1.0, 0.0, 1.0})
            self.assertTrue(any(v < 0 for v in seen["vlat"]) and any(v > 0 for v in seen["vlat"]))
            self.assertTrue(any(0 < v < 1 for v in seen["cos"]))
            self.assertEqual(L.kind_counts(F.X, L.labels(c, F)), L.kind_counts(W, L.labels(c, F)))

    def test_a_wrong_move_is_seen(self):
        made = lanes()
        moved = dict(made[5])
        x = next(i for i, k in enumerate(A.kinds(made[1], 2)) if k == A.W and made[1]["cands"][i]["pair"] == 1)
        moved[x] = -moved[x]                          # cable 1 travels -y: its slot moves to -x, not +x
        with toy(made, n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            F = L.Feat(c, meta)
            W = np.array([w for *_, w in brute_rows(c, meta, moved)])
            gi = L.F_["g_approx"]
            bad = np.abs(F.X[:, gi] - W[:, gi]) > 1.0
            self.assertTrue(bad.any())
            self.assertTrue(set(F.c[bad].tolist()) | set(F.e[bad].tolist()) >= {x})

    def test_make_and_pairs_compute_one_set_of_features(self):
        with toy(T3.geo_cell(2)) as t:
            c, meta = cell_meta(t)
            F = L.Feat(c, meta)
            y = L.labels(c, F)
            m = len(F.c) - 5                                    # the sample: all rows of U but five
            with swapped(L, DEV25=L.DEV25 + (t.cell,), SAMPLE=m):
                quiet(L.cmd_pairs, t.cell)
                idx = L.sample_of(t.cell, len(F.c))
            self.assertEqual(len(idx), m)
            with np.load(os.path.join(t.n4, t.cell, "n4.pairs.npz")) as npz:
                z = {k: npz[k] for k in npz.files}
            self.assertEqual(sorted(z), ["X", "c", "e", "idx", "y"])
            self.assertTrue(np.array_equal(z["idx"], idx))
            self.assertTrue(np.array_equal(z["X"], F.X[idx]))
            self.assertTrue(np.array_equal(z["c"], F.c[idx]) and np.array_equal(z["e"], F.e[idx]))
            self.assertTrue(np.array_equal(z["y"], y[idx]))
            pj = A.load(os.path.join(t.n4, t.cell, "n4.pairs.json"))
            self.assertEqual((pj["U"], pj["sampled"], pj["fails"], pj["sample_fails"]),
                             (len(F.c), m, int(y.sum()), int(y[idx].sum())))
            self.assertEqual(pj["kinds"], L.kind_counts(F.X, y))                  # over the whole of U
            self.assertNotEqual(pj["kinds"], L.kind_counts(F.X[idx], y[idx]))
            self.assertEqual(pj["npz_sha256"], L.sha256(os.path.join(t.n4, t.cell, "n4.pairs.npz")))
            self.assertEqual(pj["seed"], L.sample_seed(t.cell))
            self.assertEqual(pj["inputs"], N.inputs(G.Cell(t.cell, outputs=False), meta))
            self.assertEqual(pj["stats"], {f: [round(float(z["X"][:, i].min()), 4), round(float(z["X"][:, i].mean()), 4),
                                               round(float(z["X"][:, i].max()), 4)] for i, f in enumerate(L.FEATURES)})
            gi = L.F_["g_approx"]
            self.assertLess(float(z["X"][:, gi].min()), float(z["X"][:, gi].max()))
            with swapped(L, DEV25=L.DEV25 + (t.cell,)):
                with self.assertRaises(SystemExit):
                    quiet(L.cmd_pairs, t.cell)
            with self.assertRaises(SystemExit) as cm:     # not a dev cell (its files are there too)
                quiet(L.cmd_pairs, t.cell)
            self.assertEqual(cm.exception.code, "pairs is for the dev cells only: %s" % t.cell)


class Sample(unittest.TestCase):
    def test_fnv_seed_sample_and_folds(self):
        self.assertEqual(L.fnv1a64(b""), 0xcbf29ce484222325)
        self.assertEqual(L.fnv1a64(b"a"), 0xaf63dc4c8601ec8c)
        self.assertEqual(L.sample_seed("f1-n100-s9"), L.fnv1a64("f1-n100-s9".encode("utf-8")) % (1 << 32))
        self.assertEqual(L.sample_seed("f2-n100-s10"), 4240611168)          # bit 31 set: the seed has 32 bits
        self.assertEqual(L.sample_of("x", 10).tolist(), list(range(10)))
        self.assertEqual(L.sample_of("x", L.SAMPLE).tolist(), list(range(L.SAMPLE)))
        n = L.SAMPLE + 7
        s = L.sample_of("f2-n100-s10", n)
        self.assertEqual(len(s), L.SAMPLE)
        self.assertTrue((np.diff(s) > 0).all() and s[0] >= 0 and s[-1] < n)
        want = np.sort(np.random.default_rng(L.sample_seed("f2-n100-s10")).choice(n, L.SAMPLE, replace=False))
        self.assertTrue(np.array_equal(s, want))
        self.assertFalse(np.array_equal(s, L.sample_of("f3-n100-s10", n)))
        self.assertEqual(len(L.DEV25), 25)
        self.assertEqual(len(set(L.DEV25)), 25)
        for h in L.DEV100:
            fold = L.loco_cells(h)
            self.assertEqual(len(fold), 23)
            self.assertNotIn(h, fold)
            self.assertNotIn(h.replace("n100", "n25"), fold)
            self.assertEqual(fold, [x for x in L.DEV25 if x in fold])
        with self.assertRaises(SystemExit):
            L.loco_cells("f1-n25-s9")
        with self.assertRaises(SystemExit):
            L.loco_cells("f1-n100-s21")
        self.assertEqual(L.twin("f3-n100-s10"), "f3-n25-s10")
        self.assertIsNone(L.twin("f3-n25-s10"))
        self.assertEqual(L.FRESH, tuple("%s-n100-s%d" % (f, s) for s in (21, 22) for f in ("f1", "f2", "f3", "f4", "f5")))
        self.assertFalse(set(L.FRESH) & set(L.DEV25))

    def test_n4_train_trains_on_dev_cells_only_and_in_their_order(self):
        with self.assertRaises(SystemExit):
            TR.training_set(["f1-n100-s21"])
        with self.assertRaises(SystemExit):
            TR.training_set(["f1-n100-s9", "f6-n100-s100"])
        got = []
        with swapped(L, load_pairs=lambda x: (got.append(x) or (np.zeros((1, 40)), np.zeros(1)))):
            cells, X, y = TR.training_set(["f2-n100-s9", "f1-n25-s9", "f1-n100-s9"])
        self.assertEqual(cells, ["f1-n25-s9", "f1-n100-s9", "f2-n100-s9"])
        self.assertEqual(got, cells)
        self.assertEqual(TR.PARAMS, {"loss": "log_loss", "learning_rate": 0.1, "max_iter": 400, "l2_regularization": 0.0,
                                     "max_bins": 255, "min_samples_leaf": 20, "early_stopping": True,
                                     "validation_fraction": 0.1, "n_iter_no_change": 20, "tol": 1e-7,
                                     "random_state": 20261105})
        self.assertEqual(L.GRID, (15, 63))
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")


# -- the model file ----------------------------------------------------------------------------------------------------
def hand_model(path, cells=("f9-n25-s0",), leaves=15, cut=0.5):
    """A model of two trees: g_approx <= cut -> +2.5 else -2.5; cos <= 0.5 (a NaN to the right) -> +0.3 else -0.3."""
    gi, ci = L.F_["g_approx"], L.F_["cos"]
    t1 = {"feature_idx": [gi, 0, 0], "num_threshold": [cut, 0.0, 0.0], "missing_go_to_left": [1, 0, 0], "left": [1, 0, 0],
          "right": [2, 0, 0], "is_leaf": [0, 1, 1], "value": [0.0, 2.5, -2.5]}
    t2 = {"feature_idx": [ci, 0, 0], "num_threshold": [0.5, 0.0, 0.0], "missing_go_to_left": [0, 0, 0], "left": [1, 0, 0],
          "right": [2, 0, 0], "is_leaf": [0, 1, 1], "value": [0.0, 0.3, -0.3]}
    write_json(path, {"format": "n4-pq", "features": list(L.FEATURES), "classes": [0, 1], "baseline": 0.1,
                      "trees": [t1, t2], "params": {}, "leaves": leaves, "cells": list(cells), "rows": 0, "fails": 0,
                      "n_iter": 2, "sklearn": "-", "numpy": "-", "threads": 2})
    return path


class ModelFile(unittest.TestCase):
    def test_numpys_inference_of_the_file_is_sklearns_predict_proba_bit_for_bit(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(4)
        X = rng.normal(size=(6000, 40)) * rng.uniform(0.1, 300, size=40)
        X[:, 3] = rng.integers(0, 2, 6000)
        X[rng.random(6000) < 0.05, 7] = np.nan                       # a feature with missing values
        z = np.tanh(X[:, 0] / 100) + X[:, 3] - 0.5 * np.nan_to_num(X[:, 7]) / 100 + np.sin(X[:, 11] / 50)
        y = (rng.random(6000) < 1 / (1 + np.exp(-2 * z))).astype(np.int64)
        Xt = rng.normal(size=(5000, 40)) * rng.uniform(0.1, 300, size=40)
        Xt[rng.random(5000) < 0.1, 7] = np.nan
        Xt[:7, 0] = [np.inf, -np.inf, 0.0, 1e300, -1e300, 5e-324, -0.0]
        with tempfile.TemporaryDirectory() as tmp:
            for leaves in L.GRID:
                kw = dict(TR.PARAMS, max_iter=40)
                clf = HistGradientBoostingClassifier(max_leaf_nodes=leaves, **kw).fit(X, y)
                p = os.path.join(tmp, "m%d.json" % leaves)
                TR.write(p, TR.export(clf, ["a", "b"], y, leaves))
                m = L.Model(p)
                self.assertTrue(np.array_equal(m.proba(Xt), clf.predict_proba(Xt)[:, 1]), leaves)
                self.assertTrue(np.array_equal(m.proba(X, chunk=777), clf.predict_proba(X)[:, 1]), leaves)
                E = []                                                  # every root's cut and one ulp either side
                for (pr,) in clf._predictors:
                    n0 = pr.nodes[0]
                    if n0["is_leaf"]:
                        continue
                    f, thr = int(n0["feature_idx"]), float(n0["num_threshold"])
                    for v in (np.nextafter(thr, -np.inf), thr, np.nextafter(thr, np.inf)):
                        r = X[:20].copy()
                        r[:, f] = v
                        E.append(r)
                E = np.concatenate(E)
                self.assertGreater(len(E), 20 * 3 * 10)
                self.assertTrue(np.array_equal(m.proba(E), clf.predict_proba(E)[:, 1]), leaves)
                self.assertEqual(len(m.trees), clf.n_iter_)
                self.assertGreater(max(len(t[0]) for t in m.trees), 2 * min(leaves, 15) - 2)
                with open(p, "rb") as f:
                    raw = f.read()
                self.assertEqual(m.id, "pq-%016x" % L.fnv1a64(raw))
                self.assertTrue(raw.endswith(b"}\n") and b"\r" not in raw)
                meta = json.loads(raw)
                self.assertEqual((meta["cells"], meta["rows"], meta["fails"], meta["leaves"], meta["threads"]),
                                 (["a", "b"], 6000, int(y.sum()), leaves, 2))
                self.assertNotIn("id", meta)
                self.assertNotIn("wall_s", meta)
                self.assertEqual(m.proba(X[:0]).shape, (0,))
                self.assertEqual(TR.check(p, X, clf), (0, m.id))
                other = HistGradientBoostingClassifier(max_leaf_nodes=leaves, **dict(kw, max_iter=5)).fit(X, y)
                self.assertGreater(TR.check(p, X, other)[0], 1000)

    def test_n4_learn_imports_no_sklearn(self):
        code = ("import sys; sys.path.insert(0, %r); sys.path.insert(1, %r); import n4_learn; "
                "print('sklearn' in sys.modules)" % (SCRIPTS, os.path.join(REPO, "scripts")))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False")

    def test_a_file_that_is_not_a_pair_model_of_these_features_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = hand_model(os.path.join(tmp, "m.json"))
            m = L.Model(p)
            q = m.proba(np.array([[0.0] * 40, [1.0] * 40]))
            self.assertEqual(q.tolist(), [float(L.expit(0.1 + 2.5 + 0.3)), float(L.expit(0.1 - 2.5 - 0.3))])
            for change in ({"format": "x"}, {"features": list(L.FEATURES[::-1])}, {"classes": [1, 0]}):
                d = A.load(p)
                d.update(change)
                write_json(p + ".bad", d)
                with self.assertRaises(SystemExit):
                    L.Model(p + ".bad")

    def test_metrics(self):
        q = np.array([0.9, 0.2, 0.6, 0.6, 0.1])
        y = np.array([1, 0, 1, 0, 0])
        m = L.metrics(q, y)
        self.assertAlmostEqual(m["logloss"], -np.mean(np.log([0.9, 0.8, 0.6, 0.4, 0.9])))
        self.assertAlmostEqual(m["brier"], np.mean((q - y) ** 2))
        self.assertAlmostEqual(m["auc"], (1 + 1 + 1 + 0.5 + 1 + 1) / 6)        # pairs (pos, neg): ties count half
        self.assertEqual((m["rows"], m["fails"]), (5, 2))
        self.assertIsNone(L.metrics(q, np.ones(5))["auc"])
        q2, y2 = np.array([0.0, 1.0, 1.0]), np.array([1, 0, 1])                  # q of 0 and 1: clipped at 1e-15
        hi = 1 - 1e-15
        self.assertAlmostEqual(L.metrics(q2, y2)["logloss"], -np.mean(np.log([1e-15, 1 - hi, hi])), places=12)


class Train(unittest.TestCase):
    def test_loco_trains_every_fold_at_both_grids_and_final_the_chosen_grid_once(self):
        calls = []
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp), \
                swapped(TR, one=lambda path, cells, leaves: calls.append((path, list(cells), leaves))):
            self.assertEqual(TR.cmd_loco(), 0)
            self.assertEqual(calls, [(os.path.join(tmp, "loco", "%s.l%d.json" % (h, g)), L.loco_cells(h), g)
                                     for h in L.DEV100 for g in L.GRID])
            del calls[:]
            write_json(os.path.join(tmp, "loco.json"), {"grid": 63})
            self.assertEqual(TR.cmd_final(), 0)
            self.assertEqual(calls, [(os.path.join(tmp, "final", "model.json"), list(L.DEV25), 63)])
            mp = os.path.join(tmp, "final", "model.json")
            write_json(mp, {})
            with self.assertRaises(SystemExit) as cm:
                TR.cmd_final()
            self.assertEqual(cm.exception.code, "exists: %s" % mp)
            os.remove(mp)
            write_json(os.path.join(tmp, "loco.json"), {"grid": 31})
            with self.assertRaises(SystemExit) as cm:                       # no model there: the grid says no
                TR.cmd_final()
            self.assertEqual(cm.exception.code, "loco.json chose no grid")
            self.assertEqual(len(calls), 1)

    def test_fit_trains_at_the_grid_on_the_cells_in_dev_order_and_one_writes_a_checked_model_once(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(3000, 40))
        y = (X[:, L.F_["g_approx"]] + 0.3 * rng.normal(size=3000) < 0).astype(np.int64)
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp, load_pairs=lambda x: (X, y)):
            model, Xf, clf, _ = TR.fit(["f2-n25-s9", "f1-n25-s9"], 63)
            self.assertEqual((model["leaves"], clf.max_leaf_nodes, model["cells"], model["rows"], model["fails"]),
                             (63, 63, ["f1-n25-s9", "f2-n25-s9"], 6000, 2 * int(y.sum())))
            self.assertEqual((model["params"], model["threads"], model["n_iter"]), (TR.PARAMS, 2, clf.n_iter_))
            self.assertEqual(Xf.shape, (6000, 40))
            p = os.path.join(tmp, "m.json")
            r, out = quiet(TR.one, p, ["f1-n25-s9"], 15)
            line1 = json.loads(out)
            self.assertEqual((line1["leaves"], line1["cells"], line1["rows"], line1["differ"]), (15, 1, 3000, 0))
            self.assertEqual(line1["id"], L.Model(p).id)
            with open(p, "rb") as f:
                raw = f.read()
            r, out = quiet(TR.one, p, ["f2-n25-s9"], 63)
            self.assertEqual(json.loads(out)["skipped"], "exists")
            with open(p, "rb") as f:
                self.assertEqual(f.read(), raw)


# -- the arms ----------------------------------------------------------------------------------------------------------
KIND_Q = {"Z|B|0": 0.9, "P|B|0": 0.2, "P|P|1": 0.95, "W|B|1": 0.8}


def arm_tables(c, meta, model_path):
    F, qt, st, _ = L.tables(c, meta, L.Model(model_path), {"q": KIND_Q})
    return F, qt, st


class Arms(unittest.TestCase):
    def test_U_holds_every_pair_the_master_and_exp_block_ask(self):
        """The toys' runs are bunched: under the hand model's cut 0.5 seed 1's master sees no gain (3,978 of 5,484 rows
        held back) and stops at once. Cut -60 lets OM-L run its whole budget (24, many masters, the made candidates'
        kids asked too); OM-K and OM-A make what their tables let them (seed 2: 1 and 2), always inside U."""
        n_looked, made = 0, Counter()
        for seed in (1, 2):
            with toy(T3.geo_cell(seed)) as t:
                c, meta = cell_meta(t)
                F, qt, _ = arm_tables(c, meta, hand_model(os.path.join(t.n4, "m.json"), cut=-60.0))
                for a in L.ARMS:
                    got = L.run_arm(c, meta, 24, qt[a])
                    self.assertEqual(got["outside"], 0, (seed, a))
                    self.assertGreater(got["looked"], 0, (seed, a))
                    made[a] += len(got["order"])
                    n_looked += got["looked"]
                    if a == "OM-L":
                        self.assertEqual(len(got["order"]), 24, seed)
                        self.assertGreaterEqual(got["made"], 24, seed)       # a master's whole batch is made
                        self.assertGreater(len(got["path"]), 2, seed)
                asked = set()
                seen = L.q_learn

                def spy(k, x, e):
                    if k.geo.verdict(x, e) is None:
                        asked.add(x * c.n + e)
                    return seen(k, x, e)
                with swapped(L, q_learn=spy):
                    L.run_arm(c, meta, 24, qt["OM-L"])
                self.assertTrue(asked)
                self.assertLessEqual(asked, set(F.keys(c.n).tolist()))
                short = dict(qt["OM-L"])
                for key in sorted(asked)[:3]:
                    del short[key]
                self.assertGreater(L.run_arm(c, meta, 24, short)["outside"], 0)
        self.assertGreater(n_looked, 100)
        self.assertTrue(made["OM-K"] and made["OM-A"], made)

    def test_q_is_the_verdict_where_it_is_known_then_the_table_then_the_prior(self):
        with toy(T3.geo_cell(1)) as t:
            c, meta = cell_meta(t)
            F, qt, _ = arm_tables(c, meta, hand_model(os.path.join(t.n4, "m.json")))
            k = L.KnownL(c, meta, qt["OM-L"])
            n_v = n_t = 0
            for x, e in zip(F.c.tolist()[:400], F.e.tolist()[:400]):
                v = k.geo.verdict(x, e)
                q = L.q_learn(k, x, e)
                if v is not None:
                    self.assertEqual(q, v)
                    n_v += 1
                else:
                    self.assertEqual(q, qt["OM-L"][x * c.n + e])
                    n_t += 1
            self.assertGreater(n_v, 0)
            self.assertGreater(n_t, 0)
            self.assertEqual((k.outside, k.looked), (0, n_t))
            b = c.base_ids
            far = next((x, e) for x in c.X for e in b if c.run_of[x] != c.run_of[e] and x * c.n + e not in qt["OM-L"]
                       and k.geo.verdict(x, e) is None)
            self.assertEqual(L.q_learn(k, *far), L.q_prior(k, *far))
            self.assertEqual(k.outside, 1)
            off = L.KnownL(c, meta, None)
            for x, e in zip(F.c.tolist()[:200], F.e.tolist()[:200]):
                self.assertEqual(L.q_learn(off, x, e), N.q_geo(off, x, e))
            self.assertEqual((off.outside, off.looked), (0, 0))
            self.assertIs(G.q_of, L.q_prior)
            with L.learned():
                self.assertIs(G.q_of, L.q_learn)
            self.assertIs(G.q_of, L.q_prior)

    def test_the_three_tables(self):
        with toy(T3.geo_cell(2)) as t:
            c, meta = cell_meta(t)
            F, qt, st = arm_tables(c, meta, hand_model(os.path.join(t.n4, "m.json")))
            keys = F.keys(c.n).tolist()
            self.assertEqual(len(set(keys)), len(keys))
            g = F.X[:, L.F_["g_approx"]]
            prior = L.q_rows(F.X, L.prior_table())
            for i, key in enumerate(keys):
                kc, ke, same = G.NAME[c.K[F.c[i]]], G.NAME[c.K[F.e[i]]], c.layer[F.c[i]] == c.layer[F.e[i]]
                self.assertEqual(prior[i], G.Q.get((kc, ke, same), 1.0))
                self.assertEqual(qt["OM-K"][key], KIND_Q.get("%s|%s|%d" % (kc, ke, same), 1.0))
                self.assertEqual(qt["OM-A"][key], 1.0 if g[i] < -1 else 0.0 if g[i] >= 1 else prior[i])
                cos = F.X[i, L.F_["cos"]]
                self.assertEqual(qt["OM-L"][key], float(L.expit(0.1 + (2.5 if g[i] <= 0.5 else -2.5)
                                                              + (0.3 if cos <= 0.5 else -0.3))))
            self.assertTrue((g < -1).any() and (g >= 1).any())
            self.assertEqual(st["OM-K"]["mean"], round(float(np.mean([qt["OM-K"][x] for x in keys])), 6))
            self.assertEqual(st["prior"], {"mean": round(float(np.mean(prior)), 6)})
            for a in L.ARMS:
                v = np.array([qt[a][x] for x in keys])
                self.assertEqual(st[a], {"mean": round(float(v.mean()), 6), "ge_tau": round(float((v >= 0.75).mean()), 6)})
            _, q75, st75, _ = L.tables(c, meta, L.Model(os.path.join(t.n4, "m.json")),
                                       {"q": dict.fromkeys(L.prior_table(), 0.75)})        # tau itself is in
            self.assertEqual(st75["OM-K"]["ge_tau"], 1.0)
            self.assertGreater(sum(v == 0.75 for v in q75["OM-K"].values()), 0)

    def test_no_arm_reads_a_path_a_row_or_a_datum_of_a_candidate_it_never_made(self):
        for seed in (1, 2):
            with toy(T3.geo_cell(seed)) as t:
                c, meta = cell_meta(t)
                mp = hand_model(os.path.join(t.n4, "m.json"))
                _, qt, _ = arm_tables(c, meta, mp)
                for a in L.ARMS:
                    got = L.run_arm(c, meta, 24, qt[a])
                    keep = set(c.base_ids) | set(got["order"])
                    unmade = [x for x in c.X if x not in keep]
                    self.assertTrue(unmade, (seed, a))
                    for r in range(2):
                        s = T3.scrambled(c, keep, random.Random(100 * seed + r))
                        self.assertNotEqual(s.union["cands"][unmade[0]]["segs"], c.union["cands"][unmade[0]]["segs"])
                        self.assertNotEqual(s.ufail, c.ufail)
                        ms = N.Meta(s)
                        _, qs, _ = arm_tables(s, ms, mp)
                        self.assertEqual(qs[a], qt[a], (seed, a, r))
                        self.assertEqual(L.run_arm(s, ms, 24, qs[a])["order"], got["order"], (seed, a, r))

    def test_with_q_off_the_arm_is_n3s_om_g_and_the_arms_differ(self):
        differ = 0
        for seed in (1, 2):
            with toy(T3.geo_cell(seed)) as t:
                c, meta = cell_meta(t)
                _, qt, _ = arm_tables(c, meta, hand_model(os.path.join(t.n4, "m.json")))
                off = L.run_arm(c, meta, 24, None)
                ref = N.run_gen("OM-G", c, meta, 24)
                self.assertEqual(off["order"], ref["order"])
                keys = ("made", "digest", "asked", "pairs", "kinds")
                self.assertEqual({k: off[k] for k in keys}, {k: ref[k] for k in keys})
                self.assertTrue(off["asked"] and off["pairs"], seed)
                self.assertEqual((off["outside"], off["looked"]), (0, 0))
                orders = [L.run_arm(c, meta, 24, qt[a])["order"] for a in L.ARMS]
                differ += sum(o != off["order"] for o in orders) + (orders[0] != orders[1]) + (orders[1] != orders[2])
                small = L.run_arm(c, meta, 3, qt["OM-L"])
                self.assertEqual(small["order"], L.run_arm(c, meta, 24, qt["OM-L"])["order"][:3])
        self.assertGreaterEqual(differ, 4)


# -- make, repeat, read ------------------------------------------------------------------------------------------------
DEV_TOY = "f1-n100-s9"


def loco_files(n4, cell, cells=None, grid=15):
    cells = cells or [x for x in L.DEV25 if x not in (cell, L.twin(cell))]
    write_json(os.path.join(n4, "loco.json"), {"grid": grid})
    hand_model(os.path.join(n4, "loco", "%s.l%d.json" % (cell, grid)), cells, grid)
    write_json(os.path.join(n4, "loco", "%s.kind.json" % cell), {"cells": cells, "counts": {}, "q": KIND_Q})


class Make(unittest.TestCase):
    def test_make_repeat_and_read_write_their_files_once(self):
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            self.assertEqual(quiet(L.cmd_make, t.cell)[0], 0)
            mk = A.load(os.path.join(t.n4, t.cell, "n4.make.u1.json"))
            c, meta = cell_meta(t)
            tg = A.load(os.path.join(t.ud, "n1.tgen.u1.json"))
            self.assertEqual((mk["L"], mk["b_star"]), (8 * tg["b_star"], tg["b_star"]))
            self.assertGreater(mk["L"], 0)
            mp, kp = (os.path.join(t.n4, "loco", "%s.%s.json" % (t.cell, x)) for x in ("l15", "kind"))
            _, qt, st = arm_tables(c, meta, mp)
            for a in L.ARMS:
                v = mk["arms"][a]
                self.assertEqual(v["order"], L.run_arm(c, meta, mk["L"], qt[a])["order"])
                self.assertEqual(v["digest"], G.digest(v["order"]))
                self.assertEqual(v["outside"], 0)
                self.assertEqual(v["q"], st[a], a)
            self.assertEqual(mk["q_prior"], st["prior"])
            self.assertTrue(st["OM-L"] != st["OM-K"] != st["OM-A"] != st["OM-L"])
            self.assertEqual(sorted(mk["inputs"]), ["base", "ceil", "groups", "kind", "model", "pack", "pool", "scene",
                                                    "sidecar", "table", "tgen"])
            cells = [x for x in L.DEV25 if x not in (t.cell, L.twin(t.cell))]
            self.assertEqual(mk["model"], {"id": L.Model(mp).id, "sha256": L.sha256(mp), "cells": cells, "leaves": 15,
                                           "trees": 2, "file": L.rel(mp)})
            self.assertEqual(mk["kind"], {"sha256": L.sha256(kp), "cells": cells, "file": L.rel(kp)})
            self.assertNotIn(t.cell, mk["model"]["cells"])
            with self.assertRaises(SystemExit):
                quiet(L.cmd_make, t.cell)
            r, out = quiet(L.cmd_repeat, t.cell)
            rp = json.loads(out)
            self.assertEqual(r, 0)
            self.assertEqual(rp["same"], {a: True for a in L.ARMS})
            self.assertTrue(rp["off_is_n3"])
            quiet(L.cmd_read, t.cell, 30.0, WORKERS, 1)
            rd = A.load(os.path.join(t.n4, t.cell, "n4.read.u1.json"))
            budgets, rows = G.budgets_of(mk["b_star"]), G.new_rows(c)
            told = 0
            for a in L.ARMS:
                o = mk["arms"][a]["order"]
                self.assertEqual(rd["arms"][a]["cost"], json.loads(json.dumps(G.costs(c, o, budgets, rows))), a)
                told += G.costs(c, o[::-1], budgets, rows) != G.costs(c, o, budgets, rows)
                for b, n in budgets.items():
                    v = rd["arms"][a]["at"][b]
                    keep = c.base_ids + mk["arms"][a]["order"][:n]
                    s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], 30.0, WORKERS, 1)
                    self.assertEqual((v["status"], info["status"]), ("OPTIMAL", "OPTIMAL"), (a, b))
                    self.assertEqual(v["routed"], len(s), (a, b))          # an optimum; with two workers not one set
                    self.assertEqual(v["bound"], info["bound"], (a, b))    # an optimum's bound is the optimum
                    sol = v["sol"]
                    self.assertEqual((len(sol), v["budget"]), (v["routed"], len(keep) - len(c.base_ids)), (a, b))
                    self.assertLessEqual(set(sol), set(keep))
                    self.assertEqual(len({c.run_of[x] for x in sol}), len(sol))
                    self.assertFalse([p for p in itertools.combinations(sol, 2) if p in c.ufail], (a, b))
                    self.assertEqual(v["uses"], {G.NAME[kk]: n for kk, n in sorted(Counter(c.K[x] for x in sol
                                                                                          if c.K[x]).items())})
            self.assertGreater(told, 0)                                     # an order's costs are not its reverse's
            self.assertEqual((rd["legalized"], rd["above_all"]), (0, []))
            with self.assertRaises(SystemExit):
                quiet(L.cmd_read, t.cell, 30.0, WORKERS, 1)
            with self.assertRaises(SystemExit):
                quiet(L.cmd_repeat, t.cell)

    def test_make_read_and_repeat_refuse_other_inputs_cells_and_training_cells(self):
        with toy(T3.geo_cell(1), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell, cells=["f2-n25-s9", "f1-n25-s9"])             # the twin trained the model
            with self.assertRaises(SystemExit):
                quiet(L.cmd_make, t.cell)
            loco_files(t.n4, t.cell)
            quiet(L.cmd_make, t.cell)
            hand_model(os.path.join(t.n4, "loco", "%s.l15.json" % t.cell), ["f2-n25-s9"], 15, cut=0.7)
            with self.assertRaises(SystemExit):
                quiet(L.cmd_read, t.cell, 30.0, WORKERS, 1)
            with self.assertRaises(SystemExit):
                quiet(L.cmd_repeat, t.cell)
        for cell in ("f9-n25-s0", "f1-n25-s9", "f6-n100-s100"):
            with self.assertRaises(SystemExit):
                L.sources(cell)
        with tempfile.TemporaryDirectory() as tmp:
            with swapped(L, FROZEN=tmp):
                with self.assertRaises(SystemExit):
                    L.sources("f1-n100-s21")

    def test_repeat_says_when_an_order_or_the_off_order_is_not_the_same(self):
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            quiet(L.cmd_make, t.cell)
            p = os.path.join(t.n4, t.cell, "n4.make.u1.json")
            mk = A.load(p)
            mk["arms"]["OM-K"]["digest"] = "0" * 16
            write_json(p, mk)
            r, out = quiet(L.cmd_repeat, t.cell)
            self.assertEqual(r, 1)
            self.assertEqual(json.loads(out)["same"], {"OM-L": True, "OM-K": False, "OM-A": True})
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            quiet(L.cmd_make, t.cell)
            p = os.path.join(t.n3, t.cell, "n3.make.u1.json")
            mk = A.load(p)
            mk["gens"]["OM-G"]["digest"] = "0" * 16
            write_json(p, mk)
            r, out = quiet(L.cmd_repeat, t.cell)
            self.assertEqual((r, json.loads(out)["off_is_n3"]), (1, False))


# -- the gates ---------------------------------------------------------------------------------------------------------
def at(v, status="OPTIMAL", bound=None):
    return {b: {"routed": v + i - 1, "status": status if b == "2b*" else "OPTIMAL", "budget": 0,
                "bound": float(v + i - 1) if bound is None or b != "2b*" else bound, "legalized": 0, "sol": []}
            for i, b in enumerate(A.BUDGETS)}


COST = {b: {"pool_s": 1.0, "rows": 2, "row_s": 3.0} for b in A.BUDGETS}


def write_cell(tmp, cell, runs, ALL, T, gens, geo, arms=None, L3Z=None, b_star=2, unproved=None, check=None):
    """N-1's tgen (T1-T4) and ceiling (L3Z), N-2's read, N-3's read and check, N-4's read (arms OM-L, OM-K, OM-A) at 2 b* as
    given; unproved {name: bound}: that generator's 2 b* reading is FEASIBLE with that bound."""
    unproved = unproved or {}

    def at_(g, v):
        return at(v, "FEASIBLE", unproved[g]) if g in unproved else at(v)
    for root, name, obj in (
            ("n1", "n1.tgen.u1.json", {"runs": runs, "B": ALL - 10, "all_known": ALL, "b_star": b_star,
                                       "rules": {r: {"at": at_(r, v)} for r, v in zip(A.RULES, T)}}),
            ("n1", "n1.ceil.u1.json", {"arms": {"ALL": {"routed": ALL}, "L3Z": {"routed": ALL if L3Z is None else L3Z}}}),
            ("n2", "n2.read.u1.json", {"gens": {g: {"at": at_(g, v), "cost": COST}
                                                for g, v in zip(("T4",) + G.GENS, (T[3],) + tuple(gens))}}),
            ("n3", "n3.read.u1.json", {"gens": {g: {"at": at_(g, v), "cost": COST} for g, v in zip(N.GENS, geo)},
                                       "above_all": [], "legalized": 0, "unproved": 0}),
            ("n3", "n3.check.u1.json", dict({"fail_rows": 1000, "wrong": 0, "unknown_fail": 0, "unknown": 0,
                                             "pairs": 5000, "moved": {"n": 3, "max_mm": 0.0, "off": 0}}, **(check or {})))):
        write_json(os.path.join(tmp, root, cell, name), obj)
    if arms is not None:
        write_json(os.path.join(tmp, "n4", cell, "n4.read.u1.json"),
                   {"arms": {a: {"at": at_(a, v), "cost": COST} for a, v in zip(L.ARMS, arms)},
                    "above_all": [], "legalized": 0, "unproved": 0})


@contextlib.contextmanager
def roots(tmp):
    with swapped(A, N1=os.path.join(tmp, "n1")), swapped(G, N2=os.path.join(tmp, "n2")), \
            swapped(N, N3=os.path.join(tmp, "n3")), swapped(L, N4=os.path.join(tmp, "n4")):
        yield


class Gate(unittest.TestCase):
    def test_d_is_om_l_less_the_best_of_the_ten_and_passes_at_half_a_percent_with_a_lower_bound_above_zero(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # 100 runs each. f1: best10 OM 78 (T4 77), OM-L 79, OM-K 77, OM-A 78. f2: best10 PF-G 70, OM-L 71
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78), L3Z=79)
            write_cell(tmp, "f2-n100-s9", 100, 80, (60, 60, 60, 65), (66, 60, 60), (70, 60, 60), (71, 71, 69), L3Z=72)
            g = L.gate(["f1-n100-s9", "f2-n100-s9"])
            self.assertEqual(g["G"], {"sum": 2, "frac": 0.01, "lower": 0.01, "pass": True, "need": 1})
            self.assertIsNone(g["G2"])
            self.assertTrue(g["pass"])
            self.assertEqual(g["cell"]["f1-n100-s9"]["best10"], 78)
            self.assertEqual(g["cell"]["f1-n100-s9"]["by"], ["OM"])
            self.assertEqual(g["cell"]["f2-n100-s9"]["by"], ["PF-G"])
            self.assertEqual((g["cell"]["f1-n100-s9"]["a"], g["cell"]["f2-n100-s9"]["a"]), (1, 0))
            self.assertEqual(g["attribution"], {"sum": 1, "lower": 0.0, "positive": False})
            self.assertEqual(g["vs_OM-G"], {"sum": 3 + 11, "lower": round(A.lower([3, 11], [100, 100]), 6)})
            self.assertNotEqual(g["vs_OM-G"]["lower"], g["G"]["lower"])
            self.assertEqual(g["at"]["2b*"]["best10"], 148)
            self.assertEqual(g["at"]["2b*"]["best11"], 150)
            self.assertEqual(g["at"]["b*"]["best10"], 146)
            self.assertEqual(g["at"]["2b*"]["OM-L"], 150)
            # the room: f1 ALL 80, L3Z 79: best10 78 leaves 1 P + 1 noP, best11 79 leaves 1 P; f2 ALL 80, L3Z 72: 8 P + 2 noP
            # by best10, 8 P + 1 noP by best11
            self.assertEqual(g["split"], {"room 10": 12, "room 11": 10, "room P 10": 9, "room P 11": 9, "room noP 10": 3,
                                          "room noP 11": 1, "closed": 2, "closed P": 0, "closed noP": 2})
            self.assertEqual(g["cost_2b*"]["OM-L"], {"pool_s": 2.0, "rows": 4, "row_s": 6.0})
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            write_cell(tmp, "f1-n100-s9", 200, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78))
            g = L.gate(["f1-n100-s9"])
            self.assertEqual((g["G"]["frac"], g["G"]["lower"], g["pass"]), (0.005, 0.005, True))     # exactly the line
            write_cell(tmp, "f2-n100-s9", 200, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (78, 77, 78))
            g = L.gate(["f1-n100-s9", "f2-n100-s9"])
            self.assertEqual((g["G"]["frac"], g["G"]["lower"], g["pass"]), (0.0025, 0.0, False))
            with self.assertRaises(SystemExit):
                write_cell(tmp, "f1-n25-s9", 25, 20, (10, 10, 10, 10), (10, 10, 10), (10, 10, 10), (10, 10, 10))
                L.gate(["f1-n100-s9", "f1-n25-s9"])

    def test_an_unproved_rival_sets_a_second_gate_at_its_bound_and_both_must_pass(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # f1: OM-L 79 over best10 78; CG unproved at 76 with bound 80.4 -> min(80, ALL 80) = 80 -> d2 -1
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 76, 78), (70, 70, 76), (79, 77, 78),
                       unproved={"CG": 80.4})
            write_cell(tmp, "f2-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78))
            g = L.gate(["f1-n100-s9", "f2-n100-s9"])
            self.assertTrue(g["G"]["pass"])
            self.assertEqual(g["G2"]["sum"], 0)
            self.assertFalse(g["G2"]["pass"])
            self.assertFalse(g["pass"])
            self.assertEqual((g["cell"]["f1-n100-s9"]["d2"], g["cell"]["f1-n100-s9"]["best10_opt"]), (-1, 80))
            self.assertEqual(g["unproved"]["rivals@2b*"], 1)
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # a rule has no bound: ALL*; an unproved OM-L counts as found and sets no second gate
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78),
                       unproved={"T2": None, "OM-L": 90.0})
            write_cell(tmp, "f2-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78))
            g = L.gate(["f1-n100-s9", "f2-n100-s9"])
            self.assertEqual(g["cell"]["f1-n100-s9"]["best10_opt"], 80)
            self.assertEqual(g["G2"]["sum"], -1 + 1)
            with tempfile.TemporaryDirectory() as t2, roots(t2):
                write_cell(t2, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78),
                           unproved={"OM-L": 90.0})
                g = L.gate(["f1-n100-s9"])
                self.assertIsNone(g["G2"])
                self.assertEqual(g["cell"]["f1-n100-s9"]["d"], 1)

    def test_g_n4p_recounts_n3s_gate_and_adds_the_second_gate(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            write_cell(tmp, "f1-n100-s21", 100, 80, (75, 70, 70, 76), (70, 70, 77), (78, 70, 76), L3Z=78)
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 74), L3Z=75)
            n3 = json.loads(quiet(N.cmd_gate, ["f1-n100-s21", "f2-n100-s21"])[1])["scales"]["100"]
            mine = L.g_n4p(["f1-n100-s21", "f2-n100-s21"])
            self.assertEqual(mine["first"], n3["G-N4p"])
            self.assertEqual(mine["first"]["room"], 2 + 5)
            self.assertIsNone(mine["second"])
            self.assertTrue(mine["pass"])
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 74), L3Z=75,
                       unproved={"OM": 78.9})
            mine = L.g_n4p(["f1-n100-s21", "f2-n100-s21"])
            self.assertEqual((mine["second"]["room"], mine["unproved@2b*"]), (2 + 2, 1))
            self.assertTrue(mine["pass"])
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 74), L3Z=75,
                       unproved={"PF-G": 85.0})
            mine = L.g_n4p(["f1-n100-s21", "f2-n100-s21"])
            self.assertEqual(mine["second"]["room"], 2 + 0)
            self.assertFalse(mine["second"]["pass"])
            self.assertFalse(mine["pass"])
            self.assertTrue(mine["first"]["pass"])


# -- the freeze and ready ----------------------------------------------------------------------------------------------
TOY_DEV100 = ("f1-n100-s9", "f2-n100-s9")
TOY_DEV25 = ("f1-n25-s9", "f2-n25-s9") + TOY_DEV100
TOY_FRESH = ("f1-n100-s21", "f2-n100-s21")
LOCO_TABLE = {"f1-n100-s9": {"l15": {"logloss": 0.2}}, "f2-n100-s9": {"l15": {"logloss": 0.3}}}


def dev_files(tmp, om_l=(79, 71), grid=15):
    write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (om_l[0], 77, 78))
    write_cell(tmp, "f2-n100-s9", 100, 80, (70, 70, 70, 65), (66, 60, 60), (70, 60, 60), (om_l[1], 71, 69))
    n4 = os.path.join(tmp, "n4")
    for x in TOY_DEV25:
        write_json(os.path.join(n4, x, "n4.pairs.json"), {"U": 10, "sampled": 10, "seed": 1, "kinds": {"Z|B|0": [10, 4]}})
    for x in TOY_DEV100:
        write_json(os.path.join(n4, x, "n4.make.u1.json"), {"model": {"id": "pq-%s" % x}})
    write_json(os.path.join(n4, "loco.json"), {"grid": grid, "mean": {"l15": 0.2}, "below_kind": 2, "table": LOCO_TABLE})
    hand_model(os.path.join(n4, "final", "model.json"), list(TOY_DEV25), grid)


@contextlib.contextmanager
def dev_toy(tmp):
    with roots(tmp), swapped(L, DEV100=TOY_DEV100, DEV25=TOY_DEV25, FRESH=TOY_FRESH,
                             DEV_BEST10={"f1-n100-s9": 78, "f2-n100-s9": 70}, FROZEN=os.path.join(tmp, "frozen")):
        yield


class Freeze(unittest.TestCase):
    def test_goff_writes_the_four_files_once_and_checks_the_dev_cells_best10(self):
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            out = json.loads(quiet(L.cmd_goff)[1])
            self.assertTrue(out["pass"])
            fz = L.frozen_files()
            f = A.load(fz["freeze"])
            self.assertEqual(f["model_sha256"], L.sha256(fz["model"]))
            self.assertEqual(f["kind_sha256"], L.sha256(fz["kind"]))
            self.assertEqual(f["model_id"], L.Model(fz["model"]).id)
            with open(fz["model"], "rb") as a, open(os.path.join(tmp, "n4", "final", "model.json"), "rb") as b:
                self.assertEqual(a.read(), b.read())
            self.assertEqual(A.load(fz["kind"]), {"cells": list(TOY_DEV25), "counts": {"Z|B|0": [40, 16]},
                                                  "q": {"Z|B|0": 0.4}})
            g = A.load(fz["goff"])
            self.assertEqual((g["pass"], g["G"]["sum"], g["model_ids"]["f2-n100-s9"]), (True, 2, "pq-f2-n100-s9"))
            self.assertEqual((f["goff_pass"], f["grid"], f["cells"]), (True, 15, list(TOY_DEV25)))
            self.assertEqual((f["loco_table"], f["loco_mean"], f["loco_below_kind"]), (LOCO_TABLE, {"l15": 0.2}, 2))
            self.assertEqual((f["rows"], f["fails"], f["trees"], f["threads"]), (0, 0, 2, 2))
            self.assertEqual(f["sample"]["f1-n25-s9"], {"U": 10, "sampled": 10, "seed": 1})
            with self.assertRaises(SystemExit):
                quiet(L.cmd_goff)
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp, om_l=(78, 70))
            out = json.loads(quiet(L.cmd_goff)[1])
            self.assertFalse(out["pass"])                                   # a failed G-off is frozen too
            self.assertTrue(all(os.path.exists(p) for p in L.frozen_files().values()))
            self.assertFalse(A.load(L.frozen_files()["freeze"])["goff_pass"])
            os.remove(L.frozen_files()["goff"])
            with self.assertRaises(SystemExit):                             # model.json is there
                quiet(L.cmd_goff)
            self.assertFalse(os.path.exists(L.frozen_files()["goff"]))
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            with swapped(L, DEV_BEST10={"f1-n100-s9": 78, "f2-n100-s9": 71}):
                with self.assertRaises(SystemExit):
                    quiet(L.cmd_goff)
            self.assertFalse(any(os.path.exists(p) for p in L.frozen_files().values()))
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp, grid=63)
            hand_model(os.path.join(tmp, "n4", "final", "model.json"), list(TOY_DEV25), 15)
            with self.assertRaises(SystemExit):                             # not the grid loco chose
                quiet(L.cmd_goff)

    def test_ready_is_0_only_when_the_fresh_gate_geo_goff_freeze_and_git_all_hold(self):
        def fresh(tmp, best=(76, 75), check=None):
            write_cell(tmp, "f1-n100-s21", 100, 80, (75, 70, 70, best[0]), (70, 70, 70), (70, 70, 70), L3Z=75,
                       check=check)
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, best[1]), (70, 70, 70), (70, 70, 70), L3Z=75)
            p = os.path.join(tmp, "gate.n3.json")
            with open(p, "w") as f:
                f.write(quiet(N.cmd_gate, list(TOY_FRESH))[1])
            return p

        def ready(p):
            r, out = quiet(L.cmd_ready, p)
            return r, json.loads(out)["why"]
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            p = fresh(tmp)
            r, why = ready(p)
            self.assertEqual(r, 1)
            self.assertIn("model.json missing", why)
            quiet(L.cmd_goff)
            r, why = ready(p)
            self.assertEqual((r, why), (1, ["rl/data/n4 is not committed as in the tree"]))
            with swapped(L, committed=lambda paths: True):
                self.assertEqual(ready(p), (0, []))
                g3 = A.load(p)
                g3["scales"]["100"]["G-N4p"]["room"] += 1
                write_json(p + ".x", g3)
                self.assertIn("G-N4p recounted is not gate.n3.json's", ready(p + ".x")[1])
                for k in ("frac", "lower"):                                  # either number alone
                    g3 = A.load(p)
                    g3["scales"]["100"]["G-N4p"][k] += 0.0001
                    write_json(p + ".x", g3)
                    self.assertEqual(ready(p + ".x")[1], ["G-N4p recounted is not gate.n3.json's"], k)
                self.assertIn("G-N4p fails", ready(fresh(tmp, best=(79, 79)))[1])
                self.assertIn("G-geo fails", ready(fresh(tmp, check={"wrong": 500}))[1])
                p = fresh(tmp)
                g3 = A.load(p)
                g3["scales"]["100"]["G-geo"]["pass"] = False                 # the files pass, gate.n3.json does not
                write_json(p + ".g", g3)
                self.assertEqual(ready(p + ".g")[1], ["G-geo fails"])
                g3 = A.load(p)
                g3["scales"]["100"]["cells"] = list(TOY_FRESH[::-1])
                write_json(p + ".c", g3)
                self.assertEqual(ready(p + ".c")[1], ["gate.n3.json is not of the fresh cells"])
                mp = L.frozen_files()["model"]
                with open(mp, "rb") as f:
                    raw = f.read()
                with open(mp, "ab") as f:
                    f.write(b" ")
                self.assertEqual(ready(p)[1], ["freeze.json's sha256 is not the files'"])
                with open(mp, "wb") as f:
                    f.write(raw)
                self.assertEqual(ready(p), (0, []))
                with open(L.frozen_files()["kind"], "a") as f:
                    f.write(" ")
                self.assertEqual(ready(p)[1], ["freeze.json's sha256 is not the files'"])
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp, om_l=(78, 70))
            quiet(L.cmd_goff)
            with swapped(L, committed=lambda paths: True):
                self.assertEqual(ready(fresh(tmp))[1], ["G-off did not pass"])

    def test_committed_is_true_for_a_tracked_clean_file_only(self):
        self.assertTrue(L.committed([os.path.join(REPO, "scripts", "n3_geo.py")]))
        self.assertFalse(L.committed([os.path.join(REPO, "scripts", "no-such-file.py")]))
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "x.json")
            write_json(p, {})
            self.assertFalse(L.committed([p]))
        with tempfile.TemporaryDirectory() as tmp:
            def git(*a):
                subprocess.run(["git", "-C", tmp] + list(a), capture_output=True, text=True, check=True)
            git("init", "-q")
            p = os.path.join(tmp, "a.json")
            write_json(p, {"a": 1})
            git("add", "a.json")
            git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "a")
            with swapped(L, REPO=tmp):
                self.assertTrue(L.committed([p]))
                write_json(p, {"a": 2})
                self.assertFalse(L.committed([p]))                            # changed in the tree
                git("add", "a.json")
                self.assertFalse(L.committed([p]))                            # changed in the index


# -- the constants, the geometry, the kinds, loco and the rows by hand -------------------------------------------------
ORDER = os.path.join(REPO, "docs", "orders", "n4-learn-order.md")
FEATURES_ORDER = ("kc_W", "kc_Z", "kc_WZ", "kc_P", "ke_B", "ke_W", "ke_Z", "ke_WZ", "ke_P", "layer_c", "layer_e",
                  "same_layer", "dslot_c", "dslot_e", "pipe_c", "pipe_e", "od_c", "od_e", "need", "same_sys", "water",
                  "group", "chk_C-CLASH", "chk_C-SEG", "chk_C-SEP", "g_par", "vz", "vxy", "vlat", "tz_c", "tz_e", "cos",
                  "len_c", "len_e", "frac_c", "frac_e", "port_c", "port_e", "g_approx", "dz_new")      # F01-F40 (§3.3)


BEST10 = {"f1-n100-s9": 77, "f2-n100-s9": 87, "f3-n100-s9": 73, "f4-n100-s9": 74, "f5-n100-s9": 73,
          "f1-n100-s10": 80, "f2-n100-s10": 84, "f3-n100-s10": 77, "f4-n100-s10": 68, "f5-n100-s10": 68}   # best10, dev 100-run cells


def order_best10():
    """best10 of the dev 100-run cells, read from the order's table §2.1 (a tree that carries the record)."""
    out, inside = {}, False
    with open(ORDER, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("### "):
                inside = ln.startswith("### 2.1 ")
            m = re.match(r"\| (f[1-5]-n100-s\d+) \|((?: \d+ \|){10})\s*$", ln) if inside else None
            if m:
                out[m.group(1)] = int(m.group(2).split("|")[5])
    return out


class Pins(unittest.TestCase):
    def test_the_constants_are_the_orders(self):
        self.assertEqual((L.SAMPLE, L.SAG_C, L.STEP_MM, L.NEAR_MM, L.G_CLIP, L.A_MM, L.G_MIN, L.TIE_MM),
                         (300000, 1.0, 25.0, 50.0, 200.0, 1.0, 0.005, 1e-6))
        self.assertEqual(L.CHECKS, ("C-CLASH", "C-SEG", "C-SEP"))
        self.assertEqual((L.KC, L.KE), ((A.W, A.Z, A.W | A.Z, A.P), (0, A.W, A.Z, A.W | A.Z, A.P)))
        self.assertEqual(["kc_" + G.NAME[k] for k in L.KC] + ["ke_" + G.NAME[k] for k in L.KE], list(L.FEATURES[:9]))
        self.assertEqual(L.FEATURES, FEATURES_ORDER)
        self.assertEqual(L.F_, {f: i for i, f in enumerate(FEATURES_ORDER)})
        self.assertEqual(L.ARMS, ("OM-L", "OM-K", "OM-A"))
        self.assertEqual(L.TEN, ("T1", "T2", "T3", "T4", "PF", "CG", "OM", "PF-G", "CG-G", "OM-G"))
        fam = ("f1", "f2", "f3", "f4", "f5")
        self.assertEqual(L.DEV100, tuple("%s-n100-s%d" % (f, s) for s in (9, 10) for f in fam))
        self.assertEqual(L.DEV25, tuple("%s-n25-s%d" % (f, s) for s in (9, 10, 11) for f in fam) + L.DEV100)
        best = BEST10
        if os.path.exists(ORDER):                                             # the table the numbers were copied from
            self.assertEqual(order_best10(), BEST10)
        self.assertEqual(sorted(best), sorted(L.DEV100))
        self.assertEqual(L.DEV_BEST10, best)
        self.assertEqual(sum(best.values()), 761)

    def test_both_scripts_are_the_ones_under_test(self):
        here = os.path.normcase(os.path.abspath(SCRIPTS))
        for m in (L, TR):
            self.assertEqual(os.path.normcase(os.path.dirname(os.path.abspath(m.__file__))), here, m.__name__)
        self.assertIs(TR.L, L)


class HandGeometry(unittest.TestCase):
    def test_one_side_of_a_falling_path_and_a_pole_by_hand_both_ways_round(self):
        """X flat for 400 mm along +y, then falling 60 mm over 600 mm; Y a pole 50 mm to its right (+x) at y 800 from z 0
        to 200. The closest points: X's second piece at 2/3, (0, 800, 60), and Y at 0.3, (50, 800, 60)."""
        X = L.Path([line((0, 0, 100), (0, 400, 100)), line((0, 400, 100), (0, 1000, 40))])
        Y = L.Path([line((50, 800, 0), (50, 800, 200))])
        l1 = math.sqrt(600.0 ** 2 + 60.0 ** 2)
        self.assertEqual((X.ns, Y.ns, Y.step), (41, 8, 25.0))
        self.assertAlmostEqual(X.step, (400.0 + l1) / 41)
        bg = L.box_gaps(X, Y)
        o = L.orient(X, Y, bg)
        self.assertEqual((o[0], o[2]), (1, 0))
        self.assertLess(max(abs(o[1] - 2 / 3), abs(o[3] - 0.3), abs(o[4] - 50.0)), 1e-12)
        tz = 60.0 / l1
        want = (50.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, tz, 1.0, tz, 3 * X.step, 100.0, 3 / 41, 0.5, l1 / 3, 60.0,
                7.0)
        got = L.side_geo(X, Y, o, 3, 4, 7.0)
        self.assertEqual(len(got), 19)
        self.assertLess(max(abs(float(a) - b) for a, b in zip(got, want)), 1e-9)
        o2 = L.orient(Y, X, bg.T)
        self.assertEqual((o2[0], o2[2]), (0, 1))
        want2 = (-50.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, tz, tz, 100.0, 3 * X.step, 0.5, 3 / 41, 60.0, l1 / 3,
                 -3.0)
        got2 = L.side_geo(Y, X, o2, 4, 3, -3.0)
        self.assertLess(max(abs(float(a) - b) for a, b in zip(got2, want2)), 1e-9)

    def test_a_sample_h_away_is_near_and_a_box_gap_up_to_the_slack_above_the_distance_loses_nothing(self):
        X = L.Path([line((0, 0, 0), (0, 50, 0))])
        Y = L.Path([line((10, 0, 0), (10, 50, 0))])
        bg = L.box_gaps(X, Y)
        self.assertEqual((bg.tolist(), X.sp.tolist()), ([[10.0]], [[0.0, 12.5, 0.0], [0.0, 37.5, 0.0]]))
        self.assertEqual([L.near_count(X, Y, bg, h) for h in (10.0, 10.0 - 1e-9)], [2, 0])
        self.assertEqual(L.near_count(X, Y, bg + 5e-7, 10.0), 2)
        C = L.Path([line((0, -1000, 0), (0, 0, 0)), line((0, 0, 0), (0, 1000, 0))])     # box gaps = distances, 10 mm
        D = L.Path([line((-1000, 0, 10), (1000, 0, 10))])
        bg = L.box_gaps(C, D)
        self.assertEqual(bg.tolist(), [[10.0], [10.0]])
        o = L.orient(C, D, bg)
        self.assertEqual(o, (0, 1.0, 0, 0.5, 10.0))
        self.assertEqual(L.orient(C, D, bg + 5e-7), o)
        self.assertEqual((L.cap_gap(C, D, bg, o), L.cap_gap(C, D, bg + 5e-7, o)), (10.0, 10.0))
        for h in (16.0, 40.0, 200.0):
            self.assertEqual(L.near_count(C, D, bg + 5e-7, h), L.near_count(C, D, bg, h))

    def test_a_path_of_no_length_and_the_left_normal_of_a_steep_piece(self):
        P = L.Path([line((1, 2, 3), (1, 2, 3))])
        self.assertEqual((P.L, P.ns, P.step, P.sp.tolist(), P.si.tolist()), (0.0, 1, 0.0, [[1.0, 2.0, 3.0]], [0]))
        self.assertEqual((P.t.tolist(), P.nl.tolist(), P.cum.tolist()), ([[0, 0, 0]], [[0, 0, 0]], [0.0, 0.0]))
        for q in ((0, 1, 10), (0, 1e-7, 10)):                                # horizontal parts of 0.1 and 1e-8
            self.assertTrue(np.allclose(L.Path([line((0, 0, 0), q)]).nl, [[-1, 0, 0]], rtol=0, atol=1e-15), q)
        self.assertEqual(L.Path([line((0, 0, 0), (0, 1e-11, 10))]).nl.tolist(), [[0, 0, 0]])       # 1e-12: vertical

    def test_segments_about_n3s_point_threshold_are_n3s_bit_for_bit(self):
        rnd = random.Random(13)
        for _ in range(10):
            p1, q1 = rand_segs(rnd, 8)
            p2, q2 = rand_segs(rnd, 6)
            for i, ln in enumerate((1e-6, 2e-5, 3e-5, 4e-5, 1e-4)):          # |d|^2 1e-12, 4e-10, 9e-10, 1.6e-9, 1e-8
                q1[i] = p1[i] + T3.unit([rnd.uniform(-1, 1) for _ in range(3)]) * ln
                if i < 4:
                    q2[i] = p2[i] + T3.unit([rnd.uniform(-1, 1) for _ in range(3)]) * ln
            d, s, t = L.seg_pair(p1[:, None, :], q1[:, None, :], p2[None, :, :], q2[None, :, :])
            self.assertTrue(np.array_equal(d, N.seg_dist(p1, q1, p2, q2)))


def kind_rows(kinds, g=None, cos=None):
    """Rows of 40 zeros but their kinds (kc, ke, same layer), and g_approx and cos when given."""
    X = np.zeros((len(kinds), len(L.FEATURES)))
    for r, (kc, ke, same) in enumerate(kinds):
        X[r, L.KC.index(kc)] = 1.0
        X[r, 4 + L.KE.index(ke)] = 1.0
        X[r, L.F_["same_layer"]] = same
    for f, v in (("g_approx", g), ("cos", cos)):
        if v is not None:
            X[:, L.F_[f]] = v
    return X


class Kinds(unittest.TestCase):
    def test_kind_counts_q_rows_and_q_rule_by_hand(self):
        B, W, Z, WZ, P = 0, A.W, A.Z, A.W | A.Z, A.P
        X = kind_rows([(Z, B, 0), (Z, B, 1), (P, P, 1), (W, WZ, 0), (Z, B, 0)])
        y = np.array([1, 0, 1, 0, 0])
        kc, ke, same = L.kind_codes(X)
        self.assertEqual((kc.tolist(), ke.tolist(), same.tolist()),
                         ([Z, Z, P, W, Z], [B, B, P, WZ, B], [False, True, True, False, False]))
        self.assertEqual(list(L.kind_counts(X, y).items()),
                         [("P|P|1", [1, 1]), ("W|WZ|0", [1, 0]), ("Z|B|0", [2, 1]), ("Z|B|1", [1, 0])])
        self.assertEqual(L.q_rows(X, {"Z|B|0": 0.25, "P|P|1": 0.5}).tolist(), [0.25, 1.0, 0.5, 1.0, 0.25])
        pt = L.prior_table()
        self.assertEqual(len(pt), len(G.Q))
        self.assertEqual((pt["Z|B|0"], pt["W|Z|0"], pt["P|P|1"], pt["WZ|Z|1"]),
                         (G.Q[("Z", "B", False)], G.Q[("W", "Z", False)], G.Q[("P", "P", True)], G.Q[("WZ", "Z", True)]))
        self.assertNotIn("Z|B|1", pt)
        zb, wz = G.Q[("Z", "B", False)], G.Q[("W", "Z", False)]
        self.assertNotIn(1.0, (zb, wz))
        Xr = kind_rows([(Z, B, 0), (Z, B, 0), (W, Z, 0), (Z, B, 0), (Z, B, 0)], g=[-1.5, -1.0, 0.999, 1.0, 5.0])
        self.assertEqual(L.q_rule(Xr).tolist(), [1.0, zb, wz, 0.0, 0.0])

    def test_a_value_at_its_cut_goes_left_and_a_nan_the_way_its_node_says(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = L.Model(hand_model(os.path.join(tmp, "m.json")))
            X = np.full((3, 40), 0.5)
            X[1] = np.nan
            X[2] = np.nextafter(0.5, 1.0)
            self.assertEqual(m.proba(X).tolist(), [float(L.expit(0.1 + 2.5 + 0.3)), float(L.expit(0.1 + 2.5 - 0.3)),
                                                   float(L.expit(0.1 - 2.5 - 0.3))])
            self.assertEqual(m.proba(X, chunk=1).tolist(), m.proba(X).tolist())
            self.assertEqual((m.base, len(m.trees)), (0.1, 2))


LOCO_KINDS = {"f1-n25-s9": {"Z|B|0": [10, 2]}, "f2-n25-s9": {"Z|B|0": [10, 6], "P|P|1": [4, 4]},
              "f1-n100-s9": {"Z|B|0": [30, 3], "P|P|1": [2, 1]}, "f2-n100-s9": {"Z|B|0": [10, 4], "P|P|1": [6, 2]}}
LOCO_FOLD = {"f1-n100-s9": {"cells": ["f2-n25-s9", "f2-n100-s9"], "counts": {"P|P|1": [10, 6], "Z|B|0": [20, 10]},
                            "q": {"P|P|1": 0.6, "Z|B|0": 0.5}},
             "f2-n100-s9": {"cells": ["f1-n25-s9", "f1-n100-s9"], "counts": {"P|P|1": [2, 1], "Z|B|0": [40, 5]},
                            "q": {"P|P|1": 0.5, "Z|B|0": 0.125}}}


def loco_toy(tmp, cut63=-5.0, cut15=0.5):
    """The dev toy's n4.pairs.json (their kinds), the samples of its two 100-run cells (in f1 one row the cut -5 tells
    apart from the cut 0.5, in f2 none) and the hand models of both folds: cut15 at 15 leaves, cut63 at 63."""
    n4 = os.path.join(tmp, "n4")
    Z, P = A.Z, A.P
    sample = {"f1-n100-s9": ([(Z, 0, 0)] * 3 + [(P, P, 1)], [-10.0, -1.0, 3.0, -8.0], [0.2, 0.2, 0.9, 0.9], [1, 0, 0, 1]),
              "f2-n100-s9": ([(Z, 0, 0), (P, P, 1), (Z, 0, 0)], [-7.0, -6.0, 2.0], [0.2, 0.2, 0.9], [1, 1, 0])}
    for x in TOY_DEV25:
        pj = {"kinds": LOCO_KINDS[x]}
        if x in sample:
            kinds, g, cos, y = sample[x]
            p = os.path.join(n4, x, "n4.pairs.npz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "xb") as f:
                np.savez(f, X=kind_rows(kinds, g, cos), y=np.array(y, np.int8))
            pj["npz_sha256"] = L.sha256(p)
        write_json(os.path.join(n4, x, "n4.pairs.json"), pj)
    for h in TOY_DEV100:
        hand_model(os.path.join(n4, "loco", "%s.l15.json" % h), LOCO_FOLD[h]["cells"], 15, cut=cut15)
        hand_model(os.path.join(n4, "loco", "%s.l63.json" % h), LOCO_FOLD[h]["cells"], 63, cut=cut63)
    return n4


class Loco(unittest.TestCase):
    def test_loco_scores_each_held_out_cell_by_its_folds_kinds_the_prior_and_both_grids_and_picks_the_grid(self):
        """cut63 -5 is better than 0.5 on f1 (its row at g -1, y 0) and the same on f2: 63; the same models tie: 15; cut
        -100 is worse: 15. The chosen grid is below the fold's kind table on both cells at 63, on f2 only at 15. Cut15
        -6.5 (and cut63 -100): 15, below the kind table on both cells but on f2 above the prior (0.778 > 0.475)."""
        for cut63, cut15, grid, below in ((-5.0, 0.5, 63, 2), (0.5, 0.5, 15, 1), (-100.0, 0.5, 15, 1),
                                          (-100.0, -6.5, 15, 2)):
            with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
                n4 = loco_toy(tmp, cut63, cut15)
                r, out = quiet(L.cmd_loco)
                self.assertEqual(r, 0)
                lo = A.load(os.path.join(n4, "loco.json"))
                self.assertEqual((lo["cells"], lo["grid"], lo["below_kind"]), (list(TOY_DEV100), grid, below),
                                 (cut63, cut15))
                self.assertEqual(json.loads(out)["grid"], grid)
                want, models = {}, {}
                for h in TOY_DEV100:
                    self.assertEqual(A.load(os.path.join(n4, "loco", "%s.kind.json" % h)), LOCO_FOLD[h])
                    with np.load(os.path.join(n4, h, "n4.pairs.npz")) as z:
                        X, y = z["X"], z["y"]
                    want[h] = {"kind": L.metrics(L.q_rows(X, LOCO_FOLD[h]["q"]), y),
                               "prior": L.metrics(L.q_rows(X, L.prior_table()), y)}
                    models[h] = {}
                    for g in L.GRID:
                        m = L.Model(os.path.join(n4, "loco", "%s.l%d.json" % (h, g)))
                        want[h]["l%d" % g] = L.metrics(m.proba(X), y)
                        models[h]["l%d" % g] = {"id": m.id, "sha256": m.sha256, "trees": 2}
                self.assertEqual(lo["table"], json.loads(json.dumps(want)))
                self.assertEqual(lo["models"], models)
                self.assertEqual(lo["mean"], {k: sum(want[h][k]["logloss"] for h in TOY_DEV100) / 2
                                              for k in ("l15", "l63", "kind", "prior")})
                self.assertNotEqual(want["f1-n100-s9"]["kind"], want["f1-n100-s9"]["prior"])
                if cut15 != 0.5:                                            # the prior would say 1
                    self.assertEqual(sum(want[h]["l15"]["logloss"] < want[h]["prior"]["logloss"] for h in TOY_DEV100), 1)

    def test_loco_refuses_another_kind_table_a_model_of_another_fold_or_grid_a_changed_sample_and_a_second_run(self):
        h = "f2-n100-s9"

        def kp(n4):
            return os.path.join(n4, "loco", "%s.kind.json" % h)

        def changed(n4):
            with open(os.path.join(n4, h, "n4.pairs.npz"), "ab") as f:
                f.write(b"\0")
        for change in (lambda n4: write_json(kp(n4), dict(LOCO_FOLD[h], q={"P|P|1": 0.5, "Z|B|0": 0.25})),
                       lambda n4: hand_model(os.path.join(n4, "loco", "%s.l15.json" % h), ["f1-n25-s9"], 15),
                       lambda n4: hand_model(os.path.join(n4, "loco", "%s.l63.json" % h), LOCO_FOLD[h]["cells"], 15),
                       changed):
            with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
                n4 = loco_toy(tmp)
                change(n4)
                with self.assertRaises(SystemExit):
                    quiet(L.cmd_loco)
                self.assertFalse(os.path.exists(os.path.join(n4, "loco.json")))
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):          # the fold's own kind table is taken as it is
            n4 = loco_toy(tmp)
            write_json(kp(n4), LOCO_FOLD[h])
            self.assertEqual(quiet(L.cmd_loco)[0], 0)
            with self.assertRaises(SystemExit):
                quiet(L.cmd_loco)


def far_and_wide():
    """Cable 0 (lv_power, od 20) along +y at x 0, with a Z child; cable 1 (lv_signal, od 12) across it at z 10; cable 2
    (lv_power, od 400) across it at y 500, z 0; cable 3 (lv_signal, od 12) along +y at x 1500, with a Z child. Ids 0, 1
    (cable 0's B and Z), 2, 3, 4, 5 (cable 3's B and Z). The rows of B: (0, 2) C-SEG one way round and C-CLASH the
    other, (0, 3) C-CLASH (od 400 across), (0, 4) C-SEP 1.5 m apart, (2, 4) a name outside CHECKS 500 mm apart."""
    runs = [T3.cable("lv_power", 20.0), T3.cable("lv_signal", 12.0), T3.cable("lv_power", 400.0),
            T3.cable("lv_signal", 12.0)]
    paths = [{0: [line((0, -1000, 0), (0, 1000, 0))]}, {0: [line((-1000, 0, 10), (1000, 0, 10))]},
             {0: [line((-1000, 500, 0), (1000, 500, 0))]}, {0: [line((1500, -1000, 0), (1500, 1000, 0))]}]
    made = made_cell(runs, paths, [[(0, 0, 0), (0, 0, 1)], [(0, 0, 0)], [(0, 0, 0)], [(0, 0, 0), (0, 0, 1)]])
    fails = made[2]
    truth = {k: fails.get(k) for k in ((0, 2), (2, 0), (0, 3), (0, 4), (2, 4))}
    fails[(0, 2)] = "C-SEG"
    fails[(0, 4)] = fails[(4, 0)] = "C-SEP"
    fails[(2, 4)] = fails[(4, 2)] = "C-FILL"
    return made, truth


class Rows(unittest.TestCase):
    def test_feat_refuses_a_kind_outside_b_w_z_wz_and_p(self):
        for k in (A.P | A.Z, A.P | A.W, 8):
            with self.assertRaises(SystemExit):
                L.Feat(SimpleNamespace(K=[0, A.W, A.Z, k], cell="f9-n25-s0"), None)

    def test_g_par_is_cut_at_200_mm_either_way_and_a_row_takes_the_check_of_its_pair_lower_id_first(self):
        made, truth = far_and_wide()
        self.assertEqual(truth, {(0, 2): "C-CLASH", (2, 0): "C-CLASH", (0, 3): "C-CLASH", (0, 4): None, (2, 4): None})
        with toy(made, n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            self.assertEqual([G.NAME[k] for k in c.K], ["B", "Z", "B", "B", "B", "Z"])
            self.assertEqual((c.ufail[(0, 2)], c.ufail[(2, 0)]), ("C-SEG", "C-CLASH"))
            F = L.Feat(c, meta)
            got = list(zip(F.c.tolist(), F.e.tolist()))
            self.assertEqual(got, [(1, 2), (1, 3), (1, 4), (1, 5), (5, 0), (5, 1), (5, 2)])
            row = [dict(zip(L.FEATURES, x)) for x in F.X.tolist()]
            self.assertEqual([tuple(r["chk_" + n] for n in L.CHECKS) for r in row],
                             [(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 0)])
            self.assertAlmostEqual(row[0]["g_par"], 10.0 - 16.0 - 49.95)
            self.assertEqual([r["g_par"] for r in row[1:]], [-200.0] + [200.0] * 5)
            self.assertEqual(L.labels(c, F).tolist(), [1, 1, 0, 0, 0, 0, 0])

    def test_pairs_refuses_either_file_there(self):
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp, DEV25=("f9-n25-s0",)):
            d = os.path.join(tmp, "f9-n25-s0")
            for name in ("n4.pairs.npz", "n4.pairs.json"):
                p = os.path.join(d, name)
                write_json(p, {})
                with self.assertRaises(SystemExit) as cm:
                    L.cmd_pairs("f9-n25-s0")
                self.assertEqual(cm.exception.code, "exists: %s" % p)
                os.remove(p)


# -- the guards the mutation table asked for ---------------------------------------------------------------------------
def crossing_late_parent():
    """crossing() with each run's candidates in another order: cable 0's Z first (id 0; its parent, B at slot 0, is id 1),
    cable 1's Z at layer -1 first (id 5; its parent is id 6). A parent's id above its kid's."""
    runs = [T3.cable("lv_power", 20.0), T3.cable("lv_signal", 12.0)]
    p0 = [line((0, -1000, 0), (0, 0, 0)), line((0, 0, 0), (0, 1000, 0))]
    p1 = [line((-1000, 0, 10), (1000, 0, 10))]
    return made_cell(runs, [{0: p0}, {0: p1}], [[(0, 0, 1), (0, 0, 0), (0, 2, 0), (0, 3, 0), (0, 3, -1)],
                                                 [(0, 0, -1), (0, 0, 0), (0, 0, 1)]])


def apart():
    """crossing() with cable 1 at z 5000 and each run's B with one Z child: no pair of B fails, U has no rows."""
    runs = [T3.cable("lv_power", 20.0), T3.cable("lv_signal", 12.0)]
    p0 = [line((0, -1000, 0), (0, 0, 0)), line((0, 0, 0), (0, 1000, 0))]
    p1 = [line((-1000, 0, 5000), (1000, 0, 5000))]
    return made_cell(runs, [{0: p0}, {0: p1}], [[(0, 0, 0), (0, 0, 1)], [(0, 0, 0), (0, 0, 1)]])


class Guards(unittest.TestCase):
    def test_the_rows_are_in_id_order_when_a_parent_is_made_after_its_kids(self):
        made = crossing_late_parent()
        with toy(made, n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            self.assertEqual([G.NAME[k] for k in c.K], ["Z", "B", "B", "W", "WZ", "Z", "B", "Z"])
            F = L.Feat(c, meta)
            got = list(zip(F.c.tolist(), F.e.tolist()))
            self.assertEqual(got[:7], [(0, 5), (0, 6), (0, 7), (5, 0), (5, 1), (7, 0), (7, 1)])
            want = brute_rows(c, meta, made[5])
            self.assertEqual(got, [(x, e) for x, e, _ in want])
            self.assertLess(float(np.abs(F.X - np.array([w for *_, w in want])).max()), 1e-9)

    def test_made_counts_the_masters_whole_batch_past_L(self):
        with toy(T3.geo_cell(1)) as t:
            c, meta = cell_meta(t)
            _, qt, _ = arm_tables(c, meta, hand_model(os.path.join(t.n4, "m.json"), cut=-60.0))
            r = L.run_arm(c, meta, 1, qt["OM-L"])
            self.assertEqual((len(r["order"]), r["made"], r["path"][-1]["made"]), (1, 2, 2))
            self.assertEqual((r["digest"], r["kinds"]), (G.digest(r["order"]), {G.NAME[c.K[r["order"][0]]]: 1}))  # L's

    def test_sources_reads_the_grid_loco_chose_and_for_a_fresh_cell_the_frozen_files(self):
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp, FROZEN=os.path.join(tmp, "fz")):
            for g in (63, 15):
                write_json(os.path.join(tmp, "loco.json"), {"grid": g})
                self.assertEqual(L.sources("f3-n100-s10"), (os.path.join(tmp, "loco", "f3-n100-s10.l%d.json" % g),
                                                            os.path.join(tmp, "loco", "f3-n100-s10.kind.json")))
            with swapped(L, frozen_ok=lambda: []):
                self.assertEqual(L.sources("f5-n100-s22"), (os.path.join(tmp, "fz", "model.json"),
                                                            os.path.join(tmp, "fz", "kind.json")))
            with swapped(L, frozen_ok=lambda: ["G-off did not pass"]):
                with self.assertRaises(SystemExit) as cm:
                    L.sources("f5-n100-s22")
                self.assertIn("G-off did not pass", str(cm.exception.code))

    def test_a_model_or_a_kind_table_of_the_cell_or_its_twin_is_refused(self):
        def ok(cell, mc, kc):
            L.model_cells_ok(cell, SimpleNamespace(meta={"cells": mc}, path="m.json"), {"cells": kc})
        rest = [x for x in L.DEV25 if x not in ("f1-n100-s9", "f1-n25-s9")]
        ok("f1-n100-s9", rest, rest)
        ok("f1-n100-s21", list(L.DEV25), list(L.DEV25))                # a fresh cell's twin is no dev cell
        for x in ("f1-n25-s9", "f1-n100-s9"):
            for mc, kc in ((rest + [x], rest), (rest, rest + [x])):
                with self.assertRaises(SystemExit):
                    ok("f1-n100-s9", mc, kc)

    def test_make_and_repeat_return_1_when_an_arm_asked_outside_U(self):
        real = L.run_arm

        def leaky(cell, meta, L_, qtab):
            r = real(cell, meta, L_, qtab)
            if qtab is not None:
                r["outside"] += 1
            return r
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            with swapped(L, run_arm=leaky):
                self.assertEqual(quiet(L.cmd_make, t.cell)[0], 1)
            mk = A.load(os.path.join(t.n4, t.cell, "n4.make.u1.json"))
            self.assertEqual((mk["outside"], [mk["arms"][a]["outside"] for a in L.ARMS]), (3, [1, 1, 1]))
            r, out = quiet(L.cmd_repeat, t.cell)
            rp = json.loads(out)
            self.assertEqual((r, rp["outside"], rp["off_is_n3"]), (0, {a: 0 for a in L.ARMS}, True))
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            self.assertEqual(quiet(L.cmd_make, t.cell)[0], 0)
            with swapped(L, run_arm=leaky):
                r, out = quiet(L.cmd_repeat, t.cell)
            rp = json.loads(out)
            self.assertEqual((r, rp["same"], rp["off_is_n3"], rp["outside"]),
                             (1, {a: True for a in L.ARMS}, True, {a: 1 for a in L.ARMS}))
            # read names every reading above all_known and counts the legalized and the unproved ones
            real_cell, real_solve = G.Cell, A.solve_set
            calls = []

            def cell_(*a, **kw):
                x = real_cell(*a, **kw)
                x.tgen = dict(x.tgen, all_known=-1)
                return x

            def solve_(*a):
                s, info = real_solve(*a)
                calls.append(a)
                return s, (dict(info, status="FEASIBLE", legalized=3) if len(calls) == 2 else info)
            with swapped(G, Cell=cell_), swapped(A, solve_set=solve_):
                quiet(L.cmd_read, t.cell, 30.0, WORKERS, 1)
            rd = A.load(os.path.join(t.n4, t.cell, "n4.read.u1.json"))
            self.assertEqual(len(calls), 3 * len(A.BUDGETS))
            self.assertEqual(rd["above_all"], sorted("%s@%s" % (a, b) for a in L.ARMS for b in A.BUDGETS))
            self.assertEqual((rd["legalized"], rd["unproved"], rd["all_known"]), (3, 1, -1))
            self.assertEqual((rd["arms"]["OM-L"]["at"]["2b*"]["status"], rd["arms"]["OM-L"]["at"]["2b*"]["legalized"]),
                             ("FEASIBLE", 3))

    def test_a_gate_at_its_line_with_a_lower_bound_of_0_fails_and_counts_and_costs_are_its_cells(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # f1 d +2 over 100 runs, f2 d 0 over 200: 2 / 300 >= 0.5 %, but a resample of f2 alone has 0
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (80, 77, 78))
            write_cell(tmp, "f2-n100-s9", 200, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (78, 77, 78))
            for x, extra in (("f1-n100-s9", {"above_all": ["OM-L@8b*"], "legalized": 2, "unproved": 3}),
                             ("f2-n100-s9", {"above_all": ["OM-K@4b*", "OM-A@8b*"], "legalized": 1, "unproved": 2})):
                p = os.path.join(tmp, "n4", x, "n4.read.u1.json")
                r4 = A.load(p)
                r4.update(extra)
                r4["arms"]["OM-L"]["cost"]["b*"] = {"pool_s": 9.0, "rows": 9, "row_s": 9.0}
                write_json(p, r4)
            g = L.gate(["f1-n100-s9", "f2-n100-s9"])
            self.assertEqual(g["G"], {"sum": 2, "frac": round(2 / 300, 6), "lower": 0.0, "pass": False, "need": 2})
            self.assertFalse(g["pass"])
            self.assertEqual((g["above_all"], g["legalized"], g["unproved"]), (3, 3, {"arms": 3 + 2, "rivals@2b*": 0}))
            self.assertEqual(g["cost_2b*"]["OM-L"], {"pool_s": 2.0, "rows": 4, "row_s": 6.0})

    def test_g_n4p_is_n3s_gate_to_the_digit(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # f1 room 2 (PF-G 78 over L3Z 77), f2 room 5 (best 75 = L3Z): 7 of 201 runs
            write_cell(tmp, "f1-n100-s21", 103, 80, (75, 70, 70, 76), (70, 70, 77), (78, 70, 76), L3Z=77)
            write_cell(tmp, "f2-n100-s21", 98, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 74), L3Z=75)
            n3 = json.loads(quiet(N.cmd_gate, list(TOY_FRESH))[1])["scales"]["100"]
            mine = L.g_n4p(list(TOY_FRESH))
            self.assertEqual(mine["first"], n3["G-N4p"])
            self.assertEqual((mine["first"]["room"], mine["first"]["frac"]), (7, 0.0348))
            # f2's L3Z 77 above its best of the ten (75): its room is ALL* - L3Z = 3, not 5
            write_cell(tmp, "f2-n100-s21", 98, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 74), L3Z=77)
            n3 = json.loads(quiet(N.cmd_gate, list(TOY_FRESH))[1])["scales"]["100"]
            mine = L.g_n4p(list(TOY_FRESH))
            self.assertEqual(mine["first"], n3["G-N4p"])
            self.assertEqual((mine["first"]["room"], mine["first"]["frac"]), (2 + 3, round(5 / 201, 4)))

    def test_ready_needs_the_files_g_geo_as_well_as_gate_n3_jsons(self):
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            write_cell(tmp, "f1-n100-s21", 100, 80, (75, 70, 70, 76), (70, 70, 70), (70, 70, 70), L3Z=75)
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 70), L3Z=75)
            p = os.path.join(tmp, "gate.n3.json")
            with open(p, "w") as f:
                f.write(quiet(N.cmd_gate, list(TOY_FRESH))[1])
            ck = os.path.join(tmp, "n3", "f1-n100-s21", "n3.check.u1.json")
            write_json(ck, dict(A.load(ck), wrong=500))               # the files fail, gate.n3.json passes
            quiet(L.cmd_goff)
            with swapped(L, committed=lambda paths: True):
                self.assertEqual(json.loads(quiet(L.cmd_ready, p)[1])["why"], ["G-geo fails"])

    def test_frozen_ok_asks_git_about_the_four_files(self):
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            quiet(L.cmd_goff)
            seen = []
            with swapped(L, committed=lambda paths: seen.append(sorted(paths)) or True):
                self.assertEqual(L.frozen_ok(), [])
            self.assertEqual(seen, [sorted(L.frozen_files().values())])

    def test_fit_trains_on_the_cells_in_dev_order(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(400, 40))
        y = (X[:, L.F_["g_approx"]] < 0).astype(np.int64)
        with swapped(L, load_pairs=lambda x: (X, y)):
            model = TR.fit(["f1-n25-s10", "f1-n25-s9"], 15)[0]
        self.assertEqual((model["cells"], model["rows"]), (["f1-n25-s9", "f1-n25-s10"], 800))

    def test_repeat_refuses_n3s_make_of_other_inputs_or_of_another_L(self):
        for change in (lambda n3: n3["inputs"].update(pool="0" * 16), lambda n3: n3.update(L=n3["L"] + 1)):
            with toy(T3.geo_cell(1), cell=DEV_TOY, n3=True) as t:
                loco_files(t.n4, t.cell)
                quiet(L.cmd_make, t.cell)
                p = os.path.join(t.n3, t.cell, "n3.make.u1.json")
                n3 = A.load(p)
                change(n3)
                write_json(p, n3)
                with self.assertRaises(SystemExit):
                    quiet(L.cmd_repeat, t.cell)
                self.assertFalse(os.path.exists(os.path.join(t.n4, t.cell, "n4.repeat.u1.json")))

    def test_g_geo_sums_the_cells_and_fails_over_either_line_or_on_a_moved_port(self):
        def geo(*checks):
            with tempfile.TemporaryDirectory() as tmp, roots(tmp):
                for x, ck in zip(TOY_FRESH, checks):
                    write_cell(tmp, x, 100, 80, (70, 70, 70, 70), (70, 70, 70), (70, 70, 70), check=ck)
                return L.g_geo(list(TOY_FRESH))
        self.assertEqual(geo({"wrong": 1, "unknown_fail": 20}, {"wrong": 1, "unknown_fail": 20}),
                         {"fail_rows": 2000, "wrong": 2, "unknown_fail": 40, "pass": True})       # 0.1 % and 2 %: in
        self.assertFalse(geo({"wrong": 2}, {"wrong": 1})["pass"])
        self.assertFalse(geo({"unknown_fail": 21}, {"unknown_fail": 20})["pass"])
        self.assertFalse(geo({}, {"moved": {"n": 3, "max_mm": 0.5, "off": 1}})["pass"])
        self.assertFalse(geo({"fail_rows": 0}, {"fail_rows": 0})["pass"])
        self.assertTrue(geo({}, {})["pass"])

    def test_goff_refuses_a_final_model_of_other_cells_and_freezes_what_it_was_trained_with(self):
        for cells in (list(TOY_DEV25)[::-1], list(TOY_DEV25)[1:]):
            with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
                dev_files(tmp)
                hand_model(os.path.join(tmp, "n4", "final", "model.json"), cells, 15)
                with self.assertRaises(SystemExit):
                    quiet(L.cmd_goff)
                self.assertFalse(any(os.path.exists(p) for p in L.frozen_files().values()))
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            p = os.path.join(tmp, "n4", "final", "model.json")
            m = A.load(p)
            m.update(params={"max_iter": 7}, sklearn="1.x", numpy="2.x", threads=3, rows=11, fails=4)
            write_json(p, m)
            quiet(L.cmd_goff)
            f = A.load(L.frozen_files()["freeze"])
            self.assertEqual((f["params"], f["sklearn"], f["numpy"], f["threads"], f["rows"], f["fails"]),
                             ({"max_iter": 7}, "1.x", "2.x", 3, 11, 4))

    def test_the_room_below_l3z_is_never_negative(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # ALL 80, L3Z 75: best10 78 (OM) and OM-L 79 are both above L3Z
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), (79, 77, 78), L3Z=75)
            g = L.gate(["f1-n100-s9"])
            self.assertEqual(g["split"], {"room 10": 2, "room 11": 1, "room P 10": 2, "room P 11": 1, "room noP 10": 0,
                                          "room noP 11": 0, "closed": 1, "closed P": 1, "closed noP": 0})

    def test_ready_says_g_n4p_fails_when_only_its_second_gate_does(self):
        with tempfile.TemporaryDirectory() as tmp, dev_toy(tmp):
            dev_files(tmp)
            # f1 room 4 (T4 76 over L3Z 75), f2 room 5 (best 75); PF-G unproved at 85 on f2: its room at the bound is 0
            write_cell(tmp, "f1-n100-s21", 100, 80, (75, 70, 70, 76), (70, 70, 70), (70, 70, 70), L3Z=75)
            write_cell(tmp, "f2-n100-s21", 100, 80, (75, 70, 70, 75), (70, 70, 70), (70, 70, 70), L3Z=75,
                       unproved={"PF-G": 85.0})
            p = os.path.join(tmp, "gate.n3.json")
            with open(p, "w") as f:
                f.write(quiet(N.cmd_gate, list(TOY_FRESH))[1])
            quiet(L.cmd_goff)
            with swapped(L, committed=lambda paths: True):
                r, out = quiet(L.cmd_ready, p)
            o = json.loads(out)
            self.assertEqual((r, o["why"], o["ready"]), (1, ["G-N4p fails"], False))
            self.assertEqual((o["G-N4p"]["first"]["pass"], o["G-N4p"]["second"]["pass"]), (True, False))

    def test_one_exits_when_the_file_does_not_predict_as_sklearn(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(500, 40))
        y = (X[:, L.F_["g_approx"]] < 0).astype(np.int64)
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp, load_pairs=lambda x: (X, y)), \
                swapped(TR, check=lambda path, X_, clf: (1, "pq-0")):
            p = os.path.join(tmp, "m.json")
            with self.assertRaises(SystemExit):
                quiet(TR.one, p, ["f1-n25-s9"], 15)
            self.assertTrue(os.path.exists(p))

    def test_rel_is_the_path_in_the_repository_with_forward_slashes(self):
        self.assertEqual(L.rel(os.path.join(REPO, "scripts", "n3_geo.py")), "scripts/n3_geo.py")

    def test_a_cell_without_a_failing_pair_of_b_has_no_rows_of_40_columns(self):
        with toy(apart(), n1_outputs=False) as t:
            c, meta = cell_meta(t, outputs=False)
            self.assertEqual(L.bb_pairs(c), [])
            F = L.Feat(c, meta)
            self.assertEqual((F.n_bb, F.n_side, F.X.shape, F.c.shape, F.e.shape), (0, 0, (0, 40), (0,), (0,)))
            self.assertEqual(L.Model(hand_model(os.path.join(t.n4, "m.json"))).proba(F.X).shape, (0,))

    def test_kind_table_and_load_pairs_read_the_root_they_are_given(self):
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=os.path.join(tmp, "not-here")):
            p = os.path.join(tmp, "x", "n4.pairs.npz")
            os.makedirs(os.path.dirname(p))
            X = np.arange(80.0).reshape(2, 40)
            with open(p, "xb") as f:
                np.savez(f, X=X, y=np.array([0, 1], np.int8))
            write_json(os.path.join(tmp, "x", "n4.pairs.json"), {"kinds": {"Z|B|0": [4, 1]}, "npz_sha256": L.sha256(p)})
            self.assertEqual(L.kind_table(["x"], root=tmp),
                             {"cells": ["x"], "counts": {"Z|B|0": [4, 1]}, "q": {"Z|B|0": 0.25}})
            X2, y2 = L.load_pairs("x", root=tmp)
            self.assertTrue(np.array_equal(X2, X))
            self.assertEqual(y2.tolist(), [0, 1])

    def test_repeat_makes_the_orders_at_makes_L(self):
        """The toy's orders end before L = 8 b*, so make's L is cut to 1 (each arm's and N-3's OM-G's first candidate):
        repeat makes every order at that L."""
        with toy(T3.geo_cell(2), cell=DEV_TOY, n3=True) as t:
            loco_files(t.n4, t.cell)
            quiet(L.cmd_make, t.cell)
            p = os.path.join(t.n4, t.cell, "n4.make.u1.json")
            mk = A.load(p)
            mk["L"] = 1
            for a in L.ARMS:
                o = mk["arms"][a]["order"]
                self.assertTrue(o, a)
                mk["arms"][a]["digest"] = G.digest(o[:1])
            write_json(p, mk)
            p3 = os.path.join(t.n3, t.cell, "n3.make.u1.json")
            n3 = A.load(p3)
            o = n3["gens"]["OM-G"]["order"]
            self.assertTrue(o)
            n3["L"] = 1
            n3["gens"]["OM-G"]["digest"] = G.digest(o[:1])
            write_json(p3, n3)
            r, out = quiet(L.cmd_repeat, t.cell)
            rp = json.loads(out)
            self.assertEqual((r, rp["L"], rp["same"], rp["off_is_n3"]), (0, 1, {a: True for a in L.ARMS}, True))

    def test_best10_at_every_budget_counts_om_g(self):
        with tempfile.TemporaryDirectory() as tmp, roots(tmp):
            # OM-G 79 alone the best of the ten at 2 b* (OM 78), as at every budget: 78, 79, 80, 81
            write_cell(tmp, "f1-n100-s9", 100, 80, (70, 70, 70, 77), (70, 70, 78), (70, 70, 79), (79, 77, 78))
            g = L.gate(["f1-n100-s9"])
            self.assertEqual([g["at"][b]["best10"] for b in A.BUDGETS], [78, 79, 80, 81])
            self.assertEqual((g["cell"]["f1-n100-s9"]["by"], g["cell"]["f1-n100-s9"]["d"], g["G"]["sum"]), (["OM-G"], 0, 0))


if __name__ == "__main__":
    unittest.main()
