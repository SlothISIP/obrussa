"""Tests of scripts/n3_geo.py (docs/orders/n3-geo-order.md): the kernel's pair geometry as the verdict reads it (the segment
distance, an arc's pieces, a segment's box, the capsule gap below its cap, the waste-over-potable rule), the cell's rules
(Meta: a P candidate's path is its parent's moved, the verdict and its band, files that disagree), what a generator knows
(KnownG: a made candidate's path, a P candidate's parent's path moved, nothing of another unmade one), the information model
of PF-G, CG-G and OM-G (a path, a row or a datum of a candidate they never made changes nothing they do), that the verdict
switched off is N-2 and switched on frees the P candidate the prior holds back, make, read, repeat, check and the gates
G-N4, G-N4p, G-N4z and G-geo. No kernel; toy cells with paths in a temporary directory. Standard library, numpy, ortools,
scipy.
  python tests/test_n3_geo.py"""
import contextlib
import copy
import itertools
import json
import math
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N3_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(1, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "tests"))
import n3_geo as N  # noqa: E402
import n2_gen as G  # noqa: E402
import n1_arms as A  # noqa: E402
import test_n1_arms as T1  # noqa: E402
import test_n2_gen as T2  # noqa: E402

quiet = T2.quiet
EPS = 0.05
SEG = {"lv_power": {"lv_power": 0, "lv_signal": 50, "water_potable": 100, "water_waste": 100},
       "lv_signal": {"lv_power": 50, "lv_signal": 0, "water_potable": 100, "water_waste": 100},
       "water_potable": {"lv_power": 100, "lv_signal": 100, "water_potable": 0, "water_waste": 50},
       "water_waste": {"lv_power": 100, "lv_signal": 100, "water_potable": 50, "water_waste": 0}}
PACK = {"id": "toy", "eps_mm": EPS, "segregation_mm": SEG}


# -- the kernel's geometry, written again ------------------------------------------------------------------------------
def kernel_seg(p1, q1, p2, q2):
    """segment_segment_dist (geom.cpp) line by line, one pair."""
    def cl(v):
        return min(1.0, max(0.0, v))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a <= 1e-9 and e <= 1e-9:
        return float(np.linalg.norm(p1 - p2))
    if a <= 1e-9:
        s, t = 0.0, cl(f / e)
    else:
        c = float(d1 @ r)
        if e <= 1e-9:
            t, s = 0.0, cl(-c / a)
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = cl((b * f - c * e) / den) if den != 0 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, cl(-c / a)
            elif t > 1:
                t, s = 1.0, cl((b - c) / a)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def pt_seg(p, a, b):
    d = b - a
    L = float(d @ d)
    t = 0.0 if L <= 0 else min(1.0, max(0.0, float((p - a) @ d) / L))
    return float(np.linalg.norm(a + t * d - p))


def exact_seg(p1, q1, p2, q2):
    """The least distance of two segments: the least of the four end-to-segment distances and of the inner stationary
    point (the squared distance is convex on the unit square)."""
    best = min(pt_seg(p1, p2, q2), pt_seg(q1, p2, q2), pt_seg(p2, p1, q1), pt_seg(q2, p1, q1))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, b, e, c, f = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ r, d2 @ r
    den = a * e - b * b
    if a > 0 and e > 0 and den > 1e-12 * a * e:
        s, t = (b * f - c * e) / den, (a * f - b * c) / den
        if 0 < s < 1 and 0 < t < 1:
            best = min(best, float(np.linalg.norm(r + s * d1 - t * d2)))
    return best


def line(p, q, kind="line"):
    return {"kind": kind, "a": [float(v) for v in p], "b": [float(v) for v in q], "arc_center": [0.0, 0.0, 0.0],
            "radius": 0, "elbow_deg": 0}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def arc(c, u, n, th):
    """An arc segment about centre c from c + u, turning by th about the unit normal n (n perpendicular to u)."""
    c, u, n = np.asarray(c, float), np.asarray(u, float), unit(n)
    b = c + u * math.cos(th) + np.cross(n, u) * math.sin(th)
    return {"kind": "arc", "a": list(c + u), "b": list(b), "arc_center": list(c), "radius": float(np.linalg.norm(u)),
            "elbow_deg": 0}


def arc_points(s, k=400):
    """k + 1 points of the true curve of a segment (an arc turned about its normal, a line straight)."""
    a, b = np.array(s["a"]), np.array(s["b"])
    if s["kind"] != "arc":
        return [a + (b - a) * i / k for i in range(k + 1)]
    c = np.array(s["arc_center"])
    u, w = a - c, b - c
    n = unit(np.cross(u, w))
    th = math.atan2(np.linalg.norm(np.cross(u, w)), u @ w)
    return [c + u * math.cos(th * i / k) + np.cross(n, u) * math.sin(th * i / k) for i in range(k + 1)]


def rand_path(rnd, centre, n_seg=3):
    out = []
    for _ in range(n_seg):
        p = centre + np.array([rnd.uniform(-150, 150) for _ in range(3)])
        if rnd.random() < 0.5:
            u = np.array([rnd.uniform(-1, 1) for _ in range(3)])
            m = np.cross(u, np.array([rnd.uniform(-1, 1) for _ in range(3)]))
            out.append(arc(p, unit(u) * rnd.uniform(20, 400), m, rnd.uniform(0.05, 2.5)))
        else:
            out.append(line(p, p + np.array([rnd.uniform(-200, 200) for _ in range(3)])))
    return out


def brute_gap(xs, rx, es, re_):
    """The capsule gap of two paths as the kernel reads it: the least piece distance less the sags and the radii."""
    best = math.inf
    for s in xs:
        p1, q1, s1 = N.pieces(s)
        for t in es:
            p2, q2, s2 = N.pieces(t)
            for i in range(len(p1)):
                for j in range(len(p2)):
                    best = min(best, kernel_seg(p1[i], q1[i], p2[j], q2[j]) - s1 - s2 - rx - re_)
    return best


class Geometry(unittest.TestCase):
    def test_the_segment_distance_is_the_kernels_and_the_least_distance(self):
        rnd = np.random.default_rng(3)
        P1, P2 = rnd.uniform(-100, 100, (40, 3)), rnd.uniform(-100, 100, (40, 3))
        Q1, Q2 = P1 + rnd.uniform(-80, 80, (40, 3)), P2 + rnd.uniform(-80, 80, (40, 3))
        Q1[0] = P1[0]                                                        # a point against segments
        Q2[1] = P2[1]                                                        # segments against a point
        P2[0], Q2[0] = P1[0] + 3.0, P1[0] + 3.0                              # a point against a point
        P1[2], Q1[2], P2[3], Q2[3] = (0, 0, 0), (100, 0, 0), (20, 5, 0), (60, 5, 0)        # parallel, the denominator 0
        P2[4], Q2[4] = (150, 0, 0), (180, 0, 0)                              # collinear, past the end
        P2[5], Q2[5] = (50, -10, 1), (50, 10, 1)                             # crossing over it
        P1[6], Q1[6] = (0, 0, 0), (1e-5, 0, 0)                               # shorter than kEpsGeom in its square
        d = N.seg_dist(P1, Q1, P2, Q2)
        self.assertEqual(d.shape, (40, 40))
        for i, j in itertools.product(range(40), range(40)):
            self.assertAlmostEqual(d[i, j], kernel_seg(P1[i], Q1[i], P2[j], Q2[j]), delta=1e-9, msg=(i, j))
            # the kernel reads a segment shorter than sqrt(kEpsGeom) (3.2e-5 mm) as its first point
            self.assertAlmostEqual(d[i, j], exact_seg(P1[i], Q1[i], P2[j], Q2[j]), delta=4e-5 if i == 6 else 1e-6,
                                   msg=(i, j))
        self.assertAlmostEqual(d[2, 3], 5.0, delta=1e-12)
        self.assertAlmostEqual(d[2, 4], 50.0, delta=1e-12)
        self.assertAlmostEqual(d[2, 5], 1.0, delta=1e-12)
        self.assertAlmostEqual(d[0, 0], 3.0 * math.sqrt(3.0), delta=1e-12)

    def test_an_arc_is_cut_into_the_kernels_pieces_and_a_line_or_an_elbow_is_one_piece(self):
        for rho, th in ((420.0, math.pi / 2), (140.0, 0.3), (1.0, 0.2), (5000.0, 1.2), (60.0, 3.0)):
            s = arc((10, 20, 30), unit((1, 2, 0.5)) * rho, np.cross((1, 2, 0.5), (0, 0, 1)), th)
            p, q, sag = N.pieces(s)
            want = 1
            if rho * (1 - math.cos(th / 2)) > 0.01:
                want = max(1, math.ceil(th / (2 * math.acos(1 - 0.01 / rho))))
            self.assertEqual(len(p), want, (rho, th))
            self.assertEqual(sag, 0.01)
            np.testing.assert_allclose(p[0], s["a"], atol=1e-9 * rho)
            np.testing.assert_allclose(q[-1], s["b"], atol=1e-9 * rho)
            np.testing.assert_allclose(q[:-1], p[1:], atol=1e-12)
            c = np.array(s["arc_center"])
            np.testing.assert_allclose(np.linalg.norm(p - c, axis=1), rho, rtol=1e-12)
            chord = np.linalg.norm(q - p, axis=1)
            self.assertLessEqual(float((rho - np.sqrt(rho * rho - chord * chord / 4)).max()), 0.01 + 1e-9)
        for kind in ("line", "elbow"):
            p, q, sag = N.pieces(line((0, 0, 0), (10, 0, 0), kind))
            self.assertEqual((len(p), sag), (1, 0.0))
            np.testing.assert_array_equal(q[0], (10, 0, 0))
        bad = arc((0, 0, 0), (100, 0, 0), (0, 0, 1), 1.0)
        bad["b"] = [100.0, 0.0, 0.0]                                         # a = b: a line to the kernel
        self.assertEqual(N.pieces(bad)[2], 0.0)
        bad["b"] = [0.0, 101.0, 0.0]                                         # radii that differ: a line too
        self.assertEqual(len(N.pieces(bad)[0]), 1)
        self.assertEqual(N.pieces(bad)[2], 0.0)

    def test_a_segment_box_holds_the_capsule_of_its_segment(self):
        rnd = random.Random(5)
        for _ in range(20):
            segs, r = rand_path(rnd, np.zeros(3), 4), rnd.uniform(3, 20)
            sh = N.Shape(segs, r)
            for i, s in enumerate(segs):
                pts = np.array(arc_points(s))
                self.assertTrue(((pts - r >= sh.lo[i] - 1e-9) & (pts + r <= sh.hi[i] + 1e-9)).all(), i)
                self.assertAlmostEqual(sh.z[i], 0.5 * (s["a"][2] + s["b"][2]))
            np.testing.assert_array_equal(sh.blo, sh.lo.min(0))
            np.testing.assert_array_equal(sh.bhi, sh.hi.max(0))

    def test_the_capsule_gap_is_the_least_gap_of_the_pieces_up_to_its_cap(self):
        rnd = random.Random(9)
        for trial in range(25):
            c = np.array([rnd.uniform(-60, 60) for _ in range(3)])
            xs, es = rand_path(rnd, np.zeros(3), 3), rand_path(rnd, c, 3)
            rx, re_ = rnd.uniform(3, 15), rnd.uniform(3, 15)
            want = brute_gap(xs, rx, es, re_)
            X, E = N.Shape(xs, rx), N.Shape(es, re_)
            hi = max(want + 5.0, 0.5)
            self.assertAlmostEqual(N.min_gap(X, E, hi), want, delta=1e-9, msg=trial)
            self.assertAlmostEqual(N.min_gap(E, X, max(want + 0.25, 0.1)), min(want, max(want + 0.25, 0.1)), delta=1e-9)
            if want > 0.6:
                self.assertEqual(N.min_gap(X, E, want - 0.5), want - 0.5)
            with self.assertRaises(ValueError):
                N.min_gap(X, E, 0.0)
        far = N.Shape([line((1000, 0, 0), (2000, 0, 0))], 10.0)
        near = N.Shape([line((0, 0, 0), (10, 0, 0))], 10.0)
        self.assertEqual(N.min_gap(near, far, 50.0), 50.0)
        self.assertAlmostEqual(N.min_gap(near, far, 1000.0), 970.0, delta=1e-9)

    def test_the_waste_rule_fails_waste_over_potable_within_reach_and_leaves_its_band_unknown(self):
        pot = N.Shape([line((0, 0, 0), (1000, 0, 0))], 10.0)

        def waste(y, z):
            return N.Shape([line((0, y, z), (500, y, z)), line((500, y, z), (1000, y, z))], 10.0)
        for y, z, want in ((60, 100, "fails"), (-60, 100, "fails"), (70.5, 100, "edge"), (69.5, 100, "edge"),
                           (80, 100, "none"), (60, -100, "none"), (60, 0.5, "edge"), (60, 1.2, "fails"),
                           (60, -0.9, "edge"), (60, -1.0, "none"), (2000, 100, "none")):
            w = waste(y, z)
            self.assertEqual(N.waste_rule(w, pot, True, 50.0, EPS), want, (y, z))
            self.assertEqual(N.waste_rule(pot, w, False, 50.0, EPS), want, (y, z))
        # the rule reads each segment's midpoint: a waste pipe climbing over the potable one from below fails on its
        # upper half only
        climb = N.Shape([line((0, 60, -100), (500, 60, -20)), line((500, 60, -20), (1000, 60, 80))], 10.0)
        self.assertEqual(N.waste_rule(climb, pot, True, 50.0, EPS), "fails")
        low = N.Shape([line((0, 60, -100), (1000, 60, 80))], 10.0)                 # midpoint z -10
        self.assertEqual(N.waste_rule(low, pot, True, 50.0, EPS), "none")


# -- the cell's rules ------------------------------------------------------------------------------------------------
def write_rules(d, cell, union, runs, groups):
    """The scene, N-1's sidecar and groups of a toy cell whose run r is runs[r] = {sys, od, pipe}: spec S<r>, tag T<r>."""
    scene = {"format": "obrussa-scene", "pack": "toy",
             "specs": [{"name": p["spec"], "od_mm": union["specs"][p["spec"]]["od"], "sys": runs[r]["sys"],
                        "solver": "pipe" if runs[r]["pipe"] else "cable"} for r, p in enumerate(union["pairs"])],
             "cables": [{"tag": "T%d" % r, "a": p["a"], "b": p["b"], "spec": p["spec"]}
                        for r, p in enumerate(union["pairs"])]}
    side = {"pairs": [{"a": p["a"], "b": p["b"], "seed": r, "spec_id": p["spec"], "tag": "T%d" % r}
                      for r, p in enumerate(union["pairs"])]}
    for name, obj in (("scene", scene), ("obrussa.pairs", side), ("groups", {"groups": groups})):
        with open(os.path.join(d, "%s.%s.json" % (cell, name)), "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f)


def write_pack(d, pack=PACK):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "toy.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(pack, f)


def union_of(runs, cands, gap=10.0):
    pairs = []
    for r, ru in enumerate(runs):
        p = {"a": "A%d" % r, "b": "B%d" % r, "spec": "S%d" % r, "seed": r, "n_seq": 2, "n_ok": 0, "fail": {}, "pair": r}
        if ru["pipe"]:
            p["kind"] = "pipe"
        pairs.append(p)
    specs = {"S%d" % r: {"area": 100.0, "ds": "5", "limit": 0.4, "od": ru["od"]} for r, ru in enumerate(runs)}
    root = {"eps": 0.05, "format": "obrussa-pool", "ver": 1, "k": 2, "pitch_mm": 40, "tray_fill_max": 0.4, "specs": specs,
            "trays": {}, "via_window_mm": 1500, "via_cell_mm": 20, "grade_waste": True}
    union = dict(root, lanes=3, layers=1, layer_pitch_mm=30, pipe_lanes=1, pipe_lane_gap_mm=gap, pairs=pairs, cands=cands)
    bc = []
    for c in cands:
        if c["layer"] == 0 and abs(c["slot"]) <= 2:
            b = {k: v for k, v in c.items() if k != "layer"}
            b["id"] = len(bc)
            bc.append(b)
    base = dict(root, lanes=2, pairs=[dict(p) for p in pairs], cands=bc)
    return base, union


@contextlib.contextmanager
def rules(runs, segs_of=None, groups=None, pack=PACK, gap=10.0):
    """A Meta of a cell of runs (one candidate per run, layer 0 unless segs_of gives (layer, segs) per run)."""
    with tempfile.TemporaryDirectory() as tmp:
        cands = []
        for r in range(len(runs)):
            layer, segs = (segs_of or {}).get(r, (0, [line((0, 0, 0), (1, 0, 0))]))
            c = T2.c_(r, r, 0, 0, layer)
            c["segs"] = segs
            cands.append(c)
        base, union = union_of(runs, cands, gap)
        write_rules(tmp, "f9-n25-s0", union, runs, groups or {})
        write_pack(os.path.join(tmp, "packs"), pack)
        was = N.PACKS
        N.PACKS = os.path.join(tmp, "packs")
        try:
            cell = SimpleNamespace(d=tmp, cell="f9-n25-s0", union=union, run_of=[c["pair"] for c in cands],
                                   layer=[c["layer"] for c in cands])
            yield N.Meta(cell), cell, tmp
        finally:
            N.PACKS = was


def pipe(sysn="water_potable", od=20.0):
    return {"sys": sysn, "od": od, "pipe": True}


def cable(sysn="lv_power", od=20.0):
    return {"sys": sysn, "od": od, "pipe": False}


def along_y(x, z=0.0):
    return [line((x, 0, z), (x, 500, z)), line((x, 500, z), (x, 1000, z))]


class Rules(unittest.TestCase):
    def test_a_P_candidate_is_its_parents_path_with_every_inner_vertex_moved_by_its_layer(self):
        par = [line((0, 0, 0), (0, 100, 50)), line((0, 100, 50), (0, 900, 50)), line((0, 900, 50), (0, 1000, 0)),
               line((0, 1000, 0), (300, 1000, 0))]
        keep = copy.deepcopy(par)
        with rules([pipe(od=30.0), pipe(od=30.0)], {1: (-1, par)}) as (meta, cell, _):
            got = meta.moved(1, par)
            self.assertEqual(par, keep)
            self.assertEqual(got[0]["a"], par[0]["a"])
            self.assertEqual(got[-1]["b"], par[-1]["b"])
            for i, (s, t) in enumerate(zip(par, got)):
                self.assertEqual({k: v for k, v in s.items() if k not in "ab"}, {k: v for k, v in t.items() if k not in "ab"})
                self.assertEqual(t["a"][:2], s["a"][:2])
                self.assertEqual(t["b"][:2], s["b"][:2])
                self.assertEqual(t["a"][2], s["a"][2] - (40.0 if i > 0 else 0.0))
                self.assertEqual(t["b"][2], s["b"][2] - (40.0 if i < 3 else 0.0))
            cell.layer[1] = 1
            self.assertEqual(meta.moved(1, par)[1]["a"][2], 90.0)
            self.assertIsNone(meta.moved(1, par[:2] + [arc((0, 900, 0), (0, 0, 50), (1, 0, 0), 1.0)]))
        with rules([pipe(od=30.0), pipe(od=30.0)], {1: (-1, par)}, gap=25.0) as (meta, cell, _):
            self.assertEqual(meta.moved(1, par)[1]["a"][2], -5.0)

    def test_the_verdict_fails_passes_or_is_unknown_by_the_gap_and_its_band_of_M(self):
        runs = [pipe(), cable(), cable(), cable(), pipe("fuel"), pipe("water_waste")]
        with rules(runs, groups={"RED": ["T2", "T3"]}) as (meta, cell, _):
            P = N.Shape(along_y(0.0), 10.0)
            for d, want in ((20 + 99.95 - 1.001, 1.0), (20 + 99.95 - 0.999, None), (20 + 99.95 + 0.999, None),
                            (20 + 99.95 + 1.001, 0.0), (5.0, 1.0)):
                E = N.Shape(along_y(d), 10.0)
                self.assertEqual(meta.judge(0, P, 1, E), want, d)
                self.assertEqual(meta.judge(1, E, 0, P), want, d)
            self.assertIsNone(meta.judge(2, N.Shape(along_y(0.0), 10.0), 3, N.Shape(along_y(5000.0), 10.0)))
            self.assertEqual(meta.judge(2, N.Shape(along_y(0.0), 10.0), 1, N.Shape(along_y(5.0), 10.0)), 1.0)
            # a pair the pack does not name has clearance 0
            self.assertEqual(meta.clearance("fuel", "lv_power"), 0.0)
            self.assertEqual(meta.judge(4, P, 1, N.Shape(along_y(20 - 0.05 - 1.01), 10.0)), 1.0)
            self.assertIsNone(meta.judge(4, P, 1, N.Shape(along_y(20 - 0.05), 10.0)))
            self.assertEqual(meta.judge(4, P, 1, N.Shape(along_y(20 + 0.951), 10.0)), 0.0)
            # waste over potable: far enough in space, failing on the plan
            over = N.Shape([line((0, 0, 100), (0, 1000, 100))], 10.0)
            self.assertEqual(meta.judge(5, over, 0, N.Shape([line((40, 0, 0), (40, 1000, 0))], 10.0)), 1.0)
            under = N.Shape([line((0, 0, -100), (0, 1000, -100))], 10.0)
            self.assertEqual(meta.judge(5, under, 0, N.Shape([line((40, 0, 0), (40, 1000, 0))], 10.0)), 0.0)
            self.assertIsNone(meta.judge(5, over, 0, N.Shape([line((70.5, 0, 0), (70.5, 1000, 0))], 10.0)))
            self.assertEqual(meta.judge(0, N.Shape([line((40, 0, 0), (40, 1000, 0))], 10.0), 5, over), 1.0)

    def test_files_that_disagree_or_a_pack_that_depends_on_the_order_are_refused(self):
        runs = [pipe(), cable()]
        with rules(runs) as (meta, cell, tmp):
            self.assertEqual((meta.sys, meta.od, meta.group), (["water_potable", "lv_power"], [20.0, 20.0], [None, None]))
            self.assertEqual(meta.gap_mm, 10.0)
            sp = os.path.join(tmp, "f9-n25-s0.obrussa.pairs.json")
            sc = os.path.join(tmp, "f9-n25-s0.scene.json")
            for path, change in ((sp, lambda o: o["pairs"][1].__setitem__("tag", "T7")),
                                 (sp, lambda o: o["pairs"][0].__setitem__("b", "B7")),
                                 (sp, lambda o: o["pairs"][0].__setitem__("spec_id", "S1")),
                                 (sc, lambda o: o["specs"][1].__setitem__("od_mm", 21.0)),
                                 (sc, lambda o: o["specs"][0].__setitem__("solver", "cable")),
                                 (sc, lambda o: o["cables"].pop())):
                with open(path, "rb") as f:
                    keep = f.read()
                obj = json.loads(keep)
                change(obj)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(obj, f)
                with self.assertRaises(SystemExit):
                    N.Meta(cell)
                with open(path, "wb") as f:
                    f.write(keep)
            N.Meta(cell)
        odd = copy.deepcopy(PACK)
        odd["segregation_mm"]["lv_power"]["water_potable"] = 99
        with self.assertRaises(SystemExit):
            with rules(runs, pack=odd):
                pass
        odd = copy.deepcopy(PACK)
        odd["segregation_mm"]["lv_signal"]["water_waste"] = 99                 # systems the cell does not hold
        with rules(runs, pack=odd) as (meta, *_):
            self.assertEqual(meta.clearance("water_potable", "lv_power"), 100.0)


# -- toy cells with paths ----------------------------------------------------------------------------------------------
def toy_path(r, x, z):
    """A run's path: from its port A to (x, 0, z), along y to (x, 1000, z), to its port B; the ports of the runs stand
    apart, the inner vertices of all runs are near each other."""
    pts = [(400.0 * r, -600.0, 900.0), (x, 0.0, z), (x, 1000.0, z), (400.0 * r, 1600.0, 900.0)]
    return [line(p, q) for p, q in zip(pts, pts[1:])]


def truth(sa, ra, sysa, sb, rb, sysb):
    """The failing check of two toy paths (C-CLASH, C-SEG or None), from exact_seg: the clearance, then the waste rule."""
    need = SEG[sysa][sysb]
    g = min(exact_seg(np.array(s["a"]), np.array(s["b"]), np.array(t["a"]), np.array(t["b"])) for s in sa for t in sb)
    g -= ra + rb
    if g < need - EPS:
        return "C-CLASH" if g < -EPS else "C-SEG"
    if {sysa, sysb} == {"water_waste", "water_potable"}:
        w, p, rw, rp = (sa, sb, ra, rb) if sysa == "water_waste" else (sb, sa, rb, ra)
        F = np.array([1.0, 1.0, 0.0])
        for s in w:
            for t in p:
                if 0.5 * (s["a"][2] + s["b"][2]) > 0.5 * (t["a"][2] + t["b"][2]) + EPS:
                    pg = exact_seg(np.array(s["a"]) * F, np.array(s["b"]) * F, np.array(t["a"]) * F,
                                   np.array(t["b"]) * F) - rw - rp
                    if pg <= need + EPS:
                        return "C-SEG"
    return None


_GEO = {}


def geo_cell(seed, n_run=6, far=False):
    """(base, union, fails, runs, groups): runs 1, 3, 5 pipes (layers 0 and +-1 by od + gap, slot 0), the others cables
    (slots 0, +-1, +-2, +-3 and layers 0, +-1 by 30 mm), two sequences each; cables 0 and 2 one redundancy group whose
    candidates fail C-SEP within 60 mm in x; every other row is the truth of the paths. far: the last run 5 m away."""
    if (seed, far) not in _GEO:
        rnd = random.Random(seed)
        runs = []
        for r in range(n_run):
            p = r % 2 == 1
            runs.append({"pipe": p, "sys": rnd.choice(("water_potable", "water_waste") if p else ("lv_power", "lv_signal")),
                         "od": rnd.choice((12.0, 20.0, 30.0)), "x": rnd.uniform(0, 160), "z": rnd.uniform(0, 160)})
        cands = []
        for r, ru in enumerate(runs):
            for layer in (0, 1, -1):
                for seq in (0, 1):
                    for slot in ((0,) if ru["pipe"] else (0, 1, -1, 2, -2, 3, -3)):
                        x = ru["x"] + 25.13 * seq + 40.37 * slot
                        z = ru["z"] + layer * ((ru["od"] + 10.0) if ru["pipe"] else 30.0)
                        c = T2.c_(len(cands), r, seq, slot, layer, S=round(100.0 + rnd.random() * 400, 3))
                        c["segs"], c["x"] = toy_path(r, x, z), x
                        if far and r == n_run - 1:
                            for sg in c["segs"]:
                                sg["a"][0] += 5000.0
                                sg["b"][0] += 5000.0
                        cands.append(c)
        fails = {}
        for a, b in itertools.combinations(cands, 2):
            ra, rb = a["pair"], b["pair"]
            if ra == rb:
                continue
            if {ra, rb} == {0, 2}:
                w = "C-SEP" if abs(a["x"] - b["x"]) < 60 else None
            else:
                w = truth(a["segs"], 0.5 * runs[ra]["od"], runs[ra]["sys"], b["segs"], 0.5 * runs[rb]["od"],
                          runs[rb]["sys"])
            if w:
                fails[(a["id"], b["id"])] = fails[(b["id"], a["id"])] = w
        for c in cands:
            del c["x"]
        base, union = union_of(runs, cands)
        _GEO[(seed, far)] = (base, union, fails, runs, {"RED": ["T0", "T2"]})
    return copy.deepcopy(_GEO[(seed, far)])


class GeoToy(T2.Toy):
    """T2.Toy with the scene, sidecar and groups of the cell, the toy pack, and N-2's make and read when n2."""

    def __init__(self, tmp, made, cell="f9-n25-s0", n2=True, **kw):
        base, union, fails, self.runs, self.groups = made
        self.n3, self.packs = os.path.join(tmp, "n3"), os.path.join(tmp, "packs")
        self.was3 = N.N3, N.PACKS
        N.N3, N.PACKS = self.n3, self.packs
        super().__init__(tmp, base, union, fails, cell=cell, **kw)
        write_pack(self.packs)
        write_rules(self.ud, cell, union, self.runs, self.groups)
        if n2:
            quiet(G.cmd_make, cell)
            quiet(G.cmd_read, cell, 30.0, 8, 1)

    def close(self):
        super().close()
        N.N3, N.PACKS = self.was3


@contextlib.contextmanager
def geo_toy(made, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        t = GeoToy(tmp, made, **kw)
        try:
            yield t
        finally:
            t.close()


def designed():
    """Two potable pipes. Run 0 holds a (id 0): a line along x at y 500, z -15. Run 1 holds b (id 1, along y at z 0, so a
    and b clash) and b's children down (id 2, z -30: clashes with a, the cheaper and the first in id) and up (id 3,
    z +30: free of a). The prior holds both children back (q(P, B) 0.976) and cannot tell them apart."""
    runs = [pipe(), pipe()]
    a = T2.c_(0, 0, 0, 0, 0, S=100.0)
    a["segs"] = [line((-1000, 500, -15), (0, 500, -15)), line((0, 500, -15), (1000, 500, -15))]
    cands = [a]
    for i, (layer, S) in enumerate(((0, 100.0), (-1, 200.0), (1, 300.0))):
        c = T2.c_(1 + i, 1, 0, 0, layer, S=S)
        c["segs"] = toy_path(0, 0.0, 30.0 * layer)
        cands.append(c)
    base, union = union_of(runs, cands)
    fails = T2.sym([(0, 1), (0, 2)])
    return base, union, fails, runs, {}


def stacked():
    """A potable pipe (run 0, id 0: along y at z 0) under a waste pipe (run 1: id 1 along y at z 300 and its children
    down, id 2, and up, id 3, whose inner vertex moves by 30 mm): every row fails the waste rule (C-SEG, plan gap below
    0) and the boxes of the children stand more than 200 mm from the potable pipe's, past any clearance."""
    runs = [pipe("water_potable"), pipe("water_waste")]
    a = T2.c_(0, 0, 0, 0, 0, S=100.0)
    a["segs"] = along_y(0.0)
    cands = [a]
    for i, layer in enumerate((0, -1, 1)):
        c = T2.c_(1 + i, 1, 0, 0, layer, S=200.0 + 100.0 * i)
        z = 300.0 + 30.0 * layer
        c["segs"] = [line((0, 0, 300), (0, 500, z)), line((0, 500, z), (0, 1000, 300))]
        cands.append(c)
    fails = {}
    for x in cands[1:]:
        w = truth(a["segs"], 10.0, "water_potable", x["segs"], 10.0, "water_waste")
        assert w == "C-SEG", w
        fails[(0, x["id"])] = fails[(x["id"], 0)] = w
    base, union = union_of(runs, cands)
    return base, union, fails, runs, {}


def scrambled(cell, keep, rnd):
    """T2.scrambled (rows, scores and fills of the candidates outside keep drawn again) and their paths drawn again: a P
    candidate's moved to another height, every other one to another place."""
    s = T2.scrambled(cell, keep, rnd)
    for x in s.union["cands"]:
        if x["id"] not in keep:
            x["segs"] = toy_path(x["pair"], rnd.uniform(-200, 400), rnd.uniform(-200, 400))
    return s


class Knowing(unittest.TestCase):
    def test_a_made_candidate_shows_its_path_a_P_one_its_parents_moved_and_another_unmade_one_none(self):
        with geo_toy(geo_cell(1), n2=False) as t:
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            k = N.KnownG(c, meta)
            cands = c.union["cands"]
            b = c.base_ids[0]
            key, sh = k.shape(b)
            self.assertEqual(key, ("m", b))
            self.assertEqual(sh.segs, cands[b]["segs"])
            self.assertEqual(sh.r, 0.5 * meta.od[c.run_of[b]])
            ps = [x for x in c.X if c.K[x] == A.P]
            zs = [x for x in c.X if c.K[x] != A.P]
            self.assertTrue(ps and zs)
            x = ps[0]
            with self.assertRaises(KeyError):
                k.segs(x)
            key, sh = k.shape(x)
            self.assertEqual(key, ("p", x))
            self.assertEqual(sh.segs, meta.moved(x, cands[c.P[x]]["segs"]))
            self.assertEqual(sh.segs, cands[x]["segs"])
            self.assertEqual(k.shape(zs[0]), (None, None))
            self.assertIsNone(k.geo.verdict(x, zs[0]))
            self.assertEqual(k.geo.asked["none"], 1)
            k.make(zs[0])
            self.assertEqual(k.shape(zs[0])[0], ("m", zs[0]))
            self.assertEqual(k.segs(zs[0]), cands[zs[0]]["segs"])
            k.make(x)
            self.assertEqual(k.shape(x)[0], ("m", x))
            v = k.geo.verdict(x, zs[0])
            self.assertEqual(v, k.geo.verdict(zs[0], x))
            self.assertEqual(len(k.geo.cache), 1)
            self.assertEqual(sum(k.geo.asked.values()), 3)
            self.assertEqual([N.vname(v) for v in (1.0, 0.0, None, N._MISS)], ["fails", "passes", "unknown", "none"])

    def test_the_verdict_stands_for_the_prior_where_it_is_known_and_only_inside_geometric(self):
        with geo_toy(geo_cell(1), n2=False) as t:
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            k, off = N.KnownG(c, meta), N.KnownG(c, meta, on=False)
            seen = set()
            for x in [x for x in c.X if c.K[x] == A.P]:
                for e in range(c.n):
                    if c.run_of[e] == c.run_of[x]:
                        continue
                    v = k.geo.verdict(x, e)
                    seen.add(N.vname(v))
                    self.assertEqual(N.q_geo(k, x, e), G.q_of(k, x, e) if v is None else v)
                    self.assertEqual(N.q_geo(off, x, e), G.q_of(off, x, e))
            self.assertEqual(seen, {"fails", "passes", "unknown"})
            self.assertIs(G.q_of, N.q_prior)
            with N.geometric():
                self.assertIs(G.q_of, N.q_geo)
            self.assertIs(G.q_of, N.q_prior)
            with self.assertRaises(ZeroDivisionError):
                with N.geometric():
                    1 / 0
            self.assertIs(G.q_of, N.q_prior)

    def test_the_verdict_frees_the_P_candidate_the_prior_holds_back(self):
        with geo_toy(designed(), n2=False, n1_outputs=False, sol_b=[1], b_star=1) as t:
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            self.assertEqual(N.KnownG(c, meta).geo.verdict(3, 0), 0.0)
            self.assertEqual(N.KnownG(c, meta).geo.verdict(2, 0), 1.0)
            for g in N.GENS:
                n2 = G.run_gen(N.BASE[g], c, 8)
                got = N.run_gen(g, c, meta, 8)
                self.assertEqual(N.run_gen(g, c, meta, 8, on=False)["order"], n2["order"], g)
                self.assertEqual(got["order"][:1], [3], g)
                self.assertNotEqual(n2["order"][:1], [3], g)
                s, info = A.solve_set(c.union, c.ufail, c.base_ids + got["order"][:1], [1], 10.0, 1, 1)
                self.assertEqual(len(s), 2)


class Information(unittest.TestCase):
    def test_no_generator_reads_a_path_a_row_or_a_datum_of_a_candidate_it_never_made(self):
        for seed in (1, 2):
            with geo_toy(geo_cell(seed), n2=False) as t:
                c = G.Cell(t.cell)
                meta = N.Meta(c)
                self.assertLess(len(c.ceil["sol_b"]), len(c.runs))
                for g in N.GENS:
                    got = N.run_gen(g, c, meta, 24)
                    self.assertGreater(len(got["order"]), 0, (seed, g))
                    keep = set(c.base_ids) | set(got["order"])
                    unmade_p = [x for x in c.X if c.K[x] == A.P and x not in keep]
                    self.assertTrue(unmade_p, (seed, g))
                    for r in range(2):
                        s = scrambled(c, keep, random.Random(100 * seed + r))
                        self.assertNotEqual(s.union["cands"][unmade_p[0]]["segs"], c.union["cands"][unmade_p[0]]["segs"])
                        again = N.run_gen(g, s, N.Meta(s), 24)
                        self.assertEqual(again["order"], got["order"], (seed, g, r))

    def test_with_the_verdict_off_each_generator_is_N2s_and_on_some_order_is_not(self):
        differ = 0
        for seed in (1, 2):
            with geo_toy(geo_cell(seed), n2=False) as t:
                c = G.Cell(t.cell)
                meta = N.Meta(c)
                for g in N.GENS:
                    n2 = G.run_gen(N.BASE[g], c, 24)
                    off = N.run_gen(g, c, meta, 24, on=False)
                    self.assertEqual(off["order"], n2["order"], (seed, g))
                    self.assertEqual(off["asked"], {})
                    on = N.run_gen(g, c, meta, 24)
                    differ += on["order"] != n2["order"]
                    self.assertGreater(sum(on["asked"].values()), 0, (seed, g))
        self.assertGreaterEqual(differ, 3)

    def test_what_a_generator_makes_first_does_not_depend_on_where_it_stops_and_it_repeats(self):
        with geo_toy(geo_cell(2), n2=False) as t:
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            for g in N.GENS:
                small, big = N.run_gen(g, c, meta, 3), N.run_gen(g, c, meta, 20)
                self.assertEqual(len(small["order"]), 3, g)
                self.assertGreater(len(big["order"]), 3, g)
                self.assertEqual(big["order"][:3], small["order"], g)
                self.assertEqual(N.run_gen(g, c, meta, 20)["digest"], big["digest"])
                self.assertEqual(big["digest"], G.digest(big["order"]))
                self.assertEqual(N.run_gen(g, c, meta, 0)["order"], [])


# -- make, read, repeat, check -----------------------------------------------------------------------------------------
class Make(unittest.TestCase):
    def test_make_writes_three_orders_whose_P_paths_are_their_parents_moved_and_nothing_is_overwritten(self):
        with geo_toy(geo_cell(2)) as t:
            tg = A.load(os.path.join(t.ud, "n1.tgen.u1.json"))
            self.assertGreater(tg["b_star"], 0)
            quiet(N.cmd_make, t.cell)
            mk = A.load(os.path.join(t.n3, t.cell, "n3.make.u1.json"))
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            self.assertEqual(mk["L"], 8 * tg["b_star"])
            self.assertEqual(sorted(mk["gens"]), sorted(N.GENS))
            made_p = set()
            for g in N.GENS:
                v = mk["gens"][g]
                self.assertEqual(v["order"], N.run_gen(g, c, meta, mk["L"])["order"])
                self.assertLessEqual(len(v["order"]), mk["L"])
                self.assertEqual(v["digest"], G.digest(v["order"]))
                self.assertEqual(sum(v["kinds"].values()), len(v["order"]))
                made_p |= {x for x in v["order"] if c.K[x] == A.P}
            self.assertGreater(len(made_p), 0)
            self.assertEqual(mk["moved"], {"n": len(made_p), "max_mm": 0.0, "off": 0})
            self.assertEqual(mk["inputs"], N.inputs(c, meta))
            self.assertEqual(sorted(mk["inputs"]), ["base", "ceil", "groups", "pack", "pool", "scene", "sidecar", "table",
                                                    "tgen"])
            self.assertEqual(mk["args"], {"PF": G.PF_ARGS, "CG": G.CG_ARGS, "OM": G.OM_ARGS, "M_mm": 1.0, "sag_mm": 0.01})
            self.assertEqual(mk["P"], len([x for x in c.X if c.K[x] == A.P and c.P[x] is not None]))
            with self.assertRaises(SystemExit):
                quiet(N.cmd_make, t.cell)

    def test_a_P_candidate_whose_path_is_not_its_parents_moved_is_seen(self):
        with geo_toy(geo_cell(2), n2=False) as t:
            c = G.Cell(t.cell)
            meta = N.Meta(c)
            ps = [x for x in c.X if c.K[x] == A.P]
            self.assertEqual(N.moved_check(c, meta, ps), {"n": len(ps), "max_mm": 0.0, "off": 0})
            c.union["cands"][ps[0]]["segs"][1]["b"][2] += 0.5
            c.union["cands"][ps[1]]["segs"] = c.union["cands"][ps[1]]["segs"][:2]
            self.assertEqual(N.moved_check(c, meta, ps), {"n": len(ps), "max_mm": 0.5, "off": 2})


class Read(unittest.TestCase):
    def test_a_reading_is_N2s_reading_of_B_and_the_first_b(self):
        with geo_toy(geo_cell(2)) as t:
            quiet(N.cmd_make, t.cell)
            r, out = quiet(N.cmd_read, t.cell, 30.0, 8, 1)
            rd = A.load(os.path.join(t.n3, t.cell, "n3.read.u1.json"))
            mk = A.load(os.path.join(t.n3, t.cell, "n3.make.u1.json"))
            c = G.Cell(t.cell)
            b = mk["b_star"]
            for g in N.GENS:
                for name, bb in (("b*", b), ("2b*", 2 * b), ("4b*", 4 * b), ("8b*", 8 * b)):
                    s, info = A.solve_set(c.union, c.ufail, c.base_ids + mk["gens"][g]["order"][:bb], c.ceil["sol_b"],
                                          30.0, 8, 1)
                    at = rd["gens"][g]["at"][name]
                    self.assertEqual(info["status"], "OPTIMAL")
                    self.assertEqual((at["routed"], at["bound"], at["status"]), (len(s), info["bound"], "OPTIMAL"))
                    self.assertEqual(at["budget"], min(bb, len(mk["gens"][g]["order"])))
                    self.assertLessEqual(sum(at["uses"].values()), at["budget"])
                    self.assertLessEqual(set(at["uses"]), {"W", "Z", "WZ", "P"})
                self.assertEqual(rd["gens"][g]["cost"], G.costs(c, mk["gens"][g]["order"], G.budgets_of(b), G.new_rows(c)))
            self.assertEqual(rd["above_all"], [])
            self.assertEqual((rd["legalized"], rd["unproved"]), (0, 0))
            self.assertEqual(rd["all_known"], A.load(os.path.join(t.ud, "n1.tgen.u1.json"))["all_known"])
            self.assertEqual(json.loads(out)["at2"], {g: rd["gens"][g]["at"]["2b*"]["routed"] for g in N.GENS})
            with self.assertRaises(SystemExit):
                quiet(N.cmd_read, t.cell, 30.0, 8, 1)

    def test_read_check_and_repeat_refuse_rules_or_inputs_that_changed_since_make(self):
        with geo_toy(geo_cell(1)) as t:
            quiet(N.cmd_make, t.cell)
            for name in ("%s.scene.json" % t.cell, "%s.groups.json" % t.cell, "n1.ceil.u1.json"):
                p = os.path.join(t.ud, name)
                with open(p, "rb") as f:
                    keep = f.read()
                obj = json.loads(keep)
                obj["note"] = 1
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(obj, f)
                with self.assertRaises(SystemExit):
                    quiet(N.cmd_read, t.cell, 30.0, 2, 1)
                with self.assertRaises(SystemExit):
                    quiet(N.cmd_repeat, t.cell)
                with open(p, "wb") as f:
                    f.write(keep)
            p = os.path.join(t.packs, "toy.json")
            write_pack(t.packs, dict(PACK, note=1))
            with self.assertRaises(SystemExit):
                quiet(N.cmd_read, t.cell, 30.0, 2, 1)
            write_pack(t.packs)
            self.assertTrue(os.path.exists(p))
            quiet(N.cmd_read, t.cell, 30.0, 2, 1)

    def test_repeat_finds_the_same_orders_and_N2s_with_the_verdict_off_and_says_when_it_does_not(self):
        with geo_toy(geo_cell(2)) as t:
            quiet(N.cmd_make, t.cell)
            r, out = quiet(N.cmd_repeat, t.cell)
            self.assertEqual(r, 0)
            got = json.loads(out)
            self.assertGreater(got["L"], 0)
            for g in N.GENS:                                   # the verdict changes every order of this cell
                self.assertNotEqual(got["digest"][g], got["digest_off"][g], g)
            self.assertEqual(got["same"], {g: True for g in N.GENS})
            self.assertEqual(got["off_is_n2"], {g: True for g in N.GENS})
            n2 = A.load(os.path.join(t.n2, t.cell, "n2.make.u1.json"))
            self.assertEqual(got["digest_off"], {g: n2["gens"][N.BASE[g]]["digest"] for g in N.GENS})
            os.remove(os.path.join(t.n3, t.cell, "n3.repeat.u1.json"))
            p = os.path.join(t.n3, t.cell, "n3.make.u1.json")
            mk = A.load(p)
            mk["gens"]["CG-G"]["digest"] = "0" * 16
            with open(p, "w") as f:
                json.dump(mk, f)
            r, out = quiet(N.cmd_repeat, t.cell)
            self.assertEqual(r, 1)
            self.assertEqual(json.loads(out)["same"], {"PF-G": True, "CG-G": False, "OM-G": True})
            os.remove(os.path.join(t.n3, t.cell, "n3.repeat.u1.json"))
            mk["gens"]["CG-G"]["digest"] = got["digest"]["CG-G"]
            with open(p, "w") as f:
                json.dump(mk, f)
            p2 = os.path.join(t.n2, t.cell, "n2.make.u1.json")
            n2["gens"]["OM"]["digest"] = "0" * 16
            with open(p2, "w") as f:
                json.dump(n2, f)
            r, out = quiet(N.cmd_repeat, t.cell)
            self.assertEqual(r, 1)
            self.assertEqual(json.loads(out)["off_is_n2"], {"PF-G": True, "CG-G": True, "OM-G": False})
            os.remove(os.path.join(t.n3, t.cell, "n3.repeat.u1.json"))
            n2["L"] += 1
            with open(p2, "w") as f:
                json.dump(n2, f)
            with self.assertRaises(SystemExit):
                quiet(N.cmd_repeat, t.cell)


class Check(unittest.TestCase):
    def expect(self, c, meta):
        """Every P candidate with a parent against every candidate of another run: (pairs, failing rows, the verdicts by
        brute force over all of them)."""
        xs = [x for x in c.X if c.K[x] == A.P and c.P[x] is not None]
        shapes = {}

        def shape(x):
            if x not in shapes:
                segs = meta.moved(x, c.union["cands"][c.P[x]]["segs"]) if x in xs else c.union["cands"][x]["segs"]
                shapes[x] = N.Shape(segs, 0.5 * meta.od[c.run_of[x]])
            return shapes[x]
        pairs = fails = 0
        verdict = {}
        for x in xs:
            for e in range(c.n):
                if c.run_of[e] == c.run_of[x]:
                    continue
                pairs += 1
                fails += (x, e) in c.ufail
                verdict[(x, e)] = meta.judge(x, shape(x), e, shape(e))
        return xs, pairs, fails, verdict

    def test_check_puts_every_P_row_against_the_table_and_finds_the_wrong_ones(self):
        with geo_toy(geo_cell(2, far=True), n2=False) as t:
            c = G.Cell(t.cell, outputs=False)
            meta = N.Meta(c)
            xs, pairs, fails, verdict = self.expect(c, meta)
            r, out = quiet(N.cmd_check, t.cell)
            ck = A.load(os.path.join(t.n3, t.cell, "n3.check.u1.json"))
            self.assertEqual((ck["P"], ck["pairs"], ck["fail_rows"], ck["wrong"]), (len(xs), pairs, fails, 0))
            self.assertGreater(fails, 0)
            unknown = [k for k, v in verdict.items() if v is None]
            self.assertEqual(ck["unknown"], len(unknown))
            self.assertEqual(ck["unknown_fail"], sum(k in c.ufail for k in unknown))
            self.assertEqual(ck["moved"], {"n": len(xs), "max_mm": 0.0, "off": 0})
            for kind, f, v, n in ck["table"]:
                want = sum(1 for (x, e), w in verdict.items()
                           if G.NAME[c.K[e]] == kind and ((x, e) in c.ufail) == f and N.vname(w) == v)
                self.assertEqual(n, want, (kind, f, v))
            self.assertEqual(sum(n for *_, n in ck["table"]), pairs)
            with self.assertRaises(SystemExit):
                quiet(N.cmd_check, t.cell)
            # one passing pair failed, one far pair failed, one failing pair passed: three wrong rows
            def far_(k):
                x, e = k
                X = N.Shape(meta.moved(x, c.union["cands"][c.P[x]]["segs"]), 0.5 * meta.od[c.run_of[x]])
                E = N.Shape(c.union["cands"][e]["segs"], 0.5 * meta.od[c.run_of[e]])
                return float(N.box_gap(X.blo, X.bhi, E.blo, E.bhi)) > 1000.0
            near = sorted(k for k, v in verdict.items() if v == 0.0 and k not in c.ufail and not far_(k))
            far = sorted(k for k, v in verdict.items() if v == 0.0 and k not in c.ufail and far_(k))
            failing = sorted(k for k, v in verdict.items() if v == 1.0)
            self.assertTrue(near and far and failing)
            new = dict(c.ufail)
            for k in (near[0], far[0]):
                new[k] = new[(k[1], k[0])] = "C-CLASH"
            new.pop(failing[0])
            new.pop((failing[0][1], failing[0][0]))
            T1.write_table(os.path.join(t.ud, "table.v1.json"), os.path.join(t.ud, "pool.u1.json"), new)
            was = N.N3
            N.N3 = os.path.join(t.n3, "again")
            try:
                quiet(N.cmd_check, t.cell)
                ck = A.load(os.path.join(N.N3, t.cell, "n3.check.u1.json"))
            finally:
                N.N3 = was
            self.assertEqual(ck["wrong"], 3)
            self.assertEqual(sorted((x, e) for x, e, *_ in ck["wrong_rows"]), sorted([near[0], far[0], failing[0]]))

    def test_check_judges_a_waste_pipe_over_a_potable_one_past_the_clearances_box(self):
        with geo_toy(stacked(), n2=False, n1_outputs=False, sol_b=[1], b_star=1) as t:
            c = G.Cell(t.cell, outputs=False)
            meta = N.Meta(c)
            xs, pairs, n_fail, verdict = self.expect(c, meta)
            self.assertEqual(sorted(xs), [2, 3])
            A_ = N.Shape(c.union["cands"][0]["segs"], 10.0)
            for x in xs:
                X = N.Shape(meta.moved(x, c.union["cands"][c.P[x]]["segs"]), 10.0)
                self.assertGreater(float(N.box_gap(X.blo, X.bhi, A_.blo, A_.bhi)), 200.0)
                self.assertEqual(verdict[(x, 0)], 1.0)
            quiet(N.cmd_check, t.cell)
            ck = A.load(os.path.join(t.n3, t.cell, "n3.check.u1.json"))
            self.assertEqual((ck["pairs"], ck["fail_rows"], ck["wrong"], ck["unknown"]), (2, 2, 0, 0))
            self.assertEqual(ck["table"], [["B", True, "fails", 2]])

    def test_check_reads_a_P_candidates_path_predicted_from_its_parent_not_the_pools(self):
        base, union, fails, runs, groups = geo_cell(2)
        n_p = 0
        for x in union["cands"]:
            if x["layer"] and runs[x["pair"]]["pipe"]:                          # the pool's P paths 7 m away
                n_p += 1
                for sg in x["segs"]:
                    sg["a"][0] += 7000.0
                    sg["b"][0] += 7000.0
        with geo_toy((base, union, fails, runs, groups), n2=False) as t:
            c = G.Cell(t.cell, outputs=False)
            meta = N.Meta(c)
            xs, pairs, n_fail, verdict = self.expect(c, meta)
            quiet(N.cmd_check, t.cell)
            ck = A.load(os.path.join(t.n3, t.cell, "n3.check.u1.json"))
            self.assertEqual(len(xs), n_p)
            self.assertGreater(n_fail, 0)
            self.assertEqual((ck["pairs"], ck["fail_rows"], ck["wrong"]), (pairs, n_fail, 0))
            self.assertEqual(ck["moved"], {"n": n_p, "max_mm": 7000.0, "off": n_p})


# -- the gate --------------------------------------------------------------------------------------------------------
class Gate(unittest.TestCase):
    def write(self, tmp, cell, runs, ALL, T, gens, geo, b_star=2, L3Z=None, check=None):
        """N-1's tgen (T1-T4) and ceiling (L3Z, default ALL), N-2's read (T4, PF, CG, OM) and N-3's read (PF-G, CG-G,
        OM-G) at 2 b* as given, one less at b*, more after; N-3's check (fail_rows 1000, none wrong unless check says)."""
        def at(v):
            return {b: {"routed": v + i - 1, "status": "OPTIMAL", "budget": 0} for i, b in enumerate(A.BUDGETS)}
        cost = {b: {"pool_s": 1.0, "rows": 2, "row_s": 3.0} for b in A.BUDGETS}
        for root, name, obj in (
                ("n1", "n1.tgen.u1.json", {"runs": runs, "B": ALL - 10, "all_known": ALL, "b_star": b_star,
                                           "rules": {r: {"at": at(v)} for r, v in zip(A.RULES, T)}}),
                ("n1", "n1.ceil.u1.json", {"arms": {"ALL": {"routed": ALL}, "L3Z": {"routed": ALL if L3Z is None else L3Z}}}),
                ("n2", "n2.read.u1.json", {"gens": {g: {"at": at(v), "cost": cost}
                                                    for g, v in zip(("T4",) + G.GENS, (T[3],) + gens)}}),
                ("n3", "n3.read.u1.json", {"gens": {g: {"at": at(v), "cost": cost} for g, v in zip(N.GENS, geo)},
                                           "above_all": [], "legalized": 0, "unproved": 0}),
                ("n3", "n3.check.u1.json", dict({"fail_rows": 1000, "wrong": 0, "unknown_fail": 0, "unknown": 0,
                                                 "pairs": 5000, "moved": {"n": 3, "max_mm": 0.0, "off": 0}},
                                                **(check or {})))):
            d = os.path.join(tmp, root, cell)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "w") as f:
                json.dump(obj, f)

    def run_gate(self, tmp, cells):
        was = A.N1, G.N2, N.N3
        A.N1, G.N2, N.N3 = (os.path.join(tmp, x) for x in ("n1", "n2", "n3"))
        try:
            return json.loads(quiet(N.cmd_gate, cells)[1])
        finally:
            A.N1, G.N2, N.N3 = was

    def test_the_room_is_what_the_best_of_the_ten_leaves_at_2b_and_its_parts_above_and_under_L3Z(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 25 runs. f1: N-2's best OM 77, OM-G 79 closes 2 and leaves 1 (ALL 80, L3Z 78: under it 0, above it 1).
            # f2: T4 79, the G ones 70: 1 left, above L3Z (80)? no: L3Z 80 is ALL, so it is under it
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 76), (70, 70, 77), (78, 70, 79), L3Z=78)
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 79), (70, 70, 70), (70, 70, 70))
            # 100 runs: f1 PF-G 795 of 800 (5 left), f2 OM 790 (10 left, CG-G 788)
            self.write(tmp, "f1-n100-s9", 1000, 800, (780, 700, 700, 790), (791, 700, 700), (795, 700, 700), L3Z=796)
            self.write(tmp, "f2-n100-s9", 1000, 800, (780, 700, 700, 789), (700, 700, 790), (700, 788, 700), L3Z=780)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9", "f1-n100-s9", "f2-n100-s9"])
            s25, s100 = out["scales"]["25"], out["scales"]["100"]
            self.assertEqual(s25["room"]["2b*"], {"room": 2, "frac": 0.01, "closed": 2, "room before": 4, "room noP": 1,
                                                  "room P": 1, "room P before": 2})
            self.assertEqual(s25["G-N4"], {"room": 2, "frac": 0.01, "lower": 0.01, "pass": False})
            self.assertEqual(s25["G-N4p"], {"room": 1, "frac": 0.005, "lower": 0.0, "pass": False})
            self.assertEqual(s25["G-N4z"], {"room": 1, "frac": 0.005, "lower": 0.0, "pass": False})
            self.assertEqual(s25["at"]["2b*"]["max before"], 156)
            self.assertEqual(s25["at"]["2b*"]["max G"], 149)
            self.assertEqual(s25["at"]["2b*"]["max"], 158)
            self.assertEqual(s25["at"]["2b*"]["OM-G"], 149)
            self.assertEqual(s25["at"]["b*"]["max"], 156)
            self.assertEqual(sorted(s25["at"]["2b*"]), sorted(N.TEN + ("max before", "max G", "max")))
            self.assertEqual(s25["best_at_2b*"], {"f1-n25-s9": ["OM-G"], "f2-n25-s9": ["T4"]})
            self.assertEqual(s25["L3Z*"], 158)
            self.assertEqual(s25["cost_2b*"]["OM-G"], {"pool_s": 2.0, "rows": 4, "row_s": 6.0})
            self.assertEqual(s100["room"]["2b*"]["room"], 15)
            self.assertEqual(s100["room"]["2b*"]["closed"], 4)
            self.assertEqual((s100["room"]["2b*"]["room noP"], s100["room"]["2b*"]["room P"]), (1, 14))
            self.assertEqual(s100["room"]["2b*"]["room P before"], 14)
            self.assertEqual(s100["best_at_2b*"], {"f1-n100-s9": ["PF-G"], "f2-n100-s9": ["OM"]})
            self.assertEqual((s25["above_all"], s25["legalized"], s25["unproved"]), (0, 0, 0))

    def test_a_share_of_two_percent_passes_with_a_lower_bound_above_zero_and_fails_at_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70), (77, 70, 70), L3Z=78)   # 2 P left
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70), (70, 70, 70), L3Z=78)   # 2 P left
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N4"], {"room": 4, "frac": 0.02, "lower": 0.02, "pass": True})
            self.assertEqual(out["G-N4p"], {"room": 4, "frac": 0.02, "lower": 0.02, "pass": True})
            self.assertEqual(out["G-N4z"], {"room": 0, "frac": 0.0, "lower": 0.0, "pass": False})
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 80), (70, 70, 70), (70, 70, 70))        # 0 left
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 80), (70, 70, 70), (70, 70, 70))        # 0 left
            self.write(tmp, "f3-n25-s9", 100, 80, (70, 70, 70, 74), (70, 70, 70), (70, 70, 70), L3Z=77)   # 3 + 3
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9", "f3-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N4"], {"room": 6, "frac": 0.02, "lower": 0.0, "pass": False})
            self.assertEqual(out["G-N4z"], {"room": 3, "frac": 0.01, "lower": 0.0, "pass": False})

    def test_G_geo_holds_on_its_edges_and_fails_past_them(self):
        def geo(**check):
            with tempfile.TemporaryDirectory() as tmp:
                self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70), (70, 70, 70), check=check)
                self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70), (70, 70, 70))
                return self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]["G-geo"]
        self.assertEqual(geo(), {"fail_rows": 2000, "wrong": 0, "unknown_fail": 0, "pairs": 10000, "unknown": 0,
                                 "moved_off": 0, "pass": True})
        self.assertTrue(geo(wrong=2)["pass"])                         # 0.1 % of 2000
        self.assertFalse(geo(wrong=3)["pass"])
        self.assertTrue(geo(unknown_fail=40, unknown=90)["pass"])     # 2 %
        self.assertFalse(geo(unknown_fail=41)["pass"])
        self.assertFalse(geo(moved={"n": 3, "max_mm": 0.5, "off": 1})["pass"])
        self.assertFalse(geo(fail_rows=-1000)["pass"])                # no failing row to check against


if __name__ == "__main__":
    unittest.main()
