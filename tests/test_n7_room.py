"""Tests of scripts/n7_room.py (docs/orders/n7-room250-order.md): the five cells, the frozen model's refusal, the comparison
with the prototype, G-N4 recounted (the second gate on an unproved reading) and the decision table. No kernel; toy files.
  python tests/test_n7_room.py"""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get("N7_MUT") or os.path.join(REPO, "scripts", "n7_room.py")
SPEC = importlib.util.spec_from_file_location("n7_room", PATH)
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
L, A, N3, G = R.L, R.A, R.N3, R.G
TEN = list(L.TEN)
RULES = set(A.RULES)
GENS = set(G.GENS)


def toy_row(cell, runs, all_k, l3z, best, bound=None):
    """A cell's row where T1 lays best at 2 b* and every other generator 0; bound makes OM-G's reading unproved."""
    def entry(v, st="OPTIMAL", b=None):
        return {"routed": v, "status": st, "bound": b}
    rules, gens2, gens3 = {}, {}, {}
    for g in TEN:
        v = best if g == "T1" else 0
        if g in RULES:
            rules[g] = {"at": {"2b*": {"routed": v, "status": "OPTIMAL"}}}
        elif g in GENS:
            gens2[g] = {"at": {"2b*": entry(v)}}
        else:
            gens3[g] = {"at": {"2b*": entry(v)}}
    if bound is not None:
        gens3["OM-G"] = {"at": {"2b*": entry(best, "FEASIBLE", bound)}}
    return {"cell": cell, "runs": runs, "all": all_k, "l3z": l3z, "tg": {"B": 0, "b_star": 1, "rules": rules},
            "r2": {"gens": gens2}, "r3": {"gens": gens3}}


@contextlib.contextmanager
def swap(mod, name, val):
    was = getattr(mod, name)
    setattr(mod, name, val)
    try:
        yield
    finally:
        setattr(mod, name, was)


def quiet(f, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = f(*a)
    return rc, buf.getvalue()


class Cells(unittest.TestCase):
    def test_five_250_cells_of_seed_9(self):
        self.assertEqual(R.CELLS, ("f1-n250-s9", "f2-n250-s9", "f3-n250-s9", "f4-n250-s9", "f5-n250-s9"))
        self.assertEqual(R.PROTO_CELL, "f2-n250-s9")

    def test_scale_is_250(self):
        self.assertEqual({A.scale_of(c) for c in R.CELLS}, {250})

    def test_other_cell_refused(self):
        for f in (R.cmd_make, lambda c: R.cmd_read(c, 1.0, 1, 1), R.cmd_repro):
            with self.assertRaises(SystemExit):
                f("f6-n100-s100")

    def test_repro_only_on_prototype_cell(self):
        with self.assertRaises(SystemExit):
            R.cmd_repro("f1-n250-s9")

    def test_fresh_gives_back(self):
        was = L.FRESH
        with R.fresh():
            self.assertEqual(L.FRESH, R.CELLS)
        self.assertEqual(L.FRESH, was)

    def test_make_needs_the_pins(self):
        with swap(R.H, "pinned", lambda: ["no"]):
            for f in (lambda: R.cmd_make(R.CELLS[0]), lambda: R.cmd_read(R.CELLS[0], 1.0, 1, 1), R.cmd_oml):
                with self.assertRaises(SystemExit):
                    f()

    def test_make_inside_fresh(self):
        seen = []
        with swap(R.H, "pinned", lambda: []), swap(L, "cmd_make", lambda c: seen.append((c, L.FRESH)) or 0), \
                swap(L, "cmd_read", lambda c, t, w, s: seen.append((c, L.FRESH, t, w, s)) or 0):
            R.cmd_make(R.CELLS[1])
            R.cmd_read(R.CELLS[2], 600.0, 8, 1)
        self.assertEqual(seen, [(R.CELLS[1], R.CELLS), (R.CELLS[2], R.CELLS, 600.0, 8, 1)])

    def test_oml_is_marked_report_only(self):
        with swap(R.H, "pinned", lambda: []), swap(L, "gate", lambda c: {"cells": list(c)}):
            _, out = quiet(R.cmd_oml)
        d = json.loads(out)
        self.assertTrue(d["report_only"])
        self.assertEqual(d["gate"]["cells"], list(R.CELLS))


class Canon(unittest.TestCase):
    def test_pool_ignores_ids_and_clocks_only(self):
        a = {"cands": [{"id": "x", "t_solve": 1.0, "t_verify": 2.0, "layer": 1, "slot": 3, "segs": [1]}], "cost": 1}
        b = {"cands": [{"id": "y", "t_solve": 9.0, "t_verify": 8.0, "layer": 1, "slot": 3, "segs": [1]}], "cost": 2}
        self.assertEqual(R.canon_pool(a), R.canon_pool(b))
        b["cands"][0]["slot"] = 4
        self.assertNotEqual(R.canon_pool(a), R.canon_pool(b))

    def test_table_digest_matters(self):
        t = {"pool": "u1", "n_cand": 1, "rows": 2, "rows_digest": "a", "fail": [1], "tiers": [1], "n_timeout": 0, "audit": 1}
        u = dict(t, audit=2)
        self.assertEqual(R.canon_table(t), R.canon_table(u))
        for k, v in (("rows_digest", "b"), ("rows", 3), ("n_cand", 9), ("fail", [2]), ("tiers", [2]), ("n_timeout", 1),
                     ("pool", "x")):
            self.assertNotEqual(R.canon_table(t), R.canon_table(dict(t, **{k: v})), k)

    def test_ceil_and_tgen_routed_and_status(self):
        c = {"arms": {"B": {"routed": 3, "status": "OPTIMAL", "wall": 1}}}
        self.assertEqual(R.canon_ceil(c), {"B": (3, "OPTIMAL")})
        t = {"B": 1, "all_known": 2, "b_star": 3, "new": 4,
             "rules": {"T1": {"at": {"b*": {"routed": 5, "status": "OPTIMAL", "x": 1}}},
                       "R": {"at": {"b*": [{"routed": 6, "status": "FEASIBLE", "seed": 1}]}}}}
        self.assertEqual(R.canon_tgen(t), {"B": 1, "all_known": 2, "b_star": 3, "new": 4,
                                           "rules": {"T1": {"b*": (5, "OPTIMAL")}, "R": {"b*": [(6, "FEASIBLE")]}}})

    def test_make_and_read(self):
        m = {"L": 8, "b_star": 1, "gens": {"PF": {"digest": "d", "wall_s": 1}}}
        self.assertEqual(R.canon_make("gens")(m), {"L": 8, "b_star": 1, "digest": {"PF": "d"}})
        r = {"arms": {"OM-L": {"at": {"2b*": {"routed": 7, "status": "OPTIMAL", "wall": 2}}}}}
        self.assertEqual(R.canon_read("arms")(r), {"OM-L": {"2b*": (7, "OPTIMAL")}})

    def test_compare_list_names_ten(self):
        names = [x[0] for x in R.compare_list(R.PROTO_CELL)]
        self.assertEqual(names, ["pool", "table", "ceil", "tgen", "n2make", "n2read", "n3make", "n3read", "n4make", "n4read"])

    def test_compare_list_prototype_roots(self):
        byname = {x[0]: x for x in R.compare_list(R.PROTO_CELL)}
        for name, tag in (("pool", ""), ("n2make", "-n2"), ("n3read", "-n3"), ("n4make", "-n4")):
            self.assertIn(R.PROTO + tag + os.sep, byname[name][2], name)
        self.assertTrue(byname["table"][1].endswith("table.v1.json"))
        self.assertTrue(byname["pool"][1].endswith("pool.u1.json"))


class Repro(unittest.TestCase):
    def run_it(self, off, pro):
        with tempfile.TemporaryDirectory() as d:
            items = []
            for i, (a, b) in enumerate(zip(off, pro)):
                pa, pb = os.path.join(d, "a%d" % i), os.path.join(d, "b%d" % i)
                if a is not None:
                    with open(pa, "w") as f:
                        json.dump(a, f)
                if b is not None:
                    with open(pb, "w") as f:
                        json.dump(b, f)
                items.append(("x%d" % i, pa, pb, lambda v: v))
            with swap(R, "compare_list", lambda c: items):
                try:
                    rc, out = quiet(R.cmd_repro, R.PROTO_CELL)
                except SystemExit:
                    return "exit", None
            return rc, json.loads(out)

    def test_same(self):
        rc, d = self.run_it([1, 2], [1, 2])
        self.assertEqual((rc, d["same"], d["differ"]), (0, ["x0", "x1"], []))

    def test_differ_fails(self):
        rc, d = self.run_it([1, 2], [1, 3])
        self.assertEqual((rc, d["differ"]), (1, ["x1"]))

    def test_absent_official_is_skipped(self):
        rc, d = self.run_it([1, None], [1, 2])
        self.assertEqual((rc, d["absent"]), (0, ["x1"]))

    def test_nothing_to_compare_fails(self):
        rc, _ = self.run_it([None], [1])
        self.assertEqual(rc, 1)

    def test_no_prototype_file_stops(self):
        self.assertEqual(self.run_it([1], [None])[0], "exit")


class Room(unittest.TestCase):
    def gate(self, rows):
        by = {r["cell"]: r for r in rows}
        with swap(L, "cell_row", lambda c, arms=True: by[c]):
            return R.g_n4([r["cell"] for r in rows])

    def test_room_is_all_minus_best(self):
        g = self.gate([toy_row("a-n250-s9", 100, 90, 80, 85), toy_row("b-n250-s9", 100, 80, 70, 78)])
        self.assertEqual(g["first"]["room"], 7)
        self.assertEqual(g["first"]["frac"], 0.035)
        self.assertTrue(g["first"]["pass"])
        self.assertIsNone(g["second"])
        self.assertTrue(g["pass"])

    def test_threshold_is_two_percent(self):
        self.assertTrue(self.gate([toy_row("a-n250-s9", 100, 90, 80, 88)])["first"]["pass"])
        self.assertFalse(self.gate([toy_row("a-n250-s9", 100, 90, 80, 89)])["first"]["pass"])

    def test_lower_must_be_positive(self):
        g = self.gate([toy_row("a-n250-s9", 100, 90, 80, 90), toy_row("b-n250-s9", 100, 90, 80, 90)])
        self.assertEqual(g["first"]["lower"], 0)
        self.assertFalse(g["pass"])

    def test_a_lower_bound_at_zero_fails_above_the_threshold(self):
        rows = [toy_row("a-n250-s9", 100, 90, 80, 60)] + [toy_row("c%d-n250-s9" % i, 100, 90, 80, 90) for i in range(10)]
        g = self.gate(rows)                                              # 30 of 1,100 runs in one cell of eleven
        self.assertGreaterEqual(g["first"]["frac"], 0.02)
        self.assertEqual(g["first"]["lower"], 0)
        self.assertFalse(g["first"]["pass"])

    def test_unproved_makes_a_second_gate(self):
        g = self.gate([toy_row("a-n250-s9", 100, 90, 80, 80, bound=89.5)])     # found 80 (room 10), bound 89 (room 1)
        self.assertEqual(g["unproved@2b*"], 1)
        self.assertEqual(g["first"]["room"], 10)
        self.assertEqual(g["second"]["room"], 1)
        self.assertFalse(g["pass"])

    def test_second_passes_too(self):
        g = self.gate([toy_row("a-n250-s9", 100, 90, 80, 80, bound=85.5)])
        self.assertEqual(g["second"]["room"], 5)
        self.assertTrue(g["pass"])


class Rows(unittest.TestCase):
    def test_four_rows(self):
        self.assertEqual(R.row_of(False, True, True), "no-ceiling")
        self.assertEqual(R.row_of(True, False, False), "closed")
        self.assertEqual(R.row_of(True, True, False), "room-other")
        self.assertEqual(R.row_of(True, True, True), "room-P")

    def files(self, d, n4p, geo, g1, cells):
        cells = list(cells or R.CELLS)
        g = {"room": 40, "frac": 0.03, "lower": 0.02, "pass": True}
        n1 = {"scales": {"250": {"cells": cells, "G-N1": {"pass": g1}, "G-N2": {"pass": True}}}}
        n2 = {"scales": {"250": {"cells": cells, "G-N3": {"pass": True}, "G-N3z": {"pass": False}}}}
        n3 = {"scales": {"250": {"cells": cells, "G-N4": g, "G-N4p": dict(g, **{"pass": n4p}), "G-N4z": {"pass": False},
                                 "G-geo": {"pass": geo}}}}
        out = []
        for i, x in enumerate((n1, n2, n3)):
            p = os.path.join(d, "g%d.json" % i)
            with open(p, "w") as f:
                json.dump(x, f)
            out.append(p)
        return out

    def run_row(self, n4p=True, geo=True, g1=True, mismatch=False, mismatch_p=False, cells=None, second_fails=False):
        n4 = {"first": {"room": 41 if mismatch else 40, "frac": 0.03, "lower": 0.02, "pass": True}, "pass": not second_fails}
        np_ = {"first": {"room": 41 if mismatch_p else 40, "frac": 0.03, "lower": 0.02, "pass": n4p}, "pass": n4p}
        with tempfile.TemporaryDirectory() as d:
            ps = self.files(d, n4p, geo, g1, cells)
            with swap(R, "g_n4", lambda c: n4), swap(L, "g_n4p", lambda c: np_):
                rc, out = quiet(R.cmd_row, *ps)
        return rc, json.loads(out)

    def test_room_p(self):
        rc, d = self.run_row()
        self.assertEqual((rc, d["row"]), (0, "room-P"))
        for k in ("G-N1", "G-N2", "G-N3", "G-N3z", "G-N4", "G-N4p", "G-N4z", "G-geo"):
            self.assertIn(k, d)

    def test_room_other(self):
        self.assertEqual(self.run_row(n4p=False)[1]["row"], "room-other")

    def test_no_ceiling(self):
        self.assertEqual(self.run_row(g1=False)[1]["row"], "no-ceiling")

    def test_second_gate_decides(self):
        self.assertEqual(self.run_row(second_fails=True)[1]["row"], "closed")

    def test_geo_fail_stops(self):
        rc, d = self.run_row(geo=False)
        self.assertEqual((rc, d["row"], d["stop"]), (1, None, "G-geo"))

    def test_recount_must_match(self):
        with self.assertRaises(SystemExit):
            self.run_row(mismatch=True)
        with self.assertRaises(SystemExit):
            self.run_row(mismatch_p=True)

    def test_other_cells_refused(self):
        with self.assertRaises(SystemExit):
            self.run_row(cells=["f1-n250-s9"])


if __name__ == "__main__":
    unittest.main()
