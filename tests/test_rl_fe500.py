"""SE: the driver of L/X100fe at plan seeds 3 and 4 (scripts/rl_fe500.py): its constants, tasks, pins and preserve
set, the heavy limit, the guards on a row (SC's row guards on a copy at seed 1, and the guard row) and across the rows,
SC's official run, the draws and means, the gate's row and its readings, and the pool. SC's worker and row guards are
scripts/rl_fill500.py's (tests/test_rl_fill500.py, whose fixtures give SC's, SB's, RV's, RW's, RZ's and RX's rows
here: SC's L/X100fe 62 at seeds 1 and 2, OC 70, Best7 65, L/X100 63, theta 3).
  python tests/test_rl_fe500.py"""
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_fe500 as X
import test_rl_fill500 as TC

SC, TB = X.SC, TC.TB
CELLS = X.RV500
F1, F3, F5 = CELLS
ARM = X.ARM
VAL = 60                                                         # a new row's F300
_SC_GATE = []


# ---------------------------------------------------------------- rows
def sc_rows():
    """SC's rows (test_rl_fill500.rows_of): L/X100fe's F300 62 at seeds 1 and 2."""
    return TC.rows_of()


def sc_gate():
    """SC's gate on SC's rows (computed once; a copy each time)."""
    if not _SC_GATE:
        _SC_GATE.append(TC.gate_of())
    return copy.deepcopy(_SC_GATE[0])


def ref_of(sc=None, rz=None):
    return X.refs(TB.rv_rows(), TB.rw_frows(), rz or TB.rz_rows(), TB.rx_rows(), TC.sb_rows(), sc or sc_rows())


def guard_row(sc=None):
    """The guard row: SC's row (a copy)."""
    return copy.deepcopy(next(x for x in (sc or sc_rows()) if SC.key(x) == X.GUARDS[0]))


def new_row(cell, seed, f300=VAL):
    return TC.prow(cell, ARM, seed, f300)


def rows_of(v=None, sc=None, stuck=()):
    """Every task's row: the guard row SC's, a stuck task's (cell, seed) test_rl_fill500.stuck_row's, a new row's
    F300 v(cell, seed) (VAL unless given)."""
    out = []
    for t in X.tasks():
        _, c, _a, s = t
        f300 = VAL if v is None else v(c, s)
        out.append(guard_row(sc) if t in X.GUARDS else TC.stuck_row(c, ARM, s, f300) if (c, s) in stuck
                   else new_row(c, s, f300))
    return out


def gate_of(v=None, rows=None, sc=None, scg=None):
    sc = sc or sc_rows()
    return X.gate(rows or rows_of(v, sc), sc, scg or sc_gate(), TB.rw_frows(), TB.ceils())


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.ARM, "L/X100fe")
        self.assertEqual((X.OLD_SEEDS, X.SEEDS), ((1, 2), (3, 4)))
        self.assertEqual(X.GUARDS, (("plan", "f3-n500-s9", "L/X100fe", 1),))
        self.assertEqual(X.GUARD, "f3-n500-s9")
        self.assertEqual((X.HEAVY_CELL, X.MAX_HEAVY), ("f5-n500-s9", 2))
        self.assertEqual((X.WORKERS, X.LIMIT_S), (6, 4 * 3600))
        self.assertEqual((X.FINISH_SEED, X.BASE_DET, X.PRIMARY, X.TH), (1, 3, 300, 0.01))
        self.assertEqual((X.RV500, X.CELLS), (SC.RV500, SC.CELLS))
        self.assertEqual(X.CELLS, ("f1-n500-s9", "f5-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.SC_HEAD, "d70ec86")
        self.assertEqual(X.SC_OUT, ROOT / "build/sc-fill500")
        self.assertEqual(X.SC_FILES, ("rows.json", "gate.json", "run.json", "inputs.json"))
        self.assertEqual(X.SC_COLS, ("L/X100", "Best7", "Best9", "OC", "ALL*", "L/X100fe"))
        self.assertEqual((X.TWO, X.FOUR), ("L/X100fe@34", "L/X100fe@4"))
        self.assertEqual(X.COLS, X.SC_COLS + ("L/X100fe@34", "L/X100fe@4", "Best8"))
        self.assertEqual(X.DIFFS, {"Rfe@4": ("OC", "L/X100fe@4")})
        self.assertEqual(X.READ_DIFFS, {
            "Rfe@2": ("OC", "L/X100fe"), "Rfe34": ("OC", "L/X100fe@34"), "D34": ("L/X100fe@34", "L/X100fe"),
            "Db_fe@4": ("L/X100fe@4", "Best7"), "Dfe@4": ("L/X100fe@4", "L/X100"), "Rr7": ("OC", "Best7"),
            "Rr8": ("OC", "Best8"), "Best8-Best7": ("Best8", "Best7")})
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RX_OUT, X.RZ_OUT, X.SB_OUT),
                         (SC.RV_OUT, SC.RW_OUT, SC.RX_OUT, SC.RZ_OUT, SC.SB_OUT))

    def test_the_arm_is_public_f_without_h(self):
        self.assertEqual(SC.PF.PLANNERS[ARM.split("/")[1]], ("f", "est"))
        self.assertIn(ARM, SC.PUBLIC)

    def test_tasks_put_the_guard_then_the_heavy_cell(self):
        self.assertEqual(X.tasks(), [("plan", F3, ARM, 1), ("plan", F5, ARM, 3), ("plan", F5, ARM, 4),
                                     ("plan", F1, ARM, 3), ("plan", F3, ARM, 3), ("plan", F1, ARM, 4),
                                     ("plan", F3, ARM, 4)])
        self.assertEqual(X.tasks((F1,)), [("plan", F1, ARM, 3), ("plan", F1, ARM, 4)])
        self.assertEqual(X.tasks(guards=()), X.tasks()[1:])

    def test_a_rows_key_is_its_tasks(self):
        r = new_row(F1, 3)
        self.assertEqual(X.key(r), ("plan", F1, ARM, 3))
        self.assertEqual(X.key(("plan", F1, ARM, 3)), ("plan", F1, ARM, 3))

    @frozen.needs("m0b")
    def test_pins_hold_scs_pins_scs_outputs_and_the_driver(self):
        p = X.pin_paths()
        self.assertEqual(p, SC.pin_paths() + [ROOT / "build/sc-fill500" / n for n in X.SC_FILES]
                         + [ROOT / "scripts/rl_fe500.py"])
        self.assertEqual(len(p), len(set(p)))
        self.assertIn(ROOT / "scripts/rl_fill500.py", p)
        with mock.patch.object(X.R, "sha", lambda q: q.name):
            got = X.pins()
        self.assertEqual(got[X.rel(ROOT / "scripts/rl_fe500.py")], "rl_fe500.py")
        self.assertEqual(len(got), len(p))

    def test_preserve_holds_scs_and_scs_output(self):
        self.assertEqual(X.PRESERVE, SC.PRESERVE + (ROOT / "build/sc-fill500",))

    def test_read_and_rel_are_scs(self):
        self.assertEqual(X.rel(ROOT / "scripts/rl_fe500.py"), SC.rel(ROOT / "scripts/rl_fe500.py"))
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "x.json"
            q.write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(X.read(q), {"a": 1})


class Heavy(unittest.TestCase):
    def test_every_task_on_the_heavy_cell_is_heavy(self):
        self.assertEqual([t for t in X.tasks() if X.heavy(t)], [("plan", F5, ARM, 3), ("plan", F5, ARM, 4)])

    def test_a_heavy_task_waits_while_max_heavy_are_in_flight(self):
        q = [("plan", F5, ARM, 4), ("plan", F1, ARM, 3)]
        self.assertEqual(X.next_task(list(q), {1: ("plan", F5, ARM, 3)}), q[0])
        self.assertEqual(X.next_task(list(q), {1: ("plan", F5, ARM, 3)}, max_heavy=1), q[1])
        self.assertIsNone(X.next_task([q[0]], {1: ("plan", F5, ARM, 3), 2: ("plan", F5, ARM, 1)}))
        self.assertEqual(X.next_task([q[0]], {1: ("plan", F1, ARM, 3), 2: ("plan", F3, ARM, 3)}), q[0])


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def setUp(self):
        self.sc = sc_rows()
        self.ref = ref_of(self.sc)

    def test_good_rows_pass_and_count(self):
        for r in rows_of(sc=self.sc):
            n = X.check_plan(r, self.ref)
            self.assertEqual((n["mechanical"], n["start"], n["finishes"], n["est_reads"], n["truth_reads"]),
                             (1, 1, 2, 1, 0))
            self.assertEqual((n["capped_plans"], n["second_stage"], n["hints"]), (3, 2, 3))
            self.assertEqual(n["guards"], int(X.key(r) in X.GUARDS))

    def test_a_row_of_no_task_stops(self):
        for c, a, s in ((F1, ARM, 1), (F1, ARM, 5), (F1, "L/X100hfe", 3), (F3, ARM, 2)):
            with self.assertRaisesRegex(RuntimeError, "no task"):
                X.check_plan(TC.prow(c, a, s, VAL), self.ref)
        with self.assertRaisesRegex(RuntimeError, "no task"):
            X.check_plan(guard_row(self.sc), self.ref, guards=())

    def test_scs_row_guards_run_on_a_new_row_and_name_it(self):
        bad = {"valid": False}
        with self.assertRaisesRegex(RuntimeError, r"illegal or over-budget.*copy at seed 1; the row is L/X100fe "
                                                  r"seed 3 on f1-n500-s9"):
            X.check_plan(dict(new_row(F1, 3), **bad), self.ref)
        r = new_row(F5, 4)
        r["truth_reads"] = {"data": 1}
        with self.assertRaisesRegex(RuntimeError, "reads are not the planner's"):
            X.check_plan(r, self.ref)
        r = new_row(F3, 3)
        r["path"][1]["hint_n"] += 1
        with self.assertRaisesRegex(RuntimeError, "hint"):
            X.check_plan(r, self.ref)
        r = new_row(F1, 4)
        r["f300"]["1"]["routed"] = r["state_runs"] - 1
        with self.assertRaisesRegex(RuntimeError, "fewer runs than its state"):
            X.check_plan(r, self.ref)
        r = new_row(F1, 4)
        r["start_ids"] = [0, 2]
        with self.assertRaisesRegex(RuntimeError, "start"):
            X.check_plan(r, self.ref)

    def test_scs_guard_sees_the_copy_at_seed_1_and_the_row_keeps_its_seed(self):
        seen = []
        real = SC.check_plan

        def spy(r, ref, guards, proto, proto_first):
            seen.append((r["seed"], guards, proto, proto_first))
            return real(r, ref, guards=guards, proto=proto, proto_first=proto_first)
        r = new_row(F5, 3)
        with mock.patch.object(SC, "check_plan", spy):
            X.check_plan(r, self.ref)
        self.assertEqual(seen, [(1, (), {}, {})])
        self.assertEqual(r["seed"], 3)

    def test_a_stuck_new_row_passes(self):
        n = X.check_plan(TC.stuck_row(F1, ARM, 3), self.ref)
        self.assertEqual(n["stuck"], 1)

    def test_the_guard_row_must_be_scs_row(self):
        hurts = {
            "not SC's row": [lambda r: r.__setitem__("attempts", r["attempts"][::-1]),
                             lambda r: (r.__setitem__("sol", r["sol"][:-1]),
                                        r["f3"].__setitem__("sol", r["f3"]["sol"][:-1])),
                             lambda r: (r.__setitem__("routed", r["routed"] + 1),
                                        r["f3"].__setitem__("routed", r["f3"]["routed"] + 1))],
            "plans are not SC's": [lambda r: r["path"][0].__setitem__("left", r["path"][0]["left"] - 1),
                                   lambda r: r["path"][-1].__setitem__("routed", r["path"][-1]["routed"] + 1)],
            "F300 is not SC's": [lambda r: r["f300"]["1"].__setitem__("sol", r["f300"]["1"]["sol"][:-1]),
                                 lambda r: r["f300"]["1"].__setitem__("routed", r["f300"]["1"]["routed"] + 1)],
            "reads are not SC's": [lambda r: r.__setitem__("est_reads", {"est": 5})]}
        for why, fs in hurts.items():
            for f in fs:
                r = guard_row(self.sc)
                f(r)
                with self.assertRaisesRegex(RuntimeError, why):
                    X.check_plan(r, self.ref)

    def test_the_guard_compares_the_truths_reads_too(self):
        sc = sc_rows()
        g = next(x for x in sc if SC.key(x) == X.GUARDS[0])
        g["truth_reads"] = {"data": 0}                           # read nothing: SC's own guard lets it pass
        r = guard_row(sc)
        r["truth_reads"] = {}
        with self.assertRaisesRegex(RuntimeError, "reads are not SC's"):
            X.check_plan(r, ref_of(sc))

    def test_the_guard_row_compares_the_plans_one_by_one(self):
        r = guard_row(self.sc)
        r["path"] = r["path"][:-1]
        r["cost"] = SC.W.cost(r["path"])                          # SC's own guards pass: the count of plans differs
        self.assertEqual(SC.check_plan(dict(r), self.ref, guards=(), proto={}, proto_first={})["mechanical"], 1)
        with self.assertRaisesRegex(RuntimeError, "plans are not SC's"):
            X.check_plan(r, self.ref)
        r = guard_row(self.sc)
        r["path"][1]["master_s"] += 9.                          # the seconds are not the plan
        self.assertEqual(X.check_plan(r, self.ref)["guards"], 1)

    def test_a_guard_with_no_sc_row_stops(self):
        self.ref["sc"].pop((F3, ARM, 1))
        with self.assertRaisesRegex(RuntimeError, "no SC row"):
            X.check_plan(guard_row(self.sc), self.ref)

    def test_refs_hold_scs_refs_and_scs_rows(self):
        self.assertEqual(set(self.ref) - {"sc"}, set(SC.refs(TB.rv_rows(), TB.rw_frows(), TB.rz_rows(),
                                                             TB.rx_rows(), TC.sb_rows())))
        self.assertEqual(len(self.ref["sc"]), len(self.sc))
        self.assertIs(self.ref["sc"][(F3, ARM, 1)], next(x for x in self.sc if SC.key(x) == ("plan", F3, ARM, 1)))


class Across(unittest.TestCase):
    def setUp(self):
        self.sc = sc_rows()
        self.ref = ref_of(self.sc)
        self.rows = rows_of(sc=self.sc)

    def test_good_rows_pass_and_count(self):
        self.assertEqual(X.check_across(self.rows, self.ref), {"clauses": 6})
        self.assertEqual(X.check_across(self.rows, self.ref, cells=(F1,)), {"clauses": 2})

    def test_the_first_clauses_are_rzs_at_the_rows_seed(self):
        for r in self.rows:
            if X.key(r) not in X.GUARDS:
                self.assertEqual(r["path"][0]["clauses"], 1000 + r["seed"])
        r = next(r for r in self.rows if X.key(r) == ("plan", F5, ARM, 3))
        r["path"][0]["clauses"] = 1004                           # RZ's at seed 4, not 3
        with self.assertRaisesRegex(RuntimeError, "not RZ's L/X100's at seed 3 on f5"):
            X.check_across(self.rows, self.ref)

    def test_the_guard_rows_clauses_are_not_read(self):
        r = next(r for r in self.rows if X.key(r) in X.GUARDS)
        r["path"][0]["clauses"] = 1
        self.assertEqual(X.check_across(self.rows, self.ref), {"clauses": 6})

    def test_a_stuck_row_has_no_clauses_to_check(self):
        rows = rows_of(sc=self.sc, stuck={(F1, 3)})
        self.assertEqual(X.check_across(rows, self.ref), {"clauses": 5, "no_clauses": 1})

    def test_a_missing_rz_row_or_clauses_stops(self):
        rz = [z for z in TB.rz_rows() if (z["cell"], z["arm"], z.get("seed")) != (F3, "L/X100", 4)]
        with self.assertRaisesRegex(RuntimeError, "no first plan of RZ's L/X100 at seed 4 on f3"):
            X.check_across(self.rows, ref_of(self.sc, rz))
        rz = TB.rz_rows()
        for z in rz:
            if (z["cell"], z["arm"], z.get("seed")) == (F1, "L/X100", 3):
                z["path"][0].pop("clauses")
        with self.assertRaisesRegex(RuntimeError, "no first plan of RZ's"):
            X.check_across(self.rows, ref_of(self.sc, rz))

    def test_rows_check_each_rows_guards_and_the_guards_across_rows(self):
        n = X.check_rows(self.rows, self.ref)
        self.assertEqual((n["rows"], n["L_rows"], n["guards"], n["clauses"], n["mechanical"], n["finishes"]),
                         (7, 7, 1, 6, 7, 14))
        self.assertNotIn("TA_rows", n)
        bad = copy.deepcopy(self.rows)
        bad[3]["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            X.check_rows(bad, self.ref)
        bad = copy.deepcopy(self.rows)
        bad[2]["path"][0]["clauses"] = 7
        with self.assertRaisesRegex(RuntimeError, "clauses"):
            X.check_rows(bad, self.ref)

    def test_a_missing_or_repeated_row_stops(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[-1]], self.rows[1:]):
            with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
                X.check_rows(rows, self.ref)
        with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
            X.check_rows(self.rows + [new_row(F1, 5)], self.ref)
        self.assertEqual(X.check_rows(self.rows[1:], self.ref, guards=())["rows"], 6)


class Official(unittest.TestCase):
    def test_scs_official_run(self):
        good = {"head": "d70ec86818d7822285eb5cb1bb6d558fa748813b", "failure": None, "changed": [],
                "preserved_changed": []}
        self.assertTrue(X.sc_official(good))
        for k, v in (("head", "1ddb00f"), ("failure", "Traceback"), ("changed", ["x"]),
                     ("preserved_changed", ["y"])):
            self.assertFalse(X.sc_official(dict(good, **{k: v})), k)


# ---------------------------------------------------------------- draws and means
class Draws(unittest.TestCase):
    def test_draws_are_scs_seeds_and_the_new_rows(self):
        plan = X.draws(rows_of(lambda c, s: 50 + s), sc_rows())
        self.assertEqual(plan, {(c, ARM): {1: 62, 2: 62, 3: 53, 4: 54} for c in CELLS})
        self.assertEqual(list(plan[(F1, ARM)]), [1, 2, 3, 4])
        plan = X.draws(rows_of(lambda c, s: 50 + s)[::-1], sc_rows()[::-1])   # the seeds in order, whatever the rows'
        self.assertEqual(list(plan[(F1, ARM)]), [1, 2, 3, 4])

    def test_the_guard_row_and_scs_other_rows_are_not_read(self):
        rows = rows_of()
        rows[0]["f300"]["1"]["routed"] = 1                     # the guard row
        sc = sc_rows()
        for x in sc:
            if x["arm"] != ARM:
                x["f300"]["1"]["routed"] = 2
        for order in (sc, sc[::-1]):
            self.assertEqual(X.draws(rows, order)[(F3, ARM)], {1: 62, 2: 62, 3: VAL, 4: VAL})
        self.assertEqual(set(X.draws(rows, sc, cells=(F1,))), {(F1, ARM)})

    def test_means_read_scs_cells_and_the_four_seeds(self):
        by = X.means(X.draws(rows_of(lambda c, s: 50 + s), sc_rows()), sc_gate())
        g = sc_gate()["cells"][F1]
        for a in X.SC_COLS:
            self.assertEqual(by[(F1, a)], g[a])
        self.assertEqual((g["OC"], g["Best7"], g["L/X100fe"]), (70, 65, 62))
        self.assertEqual((by[(F1, X.TWO)], by[(F1, X.FOUR)], by[(F1, "Best8")]), (53.5, 57.75, 65))
        by = X.means(X.draws(rows_of(lambda c, s: 80 + s), sc_rows()), sc_gate())
        self.assertEqual((by[(F5, X.FOUR)], by[(F5, "Best8")]), (72.75, 72.75))   # (62 + 62 + 83 + 84) / 4
        scg = sc_gate()
        scg["cells"][F1]["Best9"] = 68                            # Best8 is Best7's and ARM@4's, not Best9's
        by = X.means(X.draws(rows_of(), sc_rows()), scg)
        self.assertEqual((by[(F1, "Best9")], by[(F1, "Best8")], by[(F1, X.FOUR)]), (68, 65, 61.0))

    def test_scs_rows_must_give_scs_means(self):
        sc = sc_rows()
        next(x for x in sc if SC.key(x) == ("plan", F5, ARM, 2))["f300"]["1"]["routed"] = 63
        with self.assertRaisesRegex(RuntimeError, "SC's rows do not give SC's L/X100fe on f5"):
            X.means(X.draws(rows_of(), sc), sc_gate())

    def test_every_mean_needs_exactly_the_four_seeds(self):
        rows = [r for r in rows_of() if X.key(r) != ("plan", F1, ARM, 4)]
        with self.assertRaisesRegex(RuntimeError, r"has seeds \[1, 2, 3\]"):
            X.means(X.draws(rows, sc_rows()), sc_gate())
        with self.assertRaisesRegex(RuntimeError, r"has seeds \[1, 2, 3, 4, 5\]"):
            X.means(X.draws(rows_of() + [new_row(F3, 5)], sc_rows()), sc_gate())
        with self.assertRaisesRegex(RuntimeError, "has seeds"):
            X.seeds_of({}, F1, (1,))


# ---------------------------------------------------------------- gate
class Gate(unittest.TestCase):
    def test_room_holds_with_one_percent_and_a_positive_lower_bound(self):
        g = gate_of()
        self.assertEqual(g["decision"], "room-holds")
        self.assertEqual(g["checks"], {"room": True, "one_percent": True, "lower_positive": True})
        d = g["diffs"]["Rfe@4"]
        self.assertEqual((d["sum"], d["cells"]), (27.0, [9.0, 9.0, 9.0]))
        self.assertAlmostEqual(d["rel"], 0.09)
        self.assertAlmostEqual(d["lower"], 0.09)

    def test_exactly_one_percent_holds(self):
        g = gate_of(lambda c, s: 76)                              # mu@4 69: Rfe@4 = 3 = theta
        self.assertEqual(g["diffs"]["Rfe@4"]["sum"], 3.0)
        self.assertEqual(g["decision"], "room-holds")
        g = gate_of(lambda c, s: 73 + s)                          # mu@4 69.25: 2.25 < theta
        self.assertEqual(g["decision"], "room-thin")
        self.assertEqual(g["checks"], {"room": False, "one_percent": False, "lower_positive": True})

    def test_room_is_thin_without_a_positive_lower_bound(self):
        g = gate_of(lambda c, s: 40 if c == F1 else 80)           # +19, -1, -1: 17 runs, lower < 0
        self.assertEqual(g["diffs"]["Rfe@4"]["cells"], [19.0, -1.0, -1.0])
        self.assertEqual(g["decision"], "room-thin")
        self.assertEqual(g["checks"], {"room": False, "one_percent": True, "lower_positive": False})
        g = gate_of(lambda c, s: 78)                              # mu@4 70 = OC
        self.assertEqual((g["decision"], g["diffs"]["Rfe@4"]["sum"]), ("room-thin", 0.0))
        self.assertEqual(g["checks"]["lower_positive"], False)

    def test_the_gate_checks_scs_theta_and_bar(self):
        scg = sc_gate()
        scg["theta"] += 1
        with self.assertRaisesRegex(RuntimeError, "theta"):
            gate_of(scg=scg)
        scg = sc_gate()
        scg["bar"] += 0.5
        with self.assertRaisesRegex(RuntimeError, "bar"):
            gate_of(scg=scg)
        scg = sc_gate()
        scg["cells"][F3]["Best7"] += 1
        with self.assertRaisesRegex(RuntimeError, "bar"):
            gate_of(scg=scg)

    def test_sums_bars_cells_and_draws(self):
        g = gate_of(lambda c, s: 50 + s)
        self.assertEqual((g["theta"], g["threshold"], g["primary"], g["seeds"]), (3.0, 0.01, 300, [1, 2, 3, 4]))
        self.assertEqual(g["sums"], {"L/X100": 189, "Best7": 195, "Best9": 195, "OC": 210, "ALL*": 240,
                                     ARM: 186.0, X.TWO: 160.5, X.FOUR: 173.25, "Best8": 195})
        self.assertEqual((g["bar7"], g["bar8"]), (198.0, 198.0))
        self.assertEqual(g["cells"][F5][X.FOUR], 57.75)
        self.assertEqual(g["draws"][F3], {1: 62, 2: 62, 3: 53, 4: 54})
        g = gate_of(lambda c, s: 80 if c == F5 else 50)
        self.assertEqual(g["sums"]["Best8"], 65 + 65 + 71)
        self.assertEqual(g["bar8"], 201 + 3.0)

    def test_the_gate_writes_as_json(self):
        g = gate_of()
        with tempfile.TemporaryDirectory() as d:
            X.R.write(Path(d) / "gate.json", g)
            back = json.loads((Path(d) / "gate.json").read_text(encoding="utf-8"))
        self.assertEqual(back["decision"], "room-holds")
        self.assertEqual(back["draws"][F1], {"1": 62, "2": 62, "3": VAL, "4": VAL})


class Readings(unittest.TestCase):
    def test_the_differences(self):
        d = gate_of(lambda c, s: 50 + s)["readings"]["diffs"]
        self.assertEqual(set(d), set(X.READ_DIFFS))
        want = {"Rfe@2": 24.0, "Rfe34": 49.5, "D34": -25.5, "Db_fe@4": -21.75, "Dfe@4": -15.75, "Rr7": 15.0,
                "Rr8": 15.0, "Best8-Best7": 0.0}
        self.assertEqual({k: v["sum"] for k, v in d.items()}, want)
        self.assertEqual(d["D34"]["cells"], [-8.5, -8.5, -8.5])

    def test_each_rows_masters(self):
        rows = rows_of()
        m = gate_of(rows=rows)["readings"]["masters"]
        self.assertEqual(set(m), {f"{r['cell']} {r['arm']} {r['seed']}" for r in rows})
        self.assertEqual(m[f"{F1} {ARM} 3"], SC.masters_of(rows[3], TB.ALL, VAL))
        self.assertEqual(m[f"{F3} {ARM} 1"]["f300"], 62)

    def test_the_four_draws(self):
        n = gate_of(lambda c, s: 50 + s)["readings"]["noise"]
        self.assertEqual(n[F1]["draws"], [62, 62, 53, 54])
        self.assertAlmostEqual(n[F1]["sd"], 4.9244289, places=6)
        self.assertEqual((n[F1]["mean12"], n[F1]["mean34"]), (62.0, 53.5))

    def test_the_reads_time_and_memory(self):
        rows = rows_of()
        rows[2]["task_s"], rows[4]["peak_mb"] = 99., 700
        rows[5]["f300"]["1"]["status"] = "OPTIMAL"
        r = gate_of(rows=rows)["readings"]
        self.assertEqual(r["reads"], {"est": 28, "truth": 0})
        self.assertEqual(r["time"], {"rows": 7, "task_s": 6 * 20. + 99., "task_s_max": 99., "peak_mb_max": 700,
                                     "f300_wall": 7 * 300., "f300_status": {"FEASIBLE": 6, "OPTIMAL": 1}})


# ---------------------------------------------------------------- pool
class Done:
    """A task that ends at its lag + 1st ready()."""
    def __init__(self, fn, args, pool, lag=0):
        self.fn, self.args, self.pool, self.lag = fn, args, pool, lag

    def ready(self):
        self.lag -= 1
        return self.lag < 0

    def get(self):
        self.pool.flight.remove(self.args[0])
        return self.fn(*self.args)


class FakePool:
    """Heavy tasks (f5's) end at their lag + 1st ready(), the rest at the first; most_heavy is the most heavy tasks in
    flight."""
    def __init__(self, lag=0):
        self.sent, self.flight, self.terminated, self.lag, self.most_heavy, self.most = [], [], False, lag, 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        if len(self.sent) >= 30:                                # 7 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(t[1] == F5 for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if args[0][1] == F5 else 0)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, workers=X.WORKERS, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv"):
        self.infos, sleeps = [], []
        self.sc = sc_rows()
        self.ref = ref_of(self.sc)

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 2000:
                raise RuntimeError("runaway loop")

        def task(t, info, source):
            self.infos.append((t, info, source))
            _, c, _a, s = t
            r = guard_row(self.sc) if t in X.GUARDS else new_row(c, s)
            if hurt:
                hurt(r)
            return r
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, q, self.ref, workers=workers, limit_s=limit_s, source=source, task_fn=task,
                               pool=self.pool, poll=0., max_heavy=max_heavy)

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool()
        self.assertEqual(self.pool.sent, X.tasks())
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.assertEqual(X.check_rows(rows, self.ref)["rows"], 7)
        rows = self.run_pool(lag=10, max_heavy=1)               # the heavy wait reorders the sends, not the rows
        self.assertNotEqual(self.pool.sent, X.tasks())
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])

    def test_a_task_gets_its_cells_q_and_the_source(self):
        self.run_pool()
        self.assertEqual(self.infos[0], (X.GUARDS[0], {"sha256": F3}, "rv"))
        self.assertEqual({(t[1], i["sha256"]) for t, i, _s in self.infos}, {(t[1], t[1]) for t in X.tasks()})
        self.run_pool(source="ru")
        self.assertEqual({x[2] for x in self.infos}, {"ru"})

    def test_the_default_worker_is_scs(self):
        seen = []

        class Pool1(FakePool):
            def apply_async(self, fn, args):
                seen.append(fn)
                return super().apply_async(lambda t, i, s: new_row(t[1], t[3]) if t not in X.GUARDS
                                           else guard_row(sc), args)
        sc = sc_rows()
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", lambda s: None):
            X.run_tasks(Path(tempfile.mkdtemp()), {c: {} for c in CELLS}, ref_of(sc), pool=Pool1(), poll=0.)
        self.assertEqual(set(seen), {SC._task})

    def test_no_more_than_max_heavy_tasks_are_in_flight(self):
        self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 2)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 3, 6):
            self.run_pool(lag=10, workers=workers, max_heavy=1)
            self.assertEqual(self.pool.most, workers)
        self.run_pool(lag=10, workers=7)
        self.assertEqual(self.pool.most, 7)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F1, ARM, 3):
                r["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            self.run_pool(hurt=hurt, workers=1)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual([X.key(x) for x in part], [X.key(t) for t in X.tasks()[:4]])

    def test_a_bad_guard_row_stops_first(self):
        def hurt(r):
            if X.key(r) == X.GUARDS[0]:
                r["attempts"] = r["attempts"][::-1]
        with self.assertRaisesRegex(RuntimeError, "not SC's row"):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_row_that_is_not_its_tasks_stops(self):
        def hurt(r):
            if X.key(r) == ("plan", F5, ARM, 4):
                r["seed"] = 3
        with self.assertRaisesRegex(RuntimeError, "not its task's"):
            self.run_pool(hurt=hurt)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F3, ARM, 3):
                raise RuntimeError("worker")
        with self.assertRaisesRegex(RuntimeError, "worker"):
            self.run_pool(hurt=hurt, workers=1)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), X.tasks().index(("plan", F3, ARM, 3)))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())
        self.assertTrue(self.pool.terminated)


if __name__ == "__main__":
    unittest.main()
