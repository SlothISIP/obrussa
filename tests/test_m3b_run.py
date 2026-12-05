"""M-3b tests (docs/orders/m3b-ladder-order.md): the driver scripts/m3b_run.py. No kernel, no file under build/ (the cells are toy
instances, the kernel and the ship scripts are replaced by fakes). Needs ortools, numpy, scipy; no torch.
  python tests/test_m3b_run.py
`scripts/m3b_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("M3_RL") or os.path.join(REPO, "rl")
SCRIPTS = os.environ.get("M3_SCRIPTS") or os.path.join(REPO, "scripts")
os.environ.setdefault("M3_RL", RL)
os.environ.setdefault("M3_SCRIPTS", SCRIPTS)
os.environ.setdefault("M0B_RL", RL)
os.environ.setdefault("M0B_SCRIPTS", SCRIPTS)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RL)
sys.path.insert(0, os.path.join(REPO, "tests"))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import assign_scale as S  # noqa: E402
import ls_model as LS  # noqa: E402
import m0b_gate  # noqa: E402
import m3b_run as R  # noqa: E402
from test_assign_lns import sparse  # noqa: E402


def toy(seed=301, n_run=24):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.2, tray_area=450.0)


def model(d=16, T=2, seed=3):
    return LS.LsModel(LS.random_tensors(d, T, np.random.default_rng(seed)), d, T)


CFG = {"b0_k": 6, "k": 8, "n_draw": 4, "model_id": "ls-test"}


def line(k, n, routed, cell="c", seed=1, valid=True, over=False):
    return {"cell": cell, "k": k, "n_draw": n, "routed": routed, "valid": valid, "over_budget": over, "seed": seed}


class Select(unittest.TestCase):
    def test_the_highest_mean_wins_then_the_smaller_n_then_the_smaller_k(self):
        rows = [line(60, 8, 10), line(60, 32, 12), line(90, 32, 12), line(60, 128, 12), line(90, 128, 12), line(90, 512, 11)]
        table, pick = R.select_rows(rows)
        self.assertEqual(pick, (60, 32))                              # 12.0 four ways: the smaller N, then the smaller k
        self.assertEqual(len(table), 6)
        self.assertEqual(R.select_rows([line(90, 8, 12), line(60, 8, 12)])[1], (60, 8))
        self.assertEqual(R.select_rows([line(60, 128, 12), line(90, 32, 12)])[1], (90, 32))     # N before k
        table, pick = R.select_rows([line(60, 8, 5, cell="a"), line(60, 8, 9, cell="b"), line(90, 8, 8, cell="a"), line(90, 8, 7, cell="b")])
        self.assertEqual(pick, (90, 8))                               # the mean over cells and seeds: 7.0 against 7.5
        self.assertEqual(table[0][:2], (7.5, 2))

    def test_a_line_that_is_invalid_or_over_budget_does_not_count(self):
        rows = [line(60, 8, 10), line(60, 8, 30, valid=False), line(60, 8, 40, over=True), line(90, 8, 9)]
        table, pick = R.select_rows(rows)
        self.assertEqual(pick, (60, 8))
        self.assertEqual(table[0], (10.0, 1, 60, 8))
        self.assertEqual(R.select_rows([line(60, 8, 10, valid=False)]), ([], None))


def make_read(cell, vals, same=(), bad=None):
    """A read file with the routed counts vals[method] = [seed 1, 2, 3]; `same` names the seeds where L's solution is B2's."""
    methods = {}
    for m, v in vals.items():
        methods[m] = [{"method": m, "seed": s, "routed": x, "valid": True, "over_budget": False, "info": {"legalized": 0},
                       "sol": [sum(map(ord, m)), s, x]} for s, x in zip((1, 2, 3), v)]
    for s in same:
        methods["L"][s - 1]["sol"] = list(methods["B2"][s - 1]["sol"])
    rd = {"cell": cell, "seeds": [1, 2, 3], "config": {"b0_k": 60, "k": 60, "n_draw": 128, "model_id": "ls-x"}, "methods": methods,
          "replay": {m: {"equal": True} for m in vals}}
    if bad:
        bad(rd)
    return rd


CELLS = ("f1-n500-s8", "f3-n500-s8", "f5-n500-s8", "f1-n500-s11", "f3-n500-s11", "f5-n500-s11")


def six_reads(l_gain, b2_gain=1.0, b1_gain=1.5):
    reads = {}
    for i, cell in enumerate(CELLS):
        base = 300 + 4 * i
        b0 = [base, base + 1, base - 1]
        reads[cell] = make_read(cell, {"B0": b0, "B1": [x + b1_gain for x in b0], "B2": [x + b1_gain + b2_gain for x in b0],
                                       "L": [x + b1_gain + b2_gain + l_gain[i] for x in b0]})
    return reads


class Gate(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(R.classify(1.0, 0.01), "pass")
        self.assertEqual(R.classify(2.5, 0.0), "borderline")                 # a lower bound of exactly 0 is not above 0
        self.assertEqual(R.classify(0.99, 0.4), "borderline")
        self.assertEqual(R.classify(0.2, -0.5), "fail")
        self.assertEqual(R.classify(-3.0, -4.0), "fail")

    def test_the_verdict_is_the_bootstrap_of_the_cell_differences(self):
        gains = [1.5, 2.0, 0.5, 1.0, 3.0, 2.0]
        g = R.gate_reads(six_reads(gains))
        self.assertTrue(g["ok"], g["problems"])
        want = dict(zip(CELLS, gains))
        self.assertEqual(g["cells"], sorted(CELLS))                          # the values come in the order of the sorted names
        for c, a in zip(g["cells"], g["g3bpp"]["values"]):
            self.assertAlmostEqual(a, want[c])
        self.assertAlmostEqual(g["g3bpp"]["mean"], sum(gains) / 6)
        self.assertEqual(g["g3bpp"]["lower"], m0b_gate.bootstrap_lower(g["g3bpp"]["values"]))
        self.assertEqual(g["g3bpp"]["verdict"], "pass")
        self.assertTrue(g["weak_power"])
        self.assertEqual((g["seed"], g["draws"]), (20260925, 10000))

    def test_a_pass_needs_the_mean_and_the_bound(self):
        g = R.gate_reads(six_reads([0.4, 0.5, 0.3, 0.6, 0.5, 0.4]))
        self.assertGreater(g["g3bpp"]["lower"], 0)
        self.assertLess(g["g3bpp"]["mean"], 1.0)
        self.assertEqual(g["g3bpp"]["verdict"], "borderline")
        g = R.gate_reads(six_reads([5.0, -2.0, 4.0, -1.0, 6.0, 0.0]))
        self.assertGreaterEqual(g["g3bpp"]["mean"], 1.0)
        self.assertLessEqual(g["g3bpp"]["lower"], 0)
        self.assertEqual(g["g3bpp"]["verdict"], "borderline")
        g = R.gate_reads(six_reads([0.0, -1.0, 1.0, -0.5, 0.5, -1.0]))
        self.assertEqual(g["g3bpp"]["verdict"], "fail")

    def test_the_ladder_has_five_rows_and_adopts_b2_only_with_a_positive_bound(self):
        g = R.gate_reads(six_reads([0.0] * 6, b2_gain=1.0, b1_gain=2.0))
        self.assertEqual(list(g["ladder"]), ["B1-B0", "B2-B1", "B2-B0", "L-B1", "L-B0"])
        for i in range(6):
            self.assertAlmostEqual(g["ladder"]["B1-B0"]["values"][i], 2.0)
            self.assertAlmostEqual(g["ladder"]["B2-B1"]["values"][i], 1.0)
            self.assertAlmostEqual(g["ladder"]["B2-B0"]["values"][i], 3.0)
            self.assertAlmostEqual(g["ladder"]["L-B1"]["values"][i], 1.0)
            self.assertAlmostEqual(g["ladder"]["L-B0"]["values"][i], 3.0)
        self.assertTrue(g["ladder"]["B1-B0"]["all_positive"])
        self.assertTrue(g["adopt_b2"] and g["adopt_b1"])
        g = R.gate_reads(six_reads([0.0] * 6, b2_gain=-0.5))
        self.assertFalse(g["adopt_b2"])
        self.assertTrue(g["adopt_b1"])
        reads = six_reads([0.0] * 6)
        for c, shift in zip(CELLS, (3.0, -2.0, 3.0, -2.0, 3.0, -2.0)):          # B2 - B1 positive on average, lower bound below 0
            for r in reads[c]["methods"]["B2"]:
                r["routed"] += shift - 1.0
        g = R.gate_reads(reads)
        self.assertGreater(g["ladder"]["B2-B1"]["mean"], 0)
        self.assertLessEqual(g["ladder"]["B2-B1"]["lower"], 0)
        self.assertFalse(g["adopt_b2"])

    def test_the_sensitivities(self):
        reads = six_reads([1.0] * 6)
        reads["f1-n500-s8"]["methods"]["L"][0]["sol"] = list(reads["f1-n500-s8"]["methods"]["B2"][0]["sol"])
        reads["f3-n500-s11"]["methods"]["L"][2]["sol"] = list(reads["f3-n500-s11"]["methods"]["B2"][2]["sol"])
        for c in reads:                                                   # the units (a): one per cell and seed
            for m in ("B2", "L"):
                for r in reads[c]["methods"][m]:
                    r["routed"] += {1: 0, 2: 1, 3: -1}[r["seed"]] * (m == "L")
        g = R.gate_reads(reads)
        self.assertEqual(g["sens_units"]["n"], 18)
        self.assertEqual(sorted(g["sens_units"]["values"]), sorted([1.0, 2.0, 0.0] * 6))
        self.assertEqual(g["sens_units"]["lower"], m0b_gate.bootstrap_lower(g["sens_units"]["values"]))
        self.assertEqual(g["sens_by_seed"], {"8": 1.0, "11": 1.0})
        self.assertEqual(g["sens_same_solution"], {"pairs": 2, "of": 18})

    def test_by_seed_splits_the_cells_by_the_seed_of_their_name(self):
        g = R.gate_reads(six_reads([1.0, 1.0, 1.0, 3.0, 3.0, 3.0]))
        self.assertEqual(g["sens_by_seed"], {"8": 1.0, "11": 3.0})

    def test_a_run_that_is_not_clean_is_a_problem(self):
        def invalid(rd):
            rd["methods"]["L"][1]["valid"] = False

        def over(rd):
            rd["methods"]["B0"][2]["over_budget"] = True

        def legalized(rd):
            rd["methods"]["B2"][0]["info"]["legalized"] = 2

        def replay(rd):
            rd["replay"]["B1"]["equal"] = False

        def few(rd):
            rd["methods"]["B1"].pop()

        for bad, word in ((invalid, "valid"), (over, "over_budget"), (legalized, "legalized"), (replay, "replay"), (few, "has 2 runs")):
            reads = six_reads([1.0] * 6)
            bad(reads["f5-n500-s8"])
            g = R.gate_reads(reads)
            self.assertFalse(g["ok"], word)
            self.assertTrue(any(word in p and "f5-n500-s8" in p for p in g["problems"]), (word, g["problems"]))
        self.assertTrue(R.gate_reads(six_reads([1.0] * 6))["ok"])


class Run(unittest.TestCase):
    def test_the_methods_use_their_own_k_and_neighbourhood_count(self):
        inst = toy()
        m = model()
        out = {n: R.run_method(inst, n, CFG, 1, float("inf"), m, max_iters=5) for n in R.METHODS}
        self.assertEqual({n: (r["k"], r["n_draw"]) for n, r in out.items()}, {"B0": (6, 1), "B1": (6, 1), "B2": (8, 4), "L": (8, 4)})
        self.assertEqual(out["B2"]["info"]["scorer"], "Cover")
        self.assertEqual(out["L"]["info"]["scorer"], "LsScorer")
        self.assertIsNone(out["B1"]["info"]["scorer"])
        self.assertEqual(out["B1"]["sol"], out["B0"]["sol"])                # the faster model gives B0's solution
        for r in out.values():
            self.assertTrue(r["valid"])
            self.assertFalse(r["over_budget"])
            self.assertNotIn("wall", r["info"])
            self.assertEqual(r["routed"], len(r["sol"]))
        with self.assertRaises(ValueError):
            R.run_method(inst, "B3", CFG, 1, 1.0)

    def test_the_budget_of_a_run_includes_the_construction_of_its_scorer(self):
        inst = toy()
        seen = {}

        class SlowCover:
            def __init__(self, inst):
                import time
                time.sleep(0.4)

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["budget"] = budget_s
            seen["scorer"] = scorer
            return [], {}

        with mock.patch.object(R.L2, "Cover", SlowCover), mock.patch.object(R.L2, "lns2", fake):
            r = R.run_method(inst, "B2", CFG, 1, 1.0)
        self.assertLess(seen["budget"], 0.6)
        self.assertGreater(seen["budget"], 0.0)
        self.assertGreaterEqual(r["wall"], 0.4)
        self.assertTrue(isinstance(seen["scorer"], SlowCover))

    def test_over_budget_is_a_wall_clock_beyond_one_and_a_quarter_budgets(self):
        inst = toy()

        def slow(inst, budget_s, k, n_draw, scorer, seed, **kw):
            import time
            time.sleep(0.3)
            return [], {}

        with mock.patch.object(R.L2, "lns2", slow):
            self.assertTrue(R.run_method(inst, "B1", CFG, 1, 0.2)["over_budget"])
            self.assertFalse(R.run_method(inst, "B1", CFG, 1, 0.3)["over_budget"])        # 0.3 s of 0.3 s
            self.assertFalse(R.run_method(inst, "B1", CFG, 1, float("inf"))["over_budget"])

    def test_a_read_has_three_seeds_per_method_and_every_replay_is_equal(self):
        inst = toy()
        out = []
        res = R.read_cell(inst, "toy", CFG, model(), per_run=0.03, log=out.append)
        self.assertEqual(res["seeds"], [1, 2, 3])
        self.assertEqual(list(res["methods"]), ["B0", "B1", "B2", "L"])
        for m in R.METHODS:
            self.assertEqual([r["seed"] for r in res["methods"][m]], [1, 2, 3])
            self.assertTrue(all(r["valid"] for r in res["methods"][m]))
            self.assertTrue(res["replay"][m]["equal"], m)
        self.assertEqual(res["runs"], 24)
        self.assertAlmostEqual(res["budget_s"], 0.72)
        self.assertEqual(res["config"], {k: CFG[k] for k in ("b0_k", "k", "n_draw", "model_id")})
        order = [(int(s.split()[1]), s.split()[2]) for s in out if s.startswith("  seed")]
        self.assertEqual(order, [(s, m) for s in (1, 2, 3) for m in R.METHODS])        # seeds in order, B0 B1 B2 L within a seed
        json.dumps(res)                                                                # a read file is plain JSON

    def test_a_replay_skips_the_iterations_the_clock_cut(self):
        inst = toy()

        def cutting(orig):
            def sub(inst, prep, cur, free, det, wall, seed):
                res = orig(inst, prep, cur, free, det, wall, seed)
                if wall < 5.0 and (seed % 1000003) % 2 == 0:               # only the timed runs (a replay has no clock), every second iteration
                    return res[0], res[1], res[2], res[3], True
                return res
            return sub

        with mock.patch.object(R.L, "subsolve", cutting(L.subsolve)), mock.patch.object(R.L2, "fast_subsolve", cutting(L2.fast_subsolve)):
            res = R.read_cell(inst, "toy", CFG, model(), per_run=0.03, seeds=(1,), log=lambda s: None)
        for m in R.METHODS:
            first = res["methods"][m][0]["info"]
            self.assertGreater(first["time_cut"], 0, m)
            self.assertEqual(first["cut_iters"], [i for i in range(first["iters"]) if i % 2 == 0][:first["time_cut"]], m)
            self.assertTrue(res["replay"][m]["equal"], m)

    def test_the_registered_constants(self):
        self.assertEqual((R.SUB_DET, R.SUB_WALL, R.OVER, R.TAIL_S, R.NEG_KEEP, R.MIN_TAIL_POS, R.LOG_K, R.PASS_MEAN),
                         (2.0, 20.0, 1.25, 10.0, 0.25, 300, 60, 1.0))
        self.assertEqual((R.METHODS, R.READ_SEEDS), (("B0", "B1", "B2", "L"), (1, 2, 3)))

    def test_the_evaluation_process_never_imports_torch(self):
        code = ("import sys, random\n"
                "sys.path.insert(0, %r); sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
                "import numpy as np, m3b_run as R, ls_model as LS\n"
                "from test_assign_lns import sparse\n"
                "inst = sparse(random.Random(301), 24, 4, p_fail=0.2, tray_area=450.0)\n"
                "m = LS.LsModel(LS.random_tensors(16, 2, np.random.default_rng(3)), 16, 2)\n"
                "r = R.run_method(inst, 'L', {'b0_k': 6, 'k': 8, 'n_draw': 4}, 1, float('inf'), m, max_iters=4)\n"
                "assert r['valid'] and 'torch' not in sys.modules, sorted(x for x in sys.modules if x.startswith('torch'))\n"
                "print('ok')\n") % (SCRIPTS, RL, os.path.join(REPO, "tests"))
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr[-600:])


class D2(unittest.TestCase):
    def test_the_two_sub_solves_are_compared_on_solution_set_and_status(self):
        inst = toy()
        prep = L.prepare(inst)
        cur = list(inst.legalize(list(S.min_kill(inst, "mk")[0])))
        rng = random.Random(5)
        frees = [L.neighbourhood(inst, cur, "rand", 7, rng, i) for i in range(12)]
        same, diff, t_old, t_new, diffs = R.compare_subsolves(inst, prep, cur, frees)
        self.assertEqual((same, diff, diffs), (12, 0, []))
        self.assertGreater(t_old, 0)
        self.assertGreater(t_new, 0)
        real = L2.fast_subsolve

        def worse(inst, prep, cur, free, det, wall, seed):
            res = real(inst, prep, cur, free, det, wall, seed)
            if seed in (3, 8) and res[0]:
                return res[0][:-1], res[1], res[2], res[3], res[4]           # one pick fewer
            return res

        def renamed(inst, prep, cur, free, det, wall, seed):
            res = real(inst, prep, cur, free, det, wall, seed)
            return res[0], "FEASIBLE" if seed == 5 else res[1], res[2], res[3], res[4]

        def lost(inst, prep, cur, free, det, wall, seed):
            res = real(inst, prep, cur, free, det, wall, seed)
            return (None if seed == 6 else res[0]), res[1], res[2], res[3], res[4]

        def swapped(inst, prep, cur, free, det, wall, seed):
            res = real(inst, prep, cur, free, det, wall, seed)
            if seed in (3, 8) and res[0]:
                return res[0][:-1] + [-1], res[1], res[2], res[3], res[4]   # as many picks, one of them another
            return res

        for sub, want in ((worse, [3, 8]), (renamed, [5]), (lost, [6]), (swapped, [3, 8])):
            with mock.patch.object(R.L2, "fast_subsolve", sub):
                same, diff, _, _, diffs = R.compare_subsolves(inst, prep, cur, frees)
            self.assertEqual(diffs, want)
            self.assertEqual(same + diff, 12)
            self.assertGreater(diff, 0, sub.__name__)

    def test_the_command_writes_its_file_once_and_checks_the_loops(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "d2.json")
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                rc = R.cmd_d2([out, "r:a", "r:b", "r:c", "--hoods", "4", "--iters", "6", "--k", "7", "--state-budget", "0.2"])
                with open(out, encoding="utf-8") as f:
                    d = json.load(f)
                self.assertEqual(sorted(d["cells"]), ["a", "b", "c"])
                self.assertTrue(d["all_identical"] and d["loops_equal"])
                self.assertEqual([("loop" in d["cells"][c]) for c in "abc"], [True, True, False])    # only the first two cells run the loops
                self.assertEqual(sorted(d["cells"]["a"]["states"]), ["final101", "final102", "final103", "start"])
                self.assertEqual(d["cells"]["a"]["same"], 16)
                self.assertEqual(d["cells"]["a"]["loop"]["iters"], [6, 6])
                self.assertEqual(rc, 0 if d["mean_speedup"] >= 1.8 else 1)
                with self.assertRaises(SystemExit):
                    R.cmd_d2([out, "r:a", "--state-budget", "0.1"])

    def test_the_speed_is_old_time_over_new_time_and_a_loop_that_differs_fails(self):
        inst = toy()
        real_old = L.subsolve
        real_loop = L2.lns2

        def slow_old(*a, **kw):
            import time
            time.sleep(0.05)
            return real_old(*a, **kw)

        def short_loop(*a, **kw):
            sol, info = real_loop(*a, **kw)
            return sol[:-1], info

        args = ["r:a", "--hoods", "3", "--iters", "3", "--k", "7", "--state-budget", "0.1"]
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                with mock.patch.object(R.L, "subsolve", slow_old):
                    self.assertEqual(R.cmd_d2([os.path.join(tmp, "fast.json")] + args), 0)
                with mock.patch.object(R.L2, "lns2", short_loop):
                    self.assertEqual(R.cmd_d2([os.path.join(tmp, "loop.json")] + args), 1)
            with open(os.path.join(tmp, "fast.json"), encoding="utf-8") as f:
                d = json.load(f)
            self.assertGreater(d["mean_speedup"], 1.8)
            self.assertTrue(d["ok"])
            with open(os.path.join(tmp, "loop.json"), encoding="utf-8") as f:
                d = json.load(f)
            self.assertTrue(d["all_identical"])
            self.assertFalse(d["loops_equal"])
            self.assertFalse(d["ok"])

    def test_the_speed_bar_and_the_loop_check_decide(self):
        inst = toy()
        real = L2.fast_subsolve

        def slow(inst, prep, cur, free, det, wall, seed):
            import time
            time.sleep(0.05)
            return real(inst, prep, cur, free, det, wall, seed)

        def other(inst, prep, cur, free, det, wall, seed):
            res = real(inst, prep, cur, free, det, wall, seed)
            return res[0][:-1] if res[0] else res[0], res[1], res[2], res[3], res[4]

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                with mock.patch.object(R.L2, "fast_subsolve", slow):
                    self.assertEqual(R.cmd_d2([os.path.join(tmp, "slow.json"), "r:a", "--hoods", "3", "--iters", "3", "--k", "7", "--state-budget", "0.1"]), 1)
                with mock.patch.object(R.L2, "fast_subsolve", other):
                    self.assertEqual(R.cmd_d2([os.path.join(tmp, "other.json"), "r:a", "--hoods", "3", "--iters", "3", "--k", "7", "--state-budget", "0.1"]), 1)
            with open(os.path.join(tmp, "slow.json"), encoding="utf-8") as f:
                d = json.load(f)
            self.assertTrue(d["all_identical"] and d["loops_equal"] and not d["ok"])
            self.assertLess(d["mean_speedup"], 1.8)
            with open(os.path.join(tmp, "other.json"), encoding="utf-8") as f:
                d = json.load(f)
            self.assertFalse(d["all_identical"])


class Logs(unittest.TestCase):
    def test_parse_seeds(self):
        self.assertEqual(R.parse_seeds("11-14"), [11, 12, 13, 14])
        self.assertEqual(R.parse_seeds("1,2,5-7,2"), [1, 2, 5, 6, 7])
        self.assertEqual(R.parse_seeds("35"), [35])

    def test_every_iteration_is_recorded_with_the_version_before_it(self):
        inst = toy()
        arrays, meta = R.collect_run(inst, 3, 1.2, k=7)
        n = len(arrays["t"])
        self.assertEqual(n, meta["iters"])
        self.assertGreater(n, 5)
        self.assertEqual(arrays["free"].shape, (n, 7))
        self.assertTrue(all(len(set(row.tolist())) == 7 for row in arrays["free"]))
        self.assertEqual(arrays["ver"][0], 0)
        step = np.diff(arrays["ver"])
        self.assertTrue(((step == 0) | (step == 1)).all())
        self.assertEqual(len(arrays["picks_off"]), meta["versions"] + 1)
        self.assertEqual(arrays["picks_off"][-1], len(arrays["picks"]))
        v0 = arrays["picks"][arrays["picks_off"][0]:arrays["picks_off"][1]].tolist()
        self.assertEqual(v0, sorted(inst.legalize(list(S.min_kill(inst, "mk")[0]))))          # version 0 = the start
        last = arrays["picks"][arrays["picks_off"][-2]:arrays["picks_off"][-1]].tolist()
        self.assertEqual(len(last), meta["routed"] + meta["legalized"])                       # the last version before legalizing
        self.assertEqual(int(arrays["gain"].sum()), meta["routed"] + meta["legalized"] - meta["start"])
        self.assertEqual(meta["positives"], int((arrays["gain"] > 0).sum()))
        self.assertTrue(meta["valid"])
        self.assertTrue(all(np.diff(arrays["t"]) >= 0))
        self.assertGreaterEqual(arrays["t"][0], meta["mk_s"])                                  # the clock includes the start
        picks = [arrays["picks"][arrays["picks_off"][v]:arrays["picks_off"][v + 1]].tolist() for v in range(meta["versions"])]
        for i in range(n):                                                                    # a gain raises the count by exactly that
            if arrays["ver"][i] + 1 < len(picks) and i + 1 < n and arrays["ver"][i + 1] == arrays["ver"][i] + 1:
                self.assertEqual(len(picks[arrays["ver"][i] + 1]) - len(picks[arrays["ver"][i]]), arrays["gain"][i])

    def test_the_clock_of_a_logged_run_includes_the_start(self):
        inst = toy()
        real = S.min_kill

        def slow(*a, **kw):
            import time
            time.sleep(0.3)
            return real(*a, **kw)

        budgets = []
        real_lns2 = L2.lns2

        def spy(inst, budget_s, *a, **kw):
            budgets.append(budget_s)
            return real_lns2(inst, budget_s, *a, **kw)

        with mock.patch.object(R.S, "min_kill", slow), mock.patch.object(R.L2, "lns2", spy):
            arrays, meta = R.collect_run(inst, 3, 1.0, k=7)
        self.assertLessEqual(budgets[0], 1.0 - 0.3)                             # the search gets what the start left
        self.assertGreaterEqual(meta["mk_s"], 0.3)
        self.assertGreaterEqual(arrays["t"][0], 0.3)                            # every iteration is stamped on the run's clock
        self.assertLess(meta["wall"], 1.0 + 0.5)                                # and the start is paid from the same budget

    def test_a_logged_run_is_the_run_of_the_plain_b1_with_the_same_seed(self):
        inst = toy()
        arrays, meta = R.collect_run(inst, 5, 1.0, k=7)
        sol, info = L2.lns2(inst, float("inf"), 7, 1, None, 5, max_iters=meta["iters"])
        self.assertEqual(sorted(sol), sorted(inst.legalize(arrays["picks"][arrays["picks_off"][-2]:arrays["picks_off"][-1]].tolist())))
        self.assertEqual(info["gain"], meta["gain"])

    def test_the_files_round_trip_and_a_file_that_exists_is_kept(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s")
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)), mock.patch.object(R, "LOG_K", 7):
                self.assertEqual(R.cmd_logs_cell([out, "r", "toy", "--seeds", "3-4", "--budget-per-run", "0.04"]), 0)
                p3, p4 = R.sample_path(out, "toy", 3), R.sample_path(out, "toy", 4)
                self.assertTrue(os.path.isfile(p3) and os.path.isfile(p4))
                self.assertFalse(any(f.endswith(".tmp") for f in os.listdir(out)))
                sha3 = R.sha256_file(p3)
                arrays, meta = R.load_samples(p3)
                self.assertEqual((meta["seed"], meta["cell"], meta["k"]), (3, "toy", 7))
                os.remove(p4)
                self.assertEqual(R.cmd_logs_cell([out, "r", "toy", "--seeds", "3-4", "--budget-per-run", "0.04"]), 0)
                self.assertEqual(R.sha256_file(p3), sha3)                       # kept
                self.assertTrue(os.path.isfile(p4))                            # redone
                self.assertEqual(R.load_samples(p4)[1]["seed"], 4)

    def test_the_manifest_lists_every_file_and_is_written_once(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s")
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)), mock.patch.object(R, "LOG_K", 7):
                R.cmd_logs_cell([out, "r", "toy", "--seeds", "1-2", "--budget-per-run", "0.04"])
            with self.assertRaises(SystemExit):
                R.write_manifest(out, ["toy", "other"], [1, 2])                # a missing file
            self.assertFalse(os.path.exists(os.path.join(out, "manifest.json")))
            obj = R.write_manifest(out, ["toy"], [1, 2])
            self.assertEqual(sorted(obj["files"]), ["toy.s1.npz", "toy.s2.npz"])
            for name, rec in obj["files"].items():
                self.assertEqual(rec["sha256"], R.sha256_file(os.path.join(out, name)))
            t = obj["totals"]
            self.assertEqual(t["runs"], 2)
            self.assertEqual(t["iterations"], sum(r["iters"] for r in obj["files"].values()))
            self.assertEqual(t["positives"], sum(r["positives"] for r in obj["files"].values()))
            self.assertTrue(t["all_valid"])
            with self.assertRaises(SystemExit):
                R.write_manifest(out, ["toy"], [1, 2])                         # never overwritten


class Data(unittest.TestCase):
    def logged(self, seed=7, k=7, budget=1.2):
        inst = toy()
        arrays, meta = R.collect_run(inst, seed, budget, k=k)
        return inst, arrays, meta

    def test_a_row_is_the_scorers_input_of_its_iteration(self):
        inst, arrays, meta = self.logged()
        sc = LS.LsScorer(inst, None, 2)
        d = R.dataset_of(inst, sc, arrays, 11)
        gain = arrays["gain"]
        keep = np.nonzero((gain > 0) | (np.random.default_rng(11).random(len(gain)) < R.NEG_KEEP))[0]
        self.assertEqual(len(d["y"]), len(keep))
        self.assertEqual(d["X"].shape, (len(keep), 7, LS.in_dim(2)))
        self.assertEqual(d["X"].dtype, np.float32)
        ref = LS.LsScorer(inst, None, 2)
        for j, i in enumerate(keep):
            v = arrays["ver"][i]
            ref.rebuild(arrays["picks"][arrays["picks_off"][v]:arrays["picks_off"][v + 1]].tolist())
            X, covn, frac, hand = ref.sample_inputs([set(arrays["free"][i].tolist())])
            self.assertTrue(np.array_equal(d["X"][j], X[0]), j)
            self.assertAlmostEqual(d["covn"][j], covn[0])
            self.assertAlmostEqual(d["frac"][j], frac[0])
            self.assertTrue(np.allclose(d["hand"][j], hand[0]))
            self.assertEqual(d["y"][j], 1.0 if gain[i] > 0 else 0.0)
            self.assertEqual(d["t"][j], arrays["t"][i])

    def test_every_positive_is_kept_and_the_same_seed_keeps_the_same_rows(self):
        inst, arrays, meta = self.logged(seed=9)
        sc = LS.LsScorer(inst, None, 2)
        a = R.dataset_of(inst, sc, arrays, 5)
        b = R.dataset_of(inst, sc, arrays, 5)
        self.assertEqual(int(a["y"].sum()), meta["positives"])
        for key in a:
            self.assertTrue(np.array_equal(a[key], b[key]), key)
        self.assertLess(len(a["y"]), len(arrays["t"]) + 1)

    def test_an_iteration_the_clock_cut_is_not_a_row(self):
        inst, arrays, meta = self.logged(seed=11)
        arrays["cut"][:] = False
        arrays["cut"][2] = True
        arrays["gain"][2] = 1                                                   # even a (forged) positive
        arrays["gain"][4] = 1
        d = R.dataset_of(inst, LS.LsScorer(inst, None, 2), arrays, 5)
        cutless = dict(arrays, cut=np.zeros_like(arrays["cut"]))
        d2 = R.dataset_of(inst, LS.LsScorer(inst, None, 2), cutless, 5)
        self.assertEqual(len(d2["y"]) - len(d["y"]), 1)                       # the forged positive is the only row the cut removes
        self.assertEqual(int(d["y"].sum()), int(d2["y"].sum()) - 1)

    def test_prep_writes_one_file_per_cell_and_stops_on_few_tail_positives(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            for s in (1, 2):
                arrays, meta = R.collect_run(inst, s, 0.8, k=7)
                meta["cell"] = "toy"
                R.save_samples(R.sample_path(tmp, "toy", s), arrays, meta)
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                rc = R.cmd_prep(["r:toy", "--samples", tmp, "--seeds", "1-2"])
                self.assertEqual(rc, 3)                                          # a toy never has 300 tail positives
                with np.load(os.path.join(tmp, "ds.toy.npz")) as z:
                    self.assertEqual(sorted(z.files), ["X", "covn", "frac", "hand", "seed", "t", "y"])
                    self.assertEqual(sorted(set(z["seed"].tolist())), [1, 2])
                    rows, positives = len(z["y"]), int(z["y"].sum())
                with open(os.path.join(tmp, "prep.json"), encoding="utf-8") as f:
                    prep = json.load(f)
                self.assertEqual((prep["cells"]["toy"]["rows"], prep["cells"]["toy"]["positives"]), (rows, positives))
                self.assertEqual(prep["tail_positives"], prep["cells"]["toy"]["tail_positives"])
                with self.assertRaises(SystemExit):
                    R.cmd_prep(["r:toy", "--samples", tmp, "--seeds", "1-2"])     # nothing is overwritten
            tmp2 = os.path.join(tmp, "b")
            os.makedirs(tmp2)
            for s in (1, 2):
                arrays, meta = R.load_samples(R.sample_path(tmp, "toy", s))
                R.save_samples(R.sample_path(tmp2, "toy", s), arrays, meta)
            with mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)), mock.patch.object(R, "MIN_TAIL_POS", 0):
                self.assertEqual(R.cmd_prep(["r:toy", "--samples", tmp2, "--seeds", "1-2"]), 0)


def cv_table(grid, folds=("a", "b", "c")):
    """grid: [(d, T, {fold: [tail AUC per epoch]})]"""
    return {"folds": list(folds), "epochs": len(next(iter(grid[0][2].values()))), "grid": [
        {"d": d, "T": T, "tail": tail, "all": {c: [0.0] * len(v) for c, v in tail.items()}} for d, T, tail in grid],
        "reference": {"cover": {c: [0.6, 0.5] for c in folds}, "logistic": {c: [0.7, 0.5] for c in folds}}}


class CvPick(unittest.TestCase):
    def test_the_best_epoch_of_the_mean_curve_and_the_best_grid_point(self):
        grid = [(16, 1, {"a": [0.60, 0.70, 0.65], "b": [0.60, 0.74, 0.70], "c": [0.60, 0.66, 0.70]}),       # mean .60 .70 .6833: epoch 2
                (16, 2, {"a": [0.55, 0.60, 0.80], "b": [0.55, 0.60, 0.80], "c": [0.55, 0.60, 0.80]}),       # .80 at epoch 3
                (32, 1, {"a": [0.9, 0.5, 0.5], "b": [0.5, 0.5, 0.5], "c": [0.5, 0.5, 0.5]})]               # the best fold alone, .567 at epoch 1
        sel = R.cv_pick(cv_table(grid))
        self.assertEqual((sel["d"], sel["T"], sel["epochs"]), (16, 2, 3))
        self.assertAlmostEqual(sel["cv_mean_auc"], 0.80)
        self.assertEqual([(r["d"], r["T"], r["epochs"]) for r in sel["table"]], [(16, 1, 2), (16, 2, 3), (32, 1, 1)])
        self.assertAlmostEqual(sel["table"][0]["mean_auc"], 0.70)
        self.assertEqual(sel["table"][0]["per_fold"], {"a": 0.70, "b": 0.74, "c": 0.66})
        self.assertAlmostEqual(sel["reference_mean_tail_auc"]["cover"], 0.6)
        self.assertAlmostEqual(sel["reference_mean_tail_auc"]["logistic"], 0.7)

    def test_ties_go_to_the_smaller_d_then_the_smaller_t_and_the_earlier_epoch(self):
        same = {"a": [0.7, 0.7], "b": [0.7, 0.7], "c": [0.7, 0.7]}
        sel = R.cv_pick(cv_table([(32, 2, same), (32, 1, same), (16, 2, same), (16, 1, same)]))
        self.assertEqual((sel["d"], sel["T"], sel["epochs"]), (16, 1, 1))
        sel = R.cv_pick(cv_table([(32, 1, same), (16, 2, same)]))
        self.assertEqual((sel["d"], sel["T"]), (16, 2))
        sel = R.cv_pick(cv_table([(16, 2, same), (16, 1, same)]))
        self.assertEqual((sel["d"], sel["T"]), (16, 1))

    def test_a_fold_without_an_auc_or_a_ragged_table_is_refused(self):
        nan = float("nan")
        with self.assertRaises(ValueError):
            R.cv_pick(cv_table([(16, 1, {"a": [0.7, nan], "b": [0.7, 0.7], "c": [0.7, 0.7]})]))
        with self.assertRaises(ValueError):
            R.cv_pick(cv_table([(16, 1, {"a": [0.7], "b": [0.7, 0.7], "c": [0.7, 0.7]})]))

    def test_the_command_prints_the_pick_and_writes_the_file_once(self):
        grid = [(16, 1, {"a": [0.6, 0.7], "b": [0.6, 0.7], "c": [0.6, 0.7]})]
        with tempfile.TemporaryDirectory() as tmp:
            cvp, out = os.path.join(tmp, "cv.json"), os.path.join(tmp, "sel.json")
            with open(cvp, "w", encoding="utf-8") as f:
                json.dump(cv_table(grid), f)
            self.assertEqual(R.cmd_cvselect([cvp, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                sel = json.load(f)
            self.assertEqual((sel["d"], sel["T"], sel["epochs"]), (16, 1, 2))
            with self.assertRaises(SystemExit):
                R.cmd_cvselect([cvp, "--out", out])


class Frozen(unittest.TestCase):
    def files(self, tmp, **change):
        """A frozen directory in tmp: the weights under their id, the config, and an M-3a config naming rand k 60 for 500 runs."""
        d = os.path.join(tmp, "m3b")
        os.makedirs(d)
        wp = os.path.join(d, "w.json")
        mid = LS.save_weights(wp, LS.random_tensors(16, 2, np.random.default_rng(1)), 16, 2)
        os.replace(wp, os.path.join(d, mid + ".json"))
        cfg = {"k": 60, "n_draw": 128, "model_id": mid, "hparams": {"d": 16, "T": 2},
               "weights_sha256": R.sha256_file(os.path.join(d, mid + ".json")), "cv_mean_auc": 0.75}
        cfg.update(change)
        cp = os.path.join(d, "config.json")
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        m3a = os.path.join(tmp, "m3a.json")
        with open(m3a, "w", encoding="utf-8") as f:
            json.dump({"500": {"mode": "rand", "k": 60}}, f)
        return cp, m3a, mid

    def test_the_frozen_configuration_is_read_with_its_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp, k=90)
            cfg, m = R.load_frozen(cp, m3a, check_git=False)
            self.assertEqual(cfg, {"b0_k": 60, "k": 90, "n_draw": 128, "model_id": mid, "hparams": {"d": 16, "T": 2}})
            self.assertEqual(m.id, mid)

    def test_a_weights_file_that_changed_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp, weights_sha256="0" * 64)
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, m3a, check_git=False)
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp)
            with open(cp, encoding="utf-8") as f:
                cfg = json.load(f)
            other = "ls-0123456789abcdef"                                          # the file is there, under another id
            os.replace(os.path.join(os.path.dirname(cp), mid + ".json"), os.path.join(os.path.dirname(cp), other + ".json"))
            cfg["model_id"] = other
            cfg["weights_sha256"] = R.sha256_file(os.path.join(os.path.dirname(cp), other + ".json"))
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, m3a, check_git=False)

    def test_the_b0_configuration_is_the_rand_one_of_m3a(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp)
            with open(m3a, "w", encoding="utf-8") as f:
                json.dump({"500": {"mode": "mix", "k": 60}}, f)
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, m3a, check_git=False)

    def test_the_directory_must_be_committed_and_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = os.path.join(tmp, "repo")
            os.makedirs(os.path.join(repo, "m3b"))
            cp = os.path.join(repo, "m3b", "config.json")
            git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
            with open(cp, "w", encoding="utf-8") as f:
                f.write("{}\n")
            self.assertFalse(R.frozen_ok(cp, repo))                              # not committed
            subprocess.run(git + ["add", "m3b"], check=True)
            self.assertFalse(R.frozen_ok(cp, repo))                              # staged only
            subprocess.run(git + ["commit", "-q", "-m", "freeze"], check=True)
            self.assertTrue(R.frozen_ok(cp, repo))
            with open(os.path.join(repo, "m3b", "extra.json"), "w", encoding="utf-8") as f:
                f.write("{}\n")
            self.assertFalse(R.frozen_ok(cp, repo))                              # a new file beside it
            os.remove(os.path.join(repo, "m3b", "extra.json"))
            self.assertTrue(R.frozen_ok(cp, repo))
            with open(cp, "w", encoding="utf-8") as f:
                f.write("{ }\n")
            self.assertFalse(R.frozen_ok(cp, repo))                              # edited after the freeze

    def test_a_read_needs_the_freeze_and_is_done_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp)
            with mock.patch.object(R, "M3A_CONFIG", m3a), mock.patch.object(R, "frozen_ok", lambda p: False):
                with self.assertRaises(SystemExit):
                    R.load_frozen(cp)
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "toy"))
            with open(os.path.join(out, "toy", "m3b.t.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with mock.patch.object(R, "load_frozen", side_effect=AssertionError("must refuse before loading")):
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out])

    def test_a_read_writes_its_file_and_a_second_read_is_refused(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, mid = self.files(tmp, k=8, n_draw=4)
            out = os.path.join(tmp, "out")
            with mock.patch.object(R, "M3A_CONFIG", m3a), mock.patch.object(R, "frozen_ok", lambda p: True), \
                    mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                self.assertEqual(R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"]), 0)
                with open(os.path.join(out, "toy", "m3b.t.json"), encoding="utf-8") as f:
                    rd = json.load(f)
                self.assertEqual(rd["config"]["model_id"], mid)
                self.assertEqual((rd["config"]["b0_k"], rd["config"]["k"], rd["config"]["n_draw"]), (60, 8, 4))
                self.assertTrue(all(rd["replay"][m]["equal"] for m in R.METHODS))
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"])


class Verify(unittest.TestCase):
    def fakes(self, tmp, seen):
        import types
        ship = types.SimpleNamespace(SHIP=tmp, fwd=lambda p: p.replace("\\", "/"), pair_groups=lambda cell: {0: "g0", 1: "g1"})

        def kernel(name, args):
            seen["name"] = name
            with open(args["assigns_file"], encoding="utf-8") as f:
                assigns = json.load(f)
            seen["assigns"] = assigns
            with open(args["out"], "w", encoding="utf-8") as f:
                for a in assigns:
                    f.write(json.dumps({"items": [{"ok": True} for _ in a], "recheck": []}) + "\n")

        ship.kernel = kernel
        base = types.SimpleNamespace(compare=lambda assigns, real, sur: [])
        return ship, base

    def test_equal_solutions_are_sent_once_and_the_items_are_in_run_order(self):
        inst = toy()
        runs = inst.runs[:3]
        sol_a = [inst.by_run[r][0] for r in reversed(runs)]
        sol_b = [inst.by_run[r][0] for r in runs[:2]]
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "toy"))
            seen = {}
            ship, base = self.fakes(tmp, seen)
            with mock.patch.dict(sys.modules, {"ship_run": ship, "p1c_prove": base}):
                v = R.verify_sols("toy", os.path.join(tmp, "pool.json"), inst, [("b2", sol_a), ("l", sol_b)])
                self.assertEqual((v["assignments"], v["kinds"], v["items"]), (2, ["b2", "l"], [3, 2]))
                first = seen["assigns"][0]
                self.assertEqual([it["c"] for it in first], sorted(sol_a, key=lambda c: (inst.run_of[c], c)))
                self.assertTrue(all("g" in it for it in first))
                self.assertEqual(v["kernel_clean"], [True, True])
                self.assertEqual(seen["name"], "AssignCheck")
                v = R.verify_sols("toy", os.path.join(tmp, "pool.json"), inst, [("b2", sol_a), ("l", list(sol_a))])
                self.assertEqual((v["assignments"], v["kinds"]), (1, ["b2+l"]))

    def test_the_kernels_refusal_of_one_item_shows_in_the_cleanliness(self):
        inst = toy()
        sol = [inst.by_run[r][0] for r in inst.runs[:2]]
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "toy"))
            seen = {}
            ship, base = self.fakes(tmp, seen)
            inner = ship.kernel

            def kernel(name, args):
                inner(name, args)
                with open(args["out"], encoding="utf-8") as f:
                    rows = [json.loads(x) for x in f]
                rows[0]["items"][1]["ok"] = False
                with open(args["out"], "w", encoding="utf-8") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in rows))

            ship.kernel = kernel
            with mock.patch.dict(sys.modules, {"ship_run": ship, "p1c_prove": base}):
                v = R.verify_sols("toy", os.path.join(tmp, "pool.json"), inst, [("b2", sol)])
            self.assertEqual(v["kernel_clean"], [False])

    def test_a_failed_recheck_shows_in_the_cleanliness(self):
        inst = toy()
        sol = [inst.by_run[r][0] for r in inst.runs[:2]]
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "toy"))
            seen = {}
            ship, base = self.fakes(tmp, seen)
            inner = ship.kernel

            def kernel(name, args):
                inner(name, args)
                with open(args["out"], encoding="utf-8") as f:
                    rows = [json.loads(x) for x in f]
                rows[0]["recheck"] = [{"ok": True}, {"ok": False}]
                with open(args["out"], "w", encoding="utf-8") as f:
                    f.write("".join(json.dumps(x) + "\n" for x in rows))

            ship.kernel = kernel
            with mock.patch.dict(sys.modules, {"ship_run": ship, "p1c_prove": base}):
                v = R.verify_sols("toy", os.path.join(tmp, "pool.json"), inst, [("b2", sol)])
            self.assertEqual(v["kernel_clean"], [False])

    def test_the_ship_root_has_to_be_the_cell_root(self):
        import types
        ship = types.SimpleNamespace(SHIP=os.path.abspath("elsewhere"))
        with mock.patch.dict(sys.modules, {"ship_run": ship}):
            with self.assertRaises(SystemExit):
                R.cmd_verify(["somewhere", "toy", "t"])


if __name__ == "__main__":
    unittest.main()
