"""M-3a tests (docs/orders/m3a-lns-order.md): the large-neighbourhood search of rl/assign_lns.py and the driver scripts/m3_run.py.
No kernel, no file under build/. Standard library, ortools.
  python tests/test_assign_lns.py
`scripts/m3_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import hashlib
import itertools
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("M3_RL") or os.path.join(REPO, "rl")
SCRIPTS = os.environ.get("M3_SCRIPTS") or os.path.join(REPO, "scripts")
os.environ.setdefault("M0B_RL", RL)
os.environ.setdefault("M0B_SCRIPTS", SCRIPTS)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RL)
sys.path.insert(0, os.path.join(REPO, "tests"))
import assign_lns as L  # noqa: E402
import assign_scale as S  # noqa: E402
import assign_sparse  # noqa: E402
import m3_run  # noqa: E402
from test_m0b import brute_opt, fill_free_inst, toy  # noqa: E402


def sparse(rnd, n_run, k, p_fail=0.2, fill=True, trays=2, tray_area=450.0):
    pool, table = toy(rnd, n_run, k, p_fail=p_fail, fill=fill, trays=trays, tray_area=tray_area)
    return assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))


def refill_optimum(inst, fixed, free):
    """The most runs of `free` that can be added to the picks `fixed`, by exhaustive search over the freed runs' candidates."""
    best = -1
    opts = [[None] + list(inst.by_run[r]) for r in sorted(free)]
    for combo in itertools.product(*opts):
        pick = [c for c in combo if c is not None]
        sol = list(fixed) + pick
        if inst.independent(sol) and inst.evaluate(sol)["valid"]:
            best = max(best, len(pick))
    return best


def digest(sol):
    return "%d:%s" % (len(sol), hashlib.sha256(",".join(map(str, sorted(sol))).encode()).hexdigest()[:8])


class SubSolve(unittest.TestCase):
    def test_a_subproblem_is_solved_exactly_fill_rows_included(self):
        rnd = random.Random(101)
        gains = rows = 0
        for trial in range(40):
            inst = sparse(rnd, rnd.randint(7, 9), 3, p_fail=0.15, tray_area=(250.0, 450.0, 700.0, 1000.0)[trial % 4])
            cur = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
            free = set(rnd.sample(inst.runs, rnd.randint(2, 4)))
            fixed = [c for c in cur if inst.run_of[c] not in free]
            new, name, ncand, det, cut = L.subsolve(inst, L.prepare(inst), cur, free, 5.0, 30.0, trial + 1)
            self.assertEqual(name, "OPTIMAL")
            self.assertFalse(cut)
            self.assertTrue(set(fixed) <= set(new))
            self.assertTrue(inst.evaluate(new)["valid"], trial)
            self.assertEqual(len(new) - len(fixed), refill_optimum(inst, fixed, free), trial)
            gains += len(new) > len(cur)
            rows += len(inst.fill_rows) > 0
        self.assertGreaterEqual(gains, 5)
        self.assertGreaterEqual(rows, 20)

    def test_freeing_every_run_gives_the_optimum(self):
        rnd = random.Random(102)
        for trial in range(10):
            inst, _ = fill_free_inst(rnd, rnd.randint(6, 10), 3, 0.3)
            new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), [], set(inst.runs), 5.0, 30.0, 1)
            self.assertEqual(name, "OPTIMAL")
            self.assertEqual(len(new), brute_opt(inst))

    def test_the_current_picks_are_a_feasible_start_and_the_result_never_loses(self):
        rnd = random.Random(103)
        for trial in range(20):
            inst = sparse(rnd, rnd.randint(8, 12), 3, tray_area=(250.0, 450.0, 700.0)[trial % 3])
            cur = S.min_kill(inst, "mk")[0]
            free = set(rnd.sample(inst.runs, 4))
            new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), cur, free, 5.0, 30.0, 1)
            self.assertGreaterEqual(len(new), len(cur))

    def test_a_closed_tray_row_keeps_its_candidate_out(self):
        rnd = random.Random(104)
        pool, table = toy(rnd, 8, 3, p_fail=0.1, trays=2, tray_area=450.0, closed_p=0.4)
        inst = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
        closed = {row[0] for row in inst.fill_rows if row[5]}
        self.assertTrue(closed)
        new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), [], set(inst.runs), 5.0, 30.0, 1)
        self.assertFalse(closed & set(new))
        self.assertTrue(inst.evaluate(new)["valid"])

    @staticmethod
    def two_spec(specs):
        """One candidate per run, all on tray t0 (250 mm2), area 100 each; spec LO fills to 0.4 (cap 112.5: alone), HI to 0.8 (cap 212.5: two)."""
        cands = [{"id": r, "pair": r, "S": 100.0 + r, "L": 1000.0, "B": 0,
                  "fill": {"mem": {"5": ["t0"]}, "own": [{"c": "t0", "A": 250.0, "closed": False}]}, "segs": []} for r in range(len(specs))]
        pool = {"eps": 0.05, "cands": cands, "pairs": [{"spec": x} for x in specs],
                "specs": {"LO": {"area": 100.0, "ds": "5", "limit": 0.4, "od": 20.0}, "HI": {"area": 100.0, "ds": "5", "limit": 0.8, "od": 20.0}}}
        return assign_sparse.SparseInstance(pool, {})

    def test_a_fixed_picks_own_row_stops_a_freed_candidate_that_its_own_row_lets_in(self):
        inst = self.two_spec(["LO", "HI"])             # run 0 (LO) is fixed and fits alone; run 1 (HI) is freed and would fit beside it
        self.assertFalse(inst.evaluate([0, 1])["valid"])
        self.assertTrue(inst.evaluate([0]) ["valid"] and inst.evaluate([1])["valid"])
        new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), [0], {1}, 5.0, 30.0, 1)
        self.assertEqual((name, new), ("OPTIMAL", [0]))

    def test_a_freed_candidates_row_counts_the_load_of_the_fixed_picks(self):
        inst = self.two_spec(["HI", "LO"])             # run 0 (HI) is fixed; run 1 (LO) is freed and does not fit beside it
        self.assertFalse(inst.evaluate([0, 1])["valid"])
        new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), [0], {1}, 5.0, 30.0, 1)
        self.assertEqual((name, new), ("OPTIMAL", [0]))
        new, name, _n, _d, _c = L.subsolve(inst, L.prepare(inst), [1], {0}, 5.0, 30.0, 1)         # and the other way round
        self.assertEqual((name, new), ("OPTIMAL", [1]))

    def test_the_two_limits_stop_a_subsolve(self):
        rnd = random.Random(105)
        inst = sparse(rnd, 80, 4, p_fail=0.1, trays=8, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        prep = L.prepare(inst)
        free = set(rnd.sample(inst.runs, 40))
        new, name, _n, _d, cut = L.subsolve(inst, prep, cur, free, 5.0, 30.0, 1)
        self.assertEqual((name, cut), ("OPTIMAL", False))
        new, name, _n, _d, cut = L.subsolve(inst, prep, cur, free, 5.0, 1e-6, 1)            # the clock
        self.assertEqual((name, cut, new), ("UNKNOWN", True, None))
        new, name, _n, _d, cut = L.subsolve(inst, prep, cur, free, 1e-6, 30.0, 1)           # the deterministic limit is not the clock
        self.assertEqual((name, cut, new), ("UNKNOWN", False, None))
        sol, info = L.lns(inst, 60.0, 20, "rand", 1, max_iters=4, sub_det=1e-6)
        self.assertEqual(sum(info["status"].values()), 4)
        self.assertEqual(info["status"]["feas"], 0)
        self.assertGreaterEqual(info["status"]["none"], 2)             # a neighbourhood the presolve settles is still solved
        self.assertGreaterEqual(len(sol), len(inst.legalize(S.min_kill(inst, "mk")[0])))


class Search(unittest.TestCase):
    def test_the_search_never_ends_below_its_start_and_is_legal(self):
        rnd = random.Random(111)
        for trial in range(12):
            inst = sparse(rnd, rnd.randint(10, 16), 3, tray_area=(250.0, 450.0, 700.0)[trial % 3])
            mode = L.MODES[trial % 3]
            start = S.min_kill(inst, "mk")[0]
            sol, info = L.lns(inst, 60.0, rnd.randint(3, 6), mode, trial + 1, max_iters=20)
            self.assertGreaterEqual(len(sol), len(start))
            self.assertEqual(info["start"], len(start))
            self.assertEqual(info["legalized"], 0)
            self.assertEqual(info["neg"], 0)
            self.assertTrue(inst.independent(sol))
            self.assertTrue(inst.evaluate(sol)["valid"])
            self.assertEqual(len({inst.run_of[c] for c in sol}), len(sol))

    def test_it_gets_to_the_optimum_on_small_toys(self):
        rnd = random.Random(112)
        hit = 0
        for trial in range(12):
            inst, _ = fill_free_inst(rnd, 8, 3, 0.3)
            sol, _ = L.lns(inst, 60.0, 4, "rand", trial + 1, max_iters=40)
            hit += len(sol) == brute_opt(inst)
        self.assertGreaterEqual(hit, 10)

    def test_with_every_run_freed_one_iteration_is_the_optimum(self):
        rnd = random.Random(113)
        for trial in range(8):
            inst, _ = fill_free_inst(rnd, rnd.randint(6, 9), 3, 0.3)
            sol, info = L.lns(inst, 60.0, len(inst.runs), "rand", 1, max_iters=1)
            self.assertEqual(len(sol), brute_opt(inst))
            self.assertEqual(info["iters"], 1)

    def test_a_complete_routing_stops_at_once(self):
        rnd = random.Random(114)
        inst, _ = fill_free_inst(rnd, 6, 3, 0.0)
        sol, info = L.lns(inst, 60.0, 3, "rand", 1)
        self.assertEqual(len(sol), 6)
        self.assertEqual(info["iters"], 0)

    def test_an_unknown_mode_is_refused(self):
        rnd = random.Random(115)
        inst = sparse(rnd, 6, 3)
        with self.assertRaises(ValueError):
            L.lns(inst, 1.0, 3, "swap", 1)

    def test_a_zero_budget_gives_the_start(self):
        rnd = random.Random(116)
        inst = sparse(rnd, 10, 3)
        sol, info = L.lns(inst, 0.0, 4, "rand", 1)
        self.assertGreaterEqual(len(sol), len(inst.legalize(S.min_kill(inst, "mk")[0])))
        self.assertEqual(info["iters"], 0)

    def test_a_losing_move_is_never_taken(self):
        rnd = random.Random(117)
        inst = sparse(rnd, 30, 4, p_fail=0.15, trays=8, tray_area=450.0)
        start = inst.legalize(S.min_kill(inst, "mk")[0])

        def worse(inst_, prep, cur, free, det, wall, seed):
            return list(cur)[:-1], "FEASIBLE", 1, 0.0, False

        with mock.patch.object(L, "subsolve", worse):
            sol, info = L.lns(inst, 60.0, 6, "rand", 1, max_iters=5)
        self.assertEqual(sorted(sol), sorted(start))
        self.assertEqual((info["neg"], info["gain"]), (5, 0))

    def test_a_solution_the_recheck_rejects_is_cut_back_at_the_end(self):
        rnd = random.Random(118)
        inst = sparse(rnd, 30, 4, p_fail=0.3, fill=False)
        start = inst.legalize(S.min_kill(inst, "mk")[0])
        routed = {inst.run_of[c] for c in start}
        bad = next(c for r in inst.runs if r not in routed for c in inst.by_run[r] if inst.conf[c] & set(start))

        def overreach(inst_, prep, cur, free, det, wall, seed):
            return list(cur) + [bad], "FEASIBLE", 1, 0.0, False

        with mock.patch.object(L, "subsolve", overreach):
            sol, info = L.lns(inst, 60.0, 6, "rand", 1, max_iters=1)
        self.assertEqual(info["raw"], len(start) + 1)
        self.assertGreaterEqual(info["legalized"], 1)                 # the recheck drops the worst-scored of the clashing runs
        self.assertEqual(len(sol), info["raw"] - info["legalized"])
        self.assertTrue(inst.evaluate(sol)["valid"])

    def test_a_start_that_fails_the_recheck_is_cut_back_first(self):
        rnd = random.Random(119)
        inst = sparse(rnd, 30, 4, p_fail=0.3, fill=False)
        good = inst.legalize(S.min_kill(inst, "mk")[0])
        routed = {inst.run_of[c] for c in good}
        bad = next(c for r in inst.runs if r not in routed for c in inst.by_run[r] if inst.conf[c] & set(good))
        sol, info = L.lns(inst, 60.0, 6, "rand", 1, start=good + [bad], max_iters=0)
        self.assertTrue(inst.evaluate(sol)["valid"])
        self.assertEqual(info["start"], len(inst.legalize(good + [bad])))
        self.assertLess(info["start"], len(good) + 1)


class Determinism(unittest.TestCase):
    def test_the_same_inputs_give_the_same_solution_and_counters(self):
        rnd = random.Random(121)
        inst = sparse(rnd, 36, 4, p_fail=0.12, trays=8, tray_area=450.0)
        for mode in L.MODES:
            a, ia = L.lns(inst, 60.0, 8, mode, 3, max_iters=24)
            b, ib = L.lns(inst, 60.0, 8, mode, 3, max_iters=24)
            self.assertEqual(sorted(a), sorted(b), mode)
            for key in ("start", "raw", "iters", "gain", "plateau", "neg", "status", "cut_iters"):
                self.assertEqual(ia[key], ib[key], (mode, key))
            self.assertEqual(ia["work"]["sub_cands"], ib["work"]["sub_cands"])

    def test_the_seed_changes_the_neighbourhoods(self):
        rnd = random.Random(122)
        inst = sparse(rnd, 36, 4, p_fail=0.12, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        a = L.neighbourhood(inst, cur, "rand", 8, random.Random(1))
        b = L.neighbourhood(inst, cur, "rand", 8, random.Random(2))
        self.assertNotEqual(a, b)

    def test_a_run_the_clock_stopped_is_replayed_by_its_counters(self):
        rnd = random.Random(123)
        inst = sparse(rnd, 60, 4, p_fail=0.1, tray_area=450.0)
        orig = L.subsolve

        def cut_every_third(inst_, prep, cur, free, det, wall, seed):
            new, name, n, d, cut = orig(inst_, prep, cur, free, det, wall, seed)
            return new, name, n, d, cut or (seed % 1000003) % 3 == 2     # the iteration index is the seed's remainder

        with mock.patch.object(L, "subsolve", cut_every_third):
            sol, info = L.lns(inst, 60.0, 20, "rand", 5, max_iters=12)
            self.assertEqual(info["cut_iters"], [2, 5, 8, 11])
            self.assertEqual(info["time_cut"], 4)
        rp, rinfo = L.lns(inst, float("inf"), 20, "rand", 5, max_iters=info["iters"], skip_iters=info["cut_iters"])   # no clock
        self.assertEqual(sorted(sol), sorted(rp))
        self.assertEqual(rinfo["cut_iters"], info["cut_iters"])
        self.assertGreater(info["gain"], 0)

    def test_a_result_the_clock_stopped_is_not_taken(self):
        rnd = random.Random(124)
        inst = sparse(rnd, 60, 4, p_fail=0.1, tray_area=450.0)
        start = inst.legalize(S.min_kill(inst, "mk")[0])
        orig = L.subsolve

        def always_cut(*a):
            new, name, n, d, cut = orig(*a)
            return new, name, n, d, True

        with mock.patch.object(L, "subsolve", always_cut):
            sol, info = L.lns(inst, 60.0, 20, "rand", 5, max_iters=6)
        self.assertEqual(sorted(sol), sorted(start))
        self.assertEqual((info["time_cut"], info["gain"], info["plateau"]), (6, 0, 0))
        self.assertEqual(info["cut_iters"], list(range(6)))


class Neighbourhoods(unittest.TestCase):
    def test_rand_frees_k_runs_and_blk_includes_an_unrouted_one(self):
        rnd = random.Random(131)
        inst = sparse(rnd, 30, 4, p_fail=0.2, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        routed = {inst.run_of[c] for c in cur}
        unrouted = set(inst.runs) - routed
        self.assertTrue(unrouted)
        for seed in range(10):
            r = L.neighbourhood(inst, cur, "rand", 9, random.Random(seed))
            self.assertEqual(len(r), 9)
            b = L.neighbourhood(inst, cur, "blk", 9, random.Random(seed))
            self.assertEqual(len(b), 9)
            self.assertTrue(b & unrouted)
            self.assertTrue(b <= set(inst.runs))
        self.assertEqual(len(L.neighbourhood(inst, cur, "rand", 99, random.Random(1))), 30)

    def test_blk_frees_the_runs_that_block_the_unrouted_one_first(self):
        rnd = random.Random(132)
        inst = sparse(rnd, 30, 4, p_fail=0.25, fill=False)
        cur = S.min_kill(inst, "mk")[0]
        unrouted = sorted(set(inst.runs) - {inst.run_of[c] for c in cur})
        self.assertTrue(unrouted)
        for seed in range(8):
            rng = random.Random(seed)
            u = random.Random(seed).choice(unrouted)
            b = L.neighbourhood(inst, cur, "blk", 8, rng)
            cs = set(cur)
            cnt = {}
            for c in inst.by_run[u]:
                for x in inst.conf[c] & cs:
                    cnt[x] = cnt.get(x, 0) + 1
            want = {u}
            for x, _ in sorted(cnt.items(), key=lambda t: (-t[1], t[0])):
                want.add(inst.run_of[x])
                if len(want) >= 4:                                   # the blockers come first, up to k // 2 runs with u
                    break
            self.assertTrue(want <= b, (seed, want, b))

    def test_blk_stops_when_there_are_too_few_blockers(self):
        rnd = random.Random(133)
        inst, _ = fill_free_inst(rnd, 12, 2, 0.0)
        cur = [inst.by_run[r][0] for r in inst.runs[:-1]]
        b = L.neighbourhood(inst, cur, "blk", 6, random.Random(1))
        self.assertEqual(len(b), 6)
        self.assertIn(inst.runs[-1], b)

    def test_blk_with_nothing_unrouted_is_rand(self):
        rnd = random.Random(134)
        inst, _ = fill_free_inst(rnd, 8, 2, 0.0)
        cur = [inst.by_run[r][0] for r in inst.runs]
        self.assertEqual(L.neighbourhood(inst, cur, "blk", 4, random.Random(3)), L.neighbourhood(inst, cur, "rand", 4, random.Random(3)))

    def test_mix_is_blk_every_period_and_rand_otherwise(self):
        rnd = random.Random(135)
        inst = sparse(rnd, 30, 4, p_fail=0.2, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        for it in range(2 * L.MIX_PERIOD):
            want = "blk" if it % L.MIX_PERIOD == L.MIX_PERIOD - 1 else "rand"
            self.assertEqual(L.neighbourhood(inst, cur, "mix", 7, random.Random(it), it), L.neighbourhood(inst, cur, want, 7, random.Random(it)), it)
        self.assertEqual(L.MIX_PERIOD, 8)


GOLDEN = {   # (mode, seed) -> digest of the solution after 16 iterations (k 6, sub_det 2.0) on the seeded toy, "/gains,plateau moves";
    # measured on the prototype with ortools 9.15.6755 (a single CP-SAT worker with a fixed seed and a deterministic-time limit)
    ("rand", 1): "10:585100a1/3,1", ("rand", 2): "9:495453d7/2,7", ("blk", 1): "11:c4f3aea0/4,6",
    ("blk", 2): "10:94f59586/3,4", ("mix", 1): "9:73c55c8b/2,1", ("mix", 2): "10:5d79f934/3,5"}


class Golden(unittest.TestCase):
    """The answers on a seeded toy, measured on the prototype and pinned to the letter: a change that keeps the search legal and
    exact but moves a neighbourhood, a seed or a tie shows here and nowhere else."""

    def test_the_answers_are_pinned(self):
        rnd = random.Random(141)
        inst = sparse(rnd, 40, 4, p_fail=0.14, trays=8, tray_area=450.0)
        got = {}
        for mode in L.MODES:
            for seed in (1, 2):
                sol, info = L.lns(inst, 120.0, 6, mode, seed, max_iters=16)
                got[(mode, seed)] = digest(sol) + "/%d,%d" % (info["gain"], info["plateau"])
        self.assertEqual(got, GOLDEN, got)


class Driver(unittest.TestCase):
    def test_the_configuration_with_the_highest_mean_wins_then_the_smaller_k_then_rand(self):
        def row(mode, k, routed, cell="c", valid=True, over=False):
            return {"cell": cell, "mode": mode, "k": k, "routed": routed, "valid": valid, "over_budget": over}
        rows = [row("rand", 20, 10), row("rand", 40, 12), row("blk", 20, 12), row("mix", 40, 12), row("mix", 80, 13, valid=False),
                row("blk", 80, 14, over=True)]
        table, pick = m3_run.select_rows(rows)
        self.assertEqual(pick, ("blk", 20))                          # 12.0 three ways: smaller k, then rand < mix < blk
        self.assertEqual(len(table), 4)
        table, pick = m3_run.select_rows([row("rand", 40, 12), row("mix", 40, 12), row("blk", 40, 12)])
        self.assertEqual(pick, ("rand", 40))
        table, pick = m3_run.select_rows([row("rand", 20, 5, cell="a"), row("rand", 20, 9, cell="b"), row("blk", 20, 8, cell="a"),
                                          row("blk", 20, 7, cell="b")])
        self.assertEqual(pick, ("blk", 20))                          # means 7.0 (rand) and 7.5 (blk): the mean over cells, not a cell

    def _label(self, runs, b_star, bk, bound=None, proved=False):
        return {"runs": runs, "b_star": {"routed": b_star}, "bk": {"routed": bk, "bound": bound if bound is not None else bk, "proved_optimal": proved}}

    def _m3(self, routed, valid=True, over=False, long=None, long_valid=True, repeats=(), cut=0, legalized=0):
        runs = [{"routed": routed, "valid": valid, "over_budget": over, "wall": 5.0, "sol": [1],
                 "info": {"legalized": legalized, "time_cut": cut}}]
        for x in repeats:
            runs.append({"routed": x, "valid": True, "over_budget": False, "wall": 5.0, "sol": None, "info": {"legalized": 0, "time_cut": 0}})
        out = {"lns": runs, "budget_s": 10.0, "replay": {"equal": True}}
        if long is not None:
            out["lns_long"] = {"routed": long, "valid": long_valid, "over_budget": False, "wall": 50.0, "sol": [1], "info": {}}
        return out

    def test_the_lns_run_joins_the_baselines_and_the_long_run_joins_the_best_known(self):
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66), None)
        self.assertEqual((row["b_star_p"], row["bk_p"], row["headroom"], row["headroom_p"]), (66, 70, 10, 4))
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(55), None)
        self.assertEqual((row["b_star_p"], row["headroom_p"]), (60, 10))                 # LNS below B*: B* stays
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66, valid=False), None)
        self.assertEqual(row["b_star_p"], 60)                                            # an invalid result is nothing
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66, over=True), None)
        self.assertEqual(row["b_star_p"], 60)                                            # nor is one over its budget
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66, long=72), None)
        self.assertEqual((row["bk_p"], row["bk_p_source"], row["headroom_p"]), (72, "lns_long", 6))
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66, long=72, long_valid=False), None)
        self.assertEqual(row["bk_p"], 70)
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66, long=72), {"valid": True, "routed": 75, "bound": 80})
        self.assertEqual((row["bk_p"], row["bk_p_source"], row["bound"], row["headroom_to_bound"]), (75, "bk2", 70, 4))
        row = m3_run.cell_row(self._label(100, 60, 70), self._m3(66), {"valid": False, "routed": 75, "bound": 80})
        self.assertEqual(row["bk_p"], 70)
        row = m3_run.cell_row(self._label(100, 60, 70, bound=90), self._m3(66, repeats=(64, 68)), None)
        self.assertEqual(row["lns_reps"], [66, 64, 68])
        self.assertAlmostEqual(row["headroom_p_mean"], 70 - 66)                          # the mean of repeats is 66.0
        self.assertEqual(row["headroom_to_bound"], 90 - 66)

    def test_the_gate_reads_the_cells_and_judges_each_scale(self):
        with tempfile.TemporaryDirectory() as root:
            heads = {"f1-n100-s6": (60, 70, 69), "f2-n100-s6": (62, 72, 72), "f3-n100-s6": (61, 71, 71), "f1-n25-s6": (20, 20, 20)}
            for cell, (b, bk, lns) in heads.items():
                d = os.path.join(root, cell)
                os.makedirs(d)
                runs = int(cell.split("-n")[1].split("-")[0])
                with open(os.path.join(d, "m0b.a1.json"), "w", encoding="utf-8") as f:
                    json.dump(self._label(runs, b, bk), f)
                with open(os.path.join(d, "m3.t.json"), "w", encoding="utf-8") as f:
                    json.dump(self._m3(lns), f)
            res = m3_run.gate_sets([("val", root, "a1", root, "t")])
            g = res["val"]["100"]
            self.assertEqual(g["cells"], 3)
            self.assertEqual([r["headroom_p"] for r in g["rows"]], [1, 0, 0])
            self.assertEqual([r["headroom"] for r in g["rows"]], [10, 10, 10])
            self.assertAlmostEqual(g["mean"], 1 / 3)
            self.assertAlmostEqual(g["mean_without_lns"], 10.0)
            self.assertTrue(g["passes_without_lns"])
            self.assertFalse(g["passes"])                               # mean 0.33 is under the 1 run the gate asks for
            self.assertEqual(res["val"]["25"]["cells"], 1)
            self.assertTrue(res["val"]["25"]["weak_power"])
            self.assertFalse(res["val"]["25"]["passes"])

    def test_the_gate_groups_cells_by_the_scale_in_their_name_not_by_their_run_count(self):
        # the planner gives a scale's cells different run counts (f1-n250 has 241 runs, f3-n250 248, f4-n250 259): one scale, one verdict
        with tempfile.TemporaryDirectory() as root:
            heads = {"f1-n250-s10": (241, 150, 154, 153), "f3-n250-s10": (248, 160, 164, 163), "f4-n250-s10": (259, 170, 174, 173),
                     "f1-n500-s10": (479, 300, 310, 305), "f3-n500-s10": (491, 310, 322, 320)}
            for cell, (runs, b, bk, lns) in heads.items():
                d = os.path.join(root, cell)
                os.makedirs(d)
                with open(os.path.join(d, "m0b.m1.json"), "w", encoding="utf-8") as f:
                    json.dump(self._label(runs, b, bk), f)
                with open(os.path.join(d, "m3.t.json"), "w", encoding="utf-8") as f:
                    json.dump(self._m3(lns), f)
            res = m3_run.gate_sets([("fresh", root, "m1", root, "t")])
            self.assertEqual(sorted(res["fresh"]), ["250", "500"])
            g = res["fresh"]["250"]
            self.assertEqual((g["cells"], [r["headroom_p"] for r in g["rows"]]), (3, [1, 1, 1]))
            self.assertAlmostEqual(g["need"], (241 + 248 + 259) / 300)                        # 1 % of the mean of 241, 248, 259
            self.assertEqual(res["fresh"]["500"]["cells"], 2)

    def test_a_sealed_cell_is_refused_by_every_command(self):
        with tempfile.TemporaryDirectory() as root:
            for cell in ("f6-n25-s6", "f1-n25-s100", "f7-n100-s101"):
                with self.assertRaises(SystemExit) as cm:
                    m3_run.cmd_read([root, cell, "t", "--mode", "rand", "--k", "5"])
                self.assertIn("sealed", str(cm.exception))
                with self.assertRaises(SystemExit):
                    m3_run.cmd_tune([os.path.join(root, "out.jsonl"), "%s:%s" % (root, cell)])
            d = os.path.join(root, "f1-n25-s100")
            os.makedirs(d)
            for n in ("m0b.a1.json", "m3.t.json"):
                with open(os.path.join(d, n), "w", encoding="utf-8") as f:
                    json.dump({}, f)
            with self.assertRaises(SystemExit):
                m3_run.gate_sets([("test", root, "a1", root, "t")])

    def test_the_cell_check_wants_every_run_served_and_the_audit_clean(self):
        with tempfile.TemporaryDirectory() as root:
            def build(cell, with_cand=241, n_pairs=241, n_timeout=0, audit_fail=0, asked=200, fail=None):
                d = os.path.join(root, cell)
                os.makedirs(d)
                with open(os.path.join(d, "pool.l2.json"), "w", encoding="utf-8") as f:
                    json.dump({"pairs": [{"fail": fail or {}} for _ in range(n_pairs)], "cands": [{"pair": r} for r in range(with_cand)]}, f)
                tab = {"rows": 10, "fail": [[1, 2, "C-CLASH"]], "rows_digest": "x", "n_timeout": n_timeout,
                       "audit": {"asked": asked, "n_fail": audit_fail, "n_timeout": 0}}
                with open(os.path.join(d, "table.n1.json"), "w", encoding="utf-8") as f:
                    json.dump(tab, f)

            build("f1-n250-s10", fail={"illegal:C-STRAIGHT": 3})
            r = m3_run.check_cell(root, "f1-n250-s10")
            self.assertTrue(r["ok"])
            self.assertEqual((r["runs"], r["runs_expected"], r["other_fail_codes"]), (241, 241, []))
            build("f4-n250-s14", with_cand=240)
            r = m3_run.check_cell(root, "f4-n250-s14")                                        # one run in 241 without a candidate: under 5 %
            self.assertEqual((r["ok"], r["runs_without_cand"]), (False, 1))                   # (the planner has 259 runs for f4: wrong count)
            build("f1-n250-s14", with_cand=240)
            r = m3_run.check_cell(root, "f1-n250-s14")
            self.assertEqual((r["ok"], r["runs_without_cand"]), (True, 1))
            for cell, kw, why in (("f2-n250-s10", {"with_cand": 200}, "17 % of the runs without a candidate"),
                                  ("f3-n250-s10", {}, "241 runs where the planner has 248"),
                                  ("f1-n250-s11", {"n_timeout": 1}, "a table timeout"),
                                  ("f2-n250-s11", {"audit_fail": 1}, "an audit failure"),
                                  ("f1-n250-s12", {"asked": 100}, "a short audit")):
                build(cell, **kw)
                self.assertFalse(m3_run.check_cell(root, cell)["ok"], why)
            build("f1-n250-s13", fail={"illegal:C-STRAIGHT": 1, "illegal:C-FILL": 2})
            r = m3_run.check_cell(root, "f1-n250-s13")
            self.assertEqual((r["ok"], r["other_fail_codes"]), (True, ["illegal:C-FILL"]))     # reported, not a gate

    def test_an_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            p = os.path.join(root, "x.json")
            m3_run.write_new(p, {"a": 1})
            with self.assertRaises(SystemExit):
                m3_run.write_new(p, {"a": 2})
            with open(p, encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"a": 1})


if __name__ == "__main__":
    unittest.main()
