"""M-3b tests (docs/orders/m3b-ladder-order.md): the faster sub-model, the coverage score and the selecting loop of rl/assign_lns2.py.
No kernel, no file under build/. Standard library, ortools.
  python tests/test_assign_lns2.py
`scripts/m3b_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import os
import random
import sys
import time
import unittest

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
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import assign_scale as S  # noqa: E402
from test_assign_lns import SubSolve, refill_optimum, sparse  # noqa: E402
from test_m0b import brute_opt, fill_free_inst  # noqa: E402


def brute_cover(inst, cur, free):
    """The coverage of `free` by its definition: the unrouted runs of it with a candidate whose blocking picks all belong to it."""
    cs = set(cur)
    routed = {inst.run_of[c] for c in cur}
    n = 0
    for u in free:
        if u in routed:
            continue
        for c in inst.by_run[u]:
            if {inst.run_of[b] for b in inst.conf[c] & cs} <= set(free):
                n += 1
                break
    return n


class FastSubSolve(unittest.TestCase):
    def test_it_has_the_same_solution_set_as_the_exact_sub_model(self):
        rnd = random.Random(201)
        same = gains = rows = 0
        for trial in range(40):
            inst = sparse(rnd, rnd.randint(8, 14), 3, p_fail=0.2, tray_area=(250.0, 450.0, 700.0, 1000.0)[trial % 4])
            prep = L.prepare(inst)
            cur = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
            for i in range(3):
                free = set(rnd.sample(inst.runs, rnd.randint(2, 6)))
                a = L.subsolve(inst, prep, cur, free, 5.0, 30.0, trial * 7 + i)
                b = L2.fast_subsolve(inst, prep, cur, free, 5.0, 30.0, trial * 7 + i)
                self.assertEqual((sorted(a[0]), a[1], a[2], a[4]), (sorted(b[0]), b[1], b[2], b[4]), (trial, i))
                same += 1
                gains += len(b[0]) > len(cur)
            rows += len(inst.fill_rows) > 0
        self.assertEqual(same, 120)
        self.assertGreaterEqual(gains, 10)
        self.assertGreaterEqual(rows, 30)

    def test_it_is_exact_with_the_fill_rows_in(self):
        rnd = random.Random(202)
        gains = 0
        for trial in range(30):
            inst = sparse(rnd, rnd.randint(7, 9), 3, p_fail=0.15, tray_area=(250.0, 450.0, 700.0, 1000.0)[trial % 4])
            cur = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
            free = set(rnd.sample(inst.runs, rnd.randint(2, 4)))
            fixed = [c for c in cur if inst.run_of[c] not in free]
            new, name, _n, _d, cut = L2.fast_subsolve(inst, L.prepare(inst), cur, free, 5.0, 30.0, trial + 1)
            self.assertEqual((name, cut), ("OPTIMAL", False))
            self.assertTrue(set(fixed) <= set(new))
            self.assertTrue(inst.evaluate(new)["valid"], trial)
            self.assertEqual(len(new) - len(fixed), refill_optimum(inst, fixed, free), trial)
            gains += len(new) > len(cur)
        self.assertGreaterEqual(gains, 4)

    def test_freeing_every_run_gives_the_optimum(self):
        rnd = random.Random(203)
        for trial in range(10):
            inst, _ = fill_free_inst(rnd, rnd.randint(6, 10), 3, 0.3)
            new, name, _n, _d, _c = L2.fast_subsolve(inst, L.prepare(inst), [], set(inst.runs), 5.0, 30.0, 1)
            self.assertEqual(name, "OPTIMAL")
            self.assertEqual(len(new), brute_opt(inst))

    def test_the_two_fill_row_cases_of_the_exact_model(self):
        inst = SubSolve.two_spec(["LO", "HI"])         # run 0 (LO) fixed fits alone; the freed HI would fit beside it, but not under the fixed pick's row
        new, name, _n, _d, _c = L2.fast_subsolve(inst, L.prepare(inst), [0], {1}, 5.0, 30.0, 1)
        self.assertEqual((name, new), ("OPTIMAL", [0]))
        inst = SubSolve.two_spec(["HI", "LO"])         # run 0 (HI) fixed; the freed LO's own row counts the fixed load
        new, name, _n, _d, _c = L2.fast_subsolve(inst, L.prepare(inst), [0], {1}, 5.0, 30.0, 1)
        self.assertEqual((name, new), ("OPTIMAL", [0]))
        new, name, _n, _d, _c = L2.fast_subsolve(inst, L.prepare(inst), [1], {0}, 5.0, 30.0, 1)
        self.assertEqual((name, new), ("OPTIMAL", [1]))

    def test_a_closed_tray_row_keeps_its_candidate_out(self):
        from test_m0b import toy
        import assign_sparse
        rnd = random.Random(204)
        pool, table = toy(rnd, 8, 3, p_fail=0.1, trays=2, tray_area=450.0, closed_p=0.4)
        inst = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
        closed = {row[0] for row in inst.fill_rows if row[5]}
        self.assertTrue(closed)
        new, name, _n, _d, _c = L2.fast_subsolve(inst, L.prepare(inst), [], set(inst.runs), 5.0, 30.0, 1)
        self.assertFalse(closed & set(new))
        self.assertTrue(inst.evaluate(new)["valid"])

    def test_the_two_limits_stop_it_like_the_exact_one(self):
        rnd = random.Random(205)
        inst = sparse(rnd, 80, 4, p_fail=0.1, trays=8, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        prep = L.prepare(inst)
        free = set(rnd.sample(inst.runs, 40))
        new, name, _n, _d, cut = L2.fast_subsolve(inst, prep, cur, free, 5.0, 30.0, 1)
        self.assertEqual((name, cut), ("OPTIMAL", False))
        new, name, _n, _d, cut = L2.fast_subsolve(inst, prep, cur, free, 5.0, 1e-6, 1)
        self.assertEqual((name, cut, new), ("UNKNOWN", True, None))
        new, name, _n, _d, cut = L2.fast_subsolve(inst, prep, cur, free, 1e-6, 30.0, 1)
        self.assertEqual((name, cut, new), ("UNKNOWN", False, None))

    def test_it_is_not_slower_than_the_exact_model_on_a_wide_tray(self):
        rnd = random.Random(206)
        inst = sparse(rnd, 120, 4, p_fail=0.05, trays=3, tray_area=2000.0)          # three trays hold every run: C-FILL rows with long terms
        prep = L.prepare(inst)
        cur = inst.legalize(S.min_kill(inst, "mk")[0])
        frees = [set(rnd.sample(inst.runs, 40)) for _ in range(6)]
        t0 = time.perf_counter()
        for i, f in enumerate(frees):
            L.subsolve(inst, prep, cur, f, 2.0, 20.0, i)
        t1 = time.perf_counter()
        for i, f in enumerate(frees):
            L2.fast_subsolve(inst, prep, cur, f, 2.0, 20.0, i)
        t2 = time.perf_counter()
        self.assertLess(t2 - t1, 1.5 * (t1 - t0) + 0.05)         # a loose guard on a toy; the order's D2 measures x1.8 on real cells


class CoverScore(unittest.TestCase):
    def test_the_score_is_its_definition(self):
        rnd = random.Random(211)
        for trial in range(15):
            inst = sparse(rnd, rnd.randint(14, 30), 4, p_fail=0.25, tray_area=(250.0, 450.0, 700.0)[trial % 3])
            cur = S.min_kill(inst, "mk")[0]
            cov = L2.Cover(inst)
            cov.rebuild(cur)
            hi = 0
            for _ in range(30):
                free = set(rnd.sample(inst.runs, rnd.randint(2, min(12, len(inst.runs)))))
                s = cov.score(free)
                self.assertEqual(s, brute_cover(inst, cur, free), (trial, sorted(free)))
                hi = max(hi, s)
            self.assertGreater(hi, 0)

    def test_the_blocker_lists_are_the_runs_of_the_conflicting_picks(self):
        rnd = random.Random(215)
        inst = sparse(rnd, 26, 4, p_fail=0.25, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        cs = set(cur)
        routed = {inst.run_of[c] for c in cur}
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        self.assertEqual(sorted(cov.blk), sorted(set(inst.runs) - routed))
        for u, bls in cov.blk.items():
            self.assertEqual(len(bls), len(inst.by_run[u]))
            for c, bl in zip(inst.by_run[u], bls):
                self.assertEqual(sorted(bl), sorted(inst.run_of[b] for b in inst.conf[c] & cs))
            self.assertEqual([sum(cov.bit[r] for r in bl) for bl in bls], cov.masks[u])

    def test_it_follows_the_picks_after_a_rebuild(self):
        rnd = random.Random(212)
        inst = sparse(rnd, 24, 4, p_fail=0.25, tray_area=450.0)
        cov = L2.Cover(inst)
        cur = S.min_kill(inst, "mk")[0]
        cov.rebuild(cur)
        free = set(rnd.sample(inst.runs, 10))
        before = cov.score(free)
        other = inst.legalize([rnd.choice(inst.by_run[r]) for r in inst.runs])
        cov.rebuild(other)
        self.assertEqual(cov.score(free), brute_cover(inst, other, free))
        cov.rebuild(cur)
        self.assertEqual(cov.score(free), before)

    def test_routed_runs_score_nothing_and_the_empty_set_scores_zero(self):
        rnd = random.Random(213)
        inst = sparse(rnd, 20, 4, p_fail=0.2, tray_area=450.0)
        cur = S.min_kill(inst, "mk")[0]
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        routed = {inst.run_of[c] for c in cur}
        self.assertEqual(cov.score(routed), 0)
        self.assertEqual(cov.score(set()), 0)

    def test_an_unrouted_run_whose_blockers_are_freed_scores_one(self):
        rnd = random.Random(214)
        inst = sparse(rnd, 24, 3, p_fail=0.3, fill=False)
        cur = S.min_kill(inst, "mk")[0]
        cs = set(cur)
        routed = {inst.run_of[c] for c in cur}
        u = next(r for r in inst.runs if r not in routed)
        cov = L2.Cover(inst)
        cov.rebuild(cur)
        every_blocker = {inst.run_of[b] for c in inst.by_run[u] for b in inst.conf[c] & cs}
        self.assertEqual(cov.score({u} | every_blocker), brute_cover(inst, cur, {u} | every_blocker))
        self.assertGreaterEqual(cov.score({u} | every_blocker), 1)
        self.assertEqual(cov.score({u}), brute_cover(inst, cur, {u}))


class Loop(unittest.TestCase):
    def test_one_draw_without_a_scorer_walks_the_trajectory_of_the_exact_search(self):
        rnd = random.Random(221)
        moved = 0
        for trial in range(8):
            inst = sparse(rnd, rnd.randint(30, 50), 4, p_fail=0.15, trays=6, tray_area=(450.0, 700.0)[trial % 2])
            k = rnd.randint(5, 12)
            a, ia = L.lns(inst, 60.0, k, "rand", trial + 1, max_iters=24)
            for sub in (L.subsolve, None):                  # the exact model and the fast one
                b, ib = L2.lns2(inst, 60.0, k, 1, None, trial + 1, max_iters=24, sub=sub)
                self.assertEqual(sorted(a), sorted(b), (trial, sub))
                for key in ("start", "raw", "iters", "gain", "plateau", "neg", "status", "cut_iters", "time_cut"):
                    self.assertEqual(ia[key], ib[key], (trial, key))
                self.assertEqual(ia["work"]["sub_cands"], ib["work"]["sub_cands"])
            moved += ia["gain"] > 0
        self.assertGreaterEqual(moved, 3)

    def test_the_search_never_ends_below_its_start_and_is_legal(self):
        rnd = random.Random(222)
        for trial in range(10):
            inst = sparse(rnd, rnd.randint(14, 30), 3, tray_area=(250.0, 450.0, 700.0)[trial % 3])
            start = S.min_kill(inst, "mk")[0]
            nd = (1, 4, 16)[trial % 3]
            sol, info = L2.lns2(inst, 60.0, rnd.randint(3, 8), nd, None if nd == 1 else "cover", trial + 1, max_iters=20)
            self.assertGreaterEqual(len(sol), len(start))
            self.assertEqual(info["start"], len(start))
            self.assertEqual(info["legalized"], 0)
            self.assertEqual(info["neg"], 0)
            self.assertTrue(inst.independent(sol))
            self.assertTrue(inst.evaluate(sol)["valid"])
            self.assertEqual(len({inst.run_of[c] for c in sol}), len(sol))

    def test_it_gets_to_the_optimum_on_small_toys(self):
        rnd = random.Random(223)
        hit = 0
        for trial in range(12):
            inst, _ = fill_free_inst(rnd, 8, 3, 0.3)
            sol, _ = L2.lns2(inst, 60.0, 4, 8, "cover", trial + 1, max_iters=40)
            hit += len(sol) == brute_opt(inst)
        self.assertGreaterEqual(hit, 10)

    def test_with_every_run_freed_one_iteration_is_the_optimum(self):
        rnd = random.Random(224)
        for trial in range(6):
            inst, _ = fill_free_inst(rnd, rnd.randint(6, 9), 3, 0.3)
            sol, info = L2.lns2(inst, 60.0, len(inst.runs), 4, "cover", 1, max_iters=1)
            self.assertEqual(len(sol), brute_opt(inst))
            self.assertEqual(info["iters"], 1)

    def test_a_complete_routing_stops_at_once_and_a_zero_budget_gives_the_start(self):
        rnd = random.Random(225)
        inst, _ = fill_free_inst(rnd, 6, 3, 0.0)
        sol, info = L2.lns2(inst, 60.0, 3, 1, None, 1)
        self.assertEqual((len(sol), info["iters"]), (6, 0))
        inst = sparse(rnd, 10, 3)
        sol, info = L2.lns2(inst, 0.0, 4, 4, "cover", 1)
        self.assertGreaterEqual(len(sol), len(inst.legalize(S.min_kill(inst, "mk")[0])))
        self.assertEqual(info["iters"], 0)

    def test_bad_arguments_are_refused(self):
        rnd = random.Random(226)
        inst = sparse(rnd, 8, 3)
        with self.assertRaises(ValueError):
            L2.lns2(inst, 1.0, 3, 0, None, 1)
        with self.assertRaises(ValueError):
            L2.lns2(inst, 1.0, 3, 4, None, 1)

    def test_the_chosen_neighbourhood_is_the_first_best_scored_of_the_draws(self):
        rnd = random.Random(227)
        inst = sparse(rnd, 40, 4, p_fail=0.2, tray_area=450.0)
        start = inst.legalize(S.min_kill(inst, "mk")[0])
        cov = L2.Cover(inst)
        cov.rebuild(start)
        for n_draw in (2, 8, 32):
            seen = []
            L2.lns2(inst, 60.0, 9, n_draw, "cover", 3, max_iters=1, on_iter=lambda d: seen.append(d["free"]))
            rng = random.Random(3)
            draws = [L.neighbourhood(inst, start, "rand", 9, rng, 0) for _ in range(n_draw)]
            scores = [cov.score(f) for f in draws]
            self.assertEqual(seen[0], draws[scores.index(max(scores))], n_draw)

    def test_all_draws_of_an_iteration_come_from_one_stream(self):
        rnd = random.Random(228)
        inst = sparse(rnd, 40, 4, p_fail=0.2, tray_area=450.0)
        frees = {}
        for n_draw in (1, 2):
            seen = []
            L2.lns2(inst, 60.0, 9, n_draw, None if n_draw == 1 else "cover", 4, max_iters=2, on_iter=lambda d: seen.append(set(d["free"])))
            frees[n_draw] = seen
        start = inst.legalize(S.min_kill(inst, "mk")[0])
        rng = random.Random(4)
        first = L.neighbourhood(inst, start, "rand", 9, rng, 0)
        self.assertEqual(frees[1][0], first)
        self.assertEqual(len(frees[2]), 2)

    def test_the_scorer_is_rebuilt_whenever_the_picks_change_even_by_a_swap_of_equal_size(self):
        rnd = random.Random(229)
        inst = sparse(rnd, 40, 4, p_fail=0.12, trays=6, tray_area=700.0)

        def swapper(inst_, prep, cur, free, det, wall, seed):
            new, name, n, d, cut = L2.fast_subsolve(inst_, prep, cur, free, det, wall, seed)
            if new is None or cut or set(new) != set(cur):
                return new, name, n, d, cut
            for c in new:
                r = inst_.run_of[c]
                if r in free:
                    for c2 in inst_.by_run[r]:
                        if c2 != c:
                            cand = [x for x in new if x != c] + [c2]
                            if inst_.independent(cand) and inst_.evaluate(cand)["valid"]:
                                return cand, name, n, d, cut
            return new, name, n, d, cut

        class Rec(L2.Cover):
            def __init__(self, inst_):
                super().__init__(inst_)
                self.last = None
                self.calls = 0

            def rebuild(self, cur):
                self.last = set(cur)
                self.calls += 1
                super().rebuild(cur)

        rec = Rec(inst)
        stale = []

        def check(d):
            if rec.last != set(d["cur"]):
                stale.append(d["it"])

        sol, info = L2.lns2(inst, 60.0, 8, 4, rec, 5, max_iters=30, sub=swapper, on_iter=check)
        self.assertEqual(stale, [])
        self.assertGreaterEqual(info["plateau"], 1)                       # at least one move of equal size changed the picks
        self.assertEqual(rec.calls, 1 + info["version"])
        self.assertEqual(info["rebuilds"], rec.calls)
        self.assertGreaterEqual(info["version"], info["gain"] + info["plateau"])
        self.assertTrue(inst.evaluate(sol)["valid"])

    def test_the_scoring_time_is_counted_and_charged(self):
        rnd = random.Random(230)
        inst = sparse(rnd, 30, 4, p_fail=0.2, tray_area=450.0)

        class Slow(L2.Cover):
            def score(self, free):
                time.sleep(0.01)
                return super().score(free)

        sol, info = L2.lns2(inst, 60.0, 6, 4, Slow(inst), 1, max_iters=6)
        self.assertGreaterEqual(info["score_s"], 6 * 4 * 0.01 * 0.9)
        self.assertLessEqual(info["score_s"], info["wall"])
        self.assertEqual(info["scorer"], "Slow")
        sol, info = L2.lns2(inst, 0.2, 6, 4, Slow(inst), 1)               # the budget counts the scoring: few iterations fit
        self.assertLess(info["iters"], 6 * 100)
        self.assertLess(info["wall"], 0.2 + 3.0)

    def test_the_stats_report_the_chosen_score(self):
        rnd = random.Random(231)
        inst = sparse(rnd, 40, 4, p_fail=0.2, tray_area=450.0)
        _, a = L2.lns2(inst, 60.0, 9, 1, None, 1, max_iters=4)
        self.assertIsNone(a["mean_score"])
        _, b = L2.lns2(inst, 60.0, 9, 16, "cover", 1, max_iters=4)
        self.assertIsNotNone(b["mean_score"])
        _, c = L2.lns2(inst, 60.0, 9, 1, "cover", 1, max_iters=4)
        self.assertIsNone(c["mean_score"])

    def test_no_torch_in_the_search(self):
        self.assertNotIn("torch", sys.modules)


class Determinism(unittest.TestCase):
    def test_the_same_inputs_give_the_same_solution_and_counters(self):
        rnd = random.Random(241)
        inst = sparse(rnd, 36, 4, p_fail=0.12, trays=8, tray_area=450.0)
        for nd, sc in ((1, None), (8, "cover")):
            a, ia = L2.lns2(inst, 60.0, 8, nd, sc, 3, max_iters=24)
            b, ib = L2.lns2(inst, 60.0, 8, nd, sc, 3, max_iters=24)
            self.assertEqual(sorted(a), sorted(b), nd)
            for key in ("start", "raw", "iters", "gain", "plateau", "neg", "status", "cut_iters", "version", "rebuilds", "mean_score"):
                self.assertEqual(ia[key], ib[key], (nd, key))
            self.assertEqual(ia["work"]["sub_cands"], ib["work"]["sub_cands"])

    def test_the_seed_and_the_draw_count_change_the_run(self):
        rnd = random.Random(242)
        inst = sparse(rnd, 60, 4, p_fail=0.2, trays=8, tray_area=450.0)
        a, ia = L2.lns2(inst, 60.0, 10, 8, "cover", 1, max_iters=10)
        b, ib = L2.lns2(inst, 60.0, 10, 8, "cover", 2, max_iters=10)
        c, ic = L2.lns2(inst, 60.0, 10, 1, None, 1, max_iters=10)
        self.assertNotEqual(ia["work"]["sub_cands"], ib["work"]["sub_cands"])
        self.assertNotEqual(ia["work"]["sub_cands"], ic["work"]["sub_cands"])

    def test_a_run_the_clock_stopped_is_replayed_by_its_counters(self):
        rnd = random.Random(243)
        inst = sparse(rnd, 60, 4, p_fail=0.1, trays=8, tray_area=450.0)

        def cut_every_third(inst_, prep, cur, free, det, wall, seed):
            new, name, n, d, cut = L2.fast_subsolve(inst_, prep, cur, free, det, wall, seed)
            return new, name, n, d, cut or (seed % 1000003) % 3 == 2

        sol, info = L2.lns2(inst, 60.0, 20, 8, "cover", 5, max_iters=15, sub=cut_every_third)
        self.assertEqual(info["cut_iters"], [2, 5, 8, 11, 14])
        self.assertEqual(info["time_cut"], 5)
        rp, rinfo = L2.lns2(inst, float("inf"), 20, 8, "cover", 5, max_iters=info["iters"], skip_iters=info["cut_iters"])
        self.assertEqual(sorted(sol), sorted(rp))
        self.assertEqual(rinfo["cut_iters"], info["cut_iters"])
        self.assertGreater(info["gain"], 0)

    def test_a_result_the_clock_stopped_is_not_taken(self):
        rnd = random.Random(244)
        inst = sparse(rnd, 60, 4, p_fail=0.1, tray_area=450.0)
        start = inst.legalize(S.min_kill(inst, "mk")[0])

        def always_cut(*a):
            new, name, n, d, cut = L2.fast_subsolve(*a)
            return new, name, n, d, True

        sol, info = L2.lns2(inst, 60.0, 20, 4, "cover", 5, max_iters=6, sub=always_cut)
        self.assertEqual(sorted(sol), sorted(start))
        self.assertEqual((info["time_cut"], info["gain"], info["plateau"], info["version"]), (6, 0, 0, 0))
        self.assertEqual(info["cut_iters"], list(range(6)))

    def test_a_losing_move_is_never_taken(self):
        rnd = random.Random(245)
        inst = sparse(rnd, 30, 4, p_fail=0.15, trays=8, tray_area=450.0)
        start = inst.legalize(S.min_kill(inst, "mk")[0])

        def worse(inst_, prep, cur, free, det, wall, seed):
            return list(cur)[:-1], "FEASIBLE", 1, 0.0, False

        sol, info = L2.lns2(inst, 60.0, 6, 4, "cover", 1, max_iters=5, sub=worse)
        self.assertEqual(sorted(sol), sorted(start))
        self.assertEqual((info["neg"], info["gain"], info["version"]), (5, 0, 0))

    def test_a_solution_the_recheck_rejects_is_cut_back_at_the_end(self):
        rnd = random.Random(246)
        inst = sparse(rnd, 30, 4, p_fail=0.3, fill=False)
        start = inst.legalize(S.min_kill(inst, "mk")[0])
        routed = {inst.run_of[c] for c in start}
        bad = next(c for r in inst.runs if r not in routed for c in inst.by_run[r] if inst.conf[c] & set(start))

        def overreach(inst_, prep, cur, free, det, wall, seed):
            return list(cur) + [bad], "FEASIBLE", 1, 0.0, False

        sol, info = L2.lns2(inst, 60.0, 6, 2, "cover", 1, max_iters=1, sub=overreach)
        self.assertEqual(info["raw"], len(start) + 1)
        self.assertGreaterEqual(info["legalized"], 1)
        self.assertEqual(len(sol), info["raw"] - info["legalized"])
        self.assertTrue(inst.evaluate(sol)["valid"])

    def test_a_start_that_fails_the_recheck_is_cut_back_first(self):
        rnd = random.Random(247)
        inst = sparse(rnd, 30, 4, p_fail=0.3, fill=False)
        good = inst.legalize(S.min_kill(inst, "mk")[0])
        routed = {inst.run_of[c] for c in good}
        bad = next(c for r in inst.runs if r not in routed for c in inst.by_run[r] if inst.conf[c] & set(good))
        sol, info = L2.lns2(inst, 60.0, 6, 1, None, 1, start=good + [bad], max_iters=0)
        self.assertTrue(inst.evaluate(sol)["valid"])
        self.assertEqual(info["start"], len(inst.legalize(good + [bad])))
        self.assertLess(info["start"], len(good) + 1)

    def test_the_callback_sees_every_iteration(self):
        rnd = random.Random(248)
        inst = sparse(rnd, 40, 4, p_fail=0.2, tray_area=450.0)
        recs = []
        _, info = L2.lns2(inst, 60.0, 9, 4, "cover", 2, max_iters=10, on_iter=lambda d: recs.append((d["it"], d["gain"], d["changed"], d["version"])))
        self.assertEqual([r[0] for r in recs], list(range(info["iters"])))
        self.assertEqual(sum(r[1] > 0 for r in recs), info["gain"])
        self.assertEqual(sum(r[2] for r in recs), info["version"])
        self.assertEqual(recs[-1][3], info["version"])


if __name__ == "__main__":
    unittest.main()
