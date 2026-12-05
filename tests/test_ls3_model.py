"""M-3d tests (docs/orders/m3d-screen-order.md sections 4.3, 4.4): the greedy packing, the H3 weight file and the cascade scorer of rl/ls3_model.py.
No kernel, no file under build/, no torch.
  python tests/test_ls3_model.py
`scripts/m3d_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
import os
import random
import subprocess
import sys
import tempfile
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
import numpy as np  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls_model as M  # noqa: E402
import ls2_model as M2  # noqa: E402
import ls3_model as M3  # noqa: E402
from test_ls2_model import inst_state, ref_hand, ref_profile  # noqa: E402


class Fake:
    """The part of an instance the packing reads: by_run, run_of, conf (symmetric)."""

    def __init__(self, by_run, pairs):
        self.by_run = by_run
        self.runs = sorted(by_run)
        self.run_of = {c: r for r, cl in by_run.items() for c in cl}
        self.conf = {c: set() for c in self.run_of}
        for a, b in pairs:
            self.conf[a].add(b)
            self.conf[b].add(a)


def h3_tensors(seed):
    rng = np.random.default_rng(seed)
    return {"mean": rng.uniform(0, 3, 10).astype(np.float32), "std": rng.uniform(0.5, 2, 10).astype(np.float32),
            "w": rng.standard_normal(10).astype(np.float32)}


def ref_pack(inst, cur, free):
    """(packed, chosen) by the definition of section 4.3, plain python and a different formulation from rl/ls3_model.py."""
    fixed = [c for c in cur if inst.run_of[c] not in free]
    live = {}
    for r in sorted(free):
        cl = [c for c in inst.by_run[r] if not any(f in inst.conf[c] for f in fixed)]
        if cl:
            live[r] = cl
    packed, chosen = 0, []
    while live:
        r = min(sorted(live), key=lambda q: len(live[q]))              # fewest candidates, the smaller run id among equals
        cl = live.pop(r)
        others = [b for q in live for b in live[q]]
        best = None
        for a in sorted(cl):
            n = sum(1 for b in others if b in inst.conf[a])
            if best is None or n < best[0]:
                best = (n, a)
        c = best[1]
        chosen.append(c)
        packed += 1
        live = {q: [b for b in v if b not in inst.conf[c]] for q, v in live.items()}
        live = {q: v for q, v in live.items() if v}
    return packed, chosen


def ref_g_gain(inst, cur, free):
    return ref_pack(inst, cur, free)[0] - sum(1 for c in cur if inst.run_of[c] in free)


class Packing(unittest.TestCase):
    def test_the_packing_is_the_definition(self):
        sizes = set()
        for seed in (701, 702, 703, 704, 705):
            inst, cur, rnd = inst_state(seed, n_run=34, p_fail=0.35 if seed < 704 else 0.5)
            for _ in range(30):
                free = set(rnd.sample(inst.runs, rnd.choice((3, 6, 10, 16))))
                packed, chosen = M3.packing(inst, cur, free)
                self.assertEqual((packed, chosen), ref_pack(inst, cur, free), (seed, sorted(free)))
                sizes.add(packed)
        self.assertGreater(len(sizes), 3)                              # the packings differ: the test is not looking at one number

    def test_the_packing_is_a_feasible_choice_of_the_conflict_only_problem(self):
        for seed in (706, 707):
            inst, cur, rnd = inst_state(seed, n_run=34, p_fail=0.4)
            for _ in range(30):
                free = set(rnd.sample(inst.runs, rnd.choice((4, 9, 14))))
                packed, chosen = M3.packing(inst, cur, free)
                fixed = {c for c in cur if inst.run_of[c] not in free}
                self.assertEqual(packed, len(chosen))
                self.assertEqual(len({inst.run_of[c] for c in chosen}), len(chosen))        # one candidate per run
                self.assertTrue(all(inst.run_of[c] in free for c in chosen))
                for i, a in enumerate(chosen):
                    self.assertFalse(inst.conf[a] & fixed)                                  # compatible with the fixed picks
                    for b in chosen[i + 1:]:
                        self.assertNotIn(b, inst.conf[a])
                self.assertLessEqual(packed, len(free))

    def test_g_gain_is_the_packing_minus_the_runs_routed_in_the_neighbourhood(self):
        positive = 0
        for seed in (708, 709, 710):
            inst, cur, rnd = inst_state(seed, n_run=36, p_fail=0.4)
            for _ in range(40):
                free = set(rnd.sample(inst.runs, rnd.choice((5, 10, 20))))
                g = M3.g_gain(inst, cur, free)
                self.assertEqual(g, ref_g_gain(inst, cur, free))
                routed_in = sum(1 for c in cur if inst.run_of[c] in free)
                self.assertEqual(g, M3.packing(inst, cur, free)[0] - routed_in)
                positive += g > 0
        self.assertGreater(positive, 20)

    def test_a_hand_made_instance_where_the_packing_gains_nothing_and_loses(self):
        """Four runs, eight candidates (run 0: 0 1, run 1: 2, run 2: 3 4 5, run 3: 6 7). The picks 0 4 7 route three runs. The greedy takes run 1
        first (one candidate), then run 0, and both pickings kill run 2 and run 3: it packs 2."""
        inst = Fake({0: [0, 1], 1: [2], 2: [3, 4, 5], 3: [6, 7]},
                    [(0, 3), (0, 5), (1, 2), (1, 3), (1, 4), (1, 7), (2, 4), (2, 6), (2, 7), (3, 5), (3, 6), (4, 6), (6, 7)])
        cur = [0, 4, 7]
        self.assertEqual(M3.packing(inst, cur, {0, 1, 2, 3}), (2, [2, 0]))
        self.assertEqual(M3.g_gain(inst, cur, {0, 1, 2, 3}), -1)
        # the picks of runs 0 and 3 stay: run 1's only candidate (2) conflicts with pick 7, run 2 keeps candidate 4 only (3 and 5 conflict with pick 0)
        self.assertEqual(M3.packing(inst, cur, {1, 2}), (1, [4]))
        self.assertEqual(M3.g_gain(inst, cur, {1, 2}), 0)
        self.assertEqual(M3.packing(inst, [], {1}), (1, [2]))
        self.assertEqual(M3.g_gain(inst, [], {1}), 1)
        self.assertEqual(M3.packing(inst, cur, set()), (0, []))
        for free in ({0, 1, 2, 3}, {1, 2}, {0, 3}):
            self.assertEqual(M3.packing(inst, cur, free), ref_pack(inst, cur, free))

    def test_it_is_the_packing_of_the_pilot_that_found_the_design_cells_numbers(self):
        import m3d_pilot as P
        for seed in (711, 712):
            inst, cur, rnd = inst_state(seed, n_run=36, p_fail=0.4)
            for _ in range(25):
                free = set(rnd.sample(inst.runs, rnd.choice((6, 12))))
                cand, routed_f = P.sub_parts(inst, cur, free)
                packed, chosen = P.greedy(inst, cand)
                self.assertEqual(M3.packing(inst, cur, free), (packed, chosen))
                self.assertEqual(M3.g_gain(inst, cur, free), packed - routed_f)

    def test_the_insertion_order_of_a_set_does_not_matter(self):
        inst, cur, rnd = inst_state(713, n_run=36, p_fail=0.4)
        free = set(rnd.sample(inst.runs, 12))
        other = set()
        for r in reversed(sorted(free)):
            other.add(r)
        self.assertEqual(M3.packing(inst, cur, free), M3.packing(inst, cur, other))
        self.assertEqual(M3.packing(inst, cur, frozenset(free)), M3.packing(inst, cur, free))


class Weights(unittest.TestCase):
    def test_a_weight_file_round_trips_and_its_id_is_the_fnv_of_its_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "h3.json")
            t = h3_tensors(1)
            mid = M3.save_h3(p, t)
            self.assertTrue(mid.startswith("h3-"))
            with open(p, "rb") as f:
                data = f.read()
            self.assertEqual(mid, "h3-%016x" % M.fnv64(data))
            self.assertEqual(mid, M3.file_id(p))
            loaded = M3.load_h3_weights(p)
            for k in t:
                self.assertTrue(np.array_equal(loaded[k], t[k].astype(np.float64)), k)
            m = M3.H3Model.load(p)
            self.assertEqual(m.id, mid)
            self.assertNotEqual(mid, M3.save_h3(os.path.join(td, "h3b.json"), h3_tensors(2)))
            body = json.loads(data.decode("utf-8"))
            self.assertEqual(body["format"], "h3-weights-1")
            self.assertEqual(body["arch"]["features"], M3.H3_NAMES)
            self.assertEqual(M3.H3_NAMES, M2.HAND_NAMES + ["g_gain"])
            self.assertEqual(len(M3.H3_NAMES), 10)
            self.assertEqual(list(body["tensors"]), sorted(body["tensors"]))                     # canonical: sorted keys, no spaces
            self.assertNotIn(b" ", data)

    def test_a_file_of_another_kind_or_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            h2 = os.path.join(td, "h2.json")
            M2.save_h2(h2, {"mean": np.zeros(9), "std": np.ones(9), "w": np.ones(9)})
            with self.assertRaises(ValueError):
                M3.load_h3_weights(h2)
            with self.assertRaises(ValueError):
                M3.file_id(h2)
            with self.assertRaises(AssertionError):
                M3.save_h3(os.path.join(td, "x.json"), {"mean": np.zeros(9), "std": np.ones(9), "w": np.ones(9)})
            with self.assertRaises(AssertionError):
                M3.save_h3(os.path.join(td, "y.json"), {"mean": np.zeros(10), "std": np.ones(10)})
            p = os.path.join(td, "h3.json")
            M3.save_h3(p, h3_tensors(3))
            with open(p, "rb") as f:
                d = json.loads(f.read().decode("utf-8"))
            d["arch"]["features"] = M3.H3_NAMES[::-1]
            q = os.path.join(td, "rev.json")
            with open(q, "w", encoding="utf-8") as f:
                json.dump(d, f)
            with self.assertRaises(ValueError):
                M3.load_h3_weights(q)

    def test_a_standard_deviation_that_is_not_positive_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (0.0, -1.0):
                t = h3_tensors(4)
                t["std"][3] = bad
                p = os.path.join(td, "s%s.json" % bad)
                M3.save_h3(p, t)
                with self.assertRaises(ValueError):
                    M3.load_h3_weights(p)

    def test_h3_is_the_standardised_linear_score(self):
        t = h3_tensors(5)
        m = M3.H3Model(t)
        rng = np.random.default_rng(6)
        X = rng.uniform(-2, 5, (12, 10))
        got = m.score_group(X)
        self.assertEqual(got.shape, (12,))
        for i in range(12):
            want = float(((X[i] - t["mean"].astype(np.float64)) / t["std"].astype(np.float64)) @ t["w"].astype(np.float64))
            self.assertAlmostEqual(float(got[i]), want, places=12)
        X2 = X.copy()
        X2[:, 9] += 1.0                                                  # the last column is g_gain and it matters
        self.assertFalse(np.allclose(m.score_group(X2), got))


def frees_of(inst, rnd, n, k):
    return [set(rnd.sample(inst.runs, k)) for _ in range(n)]


def ref_survivors(inst, cur, frees, m):
    cov = [ref_profile(inst, cur, f)[0] for f in frees]
    return sorted(range(len(frees)), key=lambda i: (-cov[i], i))[:m], cov


class State(unittest.TestCase):
    def test_the_light_state_arrays_are_those_of_the_heavy_rebuild(self):
        for seed in (721, 722, 723):
            inst, cur, rnd = inst_state(seed, n_run=36, p_fail=0.4)
            heavy = M.LsScorer(inst, None, T=1)
            heavy.rebuild(cur)
            sc = M3.CascadeScorer(inst)
            sc.rebuild(cur)
            for name in ("unr", "min1", "min2", "blocker"):
                self.assertTrue(np.array_equal(getattr(sc, name), getattr(heavy, name)), (seed, name))
            self.assertGreater(sc.blocker.sum(), 0)
            self.assertGreater(sc.min1.sum(), 0)
            self.assertEqual(sc.runs, heavy.runs)

    def test_the_group_features_are_the_definition_and_those_of_the_ls2_scorer(self):
        for seed in (724, 725):
            inst, cur, rnd = inst_state(seed, n_run=36, p_fail=0.35)
            sc = M3.CascadeScorer(inst)
            sc.rebuild(cur)
            ref = M2.Ls2Scorer(inst)
            ref.rebuild(cur)
            frees = frees_of(inst, rnd, 14, 10)
            idx, hand = sc.group_features(frees)
            idx2, hand2 = ref.group_features(frees)
            self.assertTrue(np.array_equal(idx, idx2))
            self.assertTrue(np.array_equal(hand, hand2))
            for i, f in enumerate(frees):
                self.assertEqual(list(hand[i]), ref_hand(inst, cur, f), (seed, i))

    def test_neighbourhoods_of_different_sizes_are_refused(self):
        inst, cur, rnd = inst_state(726, n_run=36)
        sc = M3.CascadeScorer(inst)
        sc.rebuild(cur)
        with self.assertRaises(AssertionError):
            sc.group_features([set(rnd.sample(inst.runs, 5)), set(rnd.sample(inst.runs, 6))])


class Cascade(unittest.TestCase):
    def test_the_survivors_are_the_largest_coverage_scores_and_the_rest_score_minus_infinity(self):
        for seed in (731, 732, 733):
            inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.4)
            sc = M3.CascadeScorer(inst, m=6)
            sc.rebuild(cur)
            frees = frees_of(inst, rnd, 24, 9)
            out = sc.score_many(frees)
            sur, cov = ref_survivors(inst, cur, frees, 6)
            self.assertEqual(len(out), 24)
            self.assertEqual({i for i, v in enumerate(out) if v != float("-inf")}, set(sur), seed)
            self.assertTrue(all(np.isfinite(out[i]) for i in sur))
            self.assertGreater(len({c for c in cov}), 3)             # the coverage scores differ, so the cut is not a tie everywhere

    def test_equal_coverage_is_cut_by_the_draw_order(self):
        inst, cur, rnd = inst_state(734, n_run=40, p_fail=0.4)
        frees = [set(rnd.sample(inst.runs, 9)) for _ in range(6)]
        frees = frees + [set(f) for f in frees]                      # every neighbourhood twice: a later copy ties with an earlier one
        sc = M3.CascadeScorer(inst, m=5)
        sc.rebuild(cur)
        out = sc.score_many(frees)
        sur, cov = ref_survivors(inst, cur, frees, 5)
        self.assertEqual({i for i, v in enumerate(out) if v != float("-inf")}, set(sur))
        for i in range(6):
            if i in sur and i + 6 in sur:                            # a copy and the original have the same score
                self.assertEqual(out[i], out[i + 6])

    def test_b3_picks_the_largest_greedy_gain_among_the_survivors_then_the_coverage_then_the_draw_order(self):
        picks = set()
        for seed in (735, 736, 737, 738):
            inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.4)
            sc = M3.CascadeScorer(inst, m=8)
            sc.rebuild(cur)
            for _ in range(6):
                frees = frees_of(inst, rnd, 32, 9)
                out = sc.score_many(frees)
                sur, cov = ref_survivors(inst, cur, frees, 8)
                gg = {i: ref_g_gain(inst, cur, frees[i]) for i in sur}
                want = max(sur, key=lambda i: (gg[i], cov[i], -i))
                best = max(out)
                self.assertEqual(out.index(best), want, seed)
                picks.add(want in sorted(range(32), key=lambda i: (-cov[i], i))[:1])
        self.assertIn(False, picks)                                  # the rule disagrees with the plain coverage pick on some state

    def test_l3_picks_the_best_h3_score_among_the_survivors(self):
        moved = 0
        for seed in (741, 742, 743):
            inst, cur, rnd = inst_state(seed, n_run=40, p_fail=0.4)
            t = h3_tensors(seed)
            m = M3.H3Model(t)
            sc = M3.CascadeScorer(inst, h3=m, m=8)
            sc.rebuild(cur)
            for _ in range(6):
                frees = frees_of(inst, rnd, 32, 9)
                out = sc.score_many(frees)
                sur, cov = ref_survivors(inst, cur, frees, 8)
                feat = np.array([ref_hand(inst, cur, frees[i]) + [ref_g_gain(inst, cur, frees[i])] for i in sur], dtype=np.float64)
                want_scores = ((feat - t["mean"].astype(np.float64)) / t["std"].astype(np.float64)) @ t["w"].astype(np.float64)
                for j, i in enumerate(sur):
                    self.assertAlmostEqual(out[i], float(want_scores[j]), places=9)
                self.assertEqual(out.index(max(out)), sur[int(np.argmax(want_scores))])
                moved += out.index(max(out)) != sur[0]
        self.assertGreater(moved, 3)                                 # the learned score is not the coverage order

    def test_every_neighbourhood_survives_when_m_is_at_least_the_number_drawn(self):
        inst, cur, rnd = inst_state(744, n_run=40, p_fail=0.4)
        frees = frees_of(inst, rnd, 10, 8)
        for m in (10, 16, 100):
            sc = M3.CascadeScorer(inst, m=m)
            sc.rebuild(cur)
            self.assertTrue(all(np.isfinite(v) for v in sc.score_many(frees)), m)

    def test_the_registered_cut_is_sixteen(self):
        inst, cur, rnd = inst_state(748)
        self.assertEqual(M3.M_CASCADE, 16)
        self.assertEqual(M3.CascadeScorer(inst).m, 16)
        self.assertIsNone(M3.CascadeScorer(inst).h3)

    def test_m_must_be_positive(self):
        inst, cur, rnd = inst_state(745)
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                M3.CascadeScorer(inst, m=bad)

    def test_a_score_depends_on_the_picks_and_the_neighbourhood_only(self):
        inst, cur, rnd = inst_state(746, n_run=40, p_fail=0.4)
        frees = frees_of(inst, rnd, 20, 9)
        sc = M3.CascadeScorer(inst, m=7)
        sc.rebuild(cur)
        a = sc.score_many(frees)
        sc2 = M3.CascadeScorer(inst, m=7)
        sc2.rebuild(cur)
        self.assertEqual(a, sc2.score_many(frees))
        self.assertEqual(a, sc.score_many(frees))                    # scoring leaves no state behind
        other = list(inst.legalize([inst.by_run[r][0] for r in inst.runs]))
        sc.rebuild(other)
        self.assertNotEqual(a, sc.score_many(frees))
        sc.rebuild(cur)
        self.assertEqual(a, sc.score_many(frees))
        self.assertEqual(sc.score(frees[3]), sc.score_many([frees[3]])[0])

    def test_the_picks_are_not_changed_by_scoring(self):
        inst, cur, rnd = inst_state(747, n_run=40, p_fail=0.4)
        before = list(cur)
        sc = M3.CascadeScorer(inst, m=7)
        sc.rebuild(cur)
        sc.score_many(frees_of(inst, rnd, 20, 9))
        self.assertEqual(cur, before)


class InsideTheSearch(unittest.TestCase):
    def test_with_m_one_the_cascade_is_the_coverage_rule(self):
        inst, cur, rnd = inst_state(751, n_run=40, p_fail=0.35)
        for h3 in (None, M3.H3Model(h3_tensors(11))):
            sc = M3.CascadeScorer(inst, h3=h3, m=1)
            sol_c, info_c = L2.lns2(inst, 60.0, 8, 8, sc, 3, max_iters=12)
            sol_b, info_b = L2.lns2(inst, 60.0, 8, 8, "cover", 3, max_iters=12)
            self.assertEqual(sorted(sol_c), sorted(sol_b))

    def test_both_arms_run_a_search_and_replay_to_the_same_solution(self):
        for kind in ("b3", "l3"):
            inst, cur, rnd = inst_state(752, n_run=40, p_fail=0.35)
            sols = []
            for _ in range(2):
                sc = M3.CascadeScorer(inst, h3=None if kind == "b3" else M3.H3Model(h3_tensors(12)), m=4)
                sol, info = L2.lns2(inst, 60.0, 8, 8, sc, 5, max_iters=10)
                self.assertTrue(inst.evaluate(sol)["valid"])
                sols.append(sorted(sol))
            self.assertEqual(sols[0], sols[1], kind)

    def test_the_cascade_chooses_other_neighbourhoods_than_coverage_does(self):
        inst = inst_state(753, n_run=40, p_fail=0.4)[0]
        seen = []
        for scorer in (M3.CascadeScorer(inst, m=8), "cover"):
            frees = []
            L2.lns2(inst, 60.0, 8, 12, scorer, 7, max_iters=10, on_iter=lambda d: frees.append(sorted(d["free"])))
            seen.append(frees)
        self.assertNotEqual(seen[0], seen[1])


class NoTorch(unittest.TestCase):
    def test_the_module_does_not_import_torch(self):
        code = "import sys; sys.path.insert(0, %r); import ls3_model; assert 'torch' not in sys.modules, 'torch'; print('ok')" % RL
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=1)
