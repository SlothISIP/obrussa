"""Guards for conditional completions and coverage/selection decomposition."""
from pathlib import Path
import sys
import unittest
import frozen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_choice_diag as C
import test_as_env as T


class ChoiceTests(unittest.TestCase):
    def test_outside_better_than_selected_does_not_establish_coverage_gap(self):
        g = C.gaps([0, 1], 0, {0: 10, 1: 14, 2: 12})
        self.assertEqual((g["coverage_gap"], g["within_top8_regret"], g["total_gap"]), (0, 4, 4))
        g = C.gaps([0, 1], 0, {0: 10, 1: 14, 2: 16})
        self.assertEqual((g["coverage_gap"], g["within_top8_regret"], g["total_gap"]), (2, 4, 6))

    def test_probe_includes_all_top8_and_is_bounded_and_stable(self):
        idx = T.np.arange(2, 502, 2)
        deg, score = T.np.arange(502) % 9, T.np.arange(502) % 7
        top, probe = C.probes(idx, -idx.astype(float), deg, score)
        self.assertEqual(top.tolist(), idx[:8].tolist())
        self.assertTrue(set(top) <= set(probe) <= set(idx))
        self.assertLessEqual(len(probe), 128)
        self.assertIn(int(idx[-1]), probe)

    def test_value_rank_ignores_return_ties_and_never_pools_states(self):
        r = C.rank_errors([{"h_routed": 5, "child_v": .3}, {"h_routed": 5, "child_v": .1}, {"h_routed": 6, "child_v": .2}])
        self.assertEqual(r, {"pairs": 2, "inversions": 1, "value_ties": 0})

    def test_one_cells_repeated_prefixes_cannot_choose_the_next_direction(self):
        rows = [{"cell": "a", "rl": {"coverage_gap": 3, "within_top8_regret": 0}} for _ in range(3)]
        self.assertEqual(C.direction(rows), "insufficient_single_action_signal")
        rows[-1]["cell"] = "b"
        self.assertEqual(C.direction(rows), "broaden_teacher")
        for r in rows:
            r["rl"] = {"coverage_gap": 0, "within_top8_regret": 2}
        self.assertEqual(C.direction(rows), "value_and_state_audit")

    @frozen.needs("as1")
    def test_resumed_loop_matches_play_and_preserves_forced_prefix(self):
        inst = T.real("f1-n25-s0")
        weights = T.E.load_weights(str(C.ROOT / C.D.weight_path(0)))
        game = C.D.TraceGame(inst, capacity_mask=True)
        pol = T.E.NetNP(weights)
        ctx = pol.prep(game)
        sol, _, _ = T.E.play(game, pol, ctx, sims=8)
        order = game.last_order
        state = game.init()
        positions = {int(c): i for i, c in enumerate(game.g.ids)}
        for c in order[:5]:
            state = game.step(state, positions[c])
        resumed, tail = C.finish_rl(game, state, pol, ctx)
        self.assertEqual(resumed, sorted(sol))
        self.assertEqual(tail, order[5:])
        alternate = int(T.np.flatnonzero(state.alive)[-1])
        forced, _ = C.finish_rl(game, game.step(state, alternate), pol, ctx)
        self.assertTrue(set(order[:5] + [int(game.g.ids[alternate])]) <= set(forced))


if __name__ == "__main__":
    unittest.main()
