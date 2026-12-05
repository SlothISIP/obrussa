import sys
import unittest
import frozen
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rl_role_diag as R


class RoleTests(unittest.TestCase):
    @frozen.needs("as2")
    def test_identical_observations_can_hide_different_capacity_and_optimal_returns(self):
        weights = R.D.E.load_weights(str(R.ROOT / R.WEIGHTS["r0"]))
        witness = R.synthetic_witness(weights)
        self.assertEqual(witness["alive"], [2, 3])
        self.assertEqual(witness["next_alive"], [[], [3]])
        self.assertEqual(witness["optimal_final_counts"], [2, 3])

    def test_rank_uses_candidate_tie_order_and_all_alive_denominator(self):
        np = R.D.np
        idx, logits = np.array([2, 4, 8]), np.array([0., 0., 2.])
        row = R.label_metrics(idx, logits, 4)
        self.assertEqual(row["rank"], 3)
        self.assertEqual(row["argmax"], 8)
        self.assertFalse(row["top1"])
        self.assertAlmostEqual(row["prob"], 1 / (2 + np.exp(2)))

    def test_same_observation_rejects_changed_feasible_set(self):
        game = R.synthetic_game()
        a, b = (game.step(game.init(), i) for i in (0, 1))
        self.assertTrue(R.same_observation(game, a, b))
        self.assertFalse(R.same_observation(game, game.step(a, 2), game.step(b, 2)))


if __name__ == "__main__":
    unittest.main()
