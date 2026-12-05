"""Small mathematical and asymmetric-capacity guards for the Round RD observer."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rl_diagnose as D
from assign_surrogate import Surrogate


class DiagnoseTests(unittest.TestCase):
    def test_an_outside_logit_can_change_selection_without_changing_training_loss(self):
        idx = D.np.arange(5)
        acts, probs = D.np.array([0, 1]), D.np.array([0.75, 0.25])
        before = D.policy_metrics(idx, D.np.zeros(5), acts, probs)
        after = D.policy_metrics(idx, D.np.array([0., 0., 0., 0., 10.]), acts, probs)
        self.assertAlmostEqual(before["ce_k"], D.np.log(2))
        self.assertEqual(before["ce_k"], after["ce_k"])
        self.assertAlmostEqual(before["mass"], 2 / 5)
        self.assertGreater(after["ce_all"], before["ce_all"] + 8)
        self.assertEqual(before["capture"], 1)
        self.assertEqual(after["capture"], 0.75)
        self.assertEqual((before["argmax_out"], after["argmax_out"]), (0, 1))
        self.assertEqual(after["mode_rank"], 2)
        self.assertAlmostEqual(after["ce_all"] - after["ce_k"], -after["log_mass"])

    def test_logsumexp_is_invariant_to_a_large_logit_offset(self):
        idx, acts, probs = D.np.arange(4), D.np.array([1, 3]), D.np.array([0.4, 0.6])
        a = D.policy_metrics(idx, D.np.array([3., 2., 1., 0.]), acts, probs)
        b = D.policy_metrics(idx, D.np.array([10003., 10002., 10001., 10000.]), acts, probs)
        for k in ("mass", "capture", "ce_k", "ce_all", "log_mass"):
            self.assertAlmostEqual(a[k], b[k], places=10)

    def test_new_candidate_can_pass_while_breaking_an_existing_candidate(self):
        pool = {"eps": 0., "pairs": [{"spec": 0}, {"spec": 1}],
                "specs": [{"area": 4., "ds": "d", "limit": 0.5}, {"area": 2., "ds": "d", "limit": 1.}],
                "cands": [{"pair": i, "fill": {"own": [{"c": "tray", "A": 10., "closed": False}],
                                                  "mem": {"d": ["tray"]}}} for i in range(2)]}
        sur = Surrogate(pool, {(0, 1): (True, "", ""), (1, 0): (True, "", "")})
        self.assertTrue(sur.check(1, [0])[0])
        self.assertEqual(sur.check(0, [1]), (False, "C-FILL"))
        inst = SimpleNamespace(sur=sur, score={0: 10., 1: 1.}, run_of={0: 0, 1: 1})
        trace = D.capacity_trace(inst, [0, 1], [1])
        self.assertEqual(trace["first_invalid"]["step"], 2)
        self.assertFalse(trace["first_invalid"]["new_fails"])
        self.assertEqual(trace["first_invalid"]["old_fails"], [0])
        self.assertEqual(trace["raw_failure_hist"], {"C-FILL": 1})
        self.assertEqual(trace["drop_failure_hist"], {"C-FILL": 1})
        self.assertEqual([r["candidate"] for r in trace["drops"]], [0])
        self.assertAlmostEqual(trace["drops"][0]["witness"]["ratio"], 0.6)


if __name__ == "__main__":
    unittest.main()
