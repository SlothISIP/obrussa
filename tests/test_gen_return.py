"""Terminal-return targets must include delayed gains and the common finish."""
from dataclasses import dataclass
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_return as R
import rl_generation_return as Driver


@dataclass(frozen=True)
class State:
    attempted: tuple = ()
    sol: tuple = ()
    accepted: tuple = ()
    refused: tuple = ()


class Toy:
    def __init__(self):
        self.finished = []

    def terminal(self, st):
        return len(st.attempted) == 3

    def observation(self, st):
        mask = np.ones(4, bool)
        mask[list(st.attempted)] = False
        return {"mask": mask, "state": st}

    def step(self, st, action):
        assert self.observation(st)["mask"][action]
        seq = st.attempted + (action,)
        # Action 0 has an immediate gain, but 1 opens a delayed three-run gain.
        return State(seq, (10,) if seq[0] == 0 else (), seq)

    def finish(self, st):
        assert self.terminal(st)
        self.finished.append(st)
        return State(st.attempted, (10,) if st.attempted[0] == 0 else (10, 11, 12), st.accepted), {}


class Model:
    def predict(self, obs):
        # A deliberately wrong value head must have no effect on terminal scores.
        return np.array([4., 3., 2., 1.]), 1000000.


class ReturnTests(unittest.TestCase):
    def test_delayed_gain_and_finish_override_immediate_gain_and_value_head(self):
        env = Toy()
        with patch.object(R.S, "shortlist", return_value=[0, 1]):
            action, _, ids, values, report = R.search(env, State(), Model())
        self.assertEqual(action, 1)
        np.testing.assert_array_equal(values, [1, 3])
        self.assertEqual([s.attempted for s in env.finished], [(0, 1, 2), (1, 0, 2)])
        self.assertEqual(report["visits"], [1, 1])
        np.testing.assert_array_equal(R.centered(ids, values, 0), [0, 2])

    def test_incumbent_wins_a_true_terminal_tie(self):
        env = Toy()
        env.finish = lambda st: (State(st.attempted, (10,), st.accepted), {})
        with patch.object(R.S, "shortlist", return_value=[1, 0]):
            self.assertEqual(R.search(env, State(), Model())[0], 0)

    def test_missing_incumbent_is_rejected_before_any_rollout(self):
        env = Toy()
        with patch.object(R.S, "shortlist", return_value=[1, 2]), self.assertRaises(ValueError):
            R.search(env, State(), Model())
        self.assertEqual(env.finished, [])
        with self.assertRaises(ValueError):
            R.centered(np.array([1, 2]), np.array([3., 4.]), 0)

    def test_development_sum_cannot_hide_a_cell_regression(self):
        rows = [dict(cell=c, arm=a, routed=10, valid=True, final_read={"legalized": 0},
                     attempts=[0], budget=1) for c in Driver.R.CELLS
                for a in (*Driver.ARMS, "H", "T4", "PF-G")]
        for row in rows:
            if row["arm"] == "terminal" and row["cell"] in Driver.R.DEV:
                row["routed"] = 14 if row["cell"] == Driver.R.DEV[0] else 9
        result = Driver.gate(rows)
        self.assertTrue(result["checks"]["improvement"])
        self.assertFalse(result["checks"]["nonregression"])
        self.assertFalse(result["mechanism_pass"])

    def test_recovery_requires_identical_observation_and_targets(self):
        obs = dict(x=np.zeros((2, 30), np.float32), run=np.array([0, 1], np.int64),
                   adj=np.eye(2, dtype=np.float32), mask=np.ones(2, bool))
        env = SimpleNamespace(cell="x", observation=lambda st: obs)
        model = SimpleNamespace(predict=lambda ob: (np.array([1., 0.]), 0.))
        rec = dict(cell="x", prefix=[], start_routed=0, incumbent_return=2.,
                   short=dict(incumbent=0, actions=[0, 1], targets=[2., 3.]),
                   terminal=dict(incumbent=0, actions=[0, 1], targets=[2., 3.]))
        sample = {k: obs[k].copy() for k in ("x", "run", "adj")}
        sample.update(ids=np.array([0, 1]), incumbent=np.array(0),
                      target=np.array([0., 1.], np.float32), **{"return": np.array(2.)})
        source = ROOT / "build/fake/label.x.00.json"
        with patch.object(Driver, "read", return_value=rec), \
             patch.object(Driver.np, "load", side_effect=lambda *a, **kw: nullcontext(sample)), \
             patch.object(Driver.S, "shortlist", return_value=[0, 1]), \
             patch.object(Driver.R, "sha", return_value="fake"):
            restored, files = Driver.restore_label(source, env, State(), model)
            self.assertEqual(set(files), {"short", "terminal"})
            sample["x"][0, 0] = 1
            with self.assertRaisesRegex(RuntimeError, "observation changed"):
                Driver.restore_label(source, env, State(), model)
            sample["x"][0, 0] = 0
            sample["target"][1] = 9
            with self.assertRaisesRegex(RuntimeError, "target changed"):
                Driver.restore_label(source, env, State(), model)


if __name__ == "__main__":
    unittest.main()
