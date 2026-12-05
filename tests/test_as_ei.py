"""M-2 driver tests (docs/orders/m2-agent-order.md): the stopping and selection rule, which cells the driver trains on, and one small
run of the whole loop (prep, teach, train, evaluate, select, resume) on two fit cells and two validation cells.
  python tests/test_as_ei.py
`scripts/as2_ablate.py` runs this file against mutated copies of scripts/as_ei.py (AS2_SCRIPTS names the directory)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import frozen

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("AS2_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(os.environ.get("AS2_RL") or os.path.join(REPO, "rl")))
import numpy as np  # noqa: E402
import as_ei  # noqa: E402

PY = sys.executable


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rows(*pairs):
    return [{"val100": a, "val25": b} for a, b in pairs]


class Rule(unittest.TestCase):
    def test_a_round_improves_only_by_more_than_the_gain(self):
        h = rows((10.0, 0), (10.5, 0))
        self.assertEqual(as_ei.decide(h, 1, 0.5), (1, True))             # exactly the gain is no improvement
        self.assertEqual(as_ei.decide(h, 1, 0.4), (1, False))

    def test_the_run_stops_after_patience_rounds_without_an_improvement(self):
        self.assertEqual(as_ei.decide(rows((10, 0), (10.05, 0)), 2, 0.1), (1, False))
        self.assertEqual(as_ei.decide(rows((10, 0), (10.05, 0), (10.04, 0)), 2, 0.1), (1, True))
        self.assertEqual(as_ei.decide(rows((10, 0), (10.5, 0), (10.55, 0), (10.6, 0)), 2, 0.2), (3, True))   # the reference stays at 10.5
        self.assertEqual(as_ei.decide(rows((10, 0), (11, 0), (12, 0), (13, 0)), 2, 0.1), (3, False))
        self.assertEqual(as_ei.decide(rows((10, 0)), 2, 0.1), (0, False))

    def test_the_selected_round_has_the_best_100_run_mean_then_the_25_run_mean_then_the_earlier_round(self):
        self.assertEqual(as_ei.decide(rows((10, 5), (12, 1), (11, 9)), 9, 0.1)[0], 1)
        self.assertEqual(as_ei.decide(rows((12, 1), (12, 3), (12, 2)), 9, 0.1)[0], 1)
        self.assertEqual(as_ei.decide(rows((12, 3), (12, 3), (11, 9)), 9, 0.1)[0], 0)


class Cells(unittest.TestCase):
    def test_the_driver_trains_on_the_fit_cells_only(self):
        fit = as_ei.fit_cells()
        self.assertEqual(len(fit), 45)
        self.assertEqual(sorted({(c["split"], c["runs"]) for c in fit}), [("fit", 25), ("fit", 100)])
        self.assertEqual(sum(c["runs"] == 25 for c in fit), 30)
        val = as_ei.val_cells()
        self.assertEqual((len(val), {c["split"] for c in val}), (20, {"val"}))
        self.assertFalse({c["name"] for c in fit} & {c["name"] for c in val})

    def test_games_per_cell_follow_the_scale(self):
        self.assertEqual((as_ei.games_for(25, 8, 4), as_ei.games_for(100, 8, 4)), (8, 4))

    def test_a_cell_that_is_not_a_fit_cell_is_refused(self):
        val = as_ei.val_cells()[0]["name"]
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([PY, "-W", "ignore", os.path.join(SCRIPTS, "as_ei.py"), "run", "--arm", "E", "--out", os.path.join(d, "o"), "--cells", val],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("fit cell", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "o", "r0")))


class Loop(unittest.TestCase):
    VAL = [c["name"] for c in as_ei.val_cells() if c["runs"] == 25][:1] + [c["name"] for c in as_ei.val_cells() if c["runs"] == 100][:1]

    def run_loop(self, out, rounds, patience=9, min_gain=0.1, extra=()):
        val = self.VAL
        cmd = [PY, "-W", "ignore", os.path.join(SCRIPTS, "as_ei.py"), "run", "--arm", "EB", "--out", out, "--rounds", str(rounds), "--patience", str(patience),
               "--min-gain", str(min_gain), "--root", os.path.join(REPO, "build", "as1"), "--workers", "2", "--games25", "1", "--games100", "2",
               "--sims", "4", "--eval-sims", "3", "--epochs0", "3", "--epochs", "2", "--cells", "f1-n25-s0,f1-n100-s0", "--val-names", ",".join(val)] + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=REPO, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
        return r.stdout

    @frozen.needs("as1")
    def test_two_rounds_chain_the_weights_select_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "arm")
            self.run_loop(out, 2, extra=["--aggregate", "--anchor", "--sharpen", "2", "--value-target", "mix"])
            run = jload(os.path.join(out, "run.json"))
            self.assertEqual([r["round"] for r in run["rounds"]], [0, 1])
            self.assertEqual(run["rounds"][0]["model"] != run["rounds"][1]["model"], True)
            for r in range(2):
                self.assertTrue(jload(os.path.join(out, "r%d" % r, "samples", "f1-n25-s0.json"))["anchor"])
            n_rows = [sum(len(np.load(os.path.join(out, "r%d" % r, "samples", c + ".npz"))["z"]) for c in ("f1-n25-s0", "f1-n100-s0")) for r in range(2)]
            self.assertEqual(jload(os.path.join(out, "r0", "w.train.json"))["samples"], n_rows[0])
            self.assertEqual(jload(os.path.join(out, "r1", "w.train.json"))["samples"], n_rows[0] + n_rows[1])         # --aggregate: every round so far
            t0 = jload(os.path.join(out, "r0", "samples", "f1-n25-s0.json"))
            t1 = jload(os.path.join(out, "r1", "samples", "f1-n25-s0.json"))
            self.assertEqual((t0["weights"], t0["lam"], t0["seed"], t0["sims"], len(t0["games"])), (None, 0.0, 0, 4, 1))
            self.assertEqual(len(jload(os.path.join(out, "r0", "samples", "f1-n100-s0.json"))["games"]), 2)
            self.assertEqual((os.path.normpath(t1["weights"]), t1["lam"], t1["seed"]), (os.path.normpath(os.path.join(out, "r0", "w.json")), 0.5, 1))
            tr0, tr1 = jload(os.path.join(out, "r0", "w.train.json")), jload(os.path.join(out, "r1", "w.train.json"))
            self.assertEqual((tr0["epochs"], tr0["init"], tr0["arm"]), (3, None, "EB"))
            for tr in (tr0, tr1):
                self.assertEqual((tr["sharpen"], tr["value_target"]), (2.0, "mix"))                          # the driver passes both options on
            self.assertEqual((tr1["epochs"], os.path.normpath(tr1["init"]), tr1["seed"]), (2, os.path.normpath(os.path.join(out, "r0", "w.json")), 1))
            for r in range(2):
                self.assertEqual(jload(os.path.join(out, "r%d" % r, "val.json"))["model"], run["rounds"][r]["model"])
                self.assertEqual(jload(os.path.join(out, "r%d" % r, "val.json"))["sims"], 3)
                self.assertEqual(sorted(c["cell"] for c in jload(os.path.join(out, "r%d" % r, "val.json"))["cells"]), sorted(self.VAL))
            sel = run["selected_round"]
            self.assertEqual(run["selected_model"], run["rounds"][sel]["model"])
            sys.path.insert(0, os.path.join(REPO, "rl"))
            import as_env
            self.assertEqual(as_env.model_id(os.path.join(out, "selected.json")), run["selected_model"])
            before = run["selected_model"]
            self.run_loop(out, 2)                                              # resumes: nothing is recomputed, the answer is the same
            self.assertEqual(jload(os.path.join(out, "run.json"))["selected_model"], before)
            self.assertTrue(all("teach_s" not in r for r in jload(os.path.join(out, "run.json"))["rounds"]))

    @frozen.needs("as1")
    def test_the_run_stops_when_the_rule_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "arm")
            self.run_loop(out, 4, patience=1, min_gain=1000.0)
            run = jload(os.path.join(out, "run.json"))
            self.assertEqual([r["round"] for r in run["rounds"]], [0, 1])
            self.assertEqual(run["selected_round"], as_ei.decide(run["rounds"], 1, 1000.0)[0])
            n1 = sum(len(np.load(os.path.join(out, "r1", "samples", c + ".npz"))["z"]) for c in ("f1-n25-s0", "f1-n100-s0"))
            self.assertEqual(jload(os.path.join(out, "r1", "w.train.json"))["samples"], n1)                  # without --aggregate: that round only
            self.assertFalse(jload(os.path.join(out, "r1", "samples", "f1-n25-s0.json"))["anchor"])
            tr = jload(os.path.join(out, "r1", "w.train.json"))
            self.assertEqual((tr["sharpen"], tr["value_target"]), (1.0, "q"))                                  # the defaults


if __name__ == "__main__":
    unittest.main(verbosity=1)
