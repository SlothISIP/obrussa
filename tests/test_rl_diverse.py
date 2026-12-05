"""RM: diverse proposals, common random numbers, averaged targets and the seed-mean gate."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import numpy as np
import gen_env as E
import gen_return as T
import gen_div as V
import rl_diverse as D
import rl_generation as R
import test_gen_return as TG


def toy():
    #         0    1    2    3    4    5    6    7    8    9
    q = np.array([.9, .95, .95, .2, .8, .1, .7, .3, .6, .99], np.float32)
    h = np.array([0., 0., 0., 5., 0., 9., 0., 0., 0., 0.], np.float32)
    kinds = np.array([E.A.Z, E.A.Z, E.A.Z | E.A.W, E.A.P, E.A.W, E.A.P, E.A.Z, 0, E.A.P, E.A.Z])
    run_of = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    mask = np.ones(10, bool)
    mask[9] = False  # the global argmax is not live
    return {"mask": mask}, q, h, kinds, run_of


class ProposalTests(unittest.TestCase):
    def test_order_kinds_runs_width_and_ties(self):
        obs, q, h, kinds, run_of = toy()
        out, why = V.diverse(obs, q, h, kinds, run_of, width=7)
        # Ties break to the lower id, as E.select does; slot 9 is masked.
        self.assertEqual(out[0], E.select(obs, q))
        self.assertEqual(out[:3], [1, 2, 5])
        self.assertEqual(why[:3], ["inc", "q2", "h1"])
        # One best-q slot per kind not yet represented: B=7, W=4, Z(1 already), ZW(2 already), P: best q is 8.
        kind_part = [(c, w) for c, w in zip(out, why) if w.startswith("kind:")]
        self.assertEqual(kind_part, [(7, "kind:B"), (4, "kind:W"), (8, "kind:P")])
        # Then the best slot of each further run, by q: run 5 (slot 6).
        self.assertEqual([(c, w) for c, w in zip(out, why) if w == "run"], [(6, "run")])
        self.assertEqual(len(out), 7)
        self.assertEqual(len(set(out)), len(out))
        self.assertNotIn(9, out)
        out4, _ = V.diverse(obs, q, h, kinds, run_of, width=4)
        self.assertEqual(out4, out[:4])

    def test_runs_already_proposed_are_not_repeated(self):
        obs, q, h, kinds, run_of = toy()
        out, why = V.diverse(obs, q, h, kinds, run_of, width=10)
        runs = [int(run_of[c]) for c, w in zip(out, why) if w == "run"]
        earlier = {int(run_of[c]) for c, w in zip(out, why) if w != "run"}
        self.assertFalse(set(runs) & earlier)
        self.assertEqual(len(runs), len(set(runs)))
        self.assertIn(0, earlier)
        self.assertNotIn(0, runs)
        self.assertIn(3, out)  # run 2 is reached by the run stratum once width allows it


class NoiseTests(unittest.TestCase):
    def test_noise_is_shared_by_branches_and_depends_on_seed_and_step(self):
        a, b = V.noise(3, 7, 50), V.noise(3, 7, 50)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, V.noise(3, 8, 50)))
        self.assertFalse(np.array_equal(a, V.noise(4, 7, 50)))

    def test_choose(self):
        obs = {"mask": np.array([True, True, True, False])}
        q = np.array([.30, .29, .10, 9.], np.float32)
        self.assertEqual(V.choose(obs, q, 0), E.select(obs, q))
        seen = set()
        for seed in range(1, 40):
            g = V.noise(seed, 5, 4)
            want = int(np.argmax(np.where(obs["mask"], q / V.TEMPERATURE + g, -np.inf)))
            got = V.choose(obs, q, 5, seed)
            self.assertEqual(got, want)
            seen.add(got)
        # Temperature .05 lets noise flip the .01 gap but rarely the .2 gap.
        self.assertIn(0, seen)
        self.assertIn(1, seen)

    def test_complete_without_seed_is_the_rk_rollout(self):
        env = TG.Toy()
        for first in range(4):
            st = env.step(TG.State(), first)
            self.assertEqual(V.complete(env, st, TG.Model())[1:], T.complete(env, st, TG.Model())[1:])
            self.assertEqual(V.complete(env, st, TG.Model())[0], T.complete(env, st, TG.Model())[0])
        st = env.step(TG.State(), 0)
        self.assertEqual(V.complete(env, st, TG.Model(), seed=2), V.complete(env, st, TG.Model(), seed=2))

        class Close:
            def predict(self, obs):
                return np.array([1., .99, .98, .97]), 0.
        plain = V.complete(env, st, Close())[0].attempted
        self.assertEqual(plain, (0, 1, 2))
        moved = {V.complete(env, st, Close(), seed=s)[0].attempted for s in range(1, 21)}
        self.assertGreater(len(moved - {plain}), 0)


class SampleTests(unittest.TestCase):
    def test_targets_per_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "obs").mkdir()
            x = np.zeros((5, 30), np.float32)
            with open(out / "obs" / "c.00.npz", "xb") as f:
                np.savez_compressed(f, x=x, run=np.arange(5), adj=np.eye(5, dtype=np.float32))
            lab = dict(cell="c", index=0, D=[3, 1, 4], det={"3": 2, "1": 5, "4": 2},
                       pert={"3": [1, 2, 3, 3], "1": [2, 2, 2, 2], "4": [4, 4, 3, 5]})
            paths = D.samples(out, [lab])
            self.assertEqual(sorted(paths), ["D1", "D4", "U"])
            self.assertEqual({folder for *_, folder in D.ARMS}, set(paths))
            got = {arm: dict(np.load(paths[arm][0])) for arm in D.SAMPLE_ARMS}
            np.testing.assert_allclose(got["D4"]["target"], [0., -.25, 1.75])
            np.testing.assert_allclose(got["D1"]["target"], [0., 3., 0.])
            np.testing.assert_allclose(got["U"]["target"], [0., 0., 0.])
            for arm in got:
                self.assertEqual(got[arm]["ids"].tolist(), [3, 1, 4])
                self.assertEqual(int(got[arm]["incumbent"]), 3)
                self.assertEqual(float(got[arm]["return"]), 2.25)
            with self.assertRaises(FileExistsError):
                D.samples(out, [lab])


class GateTests(unittest.TestCase):
    FASTV = {"f4-n250-s9": 180, "f5-n250-s9": 164}

    def rows(self, d4=(185, 168), u=(182, 163), ei2=(182, 164), d4_low=None):
        names = (["EI2"] + [f"EI2-s{s}" for s in (2, 3, 4)] + [f"EI2~g{s}" for s in (1, 2, 3, 4)]
                 + [f"{a}-s{s}" for a in ("short", "D4", "D1", "U", "D4c") for s in (1, 2, 3, 4)])
        out = []
        for c in R.CELLS:
            for n in names:
                v = 170
                if c in R.DEV:
                    i = R.DEV.index(c)
                    v = {"D4": d4[i], "U": u[i]}.get(n.split("-s")[0], ei2[i])
                    if d4_low and n == "D4-s3":
                        v = d4_low[i]
                out.append(dict(cell=c, arm=n, routed=v, valid=True, final_read={"legalized": 0},
                                attempts=[1, 2], budget=3, start_ids=[0]))
        return out

    def gate(self, rows):
        fake = lambda c, a: {"routed": self.FASTV.get(c, 160)}
        with patch.object(D, "eval_record", side_effect=fake):
            return D.gate(rows)

    def test_pass(self):
        g = self.gate(self.rows())
        self.assertTrue(g["development_pass"], g["checks"])
        self.assertEqual(g["stats"]["EI2"]["members"], ["EI2", "EI2-s2", "EI2-s3", "EI2-s4"])

    def test_each_failure(self):
        self.assertFalse(self.gate(self.rows(ei2=(186, 166)))["checks"]["G1_dev_above_EI2_seeds"])
        self.assertTrue(self.gate(self.rows(ei2=(185, 166)))["checks"]["G1_dev_above_EI2_seeds"])
        self.assertFalse(self.gate(self.rows(u=(184, 168)))["checks"]["G2_dev_above_uniform"])
        g = self.gate(self.rows(d4=(190, 163), u=(170, 150), ei2=(170, 150)))
        self.assertFalse(g["checks"]["G3_dev_cells_and_sum_above_fast"])
        self.assertTrue(g["checks"]["G1_dev_above_EI2_seeds"])
        # One weak seed: mean still passes G1, but G4 does not.
        g = self.gate(self.rows(d4=(186, 169), d4_low=(181, 163)))
        self.assertTrue(g["checks"]["G1_dev_above_EI2_seeds"])
        self.assertFalse(g["checks"]["G4_every_D4_seed_dev_above_EI2_mean"])
        bad = self.rows()
        bad[0]["final_read"] = {"legalized": 1}
        self.assertFalse(self.gate(bad)["development_pass"])


class DiagnosisTests(unittest.TestCase):
    def test_paired_noise_and_sources(self):
        lab = dict(cell="c", t=0, budget_left=30, D=[1, 2, 3], why=["inc", "q2", "kind:P"], extra=[], rk6=None,
                   det={"1": 3, "2": 3, "3": 5},
                   pert={"1": [1, 3, 5, 7], "2": [1, 3, 5, 7], "3": [3, 5, 7, 9]})
        d = D.diagnose([lab])
        self.assertEqual(d["paired_diff_sd_mean"], 0.)
        self.assertGreater(d["unpaired_diff_sd_mean"], 3.)
        self.assertEqual(d["argmax_source"], {"kind:P": 1})
        self.assertEqual(d["strata"]["kind:P"]["mean"], 2.)
        self.assertEqual(d["strata"]["q2"]["mean"], 0.)
        self.assertEqual(d["det_and_mean_argmax_agree"], 1)
        self.assertEqual(d["states_best_beyond_2se"], 1)


DEPS = ROOT / ".deps/rl/python.exe"


class TrainTests(unittest.TestCase):
    """Runs in the training interpreter (conda-forge Torch). The base interpreter's pip Torch
    dies with OMP Error #15 next to conda-forge OpenMP, so the parent only spawns the child."""

    def write(self, folder, target):
        rng = np.random.default_rng(5)
        paths = []
        for i in range(3):
            x = rng.normal(size=(12, 30)).astype(np.float32)
            x[:, 3] = 1.
            x[:, 18] = 0.
            p = folder / f"s{i}.{target}.npz"
            np.savez_compressed(p, x=x, run=np.arange(12) % 4, adj=np.eye(4, dtype=np.float32),
                                ids=np.array([0, 5, 7]), target=np.array({"a": [0., 2., -1.], "b": [0., -3., 4.]}[target], np.float32),
                                incumbent=np.array(0), **{"return": np.array(1., np.float32)})
            paths.append(p)
        return paths

    def test_uniform_ignores_targets_and_seed_controls_order(self):
        if os.environ.get("RM_TRAIN_CHILD") != "1":
            if not DEPS.exists():
                self.skipTest("training interpreter .deps/rl is not installed")
            env = dict(os.environ, RM_TRAIN_CHILD="1", PYTHONDONTWRITEBYTECODE="1")
            env["PATH"] = os.pathsep.join([str(DEPS.parent), str(DEPS.parent / "Library/bin"), env["PATH"]])
            r = subprocess.run([str(DEPS), "-B", "-m", "unittest", "tests.test_rl_diverse.TrainTests"], cwd=ROOT,
                               env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            self.assertIn("OK", r.stderr)
            return
        import torch
        import gen_model as M
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.manual_seed(0)
            init = tmp / "init.json"
            net = M.torch_model(30)
            init.write_text(json.dumps({"format": M.FORMAT, "meta": {},
                                        "weights": {k: v.tolist() for k, v in net.state_dict().items()}}), encoding="utf-8")
            a, b = self.write(tmp, "a"), self.write(tmp, "b")
            w = {}
            for tag, paths, kind, seed in (("ua", a, "uniform", 1), ("ub", b, "uniform", 1), ("aa", a, "adv", 1),
                                           ("ab", b, "adv", 1), ("a2", a, "adv", 2), ("ad", a, "adv", None),
                                           ("ac", a, "adv", "c"), ("ae", a, "adv", "e")):
                out = tmp / f"{tag}.json"
                if seed is None:
                    M.train(paths, out, init, 2, kind)
                elif seed == "c":
                    M.train(paths, out, init, 2, kind, 1, .5)
                elif seed == "e":
                    M.train(paths, out, init, 2, kind, 1, .05)
                else:
                    M.train(paths, out, init, 2, kind, seed)
                w[tag] = json.loads(out.read_text(encoding="utf-8"))["weights"]
            self.assertEqual(w["ua"], w["ub"])
            self.assertNotEqual(w["aa"], w["ab"])
            self.assertNotEqual(w["aa"], w["a2"])
            self.assertEqual(w["aa"], w["ad"])
            self.assertEqual(w["aa"], w["ae"])
            self.assertNotEqual(w["aa"], w["ac"])


if __name__ == "__main__":
    unittest.main()
