"""M-3c tests (docs/orders/m3c-learning-order.md sections 4.4 and 4.5, D4): the torch side of the scorers, rl/ls2_train.py, against the numpy side,
rl/ls2_model.py and rl/ls2_eval.py. The trainer runs in a subprocess: numpy's BLAS and the pip build of torch do not live in one process
(docs/rl-order.md 14.5). Skipped when torch is not installed.
  python tests/test_ls2_torch.py
`scripts/m3c_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
import math
import os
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
import numpy as np  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402

TRAIN = os.path.join(RL, "ls2_train.py")


def have_torch():
    r = subprocess.run([sys.executable, "-c", "import torch"], capture_output=True)
    return r.returncode == 0


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-W", "ignore", TRAIN] + list(args), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=900)


def synthetic(path, seed, name, S=40, n=30, G=16, k=6, mode="hand", exclude=0.03):
    """A group file (rl/ls2_eval.py) with a rule the models can learn. mode `hand`: the exact gain is 1 when the first profile count p0 is >= 3
    (the coverage count is noise); `x`: 1 when the neighbourhood's runs have a high mean in node input column 3 (hand features are noise);
    `noise`: a coin."""
    rng = np.random.default_rng(seed)
    Xagg = rng.random((S, n, M2.IN_DIM))
    idx = np.stack([np.stack([rng.choice(n, k, replace=False) for _ in range(G)]) for _ in range(S)]).astype(np.int16)
    hand = np.zeros((S, G, 9), dtype=np.float32)
    hand[:, :, 0] = rng.integers(0, 8, (S, G))
    hand[:, :, 1] = rng.integers(0, 6, (S, G))
    hand[:, :, 2] = rng.integers(0, 6, (S, G))
    hand[:, :, 3] = rng.integers(0, 9, (S, G))
    hand[:, :, 4] = rng.integers(0, k + 1, (S, G))
    hand[:, :, 5:9] = rng.integers(0, 4, (S, G, 4))
    if mode == "hand":
        gain = (hand[:, :, 5] >= 3).astype(np.int16)
    elif mode == "x":
        sc = np.stack([[Xagg[s, idx[s, g].astype(np.int64), 3].mean() for g in range(G)] for s in range(S)])
        gain = (sc > np.quantile(sc, 0.7)).astype(np.int16)
    else:
        gain = (rng.random((S, G)) < 0.3).astype(np.int16)
    gain[rng.random((S, G)) < exclude] = -1
    arrays = {"seed": np.array([21 + (s % 2) for s in range(S)], dtype=np.int16), "t": np.array([4 * (s + 1) for s in range(S)], dtype=np.int16),
              "w": np.array([4.0 if s % 2 == 0 else 20.0 for s in range(S)], dtype=np.float32), "routed": np.full(S, n // 2, dtype=np.int16),
              "Xagg": Xagg, "idx": idx, "hand": hand, "gain": gain}
    EV.save(path, arrays, {"root": "build/syn", "cell": name, "k": k, "group": G})
    return arrays


def synthetic_cells(tmp, count, seed0, **kw):
    paths = []
    for i in range(count):
        p = os.path.join(tmp, "syn.c%d.npz" % i)
        synthetic(p, seed0 + i, "c%d" % i, **kw)
        paths.append(p)
    return paths


def l2_tensors(d, seed, scale=0.4):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(s) * scale).astype(np.float32) for k, s in M2.l2_shapes(d).items()}


def h2_tensors(seed):
    rng = np.random.default_rng(seed)
    return {"mean": rng.uniform(0, 3, 9).astype(np.float32), "std": rng.uniform(0.5, 2, 9).astype(np.float32),
            "w": rng.standard_normal(9).astype(np.float32)}


@unittest.skipUnless(have_torch(), "torch is not installed")
class Parity(unittest.TestCase):
    def selftest(self, tmp, weights, arrays):
        i, o = os.path.join(tmp, "i.npz"), os.path.join(tmp, "o.npz")
        np.savez(i, **arrays)
        r = run("selftest", "--inp", i, "--weights", weights, "--out", o)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        with np.load(o) as z:
            return {k: z[k] for k in z.files}

    def test_the_torch_forward_is_the_numpy_forward_for_l2(self):
        for d, cp in ((16, 1), (32, 0), (16, 0)):
            a = synthetic_arrays(100 + d + cp, S=5, G=7)
            with tempfile.TemporaryDirectory() as tmp:
                w = os.path.join(tmp, "w.json")
                M2.save_l2(w, l2_tensors(d, d + cp), d, cp)
                out = self.selftest(tmp, w, a)
                model = M2.L2Model.load(w)
                ref = np.stack([model.score_group(a["Xagg"][s], a["idx"][s].astype(np.int64), a["hand"][s].astype(np.float64)) for s in range(5)])
                self.assertTrue(np.allclose(out["logit64"], ref, rtol=1e-9, atol=1e-9), (d, cp))
                self.assertLess(float(np.abs(out["logit32"] - ref).max()) / max(1.0, float(np.abs(ref).max())), 1e-4)

    def test_cp_zero_removes_the_profile_from_the_logit_and_cp_one_does_not(self):
        a = synthetic_arrays(131, S=3, G=6)
        b = {k: v.copy() for k, v in a.items()}
        b["hand"][:, :, 5:9] = (b["hand"][:, :, 5:9] + 2) % 4
        with tempfile.TemporaryDirectory() as tmp:
            for cp, same in ((0, True), (1, False)):
                w = os.path.join(tmp, "w%d.json" % cp)
                M2.save_l2(w, l2_tensors(16, 5), 16, cp)
                x, y = self.selftest(tmp, w, a), self.selftest(tmp, w, b)
                self.assertEqual(bool(np.allclose(x["logit64"], y["logit64"], atol=1e-12)), same, cp)

    def test_the_torch_forward_is_the_numpy_forward_for_h2(self):
        a = synthetic_arrays(141, S=5, G=7)
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "w.json")
            M2.save_h2(w, h2_tensors(3))
            out = self.selftest(tmp, w, a)
            model = M2.H2Model.load(w)
            ref = np.stack([model.score_group(a["hand"][s].astype(np.float64)) for s in range(5)])
            self.assertTrue(np.allclose(out["logit64"], ref, rtol=1e-9, atol=1e-9))
            self.assertLess(float(np.abs(out["logit32"] - ref).max()) / max(1.0, float(np.abs(ref).max())), 1e-4)

    def test_the_losses_the_top_one_and_the_proxy_gain_are_their_definitions(self):
        rng = np.random.default_rng(7)
        S, G = 9, 8
        lg = np.round(rng.standard_normal((S, G)) * 1.5, 1)                   # one decimal: ties exist
        gain = rng.integers(0, 3, (S, G)) * (rng.random((S, G)) < 0.4)
        gain[rng.random((S, G)) < 0.15] = -1
        gain[0] = 0                                                           # a state without a positive
        gain[1] = -1                                                          # a state without a valid neighbourhood
        gain[2, :4] = [2, 0, -1, 1]
        lg[2, :4] = [1.0, 1.0, 1.0, 1.0]                                      # a tie among the valid ones
        lg[2, 4:] = -5.0
        w = np.array([4, 20, 4, 4, 20, 4, 20, 4, 4], dtype=np.float32)
        a = synthetic_arrays(150, S=S, G=G)
        a.update({"lg": lg, "gain": gain.astype(np.int16), "w": w})
        with tempfile.TemporaryDirectory() as tmp:
            wf = os.path.join(tmp, "w.json")
            M2.save_h2(wf, h2_tensors(1))
            out = self.selftest(tmp, wf, a)
        valid = gain >= 0
        rows = []
        for s in range(S):
            P = [i for i in range(G) if gain[s, i] > 0]
            if P:
                num = sum(math.exp(lg[s, i]) for i in P)
                den = sum(math.exp(lg[s, i]) for i in range(G) if valid[s, i])
                rows.append(-math.log(num / den))
        self.assertAlmostEqual(float(out["group_loss"][0]), sum(rows) / len(rows), places=10)
        pw = 1.5
        terms = []
        for s in range(S):
            for i in range(G):
                if valid[s, i]:
                    y = 1.0 if gain[s, i] > 0 else 0.0
                    p = 1 / (1 + math.exp(-lg[s, i]))
                    terms.append(-(pw * y * math.log(p) + (1 - y) * math.log(1 - p)))
        self.assertAlmostEqual(float(out["point_loss"][0]), sum(terms) / len(terms), places=10)
        self.assertAlmostEqual(float(out["pos_weight"][0]), math.sqrt(int((gain == 0).sum()) / int((gain > 0).sum())), places=6)
        vals = [EV.top1(gain[s], lg[s]) for s in range(S)]
        self.assertEqual(out["top1_ok"].tolist(), [v is not None for v in vals])
        for s in range(S):
            if vals[s] is not None:
                self.assertAlmostEqual(float(out["top1"][s]), vals[s], places=12, msg=s)
        self.assertAlmostEqual(float(out["pg"][0]), EV.weighted(vals, w), places=12)
        self.assertAlmostEqual(vals[2], 1.0, places=12)                       # (2 + 0 + 1) / 3 over the valid tie, the excluded one left out
        # a batch without any positive: the loss is a number, zero
        a["gain"] = np.where(gain > 0, 0, gain).astype(np.int16)
        with tempfile.TemporaryDirectory() as tmp:
            wf = os.path.join(tmp, "w.json")
            M2.save_h2(wf, h2_tensors(1))
            out = self.selftest(tmp, wf, a)
        self.assertEqual(float(out["group_loss"][0]), 0.0)


def synthetic_arrays(seed, S, G, k=6, n=30):
    rng = np.random.default_rng(seed)
    hand = np.zeros((S, G, 9), dtype=np.float32)
    hand[:, :, 0] = rng.integers(0, 8, (S, G))
    hand[:, :, 1:4] = rng.integers(0, 6, (S, G, 3))
    hand[:, :, 4] = rng.integers(0, k + 1, (S, G))
    hand[:, :, 5:9] = rng.integers(0, 4, (S, G, 4))
    idx = np.stack([np.stack([rng.choice(n, k, replace=False) for _ in range(G)]) for _ in range(S)]).astype(np.int16)
    return {"Xagg": rng.random((S, n, M2.IN_DIM)), "idx": idx, "hand": hand, "lg": rng.standard_normal((S, G)),
            "gain": rng.integers(0, 2, (S, G)).astype(np.int16), "w": np.full(S, 4.0, dtype=np.float32)}


def cv_run(tmp, paths, configs, epochs, tag="cv"):
    out, d = os.path.join(tmp, tag + ".json"), os.path.join(tmp, tag)
    r = run("cv", "--data", *paths, "--out", out, "--dir", d, "--configs", configs, "--epochs", str(epochs), "--device", "cpu")
    if r.returncode != 0:
        raise AssertionError(r.stderr[-1200:] + r.stdout[-600:])
    with open(out, encoding="utf-8") as f:
        return json.load(f), d


def load_npz(path):
    """The arrays of an npz file with the handle closed (Windows cannot delete an open file)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def last(xs, n=5):
    return float(np.mean(xs[-n:]))


@unittest.skipUnless(have_torch(), "torch is not installed")
class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.tmp.name
        cls.hand_dir = os.path.join(t, "hand")
        os.makedirs(cls.hand_dir)
        cls.hand_paths = synthetic_cells(cls.hand_dir, 6, 200, mode="hand")
        cls.hand_cv, cls.hand_cvdir = cv_run(t, cls.hand_paths, "H,L16c0,L16c1", 30, "hand")
        cls.x_dir = os.path.join(t, "x")
        os.makedirs(cls.x_dir)
        cls.x_paths = synthetic_cells(cls.x_dir, 6, 300, mode="x", S=48)
        cls.x_cv, cls.x_cvdir = cv_run(t, cls.x_paths, "H,L16c0", 40, "x")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def gap(self, cv, cfg, n=5):
        """(mean over cells of the last-n-epoch PG of cfg minus random) / (oracle minus random)."""
        cells = cv["cells"]
        rnd = np.mean([cv["reference"][c]["random"] for c in cells])
        orc = np.mean([cv["reference"][c]["oracle"] for c in cells])
        mine = np.mean([last(cv["configs"][cfg]["pg"][c], n) for c in cells])
        return float((mine - rnd) / (orc - rnd))

    def test_the_table_has_the_cells_the_folds_and_one_value_per_epoch(self):
        cv = self.hand_cv
        self.assertEqual(cv["cells"], ["syn.c%d" % i for i in range(6)])
        self.assertEqual(cv["folds"], [[0, 3], [1, 4], [2, 5]])
        self.assertEqual(sorted(cv["configs"]), ["H", "L16c0", "L16c1"])
        self.assertEqual((cv["epochs"], cv["seed"], cv["lr"], cv["wd"], cv["batch"]), (30, 20261021, 1e-3, 1e-4, 8))
        for cfg in cv["configs"]:
            self.assertEqual(sorted(cv["configs"][cfg]["pg"]), sorted(cv["cells"]))
            self.assertEqual(cv["configs"][cfg]["loss"], "group")
            for j, held in enumerate(cv["folds"]):                 # the held-out cells are not in the training set, the other ten are
                self.assertEqual(cv["configs"][cfg]["trained_on"][j], [c for i, c in enumerate(cv["cells"]) if i not in held])
            for c in cv["cells"]:
                self.assertEqual(len(cv["configs"][cfg]["pg"][c]), 30)
        for cfg, d in (("H", None), ("L16c0", 16), ("L16c1", 16)):
            for j in range(3):
                z = load_npz(os.path.join(self.hand_cvdir, "%s.f%d.npz" % (cfg, j)))
                self.assertEqual(sorted(z), sorted(["mean", "std", "w"] if d is None else M2.l2_shapes(d)))
                for k in z:
                    self.assertEqual(z[k].shape[0], 30, (cfg, j, k))
                    self.assertEqual(str(z[k].dtype), "float32")

    def test_the_references_are_the_numpy_ones(self):
        for i, p in enumerate(self.hand_paths):
            data, _ = EV.load(p)
            ref = self.hand_cv["reference"]["syn.c%d" % i]
            self.assertAlmostEqual(ref["random"], EV.cell_pg_random(data), places=5)
            self.assertAlmostEqual(ref["cover"], EV.cell_pg(data, EV.scores_cov(data)), places=5)
            self.assertAlmostEqual(ref["oracle"], EV.cell_pg_oracle(data), places=5)

    def test_a_rule_in_the_profile_is_learned_by_h2_and_by_l2_with_the_profile_only(self):
        cv = self.hand_cv
        self.assertGreater(self.gap(cv, "H"), 0.8)
        self.assertGreater(self.gap(cv, "L16c1"), 0.6)
        self.assertLess(self.gap(cv, "L16c0"), 0.35)               # cp = 0 cannot see p0 (and the node inputs are noise here)
        cover = np.mean([cv["reference"][c]["cover"] for c in cv["cells"]])
        rnd = np.mean([cv["reference"][c]["random"] for c in cv["cells"]])
        orc = np.mean([cv["reference"][c]["oracle"] for c in cv["cells"]])
        self.assertLess((cover - rnd) / (orc - rnd), 0.2)          # the coverage count is noise in this file

    def test_a_rule_in_the_node_inputs_is_learned_through_the_neighbourhood_pooling(self):
        cv = self.x_cv
        self.assertGreater(self.gap(cv, "L16c0", n=8), 0.35)
        self.assertLess(self.gap(cv, "H"), 0.25)                   # the hand features are noise here

    def test_the_saved_epoch_weights_give_the_reported_value_in_numpy_float64(self):
        cv = self.hand_cv
        for cfg, cp in (("H", None), ("L16c1", 1)):
            for j, held in enumerate(cv["folds"]):
                z = load_npz(os.path.join(self.hand_cvdir, "%s.f%d.npz" % (cfg, j)))
                for e in (0, 12, 29):
                    t = {k: z[k][e].astype(np.float64) for k in z}
                    model = M2.H2Model(t) if cfg == "H" else M2.L2Model(t, 16, cp)
                    for i in held:
                        data, _ = EV.load(self.hand_paths[i])
                        sc = EV.scores_h2(model, data) if cfg == "H" else EV.scores_l2(model, data)
                        self.assertAlmostEqual(EV.cell_pg(data, sc), cv["configs"][cfg]["pg"]["syn.c%d" % i][e], delta=2e-3, msg=(cfg, j, i, e))

    def test_a_cell_is_never_in_its_own_training_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 4, 400, mode="noise", S=6, G=8, exclude=0.0)
            cv, _ = cv_run(tmp, paths, "L32c1", 150, "leak")
            out = os.path.join(tmp, "final.json")
            r = run("final", "--data", *paths, "--config", "L32c1", "--epochs", "150", "--out", out, "--log", os.path.join(tmp, "f.log.json"),
                    "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(os.path.join(tmp, "f.log.json"), encoding="utf-8") as f:
                train_pg = json.load(f)["train_pg"]
        rnd = np.mean([cv["reference"][c]["random"] for c in cv["cells"]])
        orc = np.mean([cv["reference"][c]["oracle"] for c in cv["cells"]])
        held = np.mean([last(cv["configs"]["L32c1"]["pg"][c], 5) for c in cv["cells"]])
        fit = np.mean(list(train_pg.values()))
        self.assertGreater((fit - rnd) / (orc - rnd), 0.5)           # a net memorises 24 coin-flip groups ...
        self.assertLess((held - rnd) / (orc - rnd), 0.35)             # ... and the cell it did not see stays near chance

    def test_without_a_rule_nothing_beats_chance_on_the_held_out_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 6, 500, mode="noise")
            cv, _ = cv_run(tmp, paths, "H,L16c1", 20, "noise")
        for cfg in ("H", "L16c1"):
            self.assertLess(self.gap(cv, cfg, n=10), 0.2, cfg)

    def test_training_is_a_function_of_the_seed_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 4, 600, mode="hand", S=16)
            a, da = cv_run(tmp, paths, "H,L16c1", 4, "a")
            b, db = cv_run(tmp, paths, "H,L16c1", 4, "b")
            self.assertEqual(a["configs"], b["configs"])
            for cfg in ("H", "L16c1"):
                for j in range(2):
                    za, zb = load_npz(os.path.join(da, "%s.f%d.npz" % (cfg, j))), load_npz(os.path.join(db, "%s.f%d.npz" % (cfg, j)))
                    for k in za:
                        self.assertTrue(np.array_equal(za[k], zb[k]), (cfg, j, k))
            out = os.path.join(tmp, "cv.s.json")
            r = run("cv", "--data", *paths, "--out", out, "--dir", os.path.join(tmp, "s"), "--configs", "L16c1", "--epochs", "4", "--seed", "7",
                    "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out, encoding="utf-8") as f:
                self.assertNotEqual(json.load(f)["configs"]["L16c1"], a["configs"]["L16c1"])

    def test_a_final_file_loads_in_numpy_has_its_id_and_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 3, 700, mode="hand")
            for cfg, loader in (("L16c1", M2.load_l2_weights), ("H", M2.load_h2_weights)):
                w, lg = os.path.join(tmp, cfg + ".json"), os.path.join(tmp, cfg + ".log.json")
                r = run("final", "--data", *paths, "--config", cfg, "--epochs", "30", "--out", w, "--log", lg, "--device", "cpu")
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                loader(w)
                with open(lg, encoding="utf-8") as f:
                    info = json.load(f)
                self.assertEqual(info["model"], M2.file_id(w))
                self.assertEqual((info["config"], info["epochs"], info["cells"]), (cfg, 30, ["syn.c0", "syn.c1", "syn.c2"]))
                self.assertEqual((info["loss"], info["trained_on"]), ("group", ["syn.c0", "syn.c1", "syn.c2"]))   # the final model sees every cell
                self.assertEqual(M2.file_id(w).split("-")[0], "h2" if cfg == "H" else "ls2")
                self.assertGreater(np.mean(list(info["train_pg"].values())), 0.8 if cfg == "H" else 0.6)
                r2 = run("final", "--data", *paths, "--config", cfg, "--epochs", "1", "--out", w, "--device", "cpu")
                self.assertNotEqual(r2.returncode, 0)                  # nothing is overwritten
            self.assertEqual(M2.load_l2_weights(os.path.join(tmp, "L16c1.json"))[1:], (16, 1))

    def test_the_standardisation_of_h2_is_the_mean_and_deviation_of_the_valid_training_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 2, 800, mode="hand", S=2, G=4, exclude=0.2)
            rows = []
            for p in paths:
                data, _ = EV.load(p)
                rows.append(data["hand"][data["gain"] >= 0].astype(np.float64))
            rows = np.concatenate(rows)
            self.assertLess(len(rows), 16)                              # excluded rows exist, so a mean over all of them would differ
            w = os.path.join(tmp, "h.json")
            r = run("final", "--data", *paths, "--config", "H", "--epochs", "1", "--out", w, "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            t = M2.load_h2_weights(w)
            self.assertTrue(np.allclose(t["mean"], rows.mean(0), rtol=1e-5, atol=1e-6))
            self.assertTrue(np.allclose(t["std"], np.maximum(rows.std(0, ddof=1), 1e-6), rtol=1e-5, atol=1e-6))

    def test_the_bce_comparison_config_trains_with_the_pointwise_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 3, 900, mode="hand")
            w, lg = os.path.join(tmp, "b.json"), os.path.join(tmp, "b.log.json")
            r = run("final", "--data", *paths, "--config", "B16c1", "--epochs", "30", "--out", w, "--log", lg, "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            self.assertEqual(M2.load_l2_weights(w)[1:], (16, 1))       # the same file format as the group-loss net
            with open(lg, encoding="utf-8") as f:
                info = json.load(f)
            self.assertEqual(info["loss"], "point")
            self.assertGreater(np.mean(list(info["train_pg"].values())), 0.5)

    def test_a_config_name_that_is_not_in_the_grid_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 4, 1000, mode="hand", S=4)
            for bad in ("L16c2", "L16", "X16c1", "H16c0"):
                r = run("cv", "--data", *paths, "--out", os.path.join(tmp, bad + ".json"), "--dir", os.path.join(tmp, bad), "--configs", bad,
                        "--epochs", "1", "--device", "cpu")
                self.assertNotEqual(r.returncode, 0, bad)

    def test_an_odd_number_of_cells_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = synthetic_cells(tmp, 5, 1100, mode="hand", S=4)
            r = run("cv", "--data", *paths, "--out", os.path.join(tmp, "o.json"), "--dir", os.path.join(tmp, "o"), "--configs", "H", "--epochs",
                    "1", "--device", "cpu")
            self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
