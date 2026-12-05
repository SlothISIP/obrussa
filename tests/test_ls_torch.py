"""M-3b tests (docs/orders/m3b-ladder-order.md section 1.4, D5): the torch side of the scorer, rl/ls_train.py, against the numpy side,
rl/ls_model.py. The trainer runs in a subprocess: numpy's BLAS and the pip build of torch do not live in one process (docs/rl-order.md 14.5).
Skipped when torch is not installed.
  python tests/test_ls_torch.py
`scripts/m3b_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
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
sys.path.insert(0, os.path.join(REPO, "tests"))
import numpy as np  # noqa: E402
import ls_model as M  # noqa: E402
from test_ls_model import inst_state  # noqa: E402

TRAIN = os.path.join(RL, "ls_train.py")


def have_torch():
    r = subprocess.run([sys.executable, "-c", "import torch"], capture_output=True)
    return r.returncode == 0


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-W", "ignore", TRAIN] + list(args), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=600)


def synthetic(path, seed, n=800, k=6, signal=True, flip_head=False):
    """A dataset file of the shape scripts/m3b_run.py prep writes: the label is whether the mean of node input column 3 is high (and the
    first hand-made feature carries it too); flip_head inverts the label of the iterations before 10 s."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, k, M.in_dim(2))).astype(np.float32)
    covn = rng.random(n)
    frac = rng.random(n)
    hand = rng.random((n, 5))
    t = rng.random(n) * 50.0
    if signal:
        y = (X[:, :, 3].mean(1) > 0.5).astype(np.float64)
        hand[:, 0] = 0.5 * y + 0.5 * rng.random(n)
    else:
        y = (rng.random(n) < 0.4).astype(np.float64)
    if flip_head:
        y = np.where(t < 10.0, 1.0 - y, y)
    np.savez(path, X=X, covn=covn, frac=frac, hand=hand, y=y, t=t)


@unittest.skipUnless(have_torch(), "torch is not installed")
class Torch(unittest.TestCase):
    def test_the_auc_is_the_pair_count_with_ties_halved(self):
        code = ("import sys; sys.path.insert(0, %r); import numpy as np, ls_train as T\n"
                "rng = np.random.default_rng(3)\n"
                "for trial in range(20):\n"
                "    n = int(rng.integers(8, 60)); s = rng.integers(0, 6, n).astype(float); y = (rng.random(n) < 0.4).astype(float)\n"
                "    if y.sum() in (0, n): continue\n"
                "    pos, neg = s[y > 0.5], s[y < 0.5]\n"
                "    ref = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))\n"
                "    assert abs(T.auc(s, y) - ref) < 1e-12, (trial, T.auc(s, y), ref)\n"
                "assert np.isnan(T.auc(np.arange(5.0), np.zeros(5)))\n"
                "print('ok')\n") % RL
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr[-600:])

    def test_the_torch_forward_is_the_numpy_forward(self):
        for d, T in ((16, 1), (32, 2)):
            inst, cur, rnd = inst_state(401 + d, n_run=40)
            model = M.LsModel(M.random_tensors(d, T, np.random.default_rng(d)), d, T)
            sc = M.LsScorer(inst, model)
            sc.rebuild(cur)
            frees = [set(rnd.sample(inst.runs, 9)) for _ in range(10)]
            X, covn, frac, hand = sc.sample_inputs(frees)
            idx = np.array([[sc.ri[r] for r in sorted(f)] for f in frees], dtype=np.int64)
            with tempfile.TemporaryDirectory() as tmp:
                w, i, o = (os.path.join(tmp, n) for n in ("w.json", "i.npz", "o.npz"))
                M.save_weights(w, {k: v.astype(np.float32) for k, v in model.t.items()}, d, T)
                np.savez(i, Xagg=sc.Xagg, idx=idx, covn=covn, frac=frac)
                r = run("selftest", "--inp", i, "--weights", w, "--out", o)
                self.assertEqual(r.returncode, 0, r.stderr[-800:])
                with np.load(o) as z:
                    z = {k: z[k] for k in z.files}
                model32 = M.LsModel(M.load_weights(w)[0], d, T)
                emb = model32.embed(sc.Xagg)
                zbar = np.stack([emb[row].mean(0) for row in idx])
                logit = model32.head(zbar, covn, frac)
                self.assertTrue(np.allclose(z["emb64"], emb, rtol=1e-9, atol=1e-9))
                self.assertTrue(np.allclose(z["logit64"], logit, rtol=1e-9, atol=1e-9))
                scale = max(1.0, float(np.abs(logit).max()))
                self.assertLess(float(np.abs(z["logit32"] - logit).max()) / scale, 1e-4)
                self.assertLess(float(np.abs(z["emb32"] - emb).max()) / max(1.0, float(np.abs(emb).max())), 1e-4)
                self.assertTrue(np.allclose(sc.score_many(frees), logit, atol=1e-9))              # and the scorer in the search

    def test_a_trained_file_loads_in_numpy_and_beats_chance_on_a_learnable_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [os.path.join(tmp, "c%d.npz" % i) for i in range(3)]
            for i, p in enumerate(ds):
                synthetic(p, 10 + i)
            w, lg = os.path.join(tmp, "w.json"), os.path.join(tmp, "l.json")
            r = run("final", "--data", *ds, "--d", "16", "--T", "2", "--epochs", "40", "--out", w, "--log", lg, "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            t, d, T = M.load_weights(w)
            self.assertEqual((d, T), (16, 2))
            with open(lg, encoding="utf-8") as f:
                info = json.load(f)
            self.assertEqual(info["model"], M.model_id(w))
            self.assertGreater(info["train_auc"], 0.85)
            self.assertEqual(info["samples"], 2400)
            r2 = run("final", "--data", *ds, "--d", "16", "--T", "2", "--epochs", "1", "--out", w, "--device", "cpu")
            self.assertNotEqual(r2.returncode, 0)                                  # nothing is overwritten

    def test_the_cv_table_has_one_row_per_grid_point_and_fold_and_leaves_the_cell_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [os.path.join(tmp, "c%d.npz" % i) for i in range(3)]
            for i, p in enumerate(ds):
                synthetic(p, 20 + i)
            out = os.path.join(tmp, "cv.json")
            r = run("cv", "--data", *ds, "--out", out, "--grid", "16:1,16:2", "--epochs", "30", "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out, encoding="utf-8") as f:
                cv = json.load(f)
            self.assertEqual(cv["folds"], ["c0", "c1", "c2"])
            self.assertEqual([(g["d"], g["T"]) for g in cv["grid"]], [(16, 1), (16, 2)])
            for g in cv["grid"]:
                for c in cv["folds"]:
                    self.assertEqual(len(g["tail"][c]), 30)
                    self.assertGreater(max(g["tail"][c]), 0.7)                       # the held-out cell has the same rule
            self.assertEqual(sorted(cv["reference"]["cover"]), ["c0", "c1", "c2"])
            self.assertEqual(sorted(cv["reference"]["logistic"]), ["c0", "c1", "c2"])
            for c in cv["folds"]:
                self.assertGreater(cv["reference"]["logistic"][c][0], 0.85)          # the hand-made features carry the label here
                self.assertLess(cv["reference"]["cover"][c][0], 0.65)                # and the coverage column is noise

    def test_the_tail_auc_leaves_out_the_first_ten_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [os.path.join(tmp, "c%d.npz" % i) for i in range(3)]
            for i, p in enumerate(ds):
                synthetic(p, 40 + i, flip_head=True)
            out = os.path.join(tmp, "cv.json")
            r = run("cv", "--data", *ds, "--out", out, "--grid", "16:1", "--epochs", "30", "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out, encoding="utf-8") as f:
                cv = json.load(f)
            g = cv["grid"][0]
            for c in cv["folds"]:
                self.assertGreater(max(g["tail"][c]), 0.7)
                self.assertLess(g["all"][c][-1], g["tail"][c][-1] - 0.03)            # the flipped head drags the all-iteration AUC down

    def test_a_label_without_signal_stays_near_chance_on_the_held_out_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [os.path.join(tmp, "c%d.npz" % i) for i in range(3)]
            for i, p in enumerate(ds):
                synthetic(p, 30 + i, signal=False)
            out = os.path.join(tmp, "cv.json")
            r = run("cv", "--data", *ds, "--out", out, "--grid", "16:1", "--epochs", "30", "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out, encoding="utf-8") as f:
                cv = json.load(f)
            vals = [v for c in cv["folds"] for v in cv["grid"][0]["tail"][c]]
            self.assertLess(float(np.mean(vals)), 0.54)

    def test_a_cell_is_never_in_its_own_training_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = [os.path.join(tmp, "c%d.npz" % i) for i in range(3)]
            for i, p in enumerate(ds):
                synthetic(p, 50 + i, n=60, signal=False)                           # a handful of random labels: a net can only memorise them
            out = os.path.join(tmp, "cv.json")
            r = run("cv", "--data", *ds, "--out", out, "--grid", "32:2", "--epochs", "150", "--device", "cpu")
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out, encoding="utf-8") as f:
                cv = json.load(f)
            last = [cv["grid"][0]["all"][c][-1] for c in cv["folds"]]
            self.assertLess(sum(last) / 3, 0.8, last)                                 # memorised and held out at once would be near 1

    def test_the_positive_class_is_weighted_by_the_root_of_the_odds(self):
        code = """import sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
import ls_model as M
import ls_train as T

rng = np.random.default_rng(3)
n, k = 2000, 6
y = (rng.random(n) < 0.03).astype(np.float64)
np.savez(sys.argv[2], X=rng.random((n, k, M.in_dim(2))).astype(np.float32), covn=rng.random(n), frac=rng.random(n),
         hand=rng.random((n, 5)), y=y, t=rng.random(n) * 50)
d = list(T.load_ds([sys.argv[2]], torch.device("cpu"), 1).values())[0]
net = T.train_net(d, 16, 1, 30, 0, torch.device("cpu"))
print("MEANP %.4f %.4f" % (float((1 / (1 + np.exp(-T.scores_of(net, d)))).mean()), float(y.mean())))
"""
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "probe.py")
            with open(script, "w", encoding="utf-8", newline="\n") as f:
                f.write(code)
            r = subprocess.run([sys.executable, "-W", "ignore", script, RL, os.path.join(tmp, "w.npz")], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        mean_p, base = (float(v) for v in r.stdout.split("MEANP")[1].split())
        # a label with no signal: the mean prediction settles at the weighted share, sqrt(odds) / (1 + sqrt(odds)), about 15 % for 3 %
        # positives; an unweighted loss settles at the 3 % itself
        self.assertGreater(mean_p, 3 * base)
        self.assertLess(mean_p, 0.30)


if __name__ == "__main__":
    unittest.main()
