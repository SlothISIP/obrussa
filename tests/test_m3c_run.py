"""M-3c tests (docs/orders/m3c-learning-order.md sections 4.5-4.8, D4-D8): the driver scripts/m3c_run.py. No kernel, no file under build/ (the
cells are toy instances, the kernel and the ship scripts are replaced by fakes). Needs ortools, numpy, scipy; torch only for the parity test.
  python tests/test_m3c_run.py
`scripts/m3c_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
import as1  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402
import m0b_gate  # noqa: E402
import m3c_run as R  # noqa: E402
from test_assign_lns import sparse  # noqa: E402

TRAIN = os.path.join(RL, "ls2_train.py")


def have_torch():
    return subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode == 0


def toy(seed=301, n_run=24):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.2, tray_area=450.0)


def l2_tensors(d, seed, scale=0.4):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(s) * scale).astype(np.float32) for k, s in M2.l2_shapes(d).items()}


def h2_tensors(seed):
    rng = np.random.default_rng(seed)
    return {"mean": rng.uniform(0, 3, 9).astype(np.float32), "std": rng.uniform(0.5, 2, 9).astype(np.float32),
            "w": rng.standard_normal(9).astype(np.float32)}


def models():
    return {"H2": M2.H2Model(h2_tensors(1)), "L2": M2.L2Model(l2_tensors(16, 2), 16, 1)}


CFG = {"b0_k": 6, "k": 8, "n_draw": 4, "M": "L2", "model_ids": {"H2": "h2-x", "L2": "ls2-x"}}


# ---------------------------------------------------------------------------------------------------------------------------- selection
def group_file(path, seed, cell, S=8, n=20, G=8, k=5):
    rng = np.random.default_rng(seed)
    hand = np.zeros((S, G, 9), dtype=np.float32)
    hand[:, :, 0] = rng.integers(0, 8, (S, G))
    hand[:, :, 1:4] = rng.integers(0, 6, (S, G, 3))
    hand[:, :, 4] = rng.integers(0, k + 1, (S, G))
    hand[:, :, 5:9] = rng.integers(0, 4, (S, G, 4))
    idx = np.stack([np.stack([rng.choice(n, k, replace=False) for _ in range(G)]) for _ in range(S)]).astype(np.int16)
    gain = (rng.random((S, G)) < 0.35).astype(np.int16) * rng.integers(1, 3, (S, G)).astype(np.int16)
    gain[rng.random((S, G)) < 0.05] = -1
    arrays = {"seed": np.full(S, 21, dtype=np.int16), "t": np.array([4 * (s + 1) for s in range(S)], dtype=np.int16),
              "w": np.array([4.0 if s % 2 == 0 else 20.0 for s in range(S)], dtype=np.float32), "routed": np.full(S, 10, dtype=np.int16),
              "Xagg": rng.random((S, n, M2.IN_DIM)), "idx": idx, "hand": hand, "gain": gain}
    EV.save(path, arrays, {"root": "build/syn", "cell": cell, "k": k, "group": G})


def manual_pg(scores, data):
    """The proxy gain by its definition, plain python: the expected gain of the best-scored valid draw (ties averaged), weighted, states
    without a valid draw left out."""
    num = den = 0.0
    for s in range(len(data["gain"])):
        ok = [g for g in range(data["gain"].shape[1]) if data["gain"][s, g] >= 0]
        if not ok:
            continue
        top = max(scores[s][g] for g in ok)
        win = [float(data["gain"][s, g]) for g in ok if scores[s][g] == top]
        num += float(data["w"][s]) * sum(win) / len(win)
        den += float(data["w"][s])
    return num / den


def fixture(tmp, epochs=3, cfgs=("H", "L16c0", "L16c1"), cells=4, shift=0.0):
    """Four synthetic cells, folds {0, 2} and {1, 3}, random fold weights for every config and epoch, and the cv table whose PG is the numpy
    value plus `shift` (what the torch process would have reported)."""
    gdir, cvdir = os.path.join(tmp, "groups"), os.path.join(tmp, "cv")
    os.makedirs(gdir)
    os.makedirs(cvdir)
    names = ["syn.c%d" % i for i in range(cells)]
    data = {}
    for i, c in enumerate(names):
        group_file(os.path.join(gdir, c + ".npz"), 10 + i, c.split(".")[1])
        data[c] = EV.load(os.path.join(gdir, c + ".npz"))[0]
    folds = [[j, j + cells // 2] for j in range(cells // 2)]
    cv = {"cells": names, "folds": folds, "epochs": epochs, "configs": {}}
    for ci, cfg in enumerate(cfgs):
        kind, d, cp = R.parse_cfg(cfg)
        pg = {c: [] for c in names}
        for j, held in enumerate(folds):
            per_epoch = [h2_tensors(100 * ci + 10 * j + e) if kind == "H" else l2_tensors(d, 100 * ci + 10 * j + e) for e in range(epochs)]
            np.savez(os.path.join(cvdir, "%s.f%d.npz" % (cfg, j)), **{k: np.stack([t[k] for t in per_epoch]) for k in per_epoch[0]})
            for e in range(epochs):
                t = {k: v.astype(np.float64) for k, v in per_epoch[e].items()}
                for i in held:
                    dt = data[names[i]]
                    if kind == "H":
                        m = M2.H2Model(t)
                        sc = np.stack([m.score_group(dt["hand"][s].astype(np.float64)) for s in range(len(dt["gain"]))])
                    else:
                        m = M2.L2Model(t, d, cp)
                        sc = np.stack([m.score_group(dt["Xagg"][s], dt["idx"][s].astype(np.int64), dt["hand"][s].astype(np.float64))
                                       for s in range(len(dt["gain"]))])
                    pg[names[i]].append(manual_pg(sc, dt) + shift)
        cv["configs"][cfg] = {"pg": pg}
    cvf = os.path.join(tmp, "cv.json")
    with open(cvf, "w", encoding="utf-8") as f:
        json.dump(cv, f)
    return cv, cvf, cvdir, gdir, data


def synth_table(cells, **cfgs):
    """pg[cfg][cell] = a list per epoch, from cfgs[cfg] = a list (the same for every cell) or a list of lists (one per cell)."""
    out = {}
    for cfg, v in cfgs.items():
        out[cfg] = {c: list(v[i] if isinstance(v[0], (list, tuple)) else v) for i, c in enumerate(cells)}
    return out


CELLS4 = ["syn.c0", "syn.c1", "syn.c2", "syn.c3"]
CV4 = {"cells": CELLS4, "folds": [[0, 2], [1, 3]], "epochs": 3}


def refs(cover, random_=0.0, oracle=9.0):
    return {c: {"random": random_, "cover": cv_, "oracle": oracle} for c, cv_ in zip(CELLS4, cover)}


class Selection(unittest.TestCase):
    def test_a_config_name_is_h_or_l_or_b_with_d_and_a_profile_switch(self):
        self.assertEqual(R.parse_cfg("H"), ("H", None, None))
        self.assertEqual(R.parse_cfg("L32c1"), ("L", 32, 1))
        self.assertEqual(R.parse_cfg("B16c0"), ("B", 16, 0))
        for bad in ("L16c2", "L16", "X16c1", "H16c0", "l16c1"):
            with self.assertRaises(ValueError):
                R.parse_cfg(bad)

    def test_the_held_out_values_are_the_numpy_proxy_gain_of_the_saved_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            cv, cvf, cvdir, gdir, data = fixture(tmp)
            pg = R.fold_pg(cv, cvdir, data)
            self.assertEqual(sorted(pg), ["H", "L16c0", "L16c1"])
            for cfg in pg:
                for c in CELLS4:
                    self.assertEqual(len(pg[cfg][c]), 3)
                    for a, b in zip(pg[cfg][c], cv["configs"][cfg]["pg"][c]):
                        self.assertAlmostEqual(a, b, places=9, msg=(cfg, c))
            self.assertNotEqual(pg["H"]["syn.c0"], pg["L16c1"]["syn.c0"])
            one = R.fold_pg(cv, cvdir, data, ["L16c0"])
            self.assertEqual(list(one), ["L16c0"])

    def test_the_folds_hold_every_cell_out_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cv, cvf, cvdir, gdir, data = fixture(tmp)
            for folds in ([[0, 2], [0, 3]], [[0, 2]], [[0, 2], [1, 3], [0, 1]]):
                with self.assertRaises(ValueError):
                    R.fold_pg(dict(cv, folds=folds), cvdir, data)

    def test_the_best_epoch_is_the_first_maximum_of_the_mean_over_the_cells(self):
        pg = synth_table(CELLS4, H=[[1, 5, 5, 2], [1, 5, 5, 2], [4, 4, 4, 4], [0, 8, 2, 2]])
        mean, e, score = R.best_epoch(pg["H"], CELLS4)
        self.assertEqual(mean, [1.5, 5.5, 4.0, 2.5])
        self.assertEqual((e, score), (1, 5.5))
        tie = synth_table(CELLS4, H=[[3, 3, 1]] * 4)
        self.assertEqual(R.best_epoch(tie["H"], CELLS4)[1], 0)                      # equal epochs: the earlier one

    def test_the_l2_pick_is_the_best_then_the_smaller_d_then_the_smaller_profile_switch(self):
        same = [0.5, 0.5]
        pg = synth_table(CELLS4, L32c1=same, L32c0=same, L16c1=same, L16c0=same)
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["l2_config"], "L16c0")
        pg = synth_table(CELLS4, L32c1=same, L32c0=same, L16c1=same, L16c0=[0.4, 0.4])
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["l2_config"], "L16c1")        # d 16 before cp 1 at d 32
        pg = synth_table(CELLS4, L32c1=[0.6, 0.6], L32c0=same, L16c1=same, L16c0=same)
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["l2_config"], "L32c1")
        pg = synth_table(CELLS4, L32c1=same, L32c0=[0.55, 0.5], L16c1=same, L16c0=same)
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["l2_config"], "L32c0")        # the best epoch counts, not the last
        pg = synth_table(CELLS4, B16c1=[0.9, 0.9], L16c0=same)
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["l2_config"], "L16c0")        # a pointwise config is not a candidate

    def test_h2_wins_a_tie_and_the_better_of_the_two_wins_otherwise(self):
        pg = synth_table(CELLS4, H=[0.5, 0.5], L16c0=[0.5, 0.5])
        r = R.pick(CV4, pg, refs([0.4] * 4))
        self.assertEqual((r["M"], r["M_config"]), ("H2", "H"))
        pg = synth_table(CELLS4, H=[0.5, 0.5], L16c0=[0.5, 0.51])
        r = R.pick(CV4, pg, refs([0.4] * 4))
        self.assertEqual((r["M"], r["M_config"]), ("L2", "L16c0"))
        pg = synth_table(CELLS4, H=[0.5, 0.52], L16c0=[0.5, 0.51])
        self.assertEqual(R.pick(CV4, pg, refs([0.4] * 4))["M"], "H2")
        pg = synth_table(CELLS4, L16c0=[0.5, 0.5])
        r = R.pick(CV4, pg, refs([0.4] * 4))
        self.assertEqual((r["M"], r["M_config"]), ("L2", "L16c0"))                   # no H2 in the table

    def test_g_off_is_the_bound_and_ten_percent_of_the_coverage_value(self):
        cover = [0.40, 0.50, 0.30, 0.60]
        gain = [0.10, 0.08, 0.12, 0.06]
        pg = synth_table(CELLS4, H=[[c + g] * 2 for c, g in zip(cover, gain)])
        r = R.pick(CV4, pg, refs(cover))
        self.assertEqual(r["M"], "H2")
        for a, b in zip(r["delta"]["values"], gain):
            self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(r["delta"]["mean"], 0.09)
        self.assertEqual(r["delta"]["lower"], m0b_gate.bootstrap_lower(r["delta"]["values"]))
        self.assertAlmostEqual(r["cover_mean"], 0.45)
        self.assertAlmostEqual(r["threshold_mean"], 0.045)
        self.assertAlmostEqual(r["relative_gain"], 0.2)
        self.assertTrue(r["passed"])
        # a positive bound but a mean below ten percent of the coverage value: fails
        small = [0.02, 0.02, 0.03, 0.01]
        pg = synth_table(CELLS4, H=[[c + g] * 2 for c, g in zip(cover, small)])
        r = R.pick(CV4, pg, refs(cover))
        self.assertGreater(r["delta"]["lower"], 0)
        self.assertLess(r["delta"]["mean"], r["threshold_mean"])
        self.assertFalse(r["passed"])
        # a mean over the bar but a lower bound that is not above zero: fails
        wide = [0.5, -0.1, 0.4, -0.1]
        pg = synth_table(CELLS4, H=[[c + g] * 2 for c, g in zip(cover, wide)])
        r = R.pick(CV4, pg, refs(cover))
        self.assertGreaterEqual(r["delta"]["mean"], r["threshold_mean"])
        self.assertLessEqual(r["delta"]["lower"], 0)
        self.assertFalse(r["passed"])
        # the value of a cell is the one at the model's best epoch, not its last
        pg = synth_table(CELLS4, H=[[c + 0.2, c - 0.5] for c in cover])
        r = R.pick(CV4, pg, refs(cover))
        self.assertAlmostEqual(r["delta"]["mean"], 0.2)
        self.assertEqual(r["configs"]["H"]["best_epoch"], 1)

    def test_the_cell_values_of_the_model_are_compared_with_the_coverage_value_of_the_same_cell(self):
        cover = [0.1, 0.2, 0.3, 0.4]
        pg = synth_table(CELLS4, H=[[0.5, 0.5]] * 4)
        r = R.pick(CV4, pg, refs(cover))
        self.assertEqual([round(v, 6) for v in r["delta"]["values"]], [0.4, 0.3, 0.2, 0.1])

    def test_the_command_recomputes_the_table_prints_the_pick_and_writes_the_file_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cv, cvf, cvdir, gdir, data = fixture(tmp, shift=0.25)
            out = os.path.join(tmp, "goff.json")
            self.assertEqual(R.cmd_select([cvf, "--dir", cvdir, "--groups", gdir, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                g = json.load(f)
            self.assertAlmostEqual(g["torch_numpy_max_pg_diff"], 0.25, places=9)       # the table's values were shifted by 0.25
            self.assertEqual(g["cells"], CELLS4)
            self.assertEqual(g["cv_sha256"], R.B.sha256_file(cvf))
            self.assertEqual((g["seed"], g["draws"]), (20260925, 10000))
            self.assertIn(g["M"], ("H2", "L2"))
            for c in CELLS4:
                self.assertAlmostEqual(g["reference"][c]["cover"], EV.cell_pg(data[c], EV.scores_cov(data[c])))
                self.assertAlmostEqual(g["reference"][c]["oracle"], EV.cell_pg_oracle(data[c]))
                self.assertAlmostEqual(g["reference"][c]["random"], EV.cell_pg_random(data[c]))
            self.assertEqual(sorted(g["configs"]), ["H", "L16c0", "L16c1"])
            self.assertEqual(g["l2_config"] in ("L16c0", "L16c1"), True)
            with self.assertRaises(SystemExit):
                R.cmd_select([cvf, "--dir", cvdir, "--groups", gdir, "--out", out])
            with self.assertRaises(SystemExit):                                       # refused before anything is read
                R.cmd_select([os.path.join(tmp, "missing.json"), "--dir", cvdir, "--groups", gdir, "--out", out])
            with self.assertRaises(SystemExit):
                R.cmd_select([cvf, "--dir", cvdir])

    def test_the_comparison_arm_needs_the_chosen_d_and_profile_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            cv, cvf, cvdir, gdir, data = fixture(tmp)
            goff = os.path.join(tmp, "goff.json")
            R.cmd_select([cvf, "--dir", cvdir, "--groups", gdir, "--out", goff])
            with open(goff, encoding="utf-8") as f:
                g = json.load(f)
            _, d, cp = R.parse_cfg(g["l2_config"])
            wrong = "B%dc%d" % (d, 1 - cp)
            with tempfile.TemporaryDirectory() as t2:
                cv2, cvf2, cvdir2, gdir2, _ = fixture(t2, cfgs=(wrong,))
                with self.assertRaises(SystemExit):
                    R.cmd_bce([cvf2, "--dir", cvdir2, "--groups", gdir2, "--goff", goff, "--out", os.path.join(t2, "bce.json")])
            bce = "B%dc%d" % (d, cp)
            with tempfile.TemporaryDirectory() as t2:
                cv2, cvf2, cvdir2, gdir2, _ = fixture(t2, cfgs=(bce,), cells=6)         # other cells than the selection's
                with self.assertRaises(SystemExit):
                    R.cmd_bce([cvf2, "--dir", cvdir2, "--groups", gdir2, "--goff", goff, "--out", os.path.join(t2, "bce.json")])
            with tempfile.TemporaryDirectory() as t2:
                cv2, cvf2, cvdir2, gdir2, _ = fixture(t2, cfgs=(bce,))
                out = os.path.join(t2, "bce.json")
                self.assertEqual(R.cmd_bce([cvf2, "--dir", cvdir2, "--groups", gdir2, "--goff", goff, "--out", out]), 0)
                with open(out, encoding="utf-8") as f:
                    b = json.load(f)
                self.assertEqual((b["config"], b["l2_config"]), (bce, g["l2_config"]))
                self.assertEqual(b["lower_than_group_loss"], b["score"] < b["l2_score"])
                with self.assertRaises(SystemExit):
                    R.cmd_bce([cvf2, "--dir", cvdir2, "--groups", gdir2, "--goff", goff, "--out", out])
                with self.assertRaises(SystemExit):                                   # refused before anything is read
                    R.cmd_bce([os.path.join(t2, "missing.json"), "--dir", cvdir2, "--groups", gdir2, "--goff", goff, "--out", out])


# --------------------------------------------------------------------------------------------------------------------------- parity, freeze
@unittest.skipUnless(have_torch(), "torch is not installed")
class Parity(unittest.TestCase):
    def test_the_parity_command_compares_the_two_forward_passes_on_random_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            gp = os.path.join(tmp, "syn.c0.npz")
            group_file(gp, 5, "c0")
            wl, wh = os.path.join(tmp, "l.json"), os.path.join(tmp, "h.json")
            M2.save_l2(wl, l2_tensors(16, 7), 16, 1)
            M2.save_h2(wh, h2_tensors(8))
            self.assertEqual(R.cmd_parity([gp, wl, wh, "--pairs", "40"]), 0)
            with mock.patch.object(R, "PARITY_TOL", 1e-12):
                self.assertEqual(R.cmd_parity([gp, wl, "--pairs", "40"]), 3)             # the float32 pass is the one that is compared, not the float64 one
            self.assertEqual(R.PARITY_TOL, 1e-4)


class Freeze(unittest.TestCase):
    def setup(self, tmp, passed=True, **change):
        """Weights, final logs, a G-off file and the inputs of the freeze command."""
        wh, wl = os.path.join(tmp, "h.json"), os.path.join(tmp, "l.json")
        hid = M2.save_h2(wh, h2_tensors(3))
        lid = M2.save_l2(wl, l2_tensors(16, 4), 16, 1)
        cells = ["syn.c0", "syn.c1"]
        g = {"passed": passed, "M": "L2", "M_config": "L16c1", "l2_config": "L16c1", "cells": cells, "epochs": 40, "folds": [[0, 1]],
             "configs": {"H": {"best_epoch": 12}, "L16c1": {"best_epoch": 25}}, "cover_mean": 0.5, "relative_gain": 0.2,
             "delta": {"mean": 0.1, "lower": 0.02}}
        g.update(change.pop("goff", {}))
        logs = {"H2": {"model": hid, "config": "H", "epochs": 12, "trained_on": cells},
                "L2": {"model": lid, "config": "L16c1", "epochs": 25, "trained_on": cells}}
        for k, v in change.items():
            logs[k[:2].upper()].update(v)
        paths = {}
        for name, obj in (("goff", g), ("h2-log", logs["H2"]), ("l2-log", logs["L2"]), ("cv", {"cells": cells}), ("manifest", {"total": {}})):
            paths[name] = os.path.join(tmp, name + ".json")
            with open(paths[name], "w", encoding="utf-8") as f:
                json.dump(obj, f)
        return dict(paths, h2=wh, l2=wl, out=os.path.join(tmp, "rl-data-m3c")), hid, lid

    def argv(self, p):
        return sum(([("--" + k), v] for k, v in p.items()), [])

    def test_a_pass_writes_the_frozen_directory_and_its_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, hid, lid = self.setup(tmp)
            self.assertEqual(R.cmd_freeze(self.argv(p)), 0)
            self.assertEqual(sorted(os.listdir(p["out"])), sorted([hid + ".json", lid + ".json", "config.json", "goff.json", "cv.json", "data-manifest.json"]))
            with open(os.path.join(p["out"], "config.json"), encoding="utf-8") as f:
                c = json.load(f)
            with open(os.path.join(REPO, "rl", "data", "m3b", "config.json"), encoding="utf-8") as f:
                b2 = json.load(f)
            self.assertEqual((c["M"], c["k"], c["n_draw"], c["b0_k"]), ("L2", b2["k"], b2["n_draw"], 60))
            self.assertEqual((c["k"], c["n_draw"]), (90, 128))
            self.assertEqual((c["model_id"], c["weights_sha256"]), (lid, R.B.sha256_file(p["l2"])))
            self.assertEqual(c["models"]["H2"], {"id": hid, "file": hid + ".json", "sha256": R.B.sha256_file(p["h2"]), "config": "H", "epochs": 12})
            self.assertEqual(c["models"]["L2"]["epochs"], 25)
            self.assertEqual(c["hparams"]["lr"], 1e-3)
            self.assertEqual((c["hparams"]["folds"], c["hparams"]["epochs_max"]), ([[0, 1]], 40))
            for dst, src in (("goff.json", "goff"), ("cv.json", "cv"), ("data-manifest.json", "manifest")):
                self.assertEqual(R.B.sha256_file(os.path.join(p["out"], dst)), R.B.sha256_file(p[src]), dst)
            self.assertEqual((c["hparams"]["wd"], c["hparams"]["batch"], c["hparams"]["seed"], c["hparams"]["loss"]), (1e-4, 8, 20261021, "group"))
            self.assertEqual(c["g_off"], {"passed": True, "mean": 0.1, "lower": 0.02, "cover_mean": 0.5, "relative_gain": 0.2, "M_config": "L16c1"})
            self.assertEqual(c["goff_sha256"], R.B.sha256_file(p["goff"]))
            self.assertEqual(c["cv_sha256"], R.B.sha256_file(p["cv"]))
            self.assertEqual(c["data_manifest_sha256"], R.B.sha256_file(p["manifest"]))
            for name in (hid, lid):
                self.assertEqual(R.B.sha256_file(os.path.join(p["out"], name + ".json")), R.B.sha256_file(p["h2" if name == hid else "l2"]))
            with self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))                                                # nothing is overwritten

    def test_a_failed_g_off_freezes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, hid, lid = self.setup(tmp, passed=False)
            with self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))
            self.assertFalse(os.path.exists(p["out"]))

    def test_a_final_training_that_is_not_the_registered_pick_is_refused(self):
        for change in ({"h2": {"epochs": 11}}, {"l2": {"epochs": 24}}, {"l2": {"config": "L32c1"}}, {"h2": {"config": "L16c1"}},
                       {"l2": {"trained_on": ["syn.c0"]}}, {"h2": {"trained_on": ["syn.c1", "syn.c0"]}}, {"l2": {"model": "ls2-0000000000000000"}}):
            with tempfile.TemporaryDirectory() as tmp:
                p, hid, lid = self.setup(tmp, **change)
                with self.assertRaises(SystemExit, msg=change):
                    R.cmd_freeze(self.argv(p))
                self.assertFalse(os.path.exists(p["out"]), change)

    def test_the_arm_that_is_m_does_not_change_which_epochs_each_model_trained_for(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, hid, lid = self.setup(tmp, goff={"M": "H2", "M_config": "H"})
            self.assertEqual(R.cmd_freeze(self.argv(p)), 0)
            with open(os.path.join(p["out"], "config.json"), encoding="utf-8") as f:
                c = json.load(f)
            self.assertEqual((c["M"], c["model_id"]), ("H2", hid))
            self.assertEqual((c["models"]["H2"]["epochs"], c["models"]["L2"]["epochs"]), (12, 25))


class Frozen(unittest.TestCase):
    def files(self, tmp, **change):
        d = os.path.join(tmp, "m3c")
        os.makedirs(d)
        hp, lp = os.path.join(d, "h.json"), os.path.join(d, "l.json")
        hid = M2.save_h2(hp, h2_tensors(1))
        lid = M2.save_l2(lp, l2_tensors(16, 2), 16, 1)
        os.replace(hp, os.path.join(d, hid + ".json"))
        os.replace(lp, os.path.join(d, lid + ".json"))
        cfg = {"M": "L2", "k": 90, "n_draw": 128, "b0_k": 60, "model_id": lid,
               "models": {"H2": {"id": hid, "file": hid + ".json", "sha256": R.B.sha256_file(os.path.join(d, hid + ".json"))},
                          "L2": {"id": lid, "file": lid + ".json", "sha256": R.B.sha256_file(os.path.join(d, lid + ".json"))}}}
        cfg.update(change)
        cp = os.path.join(d, "config.json")
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        m3a = os.path.join(tmp, "m3a.json")
        with open(m3a, "w", encoding="utf-8") as f:
            json.dump({"500": {"mode": "rand", "k": 60}}, f)
        return cp, m3a, hid, lid

    def test_the_frozen_configuration_is_read_with_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp)
            cfg, ms = R.load_frozen(cp, m3a, check_git=False)
            self.assertEqual(cfg, {"b0_k": 60, "k": 90, "n_draw": 128, "M": "L2", "model_ids": {"H2": hid, "L2": lid}})
            self.assertEqual((ms["H2"].id, ms["L2"].id), (hid, lid))
            self.assertTrue(isinstance(ms["H2"], M2.H2Model) and isinstance(ms["L2"], M2.L2Model))

    def test_a_weights_file_that_changed_or_is_under_another_id_is_refused(self):
        for which in ("H2", "L2"):
            with tempfile.TemporaryDirectory() as tmp:
                cp, m3a, hid, lid = self.files(tmp)
                with open(cp, encoding="utf-8") as f:
                    c = json.load(f)
                c["models"][which]["sha256"] = "0" * 64
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(c, f)
                with self.assertRaises(SystemExit):
                    R.load_frozen(cp, m3a, check_git=False)
            with tempfile.TemporaryDirectory() as tmp:
                cp, m3a, hid, lid = self.files(tmp)
                d = os.path.dirname(cp)
                with open(cp, encoding="utf-8") as f:
                    c = json.load(f)
                other = "xx-0123456789abcdef"
                old = os.path.join(d, c["models"][which]["file"])
                os.replace(old, os.path.join(d, other + ".json"))
                c["models"][which].update({"id": other, "file": other + ".json", "sha256": R.B.sha256_file(os.path.join(d, other + ".json"))})
                if which == "L2":
                    c["model_id"] = other
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(c, f)
                with self.assertRaises((SystemExit, ValueError, KeyError)):
                    R.load_frozen(cp, m3a, check_git=False)

    def test_m_has_to_name_one_of_the_two_models_and_its_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp, M="L3")
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, m3a, check_git=False)
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp, model_id="ls2-0000000000000000")
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, m3a, check_git=False)

    def test_the_b0_configuration_is_the_rand_one_of_m3a_with_the_frozen_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp)
            for m3a_cfg in ({"mode": "mix", "k": 60}, {"mode": "rand", "k": 45}):
                with open(m3a, "w", encoding="utf-8") as f:
                    json.dump({"500": m3a_cfg}, f)
                with self.assertRaises(SystemExit):
                    R.load_frozen(cp, m3a, check_git=False)

    def test_a_read_needs_the_freeze_and_is_done_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp)
            with mock.patch.object(R, "M3A_CONFIG", m3a), mock.patch.object(R.B, "frozen_ok", lambda p: False):
                with self.assertRaises(SystemExit):
                    R.load_frozen(cp)
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "toy"))
            with open(os.path.join(out, "toy", "m3c.t.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with mock.patch.object(R, "load_frozen", side_effect=AssertionError("must refuse before loading")):
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out])

    def test_a_read_writes_its_file_and_a_second_read_is_refused(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            cp, m3a, hid, lid = self.files(tmp)
            with open(cp, encoding="utf-8") as f:
                c = json.load(f)
            c.update({"k": 8, "n_draw": 4})
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(c, f)
            out = os.path.join(tmp, "out")
            with mock.patch.object(R, "M3A_CONFIG", m3a), mock.patch.object(R.B, "frozen_ok", lambda p: True), \
                    mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                self.assertEqual(R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"]), 0)
                with open(os.path.join(out, "toy", "m3c.t.json"), encoding="utf-8") as f:
                    rd = json.load(f)
                self.assertEqual(rd["config"], {"b0_k": 60, "k": 8, "n_draw": 4, "M": "L2", "model_ids": {"H2": hid, "L2": lid}})
                self.assertTrue(all(rd["replay"][m]["equal"] for m in R.METHODS))
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"])


# ------------------------------------------------------------------------------------------------------------------------------- runs
class Run(unittest.TestCase):
    def test_the_arms_use_their_own_k_and_neighbourhood_count_and_scorer(self):
        inst = toy()
        ms = models()
        out = {n: R.run_method(inst, n, CFG, 1, float("inf"), ms, max_iters=5) for n in R.METHODS}
        self.assertEqual({n: (r["k"], r["n_draw"]) for n, r in out.items()}, {"B0": (6, 1), "B2": (8, 4), "H2": (8, 4), "L2": (8, 4)})
        self.assertEqual(out["B2"]["info"]["scorer"], "Cover")
        self.assertEqual(out["H2"]["info"]["scorer"], "Ls2Scorer")
        self.assertEqual(out["L2"]["info"]["scorer"], "Ls2Scorer")
        for r in out.values():
            self.assertTrue(r["valid"])
            self.assertFalse(r["over_budget"])
            self.assertNotIn("wall", r["info"])
            self.assertEqual(r["routed"], len(r["sol"]))
        with self.assertRaises(ValueError):
            R.run_method(inst, "B3", CFG, 1, 1.0, ms)
        with self.assertRaises(ValueError):
            R.run_method(inst, "L", CFG, 1, 1.0, ms)

    def test_h2_and_l2_score_with_their_own_model(self):
        inst = toy()
        ms = models()
        seen = []

        def spy(inst_, budget, k, n, scorer, seed, **kw):
            seen.append((scorer.h2 is not None, scorer.m2 is not None))
            return [], {}

        with mock.patch.object(R.L2, "lns2", spy):
            R.run_method(inst, "H2", CFG, 1, 1.0, ms)
            R.run_method(inst, "L2", CFG, 1, 1.0, ms)
        self.assertEqual(seen, [(True, False), (False, True)])

    def test_the_budget_of_a_learned_run_includes_the_construction_of_its_scorer(self):
        inst = toy()
        seen = {}

        class SlowScorer:
            def __init__(self, inst, model=None, hmodel=None):
                import time
                time.sleep(0.4)

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["budget"] = budget_s
            seen["scorer"] = scorer
            return [], {}

        for name in ("H2", "L2"):
            with mock.patch.object(R.M2, "Ls2Scorer", SlowScorer), mock.patch.object(R.L2, "lns2", fake):
                r = R.run_method(inst, name, CFG, 1, 1.0, models())
            self.assertLess(seen["budget"], 0.6, name)
            self.assertGreater(seen["budget"], 0.0, name)
            self.assertGreaterEqual(r["wall"], 0.4, name)
            self.assertTrue(isinstance(seen["scorer"], SlowScorer))

    def test_over_budget_is_a_wall_clock_beyond_one_and_a_quarter_budgets(self):
        inst = toy()

        def slow(inst_, budget_s, k, n_draw, scorer, seed, **kw):
            import time
            time.sleep(0.3)
            return [], {}

        with mock.patch.object(R.L2, "lns2", slow):
            self.assertTrue(R.run_method(inst, "H2", CFG, 1, 0.2, models())["over_budget"])
            self.assertFalse(R.run_method(inst, "H2", CFG, 1, 0.3, models())["over_budget"])
            self.assertFalse(R.run_method(inst, "L2", CFG, 1, float("inf"), models())["over_budget"])

    def test_a_read_has_three_seeds_per_arm_in_the_registered_order_and_every_replay_is_equal(self):
        inst = toy()
        out = []
        res = R.read_cell(inst, "toy", CFG, models(), per_run=0.03, log=out.append)
        self.assertEqual(res["seeds"], [1, 2, 3])
        self.assertEqual(list(res["methods"]), ["B0", "B2", "H2", "L2"])
        for m in R.METHODS:
            self.assertEqual([r["seed"] for r in res["methods"][m]], [1, 2, 3])
            self.assertTrue(all(r["valid"] for r in res["methods"][m]))
            self.assertTrue(res["replay"][m]["equal"], m)
        self.assertEqual(res["runs"], 24)
        self.assertAlmostEqual(res["budget_s"], 0.72)
        self.assertEqual(res["config"], {k: CFG[k] for k in ("b0_k", "k", "n_draw", "M", "model_ids")})
        order = [(int(s.split()[1]), s.split()[2]) for s in out if s.startswith("  seed")]
        self.assertEqual(order, [(s, m) for s in (1, 2, 3) for m in R.METHODS])
        json.dumps(res)

    def test_the_registered_constants(self):
        self.assertEqual((R.B.SUB_DET, R.B.SUB_WALL, R.B.OVER, R.PASS_MEAN, R.GOFF_SHARE, R.PARITY_TOL), (2.0, 20.0, 1.25, 0.5, 0.10, 1e-4))
        self.assertEqual((R.METHODS, R.READ_SEEDS), (("B0", "B2", "H2", "L2"), (1, 2, 3)))
        self.assertEqual(R.HPARAMS, {"lr": 1e-3, "wd": 1e-4, "batch": 8, "seed": 20261021, "loss": "group"})
        self.assertEqual(R.LADDER, (("B2", "B0"), ("M", "B0"), ("H2", "B2"), ("L2", "B2")))

    def test_the_evaluation_process_never_imports_torch(self):
        code = ("import sys, random, json, tempfile, os\n"
                "sys.path.insert(0, %r); sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
                "import numpy as np, m3c_run as R, ls2_model as M2\n"
                "from test_assign_lns import sparse\n"
                "inst = sparse(random.Random(301), 24, 4, p_fail=0.2, tray_area=450.0)\n"
                "rng = np.random.default_rng(1)\n"
                "m = {'H2': M2.H2Model({'mean': np.zeros(9), 'std': np.ones(9), 'w': rng.standard_normal(9)}),\n"
                "     'L2': M2.L2Model({k: rng.standard_normal(s) * 0.3 for k, s in M2.l2_shapes(16).items()}, 16, 1)}\n"
                "cfg = {'b0_k': 6, 'k': 8, 'n_draw': 4}\n"
                "for name in ('H2', 'L2'):\n"
                "    r = R.run_method(inst, name, cfg, 1, float('inf'), m, max_iters=4)\n"
                "    assert r['valid']\n"
                "cells = ['a', 'b', 'c', 'd']\n"
                "pg = {'H': {c: [0.5, 0.6] for c in cells}}\n"
                "R.pick({'cells': cells}, pg, {c: {'cover': 0.3} for c in cells})\n"
                "assert 'torch' not in sys.modules, sorted(x for x in sys.modules if x.startswith('torch'))\n"
                "print('ok')\n") % (SCRIPTS, RL, os.path.join(REPO, "tests"))
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr[-600:])


# -------------------------------------------------------------------------------------------------------------------------------- gate
CELLS12 = tuple("f%d-n500-s%d" % (f, s) for s in (12, 13, 14, 15) for f in (1, 3, 5))


def make_read(cell, vals, M="L2", same=(), bad=None, score=(0.1, 0.02)):
    """A read file with the routed counts vals[method] = [seed 1, 2, 3]; `same` names the seeds where M's solution is B2's."""
    methods = {}
    for m, v in vals.items():
        methods[m] = [{"method": m, "seed": s, "routed": x, "valid": True, "over_budget": False, "k": 60 if m == "B0" else 90,
                       "n_draw": 1 if m == "B0" else 128, "wall": 10.0,
                       "info": dict({"legalized": 0, "iters": 100 + 10 * i + (50 if m == "B0" else 0)},
                                    **({} if m == "B0" else {"score_s": score[0] * 10, "rebuild_s": score[1] * 10})),
                       "sol": [sum(map(ord, m)), s, x]} for i, (s, x) in enumerate(zip((1, 2, 3), v))]
    for s in same:
        methods[M][s - 1]["sol"] = list(methods["B2"][s - 1]["sol"])
    rd = {"cell": cell, "seeds": [1, 2, 3], "config": {"b0_k": 60, "k": 90, "n_draw": 128, "M": M, "model_ids": {"H2": "h2-x", "L2": "ls2-x"}},
          "methods": methods, "replay": {m: {"equal": True} for m in vals}}
    if bad:
        bad(rd)
    return rd


def twelve_reads(m_gain, h_gain=None, b2_gain=2.0, M="L2"):
    """m_gain: M - B2 per cell (a list of 12, in the order of CELLS12); h_gain: the other learned arm; B2 - B0 is b2_gain."""
    reads = {}
    for i, cell in enumerate(CELLS12):
        base = 300 + 3 * i
        b0 = [base, base + 1, base - 1]
        b2 = [x + b2_gain for x in b0]
        other = "H2" if M == "L2" else "L2"
        reads[cell] = make_read(cell, {"B0": b0, "B2": b2, M: [x + m_gain[i] for x in b2],
                                       other: [x + (h_gain[i] if h_gain else 0.0) for x in b2]}, M=M)
        reads[cell]["methods"] = {m: reads[cell]["methods"][m] for m in R.METHODS}
        reads[cell]["replay"] = {m: {"equal": True} for m in R.METHODS}
    return reads


class Gate(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(R.classify(0.5, 0.01), "pass")
        self.assertEqual(R.classify(0.49, 0.4), "borderline")
        self.assertEqual(R.classify(2.5, 0.0), "borderline")                    # a bound of exactly 0 is not above 0
        self.assertEqual(R.classify(0.2, -0.5), "fail")
        self.assertEqual(R.classify(-3.0, -4.0), "fail")

    def test_the_verdict_is_the_bootstrap_of_the_cell_differences_of_m_over_b2(self):
        gains = [1.0, 2.0, 0.5, 1.5, 1.0, 0.0, 2.0, 1.0, 0.5, 1.5, 1.0, 1.0]
        for M in ("L2", "H2"):
            g = R.gate_reads(twelve_reads(gains, M=M), M)
            self.assertTrue(g["ok"], g["problems"])
            self.assertEqual(g["M"], M)
            want = dict(zip(CELLS12, gains))
            self.assertEqual(g["cells"], sorted(CELLS12))
            for c, a in zip(g["cells"], g["g3c"]["values"]):
                self.assertAlmostEqual(a, want[c])
            self.assertAlmostEqual(g["g3c"]["mean"], sum(gains) / 12)
            self.assertEqual(g["g3c"]["lower"], m0b_gate.bootstrap_lower(g["g3c"]["values"]))
            self.assertEqual(g["g3c"]["verdict"], "pass")
            self.assertFalse(g["weak_power"])
            self.assertEqual((g["seed"], g["draws"], g["pass_mean"]), (20260925, 10000, 0.5))

    def test_a_pass_needs_the_mean_and_the_bound(self):
        g = R.gate_reads(twelve_reads([0.3, 0.4, 0.2, 0.35, 0.3, 0.4] * 2), "L2")
        self.assertGreater(g["g3c"]["lower"], 0)
        self.assertLess(g["g3c"]["mean"], 0.5)
        self.assertEqual(g["g3c"]["verdict"], "borderline")
        g = R.gate_reads(twelve_reads([9.0, -5.0, 9.0, -6.0, 8.0, -5.0] * 2), "L2")
        self.assertGreaterEqual(g["g3c"]["mean"], 0.5)
        self.assertLessEqual(g["g3c"]["lower"], 0)
        self.assertEqual(g["g3c"]["verdict"], "borderline")
        g = R.gate_reads(twelve_reads([0.0, -1.0, 1.0, -0.5, 0.5, -1.0] * 2), "L2")
        self.assertEqual(g["g3c"]["verdict"], "fail")

    def test_the_report_rows_are_b2_over_b0_m_over_b0_and_each_learned_arm_over_b2(self):
        m_gain = [1.0] * 12
        h_gain = [0.5] * 12
        for M in ("L2", "H2"):
            g = R.gate_reads(twelve_reads(m_gain, h_gain, b2_gain=2.0, M=M), M)
            self.assertEqual(list(g["ladder"]), ["B2-B0", "M-B0", "H2-B2", "L2-B2"])
            for i in range(12):
                self.assertAlmostEqual(g["ladder"]["B2-B0"]["values"][i], 2.0)
                self.assertAlmostEqual(g["ladder"]["M-B0"]["values"][i], 3.0)
                self.assertAlmostEqual(g["ladder"]["%s-B2" % M]["values"][i], 1.0)
                self.assertAlmostEqual(g["ladder"]["%s-B2" % ("H2" if M == "L2" else "L2")]["values"][i], 0.5)
            self.assertTrue(g["ladder"]["B2-B0"]["all_positive"])
            self.assertEqual(g["values"]["M"], g["values"][M])

    def test_the_sensitivities(self):
        reads = twelve_reads([1.0] * 12)
        reads["f1-n500-s12"]["methods"]["L2"][0]["sol"] = list(reads["f1-n500-s12"]["methods"]["B2"][0]["sol"])
        reads["f3-n500-s15"]["methods"]["L2"][2]["sol"] = list(reads["f3-n500-s15"]["methods"]["B2"][2]["sol"])
        for c in reads:                                                       # the units (a): one per cell and seed
            for r in reads[c]["methods"]["L2"]:
                r["routed"] += {1: 0, 2: 1, 3: -1}[r["seed"]]
        g = R.gate_reads(reads, "L2")
        self.assertEqual(g["sens_units"]["n"], 36)
        self.assertEqual(sorted(g["sens_units"]["values"]), sorted([1.0, 2.0, 0.0] * 12))
        self.assertEqual(g["sens_units"]["lower"], m0b_gate.bootstrap_lower(g["sens_units"]["values"]))
        self.assertEqual(g["sens_by_seed"], {"12": 1.0, "13": 1.0, "14": 1.0, "15": 1.0})
        self.assertEqual(g["sens_same_solution"], {"pairs": 2, "of": 36})

    def test_by_seed_splits_the_cells_by_the_seed_of_their_name(self):
        gains = [1.0] * 3 + [2.0] * 3 + [3.0] * 3 + [4.0] * 3
        g = R.gate_reads(twelve_reads(gains), "L2")
        self.assertEqual(g["sens_by_seed"], {"12": 1.0, "13": 2.0, "14": 3.0, "15": 4.0})

    def test_the_iterations_and_the_share_of_the_clock_that_scoring_takes(self):
        g = R.gate_reads(twelve_reads([1.0] * 12), "L2")
        self.assertAlmostEqual(g["iters"]["B0"], 160.0)
        self.assertAlmostEqual(g["iters"]["B2"], 110.0)
        self.assertIsNone(g["score_share"]["B0"])                              # B0 has no scorer
        for m in ("B2", "H2", "L2"):
            self.assertAlmostEqual(g["score_share"][m], 0.12)                 # (score_s + rebuild_s) / wall

    def test_a_run_that_is_not_clean_is_a_problem(self):
        def invalid(rd):
            rd["methods"]["L2"][1]["valid"] = False

        def over(rd):
            rd["methods"]["B0"][2]["over_budget"] = True

        def legalized(rd):
            rd["methods"]["B2"][0]["info"]["legalized"] = 2

        def replay(rd):
            rd["replay"]["H2"]["equal"] = False

        def few(rd):
            rd["methods"]["H2"].pop()

        def other_k(rd):
            rd["methods"]["H2"][0]["k"] = 60

        def other_n(rd):
            rd["methods"]["L2"][2]["n_draw"] = 64

        def config(rd):
            rd["config"]["model_ids"] = {"H2": "h2-y", "L2": "ls2-x"}

        def other_m(rd):
            rd["config"]["M"] = "H2"

        for bad, word in ((invalid, "valid"), (over, "over_budget"), (legalized, "legalized"), (replay, "replay"), (few, "has 2 runs"),
                          (other_k, "k 60"), (other_n, "N 64"), (config, "another configuration"), (other_m, "another configuration")):
            reads = twelve_reads([1.0] * 12)
            bad(reads["f5-n500-s14"])
            g = R.gate_reads(reads, "L2")
            self.assertFalse(g["ok"], word)
            self.assertTrue(any(word in p and "f5-n500-s14" in p for p in g["problems"]), (word, g["problems"]))
        self.assertTrue(R.gate_reads(twelve_reads([1.0] * 12), "L2")["ok"])
        reads = twelve_reads([1.0] * 12)
        reads["f1-n500-s12"]["config"]["M"] = "H2"                            # reads of another arm than the frozen M
        self.assertFalse(R.gate_reads(reads, "L2")["ok"])

    def test_reads_of_another_arm_than_the_frozen_m_are_a_problem_in_every_cell(self):
        g = R.gate_reads(twelve_reads([1.0] * 12, M="H2"), "L2")
        self.assertFalse(g["ok"])
        self.assertEqual(sum("another configuration" in p for p in g["problems"]), 12)

    def test_fewer_than_ten_cells_is_weak_power(self):
        reads = twelve_reads([1.0] * 12)
        for n, weak in ((9, True), (10, False), (12, False)):
            g = R.gate_reads({c: reads[c] for c in CELLS12[:n]}, "L2")
            self.assertEqual(g["weak_power"], weak, n)
            self.assertEqual(len(g["cells"]), n)

    def test_the_b0_arm_may_have_its_own_k_and_neighbourhood_count(self):
        g = R.gate_reads(twelve_reads([1.0] * 12), "L2")
        self.assertTrue(g["ok"], g["problems"])                               # B0: k 60, N 1 in the reads; the others k 90, N 128

    def test_the_freeze_has_to_come_before_the_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = os.path.join(tmp, "repo")
            os.makedirs(os.path.join(repo, "m3c"))
            cp = os.path.join(repo, "m3c", "config.json")
            git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
            with open(cp, "w", encoding="utf-8") as f:
                f.write("{}\n")
            with open(os.path.join(repo, "other.txt"), "w", encoding="utf-8") as f:     # the repository has a commit, the frozen directory has none
                f.write("x\n")
            subprocess.run(git + ["add", "other.txt"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "other"], check=True)
            reads = []
            for cell in ("a", "b"):
                os.makedirs(os.path.join(tmp, "reads", cell))
                p = os.path.join(tmp, "reads", cell, "m3c.t.json")
                with open(p, "w", encoding="utf-8") as f:
                    f.write("{}")
                reads.append(p)
            with mock.patch.object(R, "REPO", repo), mock.patch.object(R.B, "frozen_ok", lambda p: True):
                self.assertTrue(R.freeze_before_reads(cp, reads))                 # not committed: no freeze commit at all
                subprocess.run(git + ["add", "m3c"], check=True)
                subprocess.run(git + ["commit", "-q", "-m", "freeze", "--date", "2030-01-01T00:00:00"], check=True,
                               env=dict(os.environ, GIT_COMMITTER_DATE="2030-01-01T00:00:00"))
                bad = R.freeze_before_reads(cp, reads)
                self.assertEqual(len(bad), 2, bad)                                # both reads are older than the (future) freeze commit
                self.assertTrue(all("before the freeze" in b for b in bad))
                subprocess.run(git + ["commit", "-q", "--amend", "-m", "freeze"], check=True, env=dict(os.environ, GIT_COMMITTER_DATE="2001-01-01T00:00:00"))
                self.assertEqual(R.freeze_before_reads(cp, reads), [])
            with mock.patch.object(R, "REPO", repo), mock.patch.object(R.B, "frozen_ok", lambda p: False):
                self.assertEqual(R.freeze_before_reads(cp, reads), ["the frozen directory is not committed and unchanged"])

    def test_the_command_reads_the_cells_of_the_root_writes_once_and_exits_nonzero_on_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, reads_dir = os.path.join(tmp, "root"), os.path.join(tmp, "reads")
            reads = twelve_reads([1.0] * 12)
            for c, rd in reads.items():
                os.makedirs(os.path.join(root, c))
                os.makedirs(os.path.join(reads_dir, c))
                with open(os.path.join(reads_dir, c, "m3c.t.json"), "w", encoding="utf-8") as f:
                    json.dump(rd, f)
            os.makedirs(os.path.join(root, "f1-n500-s99"))                      # a cell without a read is ignored
            cp = os.path.join(tmp, "config.json")
            with open(cp, "w", encoding="utf-8") as f:
                json.dump({"M": "L2"}, f)
            out = os.path.join(tmp, "g3c.json")
            seen = []
            with mock.patch.object(as1, "refuse", lambda d: seen.append(os.path.basename(d))), mock.patch.object(R, "freeze_before_reads", lambda c, p: []):
                self.assertEqual(R.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 0)
                self.assertEqual(sorted(seen), sorted(CELLS12))
                with open(out, encoding="utf-8") as f:
                    g = json.load(f)
                self.assertEqual((g["M"], g["g3c"]["verdict"], len(g["cells"])), ("L2", "pass", 12))
                with self.assertRaises(SystemExit):
                    R.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp])
            with mock.patch.object(as1, "refuse", lambda d: None), mock.patch.object(R, "freeze_before_reads", lambda c, p: ["too early"]):
                self.assertEqual(R.cmd_gate([os.path.join(tmp, "g2.json"), "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 1)
                with open(os.path.join(tmp, "g2.json"), encoding="utf-8") as f:
                    self.assertFalse(json.load(f)["ok"])


class Verify(unittest.TestCase):
    def gate_file(self, tmp, verdict="pass", ok=True):
        p = os.path.join(tmp, "g3c.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"g3c": {"verdict": verdict}, "ok": ok}, f)
        return p

    def read_file(self, tmp, M="L2"):
        d = os.path.join(tmp, "out", "toy")
        os.makedirs(d)
        rd = make_read("toy", {"B0": [100, 101, 99], "B2": [102, 103, 101], "H2": [102, 103, 101], "L2": [104, 105, 103]}, M=M)
        with open(os.path.join(d, "m3c.t.json"), "w", encoding="utf-8") as f:
            json.dump(rd, f)

    def test_the_kernel_check_is_for_a_pass_or_a_borderline_only(self):
        import types
        ship = types.SimpleNamespace(SHIP=os.path.abspath("somewhere"))
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"ship_run": ship}):
                for verdict, ok in (("fail", True), ("pass", False)):
                    with self.assertRaises(SystemExit, msg=(verdict, ok)):
                        R.cmd_verify(["somewhere", "toy", "t", "--gate", self.gate_file(tmp, verdict, ok)])
                with self.assertRaises(SystemExit):
                    R.cmd_verify(["somewhere", "toy", "t"])                          # no gate file named
                g = self.gate_file(tmp, "borderline")
                with mock.patch.object(R.B, "verify_sols", side_effect=AssertionError("must stop at the ship root")):
                    ship.SHIP = os.path.abspath("elsewhere")
                    with self.assertRaises(SystemExit):
                        R.cmd_verify(["somewhere", "toy", "t", "--gate", g])

    def test_b2_and_m_are_sent_and_the_file_is_written_once(self):
        import types
        for M in ("L2", "H2"):
            with tempfile.TemporaryDirectory() as tmp:
                self.read_file(tmp, M)
                root = os.path.join(tmp, "out")
                ship = types.SimpleNamespace(SHIP=os.path.abspath(root))
                got = {}

                def fake_verify(cell, pool_f, inst, named):
                    got["named"] = named
                    got["cell"] = cell
                    return {"assignments": 2, "kinds": [n for n, _ in named], "items": [1, 1], "disagreements": [], "kernel_clean": [True, True],
                            "wall_s": 1.0, "files": ["a", "b"]}

                with mock.patch.dict(sys.modules, {"ship_run": ship}), mock.patch.object(R.B, "verify_sols", fake_verify), \
                        mock.patch.object(as1, "load_cell", lambda r, c: (toy(), None, None)):
                    g = self.gate_file(tmp)
                    self.assertEqual(R.cmd_verify([root, "toy", "t", "--seed", "2", "--gate", g]), 0)
                    self.assertEqual([n for n, _ in got["named"]], ["b2", M.lower()])
                    want = {m: next(r["sol"] for r in make_read("toy", {"B2": [102, 103, 101], "H2": [102, 103, 101], "L2": [104, 105, 103]}, M=M)["methods"][m] if r["seed"] == 2) for m in ("B2", M)}
                    self.assertEqual([s for _, s in got["named"]], [want["B2"], want[M]])
                    with open(os.path.join(root, "toy", "m3c.t.verify.json"), encoding="utf-8") as f:
                        v = json.load(f)
                    self.assertEqual((v["cell"], v["seed"], v["M"], v["routed"]), ("toy", 2, M, {"b2": 103, M.lower(): 105 if M == "L2" else 103}))
                    with self.assertRaises(SystemExit):
                        R.cmd_verify([root, "toy", "t", "--seed", "2", "--gate", g])


if __name__ == "__main__":
    unittest.main()
