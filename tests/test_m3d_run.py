"""M-3d tests (docs/orders/m3d-screen-order.md sections 4.5-4.9, D4-D8): the driver scripts/m3d_run.py. No kernel, no file under build/ (the cells are
toy instances, the kernel and the ship scripts are replaced by fakes). Needs ortools, numpy, scipy; never torch.
  python tests/test_m3d_run.py
`scripts/m3d_ablate.py` runs this file against mutated copies of the sources (M3_RL and M3_SCRIPTS name the directories)."""
import json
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
import ls3_eval as E3  # noqa: E402
import ls3_model as LS3  # noqa: E402
import m3d_run as R  # noqa: E402
from test_assign_lns import sparse  # noqa: E402
from test_m3d_groups import fake_cell  # noqa: E402


def toy(seed=301, n_run=24):
    return sparse(random.Random(seed), n_run, 4, p_fail=0.2, tray_area=450.0)


def h3_tensors(seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return {"mean": rng.uniform(0, 3, LS3.N_H3), "std": rng.uniform(0.5, 2, LS3.N_H3), "w": rng.standard_normal(LS3.N_H3) * scale}


CFG = {"k": 8, "n_draw": 8, "M": 4, "arms": ["B2", "B3", "L3"], "model_id": "h3-x"}
NAMES = [R.spent_name(r, c) for r, c in R.SPENT]
ROLES = [R.cell_role(c) for _, c in R.SPENT]


def small_cells(informative=True, S=6, G_=14):
    return [fake_cell(500 + i, S=S, G_=G_, informative=informative) for i in range(12)]


class Cells(unittest.TestCase):
    def test_the_twelve_spent_cells_are_in_the_order_of_m3c_with_six_design_and_six_gate_cells(self):
        self.assertEqual(len(R.SPENT), 12)
        self.assertEqual([c for _, c in R.SPENT], ["f1-n500-s9", "f3-n500-s9", "f5-n500-s9", "f1-n500-s10", "f3-n500-s10", "f5-n500-s10",
                                                    "f1-n500-s8", "f3-n500-s8", "f5-n500-s8", "f1-n500-s11", "f3-n500-s11", "f5-n500-s11"])
        self.assertEqual([r for r, _ in R.SPENT], ["build/m0b"] * 3 + ["build/m3"] * 3 + ["build/m3b"] * 6)
        self.assertEqual(ROLES, ["design"] * 3 + ["gate"] * 3 + ["design"] * 3 + ["gate"] * 3)
        self.assertEqual(R.cell_role("f1-n500-s12"), "other")
        self.assertEqual(NAMES[0], "m0b.f1-n500-s9")
        self.assertEqual(R.spent_name("build\\m3b\\", "f3-n500-s8"), "m3b.f3-n500-s8")

    def test_the_judging_cells_are_the_three_families_of_the_four_new_seeds(self):
        self.assertEqual(len(R.JUDGING), 12)
        self.assertEqual(sorted(R.JUDGING), sorted("f%d-n500-s%d" % (f, s) for f in (1, 3, 5) for s in (12, 13, 14, 15)))
        self.assertFalse(set(R.JUDGING) & {c for _, c in R.SPENT})

    def test_the_registered_constants(self):
        self.assertEqual((R.B.SUB_DET, R.B.SUB_WALL, R.B.OVER, R.PASS_MEAN, R.GATE_SHARE, R.M_CASCADE), (2.0, 20.0, 1.25, 0.5, 0.10, 16))
        self.assertEqual((R.ARMS, R.READ_SEEDS, R.DESIGN_SEEDS, R.GATE_SEEDS), (("B2", "B3", "L3"), (1, 2, 3), (8, 9), (10, 11)))
        self.assertEqual(os.path.basename(os.path.dirname(R.CONFIG)), "m3d")


class GateStat(unittest.TestCase):
    ref = [1.0] * 12

    def test_a_pass_needs_the_bound_the_mean_and_the_gate_cells(self):
        ok = [0.2] * 12
        g = R.gate_stat(ok, self.ref, ROLES)
        self.assertTrue(g["passed"])
        self.assertAlmostEqual(g["mean"], 0.2)
        self.assertAlmostEqual(g["threshold_mean"], 0.1)
        self.assertAlmostEqual(g["relative_gain"], 0.2)
        self.assertEqual(sorted(g["values"]), sorted(ok))
        # the bound: a mean above the threshold whose lower bound is not above 0
        wide = [3.0, -2.5, 3.0, -2.5, 3.0, -2.5, 3.0, -2.5, 3.0, -2.5, 3.0, -2.5]
        g = R.gate_stat(wide, self.ref, ROLES)
        self.assertGreaterEqual(g["mean"], 0.1)
        self.assertLessEqual(g["lower"], 0)
        self.assertFalse(g["passed"])
        # the mean: the bound above 0 but the mean below a tenth of the reference
        g = R.gate_stat([0.05] * 12, self.ref, ROLES)
        self.assertGreater(g["lower"], 0)
        self.assertFalse(g["passed"])
        # the mean alone: the gate cells clear their tenth, the bound is above 0, the mean over all cells is below a tenth
        low = [0.12 if r == "gate" else 0.02 for r in ROLES]
        g = R.gate_stat(low, self.ref, ROLES)
        self.assertGreater(g["lower"], 0)
        self.assertGreaterEqual(g["gate_cells_mean"], g["gate_cells_threshold"])
        self.assertLess(g["mean"], g["threshold_mean"])
        self.assertFalse(g["passed"])
        # the gate cells: the whole mean is large but the gate cells (seeds 10, 11) gain less than a tenth of their reference
        mixed = [0.4 if r == "design" else 0.0 for r in ROLES]
        g = R.gate_stat(mixed, self.ref, ROLES)
        self.assertGreaterEqual(g["mean"], 0.1)
        self.assertFalse(g["passed"])
        self.assertAlmostEqual(g["gate_cells_mean"], 0.0)
        self.assertAlmostEqual(g["design_cells_mean"], 0.4)
        # the threshold of the gate cells is a tenth of the reference over the gate cells only
        ref = [2.0 if r == "gate" else 1.0 for r in ROLES]
        g = R.gate_stat([0.16] * 12, ref, ROLES)
        self.assertAlmostEqual(g["gate_cells_threshold"], 0.2)
        self.assertAlmostEqual(g["threshold_mean"], 0.15)
        self.assertGreaterEqual(g["mean"], g["threshold_mean"])
        self.assertFalse(g["passed"])
        self.assertAlmostEqual(g["relative_gain"], 0.16 / 1.5)                                    # the mean over the mean of the reference
        self.assertTrue(R.gate_stat([0.2] * 12, ref, ROLES)["passed"])

    def test_the_bound_is_that_of_the_earlier_gates(self):
        v = [0.3, 0.1, 0.5, 0.2, 0.4, 0.0, 0.25, 0.35, 0.15, 0.45, 0.05, 0.3]
        self.assertEqual(R.stat(v)["lower"], E3.bootstrap_lower(v))
        self.assertAlmostEqual(R.stat(v)["mean"], sum(v) / 12)
        import m0b_gate
        self.assertEqual(R.stat(v)["lower"], m0b_gate.bootstrap_lower(v))


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = small_cells()
        cls.res, cls.final = R.analyse(NAMES, cls.data, m=4)

    def test_the_table_has_the_registered_arms_and_the_values_are_the_evaluation_of_each_cell(self):
        r = self.res
        d = self.data[4]
        p = E3.perms(4, *d["gain"].shape)
        t = r["table"][NAMES[4]]
        self.assertAlmostEqual(t["random"], E3.cell_pg(d, p, np.zeros(d["gain"].shape), None), places=12)
        self.assertAlmostEqual(t["cover"], E3.cell_pg_cover(d, p), places=12)
        self.assertAlmostEqual(t["b3"], E3.cell_pg(d, p, E3.scores_hand_rule(d), 4), places=12)
        self.assertAlmostEqual(t["oracle"], EV.cell_pg_oracle(d), places=12)
        self.assertAlmostEqual(t["oracle_cascade"], E3.cell_pg_oracle_in_cascade(d, p, 4), places=12)
        self.assertEqual(t["role"], "gate")
        self.assertEqual(r["roles"], ROLES)
        self.assertEqual([r["table"][c]["role"] for c in NAMES], ROLES)
        self.assertEqual(t["costs"], E3.costs(d, 4))
        # B2 pays nothing for scoring, B3 and L3 pay S; checked on every cell (the values of cell 4 are 0 for B2 and B3)
        for c in NAMES:
            u = r["table"][c]
            self.assertGreater(u["costs"]["s"], 0)
            self.assertAlmostEqual(u["rate"]["B2"], u["cover"], places=12)
            self.assertAlmostEqual(u["rate"]["B3"], u["b3"] * u["costs"]["c0"] / (u["costs"]["c0"] + u["costs"]["s"]), places=12)
            self.assertAlmostEqual(u["rate"]["L3"], u["l3"] * u["costs"]["c0"] / (u["costs"]["c0"] + u["costs"]["s"]), places=12)
        self.assertGreater(sum(r["table"][c]["cover"] > 0 for c in NAMES), 6)
        self.assertGreater(sum(r["table"][c]["b3"] > 0 for c in NAMES), 6)
        self.assertEqual(r["cells"], NAMES)
        self.assertEqual((r["M"], r["perm_seed"], r["n_perm"]), (4, 20261022, 20))

    def test_l3_of_a_cell_is_scored_by_the_model_that_did_not_see_the_cell(self):
        r = self.res
        i = 7
        others = self.data[:i] + self.data[i + 1:]
        t, _ = E3.fit_h3(others)
        d = self.data[i]
        p = E3.perms(i, *d["gain"].shape)
        want = E3.cell_pg(d, p, E3.scores_h3(LS3.H3Model(t), d), 4)
        self.assertAlmostEqual(r["table"][NAMES[i]]["l3"], want, places=12)
        self.assertEqual(r["loco"]["w"][i], [float(x) for x in t["w"]])
        self.assertNotEqual(r["loco"]["w"][i], [float(x) for x in self.final["w"]])                # the final model has seen the cell
        # every cell: the model of the other eleven, not the final one; and the two models do give different values on some cell
        seen = 0
        for j, c in enumerate(NAMES):
            tj, _ = E3.fit_h3(self.data[:j] + self.data[j + 1:])
            dj = self.data[j]
            pj = E3.perms(j, *dj["gain"].shape)
            self.assertAlmostEqual(r["table"][c]["l3"], E3.cell_pg(dj, pj, E3.scores_h3(LS3.H3Model(tj), dj), 4), places=12, msg=c)
            if abs(E3.cell_pg(dj, pj, E3.scores_h3(LS3.H3Model(self.final), dj), 4) - r["table"][c]["l3"]) > 1e-9:
                seen += 1
        self.assertGreater(seen, 0)

    def test_the_nine_feature_diagnostic_is_the_hand_features_alone(self):
        i = 2
        others = self.data[:i] + self.data[i + 1:]
        mean, std, w, _ = E3.fit_linear(others, range(9))
        d = self.data[i]
        p = E3.perms(i, *d["gain"].shape)
        sc = E3.scores_linear(d, range(9), mean, std, w)
        self.assertAlmostEqual(self.res["table"][NAMES[i]]["nine"], E3.cell_pg(d, p, sc, None), places=12)
        self.assertAlmostEqual(self.res["table"][NAMES[i]]["nine_cascade"], E3.cell_pg(d, p, sc, 4), places=12)

    def test_the_gates_are_the_rate_differences_and_the_reference_of_l3_depends_on_b3(self):
        r = self.res
        rate = r["rate"]
        want = R.gate_stat([x - y for x, y in zip(rate["B3"], rate["B2"])], rate["B2"], r["roles"])
        self.assertEqual(r["g_b3"], want)
        ref = "B3" if want["passed"] else "B2"
        self.assertEqual(r["g_l3"]["ref"], ref)
        self.assertEqual(r["g_l3"], dict(R.gate_stat([x - y for x, y in zip(rate["L3"], rate[ref])], rate[ref], r["roles"]), ref=ref))
        self.assertEqual(r["passed"], bool(r["g_b3"]["passed"] or r["g_l3"]["passed"]))
        self.assertEqual(r["arms"], ["B2"] + (["B3"] if r["g_b3"]["passed"] else []) + (["L3"] if r["g_l3"]["passed"] else []))

    def test_the_final_model_is_trained_on_all_twelve_cells(self):
        t, info = E3.fit_h3(self.data)
        for k in ("mean", "std", "w"):
            self.assertTrue(np.array_equal(self.final[k], t[k]))
        self.assertEqual(self.res["final"]["w"], [float(x) for x in t["w"]])
        self.assertEqual(self.res["final"]["features"], LS3.H3_NAMES)
        self.assertEqual(self.res["loco"]["g_gain_weight_range"], [min(w[9] for w in self.res["loco"]["w"]), max(w[9] for w in self.res["loco"]["w"])])
        self.assertEqual(len(self.res["loco"]["w"]), 12)
        self.assertTrue(all(self.res["loco"]["fit_success"]) and all(self.res["loco"]["nine_fit_success"]))

    def test_the_random_pick_below_the_coverage_is_counted(self):
        r = self.res
        self.assertEqual(r["random_below_cover"], sum(1 for c in NAMES if r["table"][c]["random"] < r["table"][c]["cover"]))
        self.assertEqual(set(r["means"]), {"random", "cover", "b3", "l3", "oracle", "oracle_cascade", "nine", "nine_cascade"})
        self.assertAlmostEqual(r["means"]["b3"], sum(r["table"][c]["b3"] for c in NAMES) / 12, places=12)

    def test_a_signal_in_g_gain_passes_the_first_gate_and_noise_passes_nothing(self):
        # the gain is a function of g_gain: B3 (and a model on g_gain) find it, the coverage cannot
        sig = []
        for i in range(12):
            d = fake_cell(600 + i, S=8, G_=16)
            d["gain"] = np.where(d["ggain"] >= 2, 2, 0).astype(np.int16)
            d["hand"][:, :, 0] = np.random.RandomState(i).randint(0, 9, d["gain"].shape)             # the coverage knows nothing
            d["t_greedy"] = np.full(d["gain"].shape, 0.001)
            d["t_feat"] = np.full(d["gain"].shape[0], 0.002)
            d["t_sub"] = np.full((d["gain"].shape[0], 4), 0.2)
            sig.append(d)
        r, _ = R.analyse(NAMES, sig, m=8)
        self.assertTrue(r["g_b3"]["passed"], r["g_b3"])
        self.assertEqual(r["g_l3"]["ref"], "B3")
        self.assertEqual(r["arms"][:2], ["B2", "B3"])
        none = []
        for i in range(12):
            d = fake_cell(700 + i, S=8, G_=16, informative=False)
            d["gain"] = (np.random.RandomState(70 + i).rand(8, 16) < 0.2).astype(np.int16)
            none.append(d)
        r, _ = R.analyse(NAMES, none, m=8)
        self.assertFalse(r["g_b3"]["passed"], r["g_b3"])
        self.assertFalse(r["g_l3"]["passed"], r["g_l3"])
        self.assertFalse(r["passed"])
        self.assertEqual(r["arms"], ["B2"])
        self.assertEqual(r["g_l3"]["ref"], "B2")


class Select(unittest.TestCase):
    def files(self, tmp, bad=None):
        gd = os.path.join(tmp, "g")
        os.makedirs(gd)
        mf = {"cells": {}, "bad": []}
        for (root, cell), name, d in zip(R.SPENT, NAMES, small_cells(S=6, G_=12)):
            p = R.G.G3C.group_path(gd, root, cell)
            EV.save(p, d, {"root": root, "cell": cell})
            mf["cells"][name] = {"file": os.path.basename(p), "sha256": R.G.sha256_file(p), "d2_ok": True}
        if bad:
            bad(mf, gd)
        mp = os.path.join(tmp, "manifest.json")
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(mf, f)
        return gd, mp

    def test_the_command_writes_the_result_and_the_final_weights_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            gd, mp = self.files(tmp)
            out, wo = os.path.join(tmp, "goff.json"), os.path.join(tmp, "h3.json")
            self.assertEqual(R.cmd_select(["--groups", gd, "--manifest", mp, "--out", out, "--weights-out", wo]), 0)
            with open(out, encoding="utf-8") as f:
                r = json.load(f)
            self.assertEqual(r["cells"], NAMES)
            self.assertEqual(r["M"], 16)
            self.assertEqual(r["final"]["model_id"], LS3.file_id(wo))
            self.assertEqual(r["final"]["weights_sha256"], R.B.sha256_file(wo))
            self.assertEqual(r["manifest_sha256"], R.B.sha256_file(mp))
            self.assertTrue(LS3.H3Model.load(wo).id.startswith("h3-"))
            self.assertEqual(sorted(r["arms"])[0], "B2")
            for args in ([out, wo], [os.path.join(tmp, "x.json"), wo], [out, os.path.join(tmp, "y.json")]):
                with self.assertRaises(SystemExit):
                    R.cmd_select(["--groups", gd, "--manifest", mp, "--out", args[0], "--weights-out", args[1]])
            with self.assertRaises(SystemExit):
                R.cmd_select(["--groups", gd, "--manifest", mp])

    def test_a_file_that_is_not_the_manifests_or_fails_d2_or_is_missing_is_refused(self):
        def changed(mf, gd):
            p = R.G.G3C.group_path(gd, *R.SPENT[3])
            d, meta = EV.load(p)
            d["w"] = d["w"] * 2
            EV.save(p, d, meta)

        def failing(mf, gd):
            mf["cells"][NAMES[5]]["d2_ok"] = False

        def absent(mf, gd):
            del mf["cells"][NAMES[8]]

        for bad in (changed, failing, absent):
            with tempfile.TemporaryDirectory() as tmp:
                gd, mp = self.files(tmp, bad)
                with self.assertRaises(SystemExit, msg=bad.__name__):
                    R.cmd_select(["--groups", gd, "--manifest", mp, "--out", os.path.join(tmp, "o.json"), "--weights-out", os.path.join(tmp, "w.json")])
                self.assertFalse(os.path.exists(os.path.join(tmp, "o.json")))


class Freeze(unittest.TestCase):
    def setup(self, tmp, passed=True):
        wo = os.path.join(tmp, "h3.json")
        mid = LS3.save_h3(wo, h3_tensors(3))
        mp = os.path.join(tmp, "manifest.json")
        with open(mp, "w", encoding="utf-8") as f:
            json.dump({"cells": {}}, f)
        gate = {"mean": 0.1, "lower": 0.02, "passed": passed, "gate_cells_mean": 0.08}
        g = {"passed": passed, "M": 16, "arms": ["B2", "B3"] if passed else ["B2"], "final": {"model_id": mid, "weights_sha256": R.B.sha256_file(wo)},
             "manifest_sha256": R.B.sha256_file(mp), "g_b3": dict(gate), "g_l3": dict(gate, ref="B3")}
        gp = os.path.join(tmp, "goff.json")
        with open(gp, "w", encoding="utf-8") as f:
            json.dump(g, f)
        b2 = os.path.join(tmp, "b2.json")
        with open(b2, "w", encoding="utf-8") as f:
            json.dump({"k": 90, "n_draw": 128}, f)
        return {"goff": gp, "h3": wo, "manifest": mp, "out": os.path.join(tmp, "rl-data-m3d")}, mid, b2

    def argv(self, p):
        return sum(([("--" + k), v] for k, v in p.items()), [])

    def test_a_pass_writes_the_frozen_directory_and_its_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, mid, b2 = self.setup(tmp)
            with mock.patch.object(R, "B2_CONFIG", b2):
                self.assertEqual(R.cmd_freeze(self.argv(p)), 0)
            self.assertEqual(sorted(os.listdir(p["out"])), sorted([mid + ".json", "config.json", "goff.json", "data-manifest.json"]))
            with open(os.path.join(p["out"], "config.json"), encoding="utf-8") as f:
                c = json.load(f)
            self.assertEqual((c["k"], c["n_draw"], c["M"], c["arms"], c["model_id"]), (90, 128, 16, ["B2", "B3"], mid))
            self.assertEqual(c["weights_sha256"], R.B.sha256_file(os.path.join(p["out"], mid + ".json")))
            self.assertEqual(c["weights_file"], mid + ".json")
            self.assertEqual(c["goff_sha256"], R.B.sha256_file(os.path.join(p["out"], "goff.json")))
            self.assertEqual(c["data_manifest_sha256"], R.B.sha256_file(os.path.join(p["out"], "data-manifest.json")))
            self.assertEqual(c["g_off"]["g_l3"]["ref"], "B3")
            self.assertTrue(c["g_off"]["g_b3"]["passed"])
            with open(p["h3"], "rb") as a, open(os.path.join(p["out"], mid + ".json"), "rb") as b:
                self.assertEqual(a.read(), b.read())
            with mock.patch.object(R, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))                                                       # the directory exists

    def test_nothing_is_frozen_when_no_gate_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, mid, b2 = self.setup(tmp, passed=False)
            with mock.patch.object(R, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))
            self.assertFalse(os.path.exists(p["out"]))

    def test_weights_or_a_manifest_that_are_not_the_ones_of_the_gate_file_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, mid, b2 = self.setup(tmp)
            LS3.save_h3(p["h3"], h3_tensors(4))
            with mock.patch.object(R, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))
            self.assertFalse(os.path.exists(p["out"]))
        with tempfile.TemporaryDirectory() as tmp:
            p, mid, b2 = self.setup(tmp)
            with open(p["manifest"], "w", encoding="utf-8") as f:
                json.dump({"cells": {"x": 1}}, f)
            with mock.patch.object(R, "B2_CONFIG", b2), self.assertRaises(SystemExit):
                R.cmd_freeze(self.argv(p))
            self.assertFalse(os.path.exists(p["out"]))

    def test_the_arms_of_the_configuration_follow_the_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, mid, b2 = self.setup(tmp)
            with open(p["goff"], encoding="utf-8") as f:
                g = json.load(f)
            g["arms"] = ["B2", "L3"]
            with open(p["goff"], "w", encoding="utf-8") as f:
                json.dump(g, f)
            with mock.patch.object(R, "B2_CONFIG", b2):
                R.cmd_freeze(self.argv(p))
            with open(os.path.join(p["out"], "config.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["arms"], ["B2", "L3"])


class Frozen(unittest.TestCase):
    def files(self, tmp, **change):
        d = os.path.join(tmp, "m3d")
        os.makedirs(d)
        hp = os.path.join(d, "h.json")
        mid = LS3.save_h3(hp, h3_tensors(1))
        os.replace(hp, os.path.join(d, mid + ".json"))
        cfg = {"k": 90, "n_draw": 128, "M": 16, "arms": ["B2", "B3", "L3"], "model_id": mid, "weights_file": mid + ".json",
               "weights_sha256": R.B.sha256_file(os.path.join(d, mid + ".json"))}
        cfg.update(change)
        cp = os.path.join(d, "config.json")
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        b2 = os.path.join(tmp, "b2.json")
        with open(b2, "w", encoding="utf-8") as f:
            json.dump({"k": 90, "n_draw": 128}, f)
        return cp, b2, mid

    def test_the_frozen_configuration_is_read_with_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp)
            cfg, h3 = R.load_frozen(cp, b2, check_git=False)
            self.assertEqual(cfg, {"k": 90, "n_draw": 128, "M": 16, "arms": ["B2", "B3", "L3"], "model_id": mid})
            self.assertTrue(isinstance(h3, LS3.H3Model))
            self.assertEqual(h3.id, mid)

    def test_a_weights_file_that_changed_or_is_under_another_id_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp)
            p = os.path.join(os.path.dirname(cp), mid + ".json")
            with open(p, "ab") as f:
                f.write(b" ")
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, b2, check_git=False)
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp, model_id="h3-0000000000000000")
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, b2, check_git=False)
        with tempfile.TemporaryDirectory() as tmp:                                              # the file is right, the configuration names another sha256
            cp, b2, mid = self.files(tmp, weights_sha256="0" * 64)
            with self.assertRaises(SystemExit):
                R.load_frozen(cp, b2, check_git=False)

    def test_k_and_n_are_those_of_b2_the_cut_is_16_and_the_arms_are_b2_first_without_repeats(self):
        for change in ({"k": 60}, {"n_draw": 64}, {"M": 8}, {"arms": ["B3", "B2"]}, {"arms": ["B2", "B3", "B3"]}, {"arms": ["B2", "H2"]}, {"arms": []}):
            with tempfile.TemporaryDirectory() as tmp:
                cp, b2, mid = self.files(tmp, **change)
                with self.assertRaises(SystemExit, msg=change):
                    R.load_frozen(cp, b2, check_git=False)
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp, arms=["B2", "L3"])
            self.assertEqual(R.load_frozen(cp, b2, check_git=False)[0]["arms"], ["B2", "L3"])

    def test_a_read_needs_the_freeze_and_is_done_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp)
            with mock.patch.object(R.B, "frozen_ok", lambda p: False), self.assertRaises(SystemExit):
                R.load_frozen(cp, b2)
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "toy"))
            with open(os.path.join(out, "toy", "m3d.t.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            with mock.patch.object(R, "load_frozen", side_effect=AssertionError("must refuse before loading")):
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out])

    def test_a_read_writes_its_file_and_a_second_read_is_refused(self):
        inst = toy()
        with tempfile.TemporaryDirectory() as tmp:
            cp, b2, mid = self.files(tmp, k=8, n_draw=4)
            with open(b2, "w", encoding="utf-8") as f:
                json.dump({"k": 8, "n_draw": 4}, f)
            out = os.path.join(tmp, "out")
            with mock.patch.object(R, "B2_CONFIG", b2), mock.patch.object(R.B, "frozen_ok", lambda p: True), \
                    mock.patch.object(as1, "load_cell", lambda root, cell: (inst, None, None)):
                self.assertEqual(R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"]), 0)
                with open(os.path.join(out, "toy", "m3d.t.json"), encoding="utf-8") as f:
                    rd = json.load(f)
                self.assertEqual(rd["config"], {"k": 8, "n_draw": 4, "M": 16, "arms": ["B2", "B3", "L3"], "model_id": mid})
                self.assertTrue(all(rd["replay"][m]["equal"] for m in rd["config"]["arms"]))
                with self.assertRaises(SystemExit):
                    R.cmd_read(["r", "toy", "t", "--config", cp, "--out", out, "--budget-per-run", "0.02"])


class Run(unittest.TestCase):
    def test_the_arms_use_the_same_k_and_neighbourhood_count_and_their_own_scorer(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))
        out = {n: R.run_method(inst, n, CFG, 1, float("inf"), h3, max_iters=5) for n in R.ARMS}
        self.assertEqual({n: (r["k"], r["n_draw"]) for n, r in out.items()}, {"B2": (8, 8), "B3": (8, 8), "L3": (8, 8)})
        self.assertEqual(out["B2"]["info"]["scorer"], "Cover")
        self.assertEqual(out["B3"]["info"]["scorer"], "CascadeScorer")
        self.assertEqual(out["L3"]["info"]["scorer"], "CascadeScorer")
        for r in out.values():
            self.assertTrue(r["valid"])
            self.assertFalse(r["over_budget"])
            self.assertNotIn("wall", r["info"])
            self.assertEqual(r["routed"], len(r["sol"]))
        for bad in ("B0", "H2", "L2", "L"):
            with self.assertRaises(ValueError):
                R.run_method(inst, bad, CFG, 1, 1.0, h3)

    def test_b3_has_no_model_l3_has_and_both_cut_at_the_frozen_m(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))
        seen = {}

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["scorer"] = scorer
            return [], {}

        for name in ("B3", "L3"):
            with mock.patch.object(R.L2, "lns2", fake):
                R.run_method(inst, name, CFG, 1, 1.0, h3)
            s = seen["scorer"]
            self.assertTrue(isinstance(s, LS3.CascadeScorer), name)
            self.assertEqual(s.m, 4, name)
            self.assertTrue((s.h3 is h3) if name == "L3" else (s.h3 is None), name)

    def test_the_budget_of_a_cascade_run_includes_the_construction_of_its_scorer(self):
        inst = toy()
        seen = {}

        class SlowScorer:
            def __init__(self, inst, h3=None, m=16):
                import time
                time.sleep(0.4)

        def fake(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["budget"] = budget_s
            seen["scorer"] = scorer
            return [], {}

        for name in ("B3", "L3"):
            with mock.patch.object(R.LS3, "CascadeScorer", SlowScorer), mock.patch.object(R.L2, "lns2", fake):
                r = R.run_method(inst, name, CFG, 1, 1.0, None)
            self.assertLess(seen["budget"], 0.6, name)
            self.assertGreater(seen["budget"], 0.0, name)
            self.assertGreaterEqual(r["wall"], 0.4, name)
            self.assertTrue(isinstance(seen["scorer"], SlowScorer))

    def test_over_budget_is_a_wall_clock_beyond_one_and_a_quarter_budgets(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))

        def slow(inst, budget_s, k, n_draw, scorer, seed, **kw):
            import time
            time.sleep(0.3)
            return [], {}

        with mock.patch.object(R.L2, "lns2", slow):
            self.assertTrue(R.run_method(inst, "L3", CFG, 1, 0.2, h3)["over_budget"])
            self.assertFalse(R.run_method(inst, "L3", CFG, 1, 0.4, h3)["over_budget"])

    def test_over_budget_is_exactly_beyond_one_and_a_quarter_budgets_on_a_fixed_clock(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))

        class Clock:
            def __init__(self, ticks):
                self.ticks = iter(ticks)

            def perf_counter(self):
                return next(self.ticks)

        for wall, over in ((0.9, False), (1.2, False), (1.25, False), (1.26, True), (3.0, True)):
            with mock.patch.object(R.L2, "lns2", lambda *a, **kw: ([], {})), mock.patch.object(R, "time", Clock([0.0, 0.0, wall])):
                self.assertEqual(R.run_method(inst, "L3", CFG, 1, 1.0, h3)["over_budget"], over, wall)

    def test_the_iteration_cap_and_the_cut_iterations_of_a_replay_reach_every_arm(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))
        seen = {}

        def lns(inst, budget_s, k, n_draw, scorer, seed, **kw):
            seen["lns"] = kw
            return [], {}

        def b2(inst, name, cfg, seed, budget, h3, **kw):
            seen["b2"] = kw
            return {"sol": []}

        with mock.patch.object(R.L2, "lns2", lns), mock.patch.object(R.B, "run_method", b2):
            R.run_method(inst, "B3", CFG, 1, 1.0, h3, max_iters=7, skip=(2, 5))
            R.run_method(inst, "B2", CFG, 1, 1.0, h3, max_iters=7, skip=(2, 5))
        self.assertEqual((seen["lns"]["max_iters"], tuple(seen["lns"]["skip_iters"])), (7, (2, 5)))
        self.assertEqual((seen["b2"]["max_iters"], tuple(seen["b2"]["skip"])), (7, (2, 5)))

    def test_a_replay_that_gives_another_solution_is_reported_as_different(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))
        real = R.run_method

        def twisted(inst, name, cfg, seed, budget, h3, **kw):
            r = real(inst, name, cfg, seed, budget, h3, **kw)
            return dict(r, sol=[-1] + r["sol"]) if (budget == float("inf") and name == "B3") else r

        out = []
        with mock.patch.object(R, "run_method", twisted):
            res = R.read_cell(inst, "toy", CFG, h3, per_run=0.02, log=out.append)
        self.assertEqual({m: res["replay"][m]["equal"] for m in CFG["arms"]}, {"B2": True, "B3": False, "L3": True})
        self.assertTrue(any("replay B3" in s and "DIFFERENT" in s for s in out), out)

    def test_a_read_has_three_seeds_per_arm_in_the_registered_order_and_every_replay_is_equal(self):
        inst = toy()
        h3 = LS3.H3Model(h3_tensors(2))
        out = []
        res = R.read_cell(inst, "toy", CFG, h3, per_run=0.03, log=out.append)
        self.assertEqual(res["seeds"], [1, 2, 3])
        self.assertEqual(list(res["methods"]), ["B2", "B3", "L3"])
        for m in CFG["arms"]:
            self.assertEqual([r["seed"] for r in res["methods"][m]], [1, 2, 3])
            self.assertTrue(all(r["valid"] for r in res["methods"][m]))
            self.assertTrue(res["replay"][m]["equal"], m)
        self.assertEqual(res["runs"], 24)
        self.assertAlmostEqual(res["budget_s"], 0.72)
        self.assertEqual(res["config"], {k: CFG[k] for k in ("k", "n_draw", "M", "arms", "model_id")})
        order = [(int(s.split()[1]), s.split()[2]) for s in out if s.startswith("  seed")]
        self.assertEqual(order, [(s, m) for s in (1, 2, 3) for m in CFG["arms"]])
        json.dumps(res)

    def test_only_the_frozen_arms_are_read(self):
        inst = toy()
        res = R.read_cell(inst, "toy", dict(CFG, arms=["B2", "L3"]), LS3.H3Model(h3_tensors(2)), per_run=0.02, log=lambda s: None)
        self.assertEqual(list(res["methods"]), ["B2", "L3"])
        self.assertEqual(list(res["replay"]), ["B2", "L3"])

    def test_the_evaluation_process_never_imports_torch(self):
        code = ("import sys, random\n"
                "sys.path.insert(0, %r); sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
                "import numpy as np, m3d_run as R, ls3_model as LS3, ls3_eval as E3\n"
                "from test_assign_lns import sparse\n"
                "inst = sparse(random.Random(301), 24, 4, p_fail=0.2, tray_area=450.0)\n"
                "rng = np.random.default_rng(1)\n"
                "h3 = LS3.H3Model({'mean': np.zeros(10), 'std': np.ones(10), 'w': rng.standard_normal(10)})\n"
                "cfg = {'k': 8, 'n_draw': 8, 'M': 4}\n"
                "for name in ('B2', 'B3', 'L3'):\n"
                "    r = R.run_method(inst, name, cfg, 1, float('inf'), h3, max_iters=4)\n"
                "    assert r['valid']\n"
                "from test_m3d_groups import fake_cell\n"
                "names = [R.spent_name(a, b) for a, b in R.SPENT]\n"
                "R.analyse(names, [fake_cell(i, S=4, G_=10) for i in range(12)], m=4)\n"
                "assert 'torch' not in sys.modules, sorted(x for x in sys.modules if x.startswith('torch'))\n"
                "print('ok')\n") % (SCRIPTS, RL, os.path.join(REPO, "tests"))
        r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "ok"), r.stderr[-600:])


# -------------------------------------------------------------------------------------------------------------------------------- gate
def make_read(cell, vals, arms=("B2", "B3", "L3"), same=(), bad=None, score=(0.1, 0.02)):
    """A read file with the routed counts vals[arm] = [seed 1, 2, 3]; `same` names (pair, seed) where the second arm's solution is the first's."""
    methods = {}
    for m in arms:
        v = vals[m]
        methods[m] = [{"method": m, "seed": s, "routed": x, "valid": True, "over_budget": False, "k": 90, "n_draw": 128, "wall": 10.0,
                       "info": {"legalized": 0, "iters": 100 + 10 * i + (20 if m == "B2" else 0), "score_s": score[0] * 10, "rebuild_s": score[1] * 10},
                       "sol": [sum(map(ord, m)), s, x]} for i, (s, x) in enumerate(zip((1, 2, 3), v))]
    for (a, b), s in same:
        methods[b][s - 1]["sol"] = list(methods[a][s - 1]["sol"])
    rd = {"cell": cell, "seeds": [1, 2, 3], "config": {"k": 90, "n_draw": 128, "M": 16, "arms": list(arms), "model_id": "h3-x"},
          "methods": methods, "replay": {m: {"equal": True} for m in arms}}
    if bad:
        bad(rd)
    return rd


def twelve_reads(gains, arms=("B2", "B3", "L3")):
    """gains: {arm: the arm - B2 gain of each of the twelve cells (a list of 12) in the order of R.JUDGING}."""
    reads = {}
    for i, cell in enumerate(R.JUDGING):
        base = 300 + 3 * i
        b2 = [base, base + 1, base - 1]
        vals = {"B2": b2}
        for m in arms:
            if m != "B2":
                vals[m] = [x + gains[m][i] for x in b2]
        reads[cell] = make_read(cell, vals, arms)
    return reads


class Gate(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(R.classify_d(0.5, 0.01), "pass")
        self.assertEqual(R.classify_d(0.49, 0.5), "borderline")
        self.assertEqual(R.classify_d(0.8, -0.1), "borderline")
        self.assertEqual(R.classify_d(0.49, -0.1), "fail")
        self.assertEqual(R.classify_d(0.8, 0.0), "borderline")
        self.assertEqual(R.classify_e(0.01), "pass")
        self.assertEqual(R.classify_e(0.0), "fail")
        self.assertEqual(R.classify_e(-1.0), "fail")

    def test_g3d_is_l3_over_the_stronger_non_learned_arm_that_was_read(self):
        g3 = [0.5, 1.0, 0.0, 1.5, 0.5, 1.0, 0.0, 1.0, 0.5, 1.5, 1.0, 0.5]
        gl = [x + 0.7 + (0.2 if i % 2 else -0.1) for i, x in enumerate(g3)]
        g = R.gate_reads(twelve_reads({"B3": g3, "L3": gl}), ["B2", "B3", "L3"])
        self.assertTrue(g["ok"], g["problems"])
        self.assertEqual(g["g3d"]["ref"], "B3")
        order = {c: i for i, c in enumerate(R.JUDGING)}
        byc = dict(zip(g["cells"], g["g3d"]["values"]))
        for c in R.JUDGING:
            self.assertAlmostEqual(byc[c], gl[order[c]] - g3[order[c]], places=9)
        self.assertEqual(g["g3d"]["verdict"], R.classify_d(g["g3d"]["mean"], g["g3d"]["lower"]))
        self.assertEqual(g["g3e"]["verdict"], R.classify_e(g["g3e"]["lower"]))
        bye = dict(zip(g["cells"], g["g3e"]["values"]))
        for c in R.JUDGING:
            self.assertAlmostEqual(bye[c], g3[order[c]], places=9)
        # B3 not read: the reference of G3d is B2
        g = R.gate_reads(twelve_reads({"L3": gl}, arms=("B2", "L3")), ["B2", "L3"])
        self.assertTrue(g["ok"], g["problems"])
        self.assertEqual(g["g3d"]["ref"], "B2")
        self.assertIsNone(g["g3e"])
        byd = dict(zip(g["cells"], g["g3d"]["values"]))
        for c in R.JUDGING:
            self.assertAlmostEqual(byd[c], gl[order[c]], places=9)
        # L3 not read: only G3e
        g = R.gate_reads(twelve_reads({"B3": g3}, arms=("B2", "B3")), ["B2", "B3"])
        self.assertIsNone(g["g3d"])
        self.assertEqual(g["g3e"]["verdict"], R.classify_e(g["g3e"]["lower"]))
        # B2 alone is not a comparison
        g = R.gate_reads(twelve_reads({}, arms=("B2",)), ["B2"])
        self.assertTrue(g["ok"], g["problems"])
        self.assertEqual((g["g3d"], g["g3e"]), (None, None))

    def test_the_verdict_is_the_bootstrap_of_the_cell_differences(self):
        gains = [1.0, 0.5, 1.5, 1.0, 0.0, 2.0, 1.0, 0.5, 1.5, 1.0, 1.0, 0.5]
        g = R.gate_reads(twelve_reads({"B3": gains, "L3": [x + 1.0 for x in gains]}), ["B2", "B3", "L3"])
        self.assertAlmostEqual(g["g3e"]["mean"], sum(gains) / 12)
        self.assertEqual(g["g3e"]["lower"], E3.bootstrap_lower(g["g3e"]["values"]))
        self.assertEqual(g["g3d"]["lower"], E3.bootstrap_lower(g["g3d"]["values"]))
        self.assertAlmostEqual(g["g3d"]["mean"], 1.0)
        self.assertEqual(g["g3d"]["verdict"], "pass")
        self.assertEqual((g["seed"], g["draws"], g["pass_mean"]), (20260925, 10000, 0.5))

    def test_values_are_the_means_over_the_three_seeds(self):
        g = R.gate_reads(twelve_reads({"B3": [3.0] * 12, "L3": [1.0] * 12}), ["B2", "B3", "L3"])
        self.assertEqual(g["cells"], sorted(R.JUDGING))
        i = g["cells"].index("f3-n500-s13")
        k = R.JUDGING.index("f3-n500-s13")
        base = 300 + 3 * k
        self.assertAlmostEqual(g["values"]["B2"][i], base + 0.0, places=9)                       # (base + base + 1 + base - 1) / 3
        self.assertAlmostEqual(g["values"]["B3"][i], base + 3.0, places=9)
        self.assertAlmostEqual(g["values"]["L3"][i], base + 1.0, places=9)

    def test_the_report_items(self):
        reads = twelve_reads({"B3": [1.0] * 12, "L3": [2.0] * 12})
        for c in R.JUDGING[:5]:
            for s in (1, 2):
                reads[c]["methods"]["L3"][s - 1]["sol"] = list(reads[c]["methods"]["B3"][s - 1]["sol"])
        g = R.gate_reads(reads, ["B2", "B3", "L3"])
        self.assertEqual(g["same_solution"], {"B3-B2": {"pairs": 0, "of": 36}, "L3-B2": {"pairs": 0, "of": 36}, "L3-B3": {"pairs": 10, "of": 36}})
        self.assertAlmostEqual(g["iters"]["B3"], 110.0)
        self.assertAlmostEqual(g["iters"]["B2"], 130.0)
        self.assertAlmostEqual(g["score_share"]["L3"], 0.12, places=9)                                # (1.0 + 0.2) / 10 s
        self.assertEqual(sorted(g["by_seed"]["B3"]), ["12", "13", "14", "15"])
        self.assertFalse(g["weak_power"])
        reads = twelve_reads({"B3": [1.0] * 12, "L3": [2.0] * 12})
        for rd in reads.values():
            del rd["methods"]["B3"][0]["info"]["score_s"]
        self.assertIsNone(R.gate_reads(reads, ["B2", "B3", "L3"])["score_share"]["B3"])

    def test_a_run_that_is_not_clean_is_a_problem(self):
        def invalid(rd):
            rd["methods"]["L3"][1]["valid"] = False

        def over(rd):
            rd["methods"]["B2"][2]["over_budget"] = True

        def legalized(rd):
            rd["methods"]["B3"][0]["info"]["legalized"] = 2

        def replay(rd):
            rd["replay"]["B3"]["equal"] = False

        def no_replay(rd):
            del rd["replay"]["L3"]

        def few(rd):
            rd["methods"]["B3"].pop()

        def other_k(rd):
            rd["methods"]["B3"][0]["k"] = 60

        def other_n(rd):
            rd["methods"]["L3"][2]["n_draw"] = 64

        def config(rd):
            rd["config"]["model_id"] = "h3-y"

        def no_arm(rd):
            del rd["methods"]["B3"]

        def other_arms(rd):
            rd["config"]["arms"] = ["B2", "L3", "B3"]

        for bad, word in ((invalid, "valid"), (over, "over_budget"), (legalized, "legalized"), (replay, "replay"), (no_replay, "replay"), (few, "has 2 runs"),
                          (other_k, "k 60"), (other_n, "N 64"), (config, "another configuration"), (other_arms, "another configuration"), (no_arm, "has 0 runs")):
            reads = twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12})
            bad(reads["f5-n500-s14"])
            g = R.gate_reads(reads, ["B2", "B3", "L3"])
            self.assertFalse(g["ok"], word)
            self.assertTrue(any(word in p and "f5-n500-s14" in p for p in g["problems"]), (word, g["problems"]))
        self.assertTrue(R.gate_reads(twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12}), ["B2", "B3", "L3"])["ok"])

    def test_a_missing_or_foreign_cell_and_other_frozen_arms_are_problems(self):
        reads = twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12})
        del reads["f1-n500-s15"]
        g = R.gate_reads(reads, ["B2", "B3", "L3"])
        self.assertFalse(g["ok"])
        self.assertTrue(any("f1-n500-s15" in p and "not read" in p for p in g["problems"]))
        reads = twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12})
        reads["f1-n500-s9"] = reads["f1-n500-s12"]
        g = R.gate_reads(reads, ["B2", "B3", "L3"])
        self.assertTrue(any("f1-n500-s9" in p and "not a judging cell" in p for p in g["problems"]))
        g = R.gate_reads(twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12}), ["B2", "B3"])             # the reads hold an arm the freeze did not name
        self.assertEqual(sum("another configuration" in p for p in g["problems"]), 12)

    def test_fewer_than_ten_cells_is_weak_power(self):
        reads = twelve_reads({"B3": [1.0] * 12, "L3": [1.0] * 12})
        for n, weak in ((9, True), (10, False), (12, False)):
            g = R.gate_reads({c: reads[c] for c in R.JUDGING[:n]}, ["B2", "B3", "L3"], expected=R.JUDGING[:n])
            self.assertEqual(g["weak_power"], weak, n)
            self.assertEqual(len(g["cells"]), n)

    def test_the_freeze_has_to_come_before_the_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = os.path.join(tmp, "repo")
            os.makedirs(os.path.join(repo, "m3d"))
            cp = os.path.join(repo, "m3d", "config.json")
            git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            subprocess.run(["git", "-C", repo, "init", "-q"], check=True)
            with open(cp, "w", encoding="utf-8") as f:
                f.write("{}\n")
            with open(os.path.join(repo, "other.txt"), "w", encoding="utf-8") as f:
                f.write("x\n")
            subprocess.run(git + ["add", "other.txt"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", "other"], check=True)
            reads = []
            for cell in ("a", "b"):
                os.makedirs(os.path.join(tmp, "reads", cell))
                p = os.path.join(tmp, "reads", cell, "m3d.t.json")
                with open(p, "w", encoding="utf-8") as f:
                    f.write("{}")
                reads.append(p)
            with mock.patch.object(R, "REPO", repo), mock.patch.object(R.B, "frozen_ok", lambda p: True):
                self.assertTrue(R.freeze_before_reads(cp, reads))
                subprocess.run(git + ["add", "m3d"], check=True)
                subprocess.run(git + ["commit", "-q", "-m", "freeze", "--date", "2030-01-01T00:00:00"], check=True,
                               env=dict(os.environ, GIT_COMMITTER_DATE="2030-01-01T00:00:00"))
                bad = R.freeze_before_reads(cp, reads)
                self.assertEqual(len(bad), 2, bad)
                self.assertTrue(all("before the freeze" in b for b in bad))
                subprocess.run(git + ["commit", "-q", "--amend", "-m", "freeze"], check=True, env=dict(os.environ, GIT_COMMITTER_DATE="2001-01-01T00:00:00"))
                self.assertEqual(R.freeze_before_reads(cp, reads), [])
            with mock.patch.object(R, "REPO", repo), mock.patch.object(R.B, "frozen_ok", lambda p: False):
                self.assertEqual(R.freeze_before_reads(cp, reads), ["the frozen directory is not committed and unchanged"])

    def test_the_command_reads_the_cells_of_the_root_writes_once_and_exits_nonzero_on_a_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, reads_dir = os.path.join(tmp, "root"), os.path.join(tmp, "reads")
            reads = twelve_reads({"B3": [1.0] * 12, "L3": [2.0] * 12})
            for c, rd in reads.items():
                os.makedirs(os.path.join(root, c))
                os.makedirs(os.path.join(reads_dir, c))
                with open(os.path.join(reads_dir, c, "m3d.t.json"), "w", encoding="utf-8") as f:
                    json.dump(rd, f)
            os.makedirs(os.path.join(root, "f1-n500-s99"))                      # a cell without a read is ignored
            cp = os.path.join(tmp, "config.json")
            with open(cp, "w", encoding="utf-8") as f:
                json.dump({"arms": ["B2", "B3", "L3"]}, f)
            out = os.path.join(tmp, "g3d.json")
            seen = []
            with mock.patch.object(as1, "refuse", lambda d: seen.append(os.path.basename(d))), mock.patch.object(R, "freeze_before_reads", lambda c, p: []):
                self.assertEqual(R.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 0)
                self.assertEqual(sorted(seen), sorted(R.JUDGING))
                with open(out, encoding="utf-8") as f:
                    g = json.load(f)
                self.assertEqual((g["arms"], g["g3d"]["verdict"], g["g3e"]["verdict"], len(g["cells"])), (["B2", "B3", "L3"], "pass", "pass", 12))
                with self.assertRaises(SystemExit):
                    R.cmd_gate([out, "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp])
            with mock.patch.object(as1, "refuse", lambda d: None), mock.patch.object(R, "freeze_before_reads", lambda c, p: ["too early"]):
                self.assertEqual(R.cmd_gate([os.path.join(tmp, "g2.json"), "--root", root, "--reads", reads_dir, "--name", "t", "--config", cp]), 1)
                with open(os.path.join(tmp, "g2.json"), encoding="utf-8") as f:
                    self.assertFalse(json.load(f)["ok"])


class Verify(unittest.TestCase):
    def gate_file(self, tmp, d="pass", e="pass", ok=True):
        p = os.path.join(tmp, "g3d.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"g3d": None if d is None else {"verdict": d}, "g3e": None if e is None else {"verdict": e}, "ok": ok}, f)
        return p

    def read_file(self, tmp, arms=("B2", "B3", "L3")):
        d = os.path.join(tmp, "out", "toy")
        os.makedirs(d)
        vals = {"B2": [102, 103, 101], "B3": [103, 104, 102], "L3": [104, 105, 103]}
        with open(os.path.join(d, "m3d.t.json"), "w", encoding="utf-8") as f:
            json.dump(make_read("toy", vals, arms), f)

    def test_the_kernel_check_is_for_a_g3d_pass_or_borderline_or_a_g3e_pass(self):
        for d, e, ok, want in (("pass", None, True, True), ("borderline", "fail", True, True), ("fail", "pass", True, True), (None, "pass", True, True),
                               ("fail", "fail", True, False), ("fail", None, True, False), (None, None, True, False), ("pass", "pass", False, False),
                               (None, "fail", True, False)):
            g = {"g3d": None if d is None else {"verdict": d}, "g3e": None if e is None else {"verdict": e}, "ok": ok}
            self.assertEqual(R.verify_allowed(g), want, (d, e, ok))

    def test_it_stops_before_the_kernel_when_it_is_not_allowed_or_the_ship_root_is_wrong(self):
        import types
        ship = types.SimpleNamespace(SHIP=os.path.abspath("somewhere"))
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(sys.modules, {"ship_run": ship}):
                for d, e, ok in (("fail", "fail", True), ("pass", "pass", False)):
                    with self.assertRaises(SystemExit, msg=(d, e, ok)):
                        R.cmd_verify(["somewhere", "toy", "t", "--gate", self.gate_file(tmp, d, e, ok)])
                with self.assertRaises(SystemExit):
                    R.cmd_verify(["somewhere", "toy", "t"])
                g = self.gate_file(tmp, "borderline", "fail")
                with mock.patch.object(R.B, "verify_sols", side_effect=AssertionError("must stop at the ship root")):
                    ship.SHIP = os.path.abspath("elsewhere")
                    with self.assertRaises(SystemExit):
                        R.cmd_verify(["somewhere", "toy", "t", "--gate", g])

    def test_every_read_arm_is_sent_and_the_file_is_written_once(self):
        import types
        for arms in (("B2", "B3", "L3"), ("B2", "L3"), ("B2", "B3")):
            with tempfile.TemporaryDirectory() as tmp:
                self.read_file(tmp, arms)
                root = os.path.join(tmp, "out")
                ship = types.SimpleNamespace(SHIP=os.path.abspath(root))
                got = {}

                def fake_verify(cell, pool_f, inst, named):
                    got["named"] = named
                    return {"assignments": len(named), "kinds": [n for n, _ in named], "items": [1] * len(named), "disagreements": [],
                            "kernel_clean": [True] * len(named), "wall_s": 1.0, "files": ["a", "b"]}

                with mock.patch.dict(sys.modules, {"ship_run": ship}), mock.patch.object(R.B, "verify_sols", fake_verify), \
                        mock.patch.object(as1, "load_cell", lambda r, c: (toy(), None, None)):
                    g = self.gate_file(tmp)
                    self.assertEqual(R.cmd_verify([root, "toy", "t", "--seed", "2", "--gate", g]), 0)
                    self.assertEqual([n for n, _ in got["named"]], [a.lower() for a in arms])
                    vals = {"B2": [102, 103, 101], "B3": [103, 104, 102], "L3": [104, 105, 103]}
                    rd = make_read("toy", vals, arms)
                    self.assertEqual([s for _, s in got["named"]], [next(r["sol"] for r in rd["methods"][a] if r["seed"] == 2) for a in arms])
                    with open(os.path.join(root, "toy", "m3d.t.verify.json"), encoding="utf-8") as f:
                        v = json.load(f)
                    self.assertEqual((v["cell"], v["seed"], v["arms"]), ("toy", 2, list(arms)))
                    self.assertEqual(v["routed"], {a.lower(): vals[a][1] for a in arms})
                    with mock.patch.object(R.B, "verify_sols", side_effect=AssertionError("a second check must stop before the kernel")), \
                            self.assertRaises(SystemExit):
                        R.cmd_verify([root, "toy", "t", "--seed", "2", "--gate", g])


if __name__ == "__main__":
    unittest.main()
