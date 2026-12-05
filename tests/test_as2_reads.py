"""Tests of scripts/as2_reads.py and scripts/as2_freeze.py (docs/orders/m2-agent-order.md): the determinism comparison of two evaluation files,
the per-scale summary with the paired bootstrap bounds, the gap to the best known assignment and the gap closure, and the freezing of the
selected weights into a manifest.
  python tests/test_as2_reads.py
`scripts/as2_ablate.py` runs this file against mutated copies of scripts/as2_reads.py and scripts/as2_freeze.py (AS2_SCRIPTS names the directory)."""
import copy
import json
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("AS2_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
import numpy as np  # noqa: E402
import as2_reads as R  # noqa: E402
import as2_freeze as F  # noqa: E402
import as_env as E  # noqa: E402


def cell(name, runs, routed, mk=None, hrest=None, swap=None, b_star=None, bk=None, valid=True, wall=1.0, sol=None, work=None):
    routes = {"mk": mk, "hrest": hrest, "swap": swap}
    return {"cell": name, "runs": runs, "routed": routed, "valid": valid, "wall_s": wall, "budget_s": 0.1 * runs, "sol": sol or [1, 2],
            "work": work or {"sims": 5}, "label": {"bk": bk if bk is not None else routed, "b_star": b_star if b_star is not None else routed,
                                                    "routed": {k: v for k, v in routes.items() if v is not None}}}


def ev(cells, model="as-0", sims=16):
    return {"model": model, "sims": sims, "k": 8, "cells": cells}


class Same(unittest.TestCase):
    def setUp(self):
        self.a = ev([cell("x", 25, 10), cell("y", 100, 60)])

    def test_the_same_file_has_no_difference_and_the_wall_seconds_are_not_compared(self):
        b = copy.deepcopy(self.a)
        b["cells"][0]["wall_s"] = 99.0
        self.assertEqual(R.same(self.a, b), [])

    def test_a_different_solution_routed_count_validity_or_counter_is_a_difference(self):
        for key, val in (("sol", [1, 3]), ("routed", 11), ("valid", False), ("work", {"sims": 6}), ("budget_s", 1.0), ("runs", 26), ("label", {})):
            b = copy.deepcopy(self.a)
            b["cells"][1][key] = val
            self.assertEqual(R.same(self.a, b), ["y: %s differs" % key], key)

    def test_a_different_model_sims_or_cell_set_is_a_difference(self):
        for key, val in (("model", "as-1"), ("sims", 17), ("k", 4)):
            b = copy.deepcopy(self.a)
            b[key] = val
            self.assertEqual(len(R.same(self.a, b)), 1, key)
        b = copy.deepcopy(self.a)
        b["cells"].pop()
        self.assertEqual(R.same(self.a, b), ["y: only in one file"])


class Stats(unittest.TestCase):
    def test_the_cells_are_grouped_by_scale_and_the_means_are_the_means(self):
        f = ev([cell("a", 27, 10, mk=9, hrest=10, swap=11, b_star=11, bk=12), cell("b", 25, 12, mk=11, hrest=12, swap=12, b_star=12, bk=12),
                cell("c", 101, 60, mk=58, hrest=59, swap=61, b_star=62, bk=63), cell("d", 255, 150, mk=140, hrest=145, swap=147, b_star=160, bk=162),
                cell("e", 507, 260, mk=239, b_star=254, bk=314)])
        s = R.stats([f])
        self.assertEqual(list(s), ["25", "100", "250", "500"])
        self.assertEqual((s["25"]["n"], s["25"]["agent"], s["25"]["mk"], s["25"]["hrest"], s["25"]["swap"], s["25"]["b_star"], s["25"]["bk"]), (2, 11.0, 10.0, 11.0, 11.5, 11.5, 12.0))
        self.assertEqual((s["100"]["n"], s["250"]["n"], s["500"]["n"]), (1, 1, 1))
        only = R.stats([ev([cell("a", 25, 1)])])
        self.assertEqual(list(only), ["25"])

    def test_two_files_pool_their_cells_by_scale(self):
        s = R.stats([ev([cell("a", 25, 10)]), ev([cell("b", 25, 12), cell("c", 100, 60)])])
        self.assertEqual((s["25"]["n"], s["25"]["agent"], s["100"]["n"]), (2, 11.0, 1))

    def test_the_gap_to_the_best_known_assignment_is_checked_against_five_percent(self):
        at = R.stats([ev([cell("a", 25, 19, bk=20)])])["25"]
        self.assertEqual((at["gap_bk_pct"], at["g3a"]), (5.0, True))
        over = R.stats([ev([cell("a", 25, 18, bk=20)])])["25"]
        self.assertEqual((over["gap_bk_pct"], over["g3a"]), (10.0, False))

    def test_paired_differences_count_wins_ties_and_losses_and_bound_them(self):
        up = R.stats([ev([cell("a%d" % i, 25, 11, mk=10, hrest=11, b_star=11, bk=11) for i in range(4)])])["25"]
        self.assertEqual((up["vs_mk"]["mean"], up["vs_mk"]["lower"], up["vs_mk"]["wins"], up["beats_mk"]), (1.0, 1.0, 4, True))
        self.assertEqual((up["vs_hrest"]["mean"], up["vs_hrest"]["lower"], up["vs_hrest"]["ties"], up["beats_hrest"]), (0.0, 0.0, 4, False))
        down = R.stats([ev([cell("a%d" % i, 25, 9, mk=10, b_star=11, bk=11) for i in range(4)])])["25"]
        self.assertEqual((down["vs_mk"]["lower"], down["vs_mk"]["losses"], down["beats_mk"]), (-1.0, 4, False))
        mixed = R.stats([ev([cell("a", 25, 12, mk=10), cell("b", 25, 9, mk=10), cell("c", 25, 11, mk=11), cell("d", 25, 11, mk=10)])])["25"]
        self.assertEqual((mixed["vs_mk"]["wins"], mixed["vs_mk"]["ties"], mixed["vs_mk"]["losses"], mixed["vs_mk"]["mean"]), (2, 1, 1, 0.5))
        self.assertLessEqual(mixed["vs_mk"]["lower"], mixed["vs_mk"]["mean"])
        self.assertGreater(mixed["vs_mk"]["lower"], -1.0)                                  # a bound is a mean of resampled differences, not an extreme

    def test_the_bound_is_the_one_of_the_g1b_gate(self):
        d = [1.0, -1.0, 2.0, 0.0, 3.0]
        rows = [cell("c%d" % i, 25, 10 + x, mk=10) for i, x in enumerate(d)]
        self.assertEqual(R.stats([ev(rows)])["25"]["vs_mk"]["lower"], R.bootstrap_lower(d))

    def test_a_baseline_a_label_lacks_leaves_that_comparison_out(self):
        s = R.stats([ev([cell("a", 25, 10, mk=9, hrest=9, bk=10), cell("b", 25, 10, mk=9, bk=10)])])["25"]
        self.assertIsNone(s["hrest"])
        self.assertIsNone(s["vs_hrest"])
        self.assertFalse(s["beats_hrest"])
        self.assertEqual(s["mk"], 9.0)

    def test_the_gap_closure_is_taken_from_b_star_towards_the_best_known_assignment(self):
        ok = R.stats([ev([cell("a", 500, 16, b_star=10, bk=20)])])["500"]
        self.assertEqual((ok["closure"], ok["g3b"]), (0.6, True))
        low = R.stats([ev([cell("a", 500, 14, b_star=10, bk=20)])])["500"]
        self.assertEqual((low["closure"], low["g3b"]), (0.4, False))
        half = R.stats([ev([cell("a", 500, 15, b_star=10, bk=20)])])["500"]
        self.assertEqual((half["closure"], half["g3b"]), (0.5, True))                      # exactly the registered closure counts
        no_room = R.stats([ev([cell("a", 25, 11, b_star=10, bk=10)])])["25"]
        self.assertIsNone(no_room["closure"])
        self.assertFalse(no_room["g3b"])
        under = R.stats([ev([cell("a", 500, 9, b_star=10, bk=20)] * 3)])["500"]
        self.assertEqual((under["closure"], under["g3b"]), (-0.1, False))                  # below B* is a negative closure

    def test_g3b_needs_the_bound_above_zero_not_only_the_mean_closure(self):
        rows = [cell("a", 500, 40, b_star=10, bk=20), cell("b", 500, 0, b_star=10, bk=20)]
        s = R.stats([ev(rows)])["500"]
        self.assertGreaterEqual(s["closure"], 0.5)
        self.assertLessEqual(s["vs_b_star"]["lower"], 0.0)
        self.assertFalse(s["g3b"])

    def test_invalid_solutions_and_wall_seconds_are_reported(self):
        s = R.stats([ev([cell("a", 25, 1, valid=False, wall=2.0), cell("b", 25, 1, wall=4.0), cell("c", 25, 1, wall=3.0)])])["25"]
        self.assertEqual((s["invalid"], s["wall_mean"], s["wall_max"], s["budget"]), (1, 3.0, 4.0, 2.5))


class Cli(unittest.TestCase):
    def test_same_and_stats_commands(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, out = (os.path.join(d, n) for n in ("a.json", "b.json", "o.json"))
            fa = ev([cell("x", 25, 10, mk=9, bk=10)])
            fb = copy.deepcopy(fa)
            for p, v in ((a, fa), (b, fb)):
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(v, f)
            self.assertEqual(R.main(["same", a, b]), 0)
            fb["cells"][0]["sol"] = [9]
            with open(b, "w", encoding="utf-8") as f:
                json.dump(fb, f)
            self.assertEqual(R.main(["same", a, b]), 1)
            self.assertEqual(R.main(["stats", a, "--out", out]), 0)
            with open(out, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["25"]["n"], 1)
            self.assertEqual(R.main(["nothing"]), 2)


def weights(seed):
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(sh) * 0.2).astype(np.float32) for k, sh in E.tensor_shapes().items()}


def fake_run(d, name, seed, val100, val25, selected=1, wrong_id=False):
    """A driver output directory: two rounds of weights, run.json and selected.json (the weights of round `selected`)."""
    os.makedirs(d)
    ids = []
    for r in range(2):
        os.makedirs(os.path.join(d, "r%d" % r))
        ids.append(E.save_weights(os.path.join(d, "r%d" % r, "w.json"), weights(seed + r)))
    sel = os.path.join(d, "selected.json")
    with open(os.path.join(d, "r%d" % selected, "w.json"), "rb") as f, open(sel, "wb") as g:
        g.write(f.read())
    rounds = [{"round": r, "model": ids[r], "val100": 1.0 + r if r != selected else val100, "val25": 2.0 if r != selected else val25,
               "fit100": 3.0, "invalid": 0, "val": {"100": {}}} for r in range(2)]
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"arm": name, "args": dict(arm=name, rounds=4, patience=2, min_gain=0.1, games25=8, games100=4, sims=48, lam=0.5, value_target="q",
                                              sharpen=1.0, aggregate=False, anchor=False, eval_sims=16, epochs0=80, epochs=40, out="/somewhere", workers=14),
                   "rounds": rounds, "selected_round": selected, "selected_model": "as-0000000000000000" if wrong_id else ids[selected]}, f)
    return ids[selected]


class Freeze(unittest.TestCase):
    def test_the_arm_with_the_higher_100_run_mean_wins_then_the_25_run_mean_then_the_first(self):
        rec = lambda a, b: {"val100": a, "val25": b}  # noqa: E731
        self.assertEqual(F.winner([("E", rec(62.0, 17.0)), ("EB", rec(62.5, 16.0))]), "EB")
        self.assertEqual(F.winner([("E", rec(62.0, 17.0)), ("EB", rec(62.0, 17.5))]), "EB")
        self.assertEqual(F.winner([("E", rec(62.0, 17.5)), ("EB", rec(62.0, 17.0))]), "E")
        self.assertEqual(F.winner([("EB", rec(62.0, 17.0)), ("E", rec(62.0, 17.0))]), "EB")                 # the arm named first
        self.assertEqual(F.winner([("E", rec(63.0, 10.0)), ("EB", rec(62.9, 18.0))]), "E")

    def test_the_manifest_names_the_copied_weights_by_their_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            ide = fake_run(os.path.join(d, "E"), "E", 1, 62.0, 17.0)
            idb = fake_run(os.path.join(d, "EB"), "EB", 5, 62.5, 16.5, selected=0)
            labels = os.path.join(d, "labels.json")
            with open(labels, "w", encoding="utf-8") as f:
                f.write("{}")
            ctl = os.path.join(d, "ctl.json")
            idc = E.save_weights(ctl, weights(9))
            out = os.path.join(d, "out")
            man = F.freeze([("E", os.path.join(d, "E")), ("EB", os.path.join(d, "EB"))], ctl, out, labels)
            self.assertEqual((man["arms"]["E"]["model"], man["arms"]["EB"]["model"], man["control"]["model"]), (ide, idb, idc))
            self.assertEqual((man["selected_arm"], man["selected_model"]), ("EB", idb))
            self.assertEqual((man["arms"]["E"]["selected_round"], man["arms"]["EB"]["selected_round"]), (1, 0))
            for name in ("E", "EB"):
                path = os.path.join(out, name, "model.json")
                self.assertEqual(E.model_id(path), man["arms"][name]["model"])
                self.assertEqual(F.sha256(path), man["arms"][name]["sha256"])
                with open(path, "rb") as f, open(os.path.join(d, name, "selected.json"), "rb") as g:
                    self.assertEqual(f.read(), g.read())
            self.assertEqual(F.sha256(os.path.join(out, "control", "untrained.json")), man["control"]["sha256"])
            self.assertEqual(man["labels_sha256"], F.sha256(labels))
            with open(os.path.join(out, "manifest.json"), encoding="utf-8") as f:
                on_disk = json.load(f)
            self.assertEqual(on_disk, json.loads(json.dumps(man)))
            self.assertEqual([r["round"] for r in man["arms"]["E"]["rounds"]], [0, 1])
            self.assertNotIn("val", man["arms"]["E"]["rounds"][0])
            self.assertEqual(sorted(man["arms"]["E"]["args"]), sorted(F.KEPT_ARGS))
            self.assertNotIn("out", man["arms"]["E"]["args"])

    def test_weights_that_are_not_the_ones_the_run_selected_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            fake_run(os.path.join(d, "E"), "E", 1, 62.0, 17.0, wrong_id=True)
            labels = os.path.join(d, "labels.json")
            with open(labels, "w", encoding="utf-8") as f:
                f.write("{}")
            with self.assertRaises(SystemExit):
                F.freeze([("E", os.path.join(d, "E"))], None, os.path.join(d, "out"), labels)

    def test_the_command_line_prints_the_selection(self):
        with tempfile.TemporaryDirectory() as d:
            fake_run(os.path.join(d, "E"), "E", 1, 62.0, 17.0)
            labels = os.path.join(d, "labels.json")
            with open(labels, "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertEqual(F.main(["--run", "E=" + os.path.join(d, "E"), "--out", os.path.join(d, "out"), "--labels", labels]), 0)
            self.assertTrue(os.path.exists(os.path.join(d, "out", "manifest.json")))
            self.assertFalse(os.path.exists(os.path.join(d, "out", "control")))


if __name__ == "__main__":
    unittest.main(verbosity=1)
