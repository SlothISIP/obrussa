"""M-1b tests (docs/orders/m1b-data-order.md): the split plan, the seal on the test cells, the pool digest, the manifest, the labels,
and the generators' --open-heldout flag. No kernel call, no file under build/. Standard library only.
  python tests/test_as1.py
`scripts/as1_ablate.py` runs this file against mutated copies of the sources (AS1_RL, AS1_SCRIPTS and AS1_BENCH name the directories)."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("AS1_RL") or os.path.join(REPO, "rl")
SCRIPTS = os.environ.get("AS1_SCRIPTS") or os.path.join(REPO, "scripts")
BENCH = os.environ.get("AS1_BENCH") or os.path.join(REPO, "bench", "ship")
sys.path.insert(0, BENCH)
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RL)
import as1  # noqa: E402
import as1_collect  # noqa: E402
import families  # noqa: E402
import m0b_pool  # noqa: E402

REG = families.registry()
CELLS = as1.cells(REG)


def by(split=None, runs=None):
    return [c for c in CELLS if (split is None or c["split"] == split) and (runs is None or c["runs"] == runs)]


class Plan(unittest.TestCase):
    def test_the_plan_has_the_cells_the_order_names(self):
        got = {}
        for c in CELLS:
            got[(c["split"], c["runs"])] = got.get((c["split"], c["runs"]), 0) + 1
        self.assertEqual(got, {("fit", 25): 30, ("fit", 100): 15, ("val", 25): 10, ("val", 100): 10,
                               ("test", 25): 18, ("test", 100): 12, ("test", 250): 6, ("test", 500): 3})
        self.assertEqual(len(CELLS), 104)
        self.assertEqual(len({c["name"] for c in CELLS}), 104)

    def test_the_seeds_of_a_scale(self):
        want = {("fit", 25): [0, 1, 2, 3, 4, 5], ("fit", 100): [0, 1, 2], ("val", 25): [6, 7], ("val", 100): [6, 7],
                ("test", 25): [100, 101, 102, 103, 104, 105], ("test", 100): [100, 101, 102, 103],
                ("test", 250): [100, 101], ("test", 500): [100]}
        for (split, runs), seeds in want.items():
            self.assertEqual(sorted({c["seed"] for c in by(split, runs)}), seeds, (split, runs))

    def test_the_families_of_a_split(self):
        for c in CELLS:
            role = REG["families"][c["family"]]["role"]
            self.assertEqual(role, "heldout" if c["split"] == "test" else "train", c)
        for split, fams in (("fit", 5), ("val", 5), ("test", 3)):
            self.assertEqual(len({c["family"] for c in by(split)}), fams, split)

    def test_the_splits_share_no_seed_and_no_dev_seed_is_used(self):
        seeds = {s: {c["seed"] for c in by(s)} for s in ("fit", "val", "test")}
        self.assertEqual(seeds["fit"] & seeds["val"], set())
        self.assertEqual(seeds["fit"] & seeds["test"], set())
        self.assertEqual(seeds["val"] & seeds["test"], set())
        used = set().union(*seeds.values())
        self.assertEqual(used & set(REG["seeds"]["dev"]), set(), "the dev seeds are the M-0b cells and stay out of the plan")
        self.assertTrue(seeds["test"] <= set(REG["seeds"]["heldout"]))
        self.assertTrue(seeds["fit"] <= set(REG["seeds"]["fit"]) and seeds["val"] <= set(REG["seeds"]["val"]))

    def test_every_cell_plans_to_a_ship_of_about_its_scale(self):
        for c in CELLS:
            pc = families.plan_cell(families.family(c["family"], REG), c["runs"], REG)
            tol = max(2, math.ceil(REG["ladder"]["tolerance"] * c["runs"]))
            self.assertLessEqual(abs(pc["runs"] - c["runs"]), tol, c)

    def test_the_order_is_split_then_scale_then_family_then_seed(self):
        order = [(as1.SPLITS.index(c["split"]), c["runs"], c["family"], c["seed"]) for c in CELLS]
        self.assertEqual(order, sorted(order))

    def test_split_of_and_parse(self):
        self.assertEqual(as1.split_of("f1-n25-s0", REG), "fit")
        self.assertEqual(as1.split_of("f2-n100-s7", REG), "val")
        self.assertEqual(as1.split_of("f8-n500-s100", REG), "test")
        self.assertIsNone(as1.split_of("f1-n25-s9", REG))        # a dev cell of M-0b
        self.assertIsNone(as1.split_of("f1-n250-s6", REG))       # a scale the split does not take
        self.assertEqual(as1.parse("f6-n250-s101"), ("f6", 250, 101))
        with self.assertRaises(ValueError):
            as1.parse("f6-250-101")


class Seal(unittest.TestCase):
    def test_a_cell_is_sealed_by_its_family_or_its_seed(self):
        self.assertTrue(as1.sealed("f6-n25-s100", REG))
        self.assertTrue(as1.sealed("f1-n25-s100", REG), "a train family on a sealed seed")
        self.assertTrue(as1.sealed("f6-n25-s9", REG), "a held-out family on a dev seed")
        self.assertTrue(as1.sealed("f8-n500-s100", REG))
        for name in ("f1-n25-s0", "f5-n100-s7", "f1-n25-s9", "f3-n500-s9"):
            self.assertFalse(as1.sealed(name, REG), name)

    def test_refuse_stops_a_path_through_a_sealed_cell(self):
        for path in ("build/as1/f6-n25-s100/pool.l2.json", "D:\\x\\as1\\f7-n250-s101\\table.n1.json", "x/f1-n25-s100.scene.json",
                     "build/as1/f8-n500-s100", "rl/data/as1/test/labels.json", "a/f6-n25-s9.obrussa"):
            with self.assertRaises(SystemExit, msg=path):
                as1.refuse(path, reg=REG)
        for path in ("build/as1/f1-n25-s0/pool.l2.json", "build/m0b/f1-n25-s9/table.n1.json", "rl/data/as1/labels.json",
                     "build/as1/f5-n100-s7"):
            as1.refuse(path, reg=REG)

    def test_allow_opens_it(self):
        as1.refuse("build/as1/f6-n25-s100/pool.l2.json", allow=True, reg=REG)

    def test_load_cell_refuses_before_it_reads_anything(self):
        with self.assertRaises(SystemExit):
            as1.load_cell("no/such/root", "f7-n100-s102")
        with self.assertRaises(Exception) as cm:
            as1.load_cell("no/such/root", "f1-n25-s0")                # a fit cell is not refused: it fails on the missing file
        self.assertNotIsInstance(cm.exception, SystemExit)


def pool_of(cands, pairs=None):
    return {"format": "obrussa-pool", "k": 4, "cost": {"t_solve": 1.5, "n_try": 3}, "pairs": pairs or [{"pair": 0, "fail": {}}],
            "cands": [dict(c, id=i) for i, c in enumerate(cands)]}


C0 = {"pair": 0, "S": 10.0, "L": 9.0, "B": 2, "segs": [{"a": [0, 0, 0], "b": [1, 0, 0]}], "t_solve": 0.1, "t_verify": 1.0, "h": "aa"}
C1 = {"pair": 0, "S": 12.0, "L": 11.0, "B": 3, "segs": [{"a": [0, 0, 0], "b": [2, 0, 0]}], "t_solve": 0.2, "t_verify": 2.0, "h": "bb"}


class Digest(unittest.TestCase):
    def test_timings_and_cost_do_not_move_it(self):
        a = pool_of([C0, C1])
        b = pool_of([dict(C0, t_solve=9.9, t_verify=8.8), dict(C1, t_solve=7.7)])
        b["cost"] = {"t_solve": 99.0, "n_try": 4, "extra": 1}
        self.assertEqual(as1.pool_digest(a), as1.pool_digest(b))

    def test_key_order_does_not_move_it(self):
        a = pool_of([C0])
        b = pool_of([dict(reversed(list(C0.items())))])
        self.assertEqual(as1.pool_digest(a), as1.pool_digest(b))

    def test_what_a_run_gets_moves_it(self):
        base = as1.pool_digest(pool_of([C0, C1]))
        self.assertNotEqual(base, as1.pool_digest(pool_of([C1, C0])), "order of the candidates")
        self.assertNotEqual(base, as1.pool_digest(pool_of([C0, dict(C1, S=12.5)])), "a score")
        self.assertNotEqual(base, as1.pool_digest(pool_of([C0, dict(C1, segs=[{"a": [0, 0, 0], "b": [2, 0, 1]}])])), "a segment")
        self.assertNotEqual(base, as1.pool_digest(pool_of([C0, C1], [{"pair": 0, "fail": {"illegal:C-STRAIGHT": 1}}])), "a failure code")
        self.assertNotEqual(base, as1.pool_digest(pool_of([C0])), "a candidate fewer")

    def test_strip_is_the_one_of_the_pool_merger(self):
        p = pool_of([C0, C1])
        self.assertEqual(as1.strip_pool(p), m0b_pool.strip(p))
        self.assertEqual(as1.TIMING, m0b_pool.TIMING)


def write(d, name, obj):
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f)


def make_cell(root, name="f1-n25-s0", pool=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    write(d, name + ".scene.json", {"params": {"name": name, "zones": 1, "loads": 8, "waste": 4}, "boxes": [1, 2, 3], "ports": [1, 2]})
    write(d, name + ".groups.json", {"groups": {}})
    write(d, name + ".obrussa", "sqlite")
    write(d, name + ".obrussa.pairs.json", {"pairs": []})
    write(d, "pool.l2.json", pool or pool_of([C0, C1], [{"pair": 0, "fail": {"illegal:C-STRAIGHT": 2}},
                                                         {"pair": 1, "fail": {"illegal:C-STRAIGHT": 1, "NO_PATH": 4}}]))
    write(d, "table.n1.json", {"rows": 10, "fail": [[0, 1]], "rows_digest": "abcd", "tiers": [0, 0, 1, 2, 3], "n_timeout": 0,
                               "audit": {"asked": 200, "n_fail": 0}, "unordered_kept": 5})
    return d


class Manifest(unittest.TestCase):
    def test_a_record_counts_what_is_in_the_cell(self):
        with tempfile.TemporaryDirectory() as root:
            make_cell(root)
            r = as1.record(root, "f1-n25-s0")
        self.assertEqual((r["n_run"], r["n_cand"], r["runs_with_cand"], r["n_box"], r["n_port"]), (2, 2, 1, 3, 2))
        self.assertEqual(r["fail"], {"NO_PATH": 4, "illegal:C-STRAIGHT": 3})
        self.assertEqual((r["family"], r["runs_target"], r["seed"]), ("f1", 25, 0))
        self.assertEqual(r["table"]["rows"], 10)
        self.assertEqual(r["table"]["fail_rows"], 1)
        self.assertEqual(r["table"]["rows_digest"], "abcd")
        self.assertEqual(r["pool_digest"], as1.pool_digest(json.loads(open_pool_text())))

    def test_check_sees_a_changed_a_missing_and_a_new_file(self):
        with tempfile.TemporaryDirectory() as root:
            d = make_cell(root)
            man = {"cells": [as1.record(root, "f1-n25-s0")]}
            self.assertEqual(as1.check(root, man), [])
            write(d, "pool.l2.json", pool_of([C0]))
            self.assertEqual(as1.check(root, man), ["f1-n25-s0/pool.l2.json"])
            man = {"cells": [as1.record(root, "f1-n25-s0")]}
            os.remove(os.path.join(d, "table.n1.json"))
            self.assertEqual(as1.check(root, man), ["f1-n25-s0/table.n1.json"])
            write(d, "table.n1.json", {"rows": 10, "fail": [], "rows_digest": "abcd", "tiers": [0] * 5, "n_timeout": 0, "audit": None})
            write(d, "pool.x1.json", "new")
            diff = as1.check(root, man)
            self.assertIn("f1-n25-s0/pool.x1.json", diff)
            self.assertIn("f1-n25-s0/table.n1.json", diff)

    def test_check_sees_a_change_that_keeps_the_size(self):
        with tempfile.TemporaryDirectory() as root:
            d = make_cell(root)
            man = {"cells": [as1.record(root, "f1-n25-s0")]}
            write(d, "f1-n25-s0.obrussa", "sqlitX")
            self.assertEqual(as1.check(root, man), ["f1-n25-s0/f1-n25-s0.obrussa"])

    def test_files_that_are_not_data_are_not_covered(self):
        with tempfile.TemporaryDirectory() as root:
            d = make_cell(root)
            write(d, "f1-n25-s0.obrussa-shm", "x")
            write(d, "f1-n25-s0.obrussa-wal", "x")
            write(d, "notes.txt", "x")
            write(d, "m0b.m1.json", "{}")
            write(d, "assign.s1.jsonl", "x")
            write(d, "m0b.a1.json", "{}")
            names = as1.covered(d, "f1-n25-s0")
        self.assertIn("m0b.a1.json", names)
        for n in ("f1-n25-s0.obrussa-shm", "f1-n25-s0.obrussa-wal", "notes.txt", "m0b.m1.json", "assign.s1.jsonl"):
            self.assertNotIn(n, names)
        for n in ("f1-n25-s0.scene.json", "f1-n25-s0.obrussa", "f1-n25-s0.groups.json", "f1-n25-s0.obrussa.pairs.json", "pool.l2.json", "table.n1.json"):
            self.assertIn(n, names)


def open_pool_text():
    return json.dumps(pool_of([C0, C1], [{"pair": 0, "fail": {"illegal:C-STRAIGHT": 2}},
                                         {"pair": 1, "fail": {"illegal:C-STRAIGHT": 1, "NO_PATH": 4}}]))


class Labels(unittest.TestCase):
    def test_the_label_of_a_cell_holds_the_best_known_assignment(self):
        r = {"runs": 27, "cands": 316, "conflicts": 8664, "fill_rows": 97, "budget_s": 2.7, "bk_time_s": 60.0, "h_best": 21,
             "b_star": {"routed": 21, "method": "mk", "cost": 1.0}, "headroom": 0,
             "bk": {"routed": 21, "bound": 21.0, "proved_optimal": True, "method": "cp8", "cost": 1.0},
             "methods": {"mk": {"routed": 21, "valid": True, "sol": [5, 3]}, "cp8": {"routed": 21, "valid": True, "sol": [9, 2, 7]},
                         "queue": {"routed": 9, "valid": True, "sol": [1]}}}
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "f1-n25-s0")
            os.makedirs(d)
            write(d, "m0b.a1.json", r)
            out = as1.labels_of(root, ["f1-n25-s0"])["f1-n25-s0"]
        self.assertEqual(out["bk"], {"routed": 21, "bound": 21.0, "proved_optimal": True, "method": "cp8", "sol": [2, 7, 9]})
        self.assertEqual(out["routed"], {"cp8": 21, "mk": 21, "queue": 9})
        self.assertEqual(out["headroom"], 0)

    def test_a_skipped_method_is_listed_and_has_no_count(self):
        # the column generation is skipped above 60 runs: {"skipped": reason} has neither routed nor valid (the 100-run cells)
        r = {"runs": 105, "cands": 1200, "conflicts": 90000, "fill_rows": 300, "budget_s": 10.5, "bk_time_s": 60.0, "h_best": 70,
             "b_star": {"routed": 70, "method": "swap", "cost": 1.0}, "headroom": 0,
             "bk": {"routed": 70, "bound": 70.0, "proved_optimal": True, "method": "cp8", "cost": 1.0},
             "methods": {"swap": {"routed": 70, "valid": True, "sol": [5]}, "cp8": {"routed": 70, "valid": True, "sol": [9, 2]},
                         "colgen": {"skipped": "no time cut; runs 105 > 60"}}}
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "f1-n100-s0")
            os.makedirs(d)
            write(d, "m0b.a1.json", r)
            out = as1.labels_of(root, ["f1-n100-s0"])["f1-n100-s0"]
        self.assertEqual(out["routed"], {"cp8": 70, "swap": 70})
        self.assertEqual(out["valid"], {"cp8": True, "swap": True})
        self.assertEqual(out["skipped"], ["colgen"])


class Same(unittest.TestCase):
    def two(self, edit=None):
        with tempfile.TemporaryDirectory() as ra, tempfile.TemporaryDirectory() as rb:
            make_cell(ra)
            make_cell(rb)
            if edit:
                edit(os.path.join(rb, "f1-n25-s0"))
            return as1.same(ra, rb, "f1-n25-s0")

    def test_two_equal_builds_are_the_same_in_every_key(self):
        eq = self.two()
        self.assertEqual(set(eq), set(as1.SAME_GATE + as1.SAME_INFO))
        self.assertTrue(all(eq.values()), eq)

    def test_timings_do_not_make_a_build_different(self):
        def retime(d):
            pool = pool_of([dict(C0, t_solve=7.0, t_verify=9.0), dict(C1, t_verify=3.0)],
                           [{"pair": 0, "fail": {"illegal:C-STRAIGHT": 2}}, {"pair": 1, "fail": {"illegal:C-STRAIGHT": 1, "NO_PATH": 4}}])
            pool["cost"] = {"t_solve": 123.0}
            write(d, "pool.l2.json", pool)
        eq = self.two(retime)
        self.assertTrue(all(eq[k] for k in as1.SAME_GATE), eq)

    def test_each_gated_key_notices_its_difference(self):
        def hit(key, edit):
            eq = self.two(edit)
            self.assertFalse(eq[key], (key, eq))
            self.assertEqual([k for k, v in eq.items() if not v and k in as1.SAME_GATE][:1], [key] if key != "n_cand" else [k for k, v in eq.items() if not v][:1])
        hit("scene_sha256", lambda d: write(d, "f1-n25-s0.scene.json", {"params": {"name": "f1-n25-s0", "zones": 2}, "boxes": [1, 2, 3], "ports": [1, 2]}))
        hit("groups_sha256", lambda d: write(d, "f1-n25-s0.groups.json", {"groups": {"g": ["a"]}}))
        hit("pairs_sha256", lambda d: write(d, "f1-n25-s0.obrussa.pairs.json", {"pairs": [1]}))
        hit("pool_digest", lambda d: write(d, "pool.l2.json", pool_of([C0, dict(C1, S=13.0)], [{"pair": 0, "fail": {"illegal:C-STRAIGHT": 2}},
                                                                                            {"pair": 1, "fail": {"illegal:C-STRAIGHT": 1, "NO_PATH": 4}}])))

    def test_the_table_keys(self):
        def table(**kw):
            t = {"rows": 10, "fail": [[0, 1]], "rows_digest": "abcd", "tiers": [0, 0, 1, 2, 3], "n_timeout": 0, "audit": {"asked": 200, "n_fail": 0},
                 "unordered_kept": 5}
            t.update(kw)
            return lambda d: write(d, "table.n1.json", t)
        self.assertFalse(self.two(table(rows_digest="abce"))["rows_digest"])
        self.assertFalse(self.two(table(rows=11))["rows"])
        self.assertFalse(self.two(table(fail=[[0, 1], [1, 2]]))["fail_rows"])
        eq = self.two(table(tiers=[0, 0, 2, 1, 3], unordered_kept=6))
        self.assertFalse(eq["tiers"])
        self.assertFalse(eq["unordered_kept"])
        self.assertTrue(all(eq[k] for k in as1.SAME_GATE), "the layer counts are reported, not gated")


LOG = """== gen 23:59:00
ship f1-n25-s0: zones 1
WARN a box overlaps
BuildScene 1.1 s
== pool 00:01:00
{"cands": 3, "cost": {}, "fail": {}, "max_peak_mb": 1, "runs": 2, "runs_with_cand": 2, "wall_s": 5.0}
== table 00:03:30
{"audit": null, "kernel_wall_s": 7.5, "max_peak_mb": 2, "n_timeout": 0, "rows": 4}
== done 00:04:00
"""


class Collect(unittest.TestCase):
    def read(self, text, name="c1"):
        with tempfile.TemporaryDirectory() as d:
            if text is not None:
                with open(os.path.join(d, name + ".log"), "w", encoding="utf-8") as f:
                    f.write(text)
            return as1_collect.log_of(d, name)

    def test_the_steps_of_a_log_are_timed_across_midnight(self):
        lg = self.read(LOG)
        self.assertEqual(lg["steps"], {"gen": 120, "pool": 150, "table": 30})
        self.assertTrue(lg["done"])
        self.assertFalse(lg["failed"])
        self.assertEqual(lg["warn"], 1)
        self.assertEqual(lg["pool"]["wall_s"], 5.0)
        self.assertEqual(lg["table"]["kernel_wall_s"], 7.5)

    def test_a_failed_cell_is_not_done(self):
        lg = self.read(LOG.replace("== done 00:04:00", "== FAILED 00:04:00"))
        self.assertTrue(lg["failed"])
        self.assertFalse(lg["done"])

    def test_a_missing_log_says_so(self):
        lg = self.read(None)
        self.assertTrue(lg["missing"])
        self.assertFalse(lg["done"])


def run_py(args, env_extra=None, cwd=REPO):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-W", "ignore"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, cwd=cwd, timeout=120)


class OpenFlag(unittest.TestCase):
    """The generators refuse a sealed seed unless they are told that a split opens it."""

    def test_ship_gen_refuses_a_sealed_seed_and_builds_it_with_the_flag(self):
        gen = os.path.join(BENCH, "ship_gen.py")
        with tempfile.TemporaryDirectory() as out:
            base = [gen, "t", "--family", "f6", "--seed", "100", "--zones", "1", "--loads", "7", "--waste", "4", "--out", out]
            r = run_py(base)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("sealed", r.stderr)
            self.assertEqual(os.listdir(out), [])
            r = run_py(base + ["--open-heldout"])
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertTrue(os.path.isfile(os.path.join(out, "t.scene.json")))

    def test_ship_run_gen_refuses_a_sealed_seed_and_gets_past_the_guard_with_the_flag(self):
        run = os.path.join(SCRIPTS, "ship_run.py")
        with tempfile.TemporaryDirectory() as ships:
            env = {"SHIP_ROOT": ships, "OBRUSSA_KERNEL_EXE": os.path.join(ships, "no-kernel.exe")}
            r = run_py([run, "gen", "t1", "--family", "f6", "--runs", "25", "--seed", "100"], env)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(os.path.exists(os.path.join(ships, "t1")), "refused: nothing was made")
            run_py([run, "gen", "t2", "--family", "f6", "--runs", "25", "--seed", "100", "--open-heldout"], env)
            self.assertTrue(os.path.isfile(os.path.join(ships, "t2", "t2.scene.json")), "past the guard: the scene was written")

    def test_a_train_family_on_a_dev_seed_needs_no_flag(self):
        gen = os.path.join(BENCH, "ship_gen.py")
        with tempfile.TemporaryDirectory() as out:
            r = run_py([gen, "t", "--family", "f1", "--seed", "9", "--zones", "1", "--loads", "7", "--waste", "4", "--out", out])
            self.assertEqual(r.returncode, 0, r.stderr[-400:])


if __name__ == "__main__":
    unittest.main(verbosity=1)
