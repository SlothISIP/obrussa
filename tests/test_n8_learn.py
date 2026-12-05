"""Tests of scripts/n8_learn.py and scripts/n8_train.py (docs/orders/n8-learn250-order.md): the cells, the folds, the roots
guard, the two-root samples and kind table, the sources an arm reads, the freeze's checks, stage A's row and stage B's
rows. No kernel; toy files.
  python tests/test_n8_learn.py"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.environ.get("N8_MUT") or os.path.join(REPO, "scripts", "n8_learn.py")
SPEC = importlib.util.spec_from_file_location("n8_learn", PATH)
E = importlib.util.module_from_spec(SPEC)
sys.modules["n8_learn"] = E          # n8_train imports n8_learn: the copy under test
SPEC.loader.exec_module(E)
L, A, N3, G = E.L, E.A, E.N3, E.G


@contextlib.contextmanager
def swap(mod, **kv):
    was = {k: getattr(mod, k) for k in kv}
    for k, v in kv.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(mod, k, v)


def quiet(f, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = f(*a)
    return rc, buf.getvalue()


def write(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def toy_pairs(root, cell, kinds, n=4, fails=1):
    """A sample of n rows (fails of them failing) and its json, as n4_learn's pairs writes them."""
    d = os.path.join(root, cell)
    os.makedirs(d, exist_ok=True)
    X = np.full((n, len(L.FEATURES)), float(len(cell)))
    y = np.array([1] * fails + [0] * (n - fails), np.int8)
    p = os.path.join(d, "n4.pairs.npz")
    with open(p, "wb") as f:
        np.savez(f, X=X, y=y)
    write(os.path.join(d, "n4.pairs.json"), {"cell": cell, "kinds": kinds, "npz_sha256": L.sha256(p), "U": n,
                                              "sampled": n, "seed": 1})


def train_module():
    """n8_train from N8_TRAIN_MUT (the mutation table's copy) or scripts/, importing the n8_learn under test."""
    p = os.environ.get("N8_TRAIN_MUT") or os.path.join(REPO, "scripts", "n8_train.py")
    spec = importlib.util.spec_from_file_location("n8_train", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Cells(unittest.TestCase):
    def test_dev_is_N7s_five_and_fresh_is_seed_24(self):
        self.assertEqual(E.DEV, ("f1-n250-s9", "f2-n250-s9", "f3-n250-s9", "f4-n250-s9", "f5-n250-s9"))
        self.assertEqual(E.FRESH, ("f1-n250-s24", "f2-n250-s24", "f3-n250-s24", "f4-n250-s24", "f5-n250-s24"))
        self.assertEqual({A.scale_of(c) for c in E.DEV + E.FRESH}, {250})
        self.assertEqual(E.VERIFY_CELL, "f2-n250-s24")

    def test_fresh_seed_is_no_seed_of_the_registry_or_of_an_earlier_round(self):
        reg = A.load(os.path.join(REPO, "bench", "ship", "families.json"))["seeds"]
        used = {s for v in reg.values() for s in v} | {12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
        self.assertNotIn(24, used)

    def test_train_is_N4s_25_then_the_five(self):
        self.assertEqual(E.TRAIN, tuple(L.DEV25) + E.DEV)
        self.assertEqual(len(set(E.TRAIN)), 30)
        self.assertFalse(set(E.TRAIN) & set(E.FRESH))

    def test_best10_is_N7s(self):
        self.assertEqual(E.DEV_BEST10, {"f1-n250-s9": 181, "f2-n250-s9": 197, "f3-n250-s9": 192, "f4-n250-s9": 181,
                                        "f5-n250-s9": 173})

    def test_rows(self):
        self.assertEqual(E.ROWS, ("no-ceiling", "no-room", "claim", "limited", "no-claim"))


class Folds(unittest.TestCase):
    def test_a_fold_holds_out_the_cell_and_its_kin_only(self):
        for h in E.DEV:
            f = h.split("-")[0]
            cells = E.fold_cells(h)
            self.assertEqual(set(E.TRAIN) - set(cells), {h, "%s-n25-s9" % f, "%s-n100-s9" % f})
            self.assertEqual(len(cells), 27)
            self.assertEqual(cells, [x for x in E.TRAIN if x in cells])

    def test_a_cell_not_of_dev_has_no_fold(self):
        for c in ("f1-n250-s24", "f1-n100-s9", "f6-n250-s9"):
            with self.assertRaises(SystemExit):
                E.fold_cells(c)

    def test_kin_is_the_family_and_seed(self):
        self.assertEqual(E.kin("f3-n250-s9"), {"f3-n25-s9", "f3-n100-s9"})


class Roots(unittest.TestCase):
    def test_a_dev_cell_reads_N7s_roots_and_a_fresh_one_N8s(self):
        with tempfile.TemporaryDirectory() as t:
            with swap(E, N8_DEV=os.path.join(t, "n7"), N8_BASE=os.path.join(t, "n8"), M0B_DEV=os.path.join(t, "m0b")):
                d, f = E.roots_of("f1-n250-s9"), E.roots_of("f1-n250-s24")
                self.assertEqual(d, {"M0B": os.path.join(t, "m0b"), "N1": os.path.join(t, "n7", "n1"),
                                     "N2": os.path.join(t, "n7", "n2"), "N3": os.path.join(t, "n7", "n3")})
                self.assertEqual(f, {"M0B": os.path.join(t, "n8", "m0b"), "N1": os.path.join(t, "n8", "n1"),
                                     "N2": os.path.join(t, "n8", "n2"), "N3": os.path.join(t, "n8", "n3")})
                with self.assertRaises(SystemExit):
                    E.roots_of("f1-n100-s21")

    def test_the_guard_refuses_each_root_that_is_not_the_cells(self):
        with tempfile.TemporaryDirectory() as t:
            with swap(E, N8_BASE=t):
                want = E.roots_of("f2-n250-s24")
                with swap(A, M0B=want["M0B"], N1=want["N1"]), swap(G, N2=want["N2"]), swap(N3, N3=want["N3"]):
                    E.need_roots(["f2-n250-s24"])
                    with self.assertRaises(SystemExit):
                        E.need_roots(["f2-n250-s9"])
                for mod, k, attr in ((A, "M0B", "M0B"), (A, "N1", "N1"), (G, "N2", "N2"), (N3, "N3", "N3")):
                    good = {"M0B": want["M0B"], "N1": want["N1"]}
                    with swap(A, **good), swap(G, N2=want["N2"]), swap(N3, N3=want["N3"]), \
                            swap(mod, **{attr: os.path.join(t, "elsewhere")}):
                        with self.assertRaises(SystemExit, msg=k):
                            E.need_roots(["f2-n250-s24"])


class Samples(unittest.TestCase):
    def test_samples_and_kinds_come_from_two_roots(self):
        with tempfile.TemporaryDirectory() as t:
            n4, n8 = os.path.join(t, "n4"), os.path.join(t, "n8")
            toy_pairs(n4, "f1-n25-s9", {"a": [10, 2], "b": [4, 4]})
            toy_pairs(n8, "f1-n250-s9", {"a": [30, 6], "c": [0, 0]}, n=6, fails=2)
            with swap(E, N4DEV=n4, N8=n8):
                self.assertEqual(E.pairs_root("f1-n25-s9"), n4)
                self.assertEqual(E.pairs_root("f1-n250-s9"), n8)
                with self.assertRaises(SystemExit):
                    E.pairs_root("f1-n250-s24")
                kt = E.kind_table(["f1-n25-s9", "f1-n250-s9"])
                self.assertEqual(kt["counts"], {"a": [40, 8], "b": [4, 4], "c": [0, 0]})
                self.assertEqual(kt["q"], {"a": 0.2, "b": 1.0})
                self.assertEqual(set(kt), {"cells", "counts", "q"})
                self.assertEqual(kt["cells"], ["f1-n25-s9", "f1-n250-s9"])
                X, y = E.load_pairs("f1-n250-s9")
                self.assertEqual((X.shape[0], int(y.sum())), (6, 2))

    def test_the_trainer_takes_TRAINs_order_and_refuses_other_cells(self):
        T = train_module()
        self.assertIs(T.E, E)
        with tempfile.TemporaryDirectory() as t:
            n4, n8 = os.path.join(t, "n4"), os.path.join(t, "n8")
            toy_pairs(n4, "f2-n25-s9", {}, n=3)
            toy_pairs(n8, "f2-n250-s9", {}, n=5)
            with swap(E, N4DEV=n4, N8=n8):
                cells, X, y = T.training_set(["f2-n250-s9", "f2-n25-s9"])
                self.assertEqual(cells, ["f2-n25-s9", "f2-n250-s9"])
                self.assertEqual(len(X), 8)
                self.assertEqual(float(X[0, 0]), float(len("f2-n25-s9")))
                with self.assertRaises(SystemExit):
                    T.training_set(["f2-n250-s24"])

    def test_pairs_only_on_dev(self):
        ran = []
        with swap(E, need_roots=lambda cells: None), swap(L, cmd_pairs=lambda c: ran.append((c, L.N4, L.DEV25)) or 0):
            for c in ("f1-n250-s24", "f1-n100-s9"):
                with self.assertRaises(SystemExit):
                    E.cmd_pairs(c)
            self.assertEqual(ran, [])
            self.assertEqual(E.cmd_pairs("f4-n250-s9"), 0)
        self.assertEqual(ran, [("f4-n250-s9", E.N8, ("f4-n250-s9",))])


class Sources(unittest.TestCase):
    def fold(self, t, h, cells, grid=15, kind_cells=None):
        n8 = os.path.join(t, "n8")
        write(os.path.join(n8, "loco.json"), {"grid": grid})
        mp = os.path.join(n8, "loco", "%s.l%d.json" % (h, grid))
        write(mp, {"format": "n4-pq", "features": list(L.FEATURES), "classes": [0, 1], "baseline": 0.0, "trees": [],
                   "cells": cells, "leaves": grid})
        write(os.path.join(n8, "loco", "%s.kind.json" % h), {"cells": kind_cells if kind_cells is not None else cells})
        return n8, mp

    def test_a_dev_cell_reads_its_folds_model_of_the_chosen_grid(self):
        h = "f3-n250-s9"
        with tempfile.TemporaryDirectory() as t:
            n8, mp = self.fold(t, h, E.fold_cells(h))
            with swap(E, N8=n8):
                self.assertEqual(E.sources(h), (mp, os.path.join(n8, "loco", "%s.kind.json" % h)))

    def test_a_dev_cell_refuses_a_model_of_another_fold(self):
        h = "f3-n250-s9"
        for cells, kind in ((E.fold_cells("f1-n250-s9"), None), (list(E.TRAIN), None),
                            (E.fold_cells("f1-n250-s9"), E.fold_cells(h)),
                            (E.fold_cells(h), E.fold_cells("f2-n250-s9"))):
            with tempfile.TemporaryDirectory() as t:
                n8, _ = self.fold(t, h, cells, kind_cells=kind)
                with swap(E, N8=n8):
                    with self.assertRaises(SystemExit):
                        E.sources(h)

    def test_a_fresh_cell_reads_the_frozen_files_only_when_they_may_be_used(self):
        with swap(E, frozen_ok=lambda: ["no"]):
            with self.assertRaises(SystemExit):
                E.sources("f1-n250-s24")
        with swap(E, frozen_ok=lambda: []):
            self.assertEqual(E.sources("f1-n250-s24"), (E.frozen_files()["model"], E.frozen_files()["kind"]))
        with self.assertRaises(SystemExit):
            E.sources("f1-n100-s21")

    def test_the_frozen_files_are_rl_data_n8(self):
        self.assertEqual(E.FROZEN, os.path.join(E.REPO, "rl", "data", "n8"))
        self.assertEqual(set(E.frozen_files()), {"model", "kind", "freeze", "goff"})

    def test_frozen_ok_wants_n4s_checks_on_n8s_files_and_the_thirty_cells(self):
        with tempfile.TemporaryDirectory() as t:
            seen = []

            def fake():
                seen.append(L.FROZEN)
                return []
            write(os.path.join(t, "model.json"), {"format": "n4-pq", "features": list(L.FEATURES), "classes": [0, 1],
                                                  "baseline": 0.0, "trees": [], "cells": list(E.TRAIN)})
            write(os.path.join(t, "kind.json"), {"cells": list(E.TRAIN)})
            with swap(E, FROZEN=t), swap(L, frozen_ok=fake):
                self.assertEqual(E.frozen_ok(), [])
                self.assertEqual(seen, [t])
                write(os.path.join(t, "kind.json"), {"cells": list(E.TRAIN)[:-1]})
                self.assertEqual(len(E.frozen_ok()), 1)
                write(os.path.join(t, "model.json"), {"format": "n4-pq", "features": list(L.FEATURES),
                                                      "classes": [0, 1], "baseline": 0.0, "trees": [],
                                                      "cells": list(L.DEV25)})
                self.assertEqual(len(E.frozen_ok()), 2)
            with swap(L, frozen_ok=lambda: ["n4 says no"]), swap(E, FROZEN=t):
                self.assertEqual(E.frozen_ok(), ["n4 says no"])

    def test_ours_gives_back_n4_learns_root_and_sources(self):
        was = (L.N4, L.sources)
        with E.ours():
            self.assertEqual(L.N4, E.N8)
            self.assertIs(L.sources, E.sources)
        self.assertEqual((L.N4, L.sources), was)

    def test_old_reads_n4s_frozen_model_on_the_fresh_cells_in_its_own_root(self):
        was = (L.N4, L.FRESH, L.sources, L.FROZEN)
        with swap(E.H, need_pinned=lambda: None):
            with E.old():
                self.assertEqual((L.N4, L.FRESH), (E.N8_OLD, E.FRESH))
                self.assertIs(L.sources, was[2])
                self.assertEqual(L.FROZEN, was[3])
        self.assertEqual((L.N4, L.FRESH, L.sources, L.FROZEN), was)
        with swap(E.H, need_pinned=lambda: sys.exit("not pinned")):
            with self.assertRaises(SystemExit):
                with E.old():
                    pass


class Goff(unittest.TestCase):
    def setup(self, t, best=None, cells=None, grid=15):
        n8 = os.path.join(t, "n8")
        write(os.path.join(n8, "loco.json"), {"grid": grid, "mean": {}, "below_kind": 5, "table": {}})
        write(os.path.join(n8, "final", "model.json"), {"format": "n4-pq", "features": list(L.FEATURES),
                                                        "classes": [0, 1], "baseline": 0.0, "trees": [],
                                                        "cells": cells if cells is not None else list(E.TRAIN),
                                                        "leaves": 15, "rows": 1, "fails": 0, "params": {},
                                                        "sklearn": "x", "numpy": "y", "threads": 2})
        for x in E.DEV:
            write(os.path.join(n8, x, "n4.make.%s.json" % L.PTAG), {"model": {"id": "pq-" + x}})
        b = dict(E.DEV_BEST10, **(best or {}))
        gate = {"cell": {x: {"best10": v} for x, v in b.items()}, "pass": True, "G": {}, "G2": None,
                "attribution": {}, "vs_OM-G": {}}
        return n8, gate

    def run_goff(self, t, n8, gate):
        fro = os.path.join(t, "frozen")
        with swap(E, N8=n8, FROZEN=fro, need_roots=lambda cells: None,
                  kind_table=lambda cells: {"cells": list(cells)},
                  pairs_root=lambda x: n8), swap(L, gate=lambda cells: dict(gate)):
            for x in E.TRAIN:
                write(os.path.join(n8, x, "n4.pairs.json"), {"U": 1, "sampled": 1, "seed": 1})
            quiet(E.cmd_goff)
        return fro

    def test_goff_freezes_the_final_model_and_the_thirty_cells_kind_table(self):
        with tempfile.TemporaryDirectory() as t:
            n8, gate = self.setup(t)
            fro = self.run_goff(t, n8, gate)
            fz = A.load(os.path.join(fro, "freeze.json"))
            self.assertEqual(fz["cells"], list(E.TRAIN))
            self.assertEqual(fz["model_sha256"], L.sha256(os.path.join(fro, "model.json")))
            self.assertEqual(L.sha256(os.path.join(fro, "model.json")), L.sha256(os.path.join(n8, "final", "model.json")))
            self.assertEqual(A.load(os.path.join(fro, "kind.json"))["cells"], list(E.TRAIN))
            g = A.load(os.path.join(fro, "goff.json"))
            self.assertTrue(g["pass"])
            self.assertEqual(g["model_ids"], {x: "pq-" + x for x in E.DEV})

    def test_goff_refuses_best10_not_N7s_a_model_of_other_cells_or_another_grid(self):
        for best, cells, grid in (({"f4-n250-s9": 180}, None, 15), (None, list(L.DEV25), 15), (None, None, 63)):
            with tempfile.TemporaryDirectory() as t:
                n8, gate = self.setup(t, best, cells, grid)
                with self.assertRaises(SystemExit):
                    self.run_goff(t, n8, gate)
                self.assertFalse(os.path.exists(os.path.join(t, "frozen", "model.json")))


def gates(t, n1_pass=True, n4p=None, geo=True, cells=None):
    cells = list(cells or E.FRESH)
    n4p = n4p or {"room": 40, "frac": 0.03, "lower": 0.02, "pass": True}
    p1, p3 = os.path.join(t, "gate.n1.json"), os.path.join(t, "gate.n3.json")
    write(p1, {"scales": {"250": {"cells": cells, "G-N1": {"pass": n1_pass}}}})
    write(p3, {"scales": {"250": {"cells": cells, "G-N4p": n4p, "G-geo": {"pass": geo}}}})
    return p1, p3


class StageA(unittest.TestCase):
    def run_a(self, t, n1_pass=True, mine=None, geo=True, gate_n4p=None, b_bk=True, is_bk=True, cells=None):
        p1, p3 = gates(t, n1_pass, gate_n4p, geo, cells)
        mine = mine or {"room": 40, "frac": 0.03, "lower": 0.02, "pass": True}
        n1 = os.path.join(t, "n1")
        for x in E.FRESH:
            write(os.path.join(n1, x, "n1.ceil.%s.json" % L.PTAG), {"b_bk": b_bk, "sol_b_is_bk": is_bk})
        with swap(E, need_roots=lambda cells: None), swap(A, N1=n1), \
                swap(L, g_n4p=lambda cells: {"first": mine, "pass": mine["pass"]},
                     g_geo=lambda cells: {"pass": geo}), swap(E, g_n4=lambda cells: {"pass": True}):
            return E.stage_a(p1, p3)

    def test_the_rows_of_stage_A(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.run_a(t)[0], None)
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.run_a(t, n1_pass=False)[0], "no-ceiling")
        bad = {"room": 10, "frac": 0.008, "lower": 0.001, "pass": False}
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.run_a(t, mine=bad, gate_n4p=bad)[0], "no-room")
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self.run_a(t, geo=False)[0], "no-room")

    def test_stage_A_refuses_gates_of_other_cells_a_recount_that_differs_and_a_start_that_is_not_BK(self):
        for kw in ({"cells": E.DEV}, {"gate_n4p": {"room": 41, "frac": 0.03, "lower": 0.02, "pass": True}},
                   {"b_bk": None}, {"is_bk": False}):
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(SystemExit, msg=str(kw)):
                    self.run_a(t, **kw)

    def test_ready_wants_stage_A_to_let_the_arm_be_read_and_the_freeze(self):
        for row, frz, rc in ((None, [], 0), ("no-room", [], 1), (None, ["x"], 1)):
            with swap(E, stage_a=lambda a, b: (row, {}), frozen_ok=lambda: list(frz)):
                got, out = quiet(E.cmd_ready, "a", "b")
                self.assertEqual(got, rc)
                self.assertEqual(json.loads(out)["ready"], rc == 0)


class StageB(unittest.TestCase):
    def test_the_rows_of_stage_B(self):
        self.assertEqual(E.row_of({"pass": True, "attribution": {"positive": True}}), "claim")
        self.assertEqual(E.row_of({"pass": True, "attribution": {"positive": False}}), "limited")
        self.assertEqual(E.row_of({"pass": False, "attribution": {"positive": True}}), "no-claim")

    def test_gate_reads_the_fresh_cells_in_n8s_root(self):
        seen = []

        def fake(cells):
            seen.append((tuple(cells), L.N4, L.sources))
            return {"pass": True, "attribution": {"positive": True}}
        with swap(E, need_roots=lambda cells: None), swap(L, gate=fake):
            rc, out = quiet(E.cmd_gate)
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [(E.FRESH, E.N8, E.sources)])
        self.assertEqual(json.loads(out)["row"], "claim")

    def test_the_kernel_check_is_of_one_fresh_cell(self):
        ran = []
        with swap(E, need_roots=lambda cells: None), swap(L, cmd_verify=lambda c: ran.append((c, L.N4)) or 0):
            for c in ("f1-n250-s24", "f2-n250-s9"):
                with self.assertRaises(SystemExit):
                    E.cmd_verify(c)
            self.assertEqual(ran, [])
            self.assertEqual(E.cmd_verify("f2-n250-s24"), 0)
        self.assertEqual(ran, [("f2-n250-s24", E.N8)])

    def test_old_is_for_the_fresh_cells(self):
        ran = []
        with swap(E, need_roots=lambda cells: None), swap(E.H, need_pinned=lambda: None), \
                swap(L, cmd_make=lambda c: ran.append((c, L.N4)) or 0):
            with self.assertRaises(SystemExit):
                E.cmd_old("make", "f1-n250-s9", [])
            self.assertEqual(ran, [])
            self.assertEqual(E.cmd_old("make", "f1-n250-s24", []), 0)
        self.assertEqual(ran, [("f1-n250-s24", E.N8_OLD)])

    def test_make_repeat_and_read_run_n4_learn_in_our_roots(self):
        ran = []
        rec = lambda step: lambda c, *r: ran.append((step, c, r, L.N4, L.sources)) or 0
        with swap(E, need_roots=lambda cells: ran.append(("roots", list(cells)))),                 swap(L, cmd_make=rec("make"), cmd_repeat=rec("repeat"), cmd_read=rec("read")):
            for argv in (["make", "f3-n250-s24"], ["repeat", "f3-n250-s24"], ["read", "f3-n250-s9", "--tl", "5"]):
                with swap(sys, argv=["n8_learn.py"] + argv):
                    self.assertEqual(E.main(), 0)
        self.assertEqual(ran, [("roots", ["f3-n250-s24"]), ("make", "f3-n250-s24", (), E.N8, E.sources),
                               ("roots", ["f3-n250-s24"]), ("repeat", "f3-n250-s24", (), E.N8, E.sources),
                               ("roots", ["f3-n250-s9"]), ("read", "f3-n250-s9", (5.0, 8, 1), E.N8, E.sources)])

    def test_the_command_line(self):
        with swap(sys, argv=["n8_learn.py", "nothing"]):
            rc, _ = quiet(E.main)
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
