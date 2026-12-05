"""Tests of scripts/n5_heldout.py (docs/orders/n5-heldout-order.md): the twelve held-out cells and the pins (M-1b's plan
and manifest, the frozen files of rl/data/n4, the order's table, the ladder), the copy (every listed file checked before
any is copied and every copy after; the refusals), ready (G-N4p reported and not required; the cells, G-geo, the recounts,
the frozen files and the pins), make, repeat and read of a held-out cell (the frozen files; n4_learn's FRESH given back),
the gate's room, room_min and decision row, the cell of the kernel check, the reproduction of N-4 on a toy N-4 (its gate
recounted, its cell made and read again under another root), the pair model's diagnostic and its sum. No kernel; toy
cells in temporary directories; build/as1 is never opened (the committed manifest of rl/data/as1 and the committed frozen
files of rl/data/n4 are read).
  python tests/test_n5_heldout.py"""
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N5_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, os.path.join(REPO, "tests"))
import test_n4_learn as T4  # noqa: E402   n4_learn and N-1's to N-3's tools from scripts/; rl/ on the path
sys.path.insert(0, SCRIPTS)
import n5_heldout as H  # noqa: E402
import as1  # noqa: E402

L, A, G, N, T3 = T4.L, T4.A, T4.G, T4.N, T4.T3
quiet, swapped, write_json = T4.quiet, T4.swapped, T4.write_json
WORKERS = T4.WORKERS
FROZEN = os.path.join(REPO, "rl", "data", "n4")
ORDER = os.path.join(REPO, "docs", "orders", "n5-heldout-order.md")
LADDER = os.path.join(REPO, "scripts", "n5_ladder.sh")
CELL = "f6-n100-s100"
N4_FRESH = L.FRESH                     # n4_learn's FRESH as imported: N-4's ten fresh cells
TOY_HELD = ("f6-n100-s100", "f7-n100-s100")
CELLS = (("f6-n100-s100", 105, 1021, 83934), ("f7-n100-s100", 102, 1256, 120306), ("f8-n100-s100", 105, 1012, 56976),
         ("f6-n100-s101", 105, 1032, 91760), ("f7-n100-s101", 102, 1145, 102184), ("f8-n100-s101", 105, 1018, 61552),
         ("f6-n100-s102", 105, 1051, 91924), ("f7-n100-s102", 102, 1169, 108180), ("f8-n100-s102", 105, 1016, 59656),
         ("f6-n100-s103", 105, 1039, 98706), ("f7-n100-s103", 102, 1203, 118962), ("f8-n100-s103", 105, 1026, 64144))
#        name, runs, candidates, table rows of the twelve held-out cells, in the order they are read


def order_rows():
    """The same table as the order states it (§1.1), in a tree that carries the record."""
    rows, inside = [], False
    with open(ORDER, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("#"):
                inside = ln.startswith("### 1.1 ")
            m = re.match(r"\| (f[678]-n100-s10[0-3]) \| (\d+) \| (\d[\d,]*) \| (\d[\d,]*) \|", ln) if inside else None
            if m:
                rows.append((m.group(1),) + tuple(int(x.replace(",", "")) for x in m.groups()[1:]))
    return rows


def toy_frozen(tmp, name="frozen", cells=None):
    """The four frozen files of a hand model (trained on cells, default N-4's DEV25) in tmp/name."""
    fz = os.path.join(tmp, name)
    mp = T4.hand_model(os.path.join(fz, "model.json"), list(cells or L.DEV25), 15)
    kp = os.path.join(fz, "kind.json")
    write_json(kp, {"cells": list(L.DEV25), "counts": {}, "q": T4.KIND_Q})
    m = L.Model(mp)
    write_json(os.path.join(fz, "freeze.json"), {"model_sha256": L.sha256(mp), "model_id": m.id,
                                                 "kind_sha256": L.sha256(kp)})
    write_json(os.path.join(fz, "goff.json"), {"pass": True})
    return SimpleNamespace(fz=fz, model=mp, kind=kp, id=m.id, sha=L.sha256(mp), ksha=L.sha256(kp))


@contextlib.contextmanager
def pinned_toy(tmp, name="frozen", cells=None, **h):
    """n4_learn reads the toy's frozen files (git says they are committed) and n5_heldout pins them; h: more of H."""
    z = toy_frozen(tmp, name, cells)
    with swapped(L, FROZEN=z.fz, committed=lambda paths: True), \
            swapped(H, MODEL_ID=z.id, MODEL_SHA256=z.sha, KIND_SHA256=z.ksha, **h):
        yield z


def exits(test, fn, *a):
    with test.assertRaises(SystemExit) as cm:
        quiet(fn, *a)
    return str(cm.exception.code)


# -- the cells and the pins --------------------------------------------------------------------------------------------
class Pins(unittest.TestCase):
    def test_the_cells_are_m1bs_sealed_held_out_100_run_cells_seed_major(self):
        want = tuple("%s-n100-s%d" % (f, s) for s in (100, 101, 102, 103) for f in ("f6", "f7", "f8"))
        self.assertEqual(H.HELDOUT, want)
        self.assertEqual((H.FAM, H.SEEDS), (("f6", "f7", "f8"), (100, 101, 102, 103)))
        plan = [c["name"] for c in as1.cells() if c["split"] == "test" and c["runs"] == 100]
        self.assertEqual(sorted(plan), sorted(want))
        self.assertTrue(all(as1.sealed(x) for x in want))
        names = [c["name"] for c in A.load(H.MANIFEST)["cells"]]
        self.assertEqual([names.count(x) for x in want], [1] * 12)
        self.assertEqual(H.N4_FRESH, tuple("%s-n100-s%d" % (f, s) for s in (21, 22) for f in ("f1", "f2", "f3", "f4", "f5")))
        self.assertEqual(H.N4_FRESH, N4_FRESH)
        self.assertEqual(L.FRESH, N4_FRESH)                                  # importing n5_heldout changes nothing
        self.assertFalse(set(want) & set(L.DEV25 + L.FRESH))
        self.assertEqual((H.ROOM_K, H.METRICS), (2, ("model", "kind", "prior")))

    def test_the_pins_are_the_frozen_files_of_rl_data_n4(self):
        fz = A.load(os.path.join(FROZEN, "freeze.json"))
        self.assertEqual((H.MODEL_ID, H.MODEL_SHA256, H.KIND_SHA256),
                         ("pq-d246dac3f9fb9b33", "71e00bc3176e698ae17e80721890023d13079d2e905e8b8af0c9e35953a5a729",
                          "e1eb02113e01c4ca138c0577e8b219e2c5284ef45b497639b9657aa23a4141a6"))
        self.assertEqual((fz["model_id"], fz["model_sha256"], fz["kind_sha256"]),
                         (H.MODEL_ID, H.MODEL_SHA256, H.KIND_SHA256))
        self.assertEqual(L.sha256(os.path.join(FROZEN, "model.json")), H.MODEL_SHA256)
        self.assertEqual(L.sha256(os.path.join(FROZEN, "kind.json")), H.KIND_SHA256)
        self.assertEqual(L.Model(os.path.join(FROZEN, "model.json")).id, H.MODEL_ID)
        self.assertEqual(H.pinned(), [])
        for k, v in (("MODEL_ID", "pq-0"), ("MODEL_SHA256", "0" * 64), ("KIND_SHA256", "0" * 64)):
            with swapped(H, **{k: v}):
                self.assertEqual(H.pinned(), ["the frozen model is not %s" % H.MODEL_ID], k)
                self.assertIn("may not be used", exits(self, H.need_pinned))
        with swapped(L, frozen_ok=lambda: ["G-off did not pass"]):
            self.assertEqual(H.pinned(), ["G-off did not pass"])

    def test_the_paths_are_the_repositorys_and_the_pack_and_registry_the_manifests(self):
        self.assertEqual(os.path.normcase(H.REPO), os.path.normcase(REPO))
        self.assertEqual(H.MANIFEST, os.path.join(H.REPO, "rl", "data", "as1", "manifest.json"))
        self.assertEqual(H.PACK, os.path.join(H.REPO, "packs", "marine.dnv.v1.json"))
        self.assertEqual(H.FAMILIES, os.path.join(H.REPO, "bench", "ship", "families.json"))
        self.assertEqual(H.AS1, os.environ.get("N5_AS1") or os.path.join(H.REPO, "build", "as1"))
        m = A.load(H.MANIFEST)
        self.assertEqual((L.sha256(H.PACK), L.sha256(H.FAMILIES)), (m["pack_sha256"], m["families_sha256"]))
        self.assertTrue(L.committed([H.MANIFEST]))

    def test_the_orders_table_is_the_manifests_cells_in_this_order(self):
        rows = CELLS
        by = {c["name"]: c for c in A.load(H.MANIFEST)["cells"]}
        self.assertEqual([r[0] for r in rows], list(H.HELDOUT))
        for x, n_run, n_cand, rows_ in rows:
            self.assertEqual((n_run, n_cand, rows_), (by[x]["n_run"], by[x]["n_cand"], by[x]["table"]["rows"]), x)
        self.assertEqual(sum(r[1] for r in rows), 1248)
        if os.path.exists(ORDER):                                             # the table the numbers were copied from
            self.assertEqual(order_rows(), list(CELLS))
            with open(ORDER, encoding="utf-8") as f:
                text = f.read()
            self.assertIn(H.MODEL_ID, text)
            self.assertIn(H.MODEL_SHA256, text)

    def test_the_ladder_goes_over_the_cells_and_repeats_the_first_seeds(self):
        with open(LADDER, encoding="utf-8") as f:
            text = f.read()
        self.assertIn('FAMS="f6 f7 f8"', text)
        self.assertIn("cells() { for S in 100 101 102 103; do for F in $FAMS; do echo $F-n100-s$S; done; done; }", text)
        self.assertIn('REPEAT="%s"' % " ".join(H.HELDOUT[:3]), text)
        self.assertIn("scripts/n5_heldout.py repro f2-n100-s21 build/n4 build/n4-logs --tl 600 --workers 8 --seed 1", text)
        self.assertIn("tool_cell lread n5_heldout read \"$1\" --tl 600 --workers 8 --seed 1", text)
        self.assertTrue(text.rstrip().splitlines()[-2].startswith("esac; exit"))

    def test_the_script_is_the_one_under_test(self):
        here = os.path.normcase(os.path.abspath(SCRIPTS))
        self.assertEqual(os.path.normcase(os.path.dirname(os.path.abspath(H.__file__))), here)
        self.assertIs(H.L, L)


# -- the copy ----------------------------------------------------------------------------------------------------------
def as1_toy(tmp, cell=CELL, wal=b""):
    """A cell folder of build/as1 in tmp/as1 (three listed files, the shared memory and the write-ahead log of SQLite
    unlisted), its manifest, pack and family registry."""
    src = os.path.join(tmp, "as1", cell)
    os.makedirs(src)
    files = {"%s.obrussa" % cell: bytes(range(256)) * 8, "pool.l2.json": b'{"cands": []}\n', "table.n1.json": b'{"r": 3}\n'}
    listed = {}
    for name, raw in files.items():
        with open(os.path.join(src, name), "wb") as f:
            f.write(raw)
        listed[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    with open(os.path.join(src, "%s.obrussa-shm" % cell), "wb") as f:
        f.write(b"shared memory")
    if wal is not None:
        with open(os.path.join(src, "%s.obrussa-wal" % cell), "wb") as f:
            f.write(wal)
    pack, fams = os.path.join(tmp, "pack.json"), os.path.join(tmp, "families.json")
    for p, raw in ((pack, b'{"id": "marine.dnv.v1"}\n'), (fams, b'{"families": {}}\n')):
        with open(p, "wb") as f:
            f.write(raw)
    fam, _, s = cell.split("-")
    other = {"name": "f7-n100-s100", "family": "f7", "seed": 100, "runs_target": 100,
             "files": {"x.json": {"bytes": 1, "sha256": "0" * 64}}}
    m = {"format": "obrussa-as1-manifest", "pool_tag": "l2", "table_tag": "n1", "pack_sha256": L.sha256(pack),
         "families_sha256": L.sha256(fams),
         "cells": [other, {"name": cell, "family": fam, "seed": int(s[1:]), "runs_target": 100, "files": listed,
                           "pool_digest": "d" * 64, "n_run": 105, "n_cand": 1021}]}
    mp = os.path.join(tmp, "manifest.json")
    write_json(mp, m)
    return SimpleNamespace(src=src, files=files, manifest=mp, m=m, pack=pack, fams=fams, m0b=os.path.join(tmp, "m0b"),
                           dst=os.path.join(tmp, "m0b", cell), root=os.path.join(tmp, "as1"))


@contextlib.contextmanager
def copy_toy(**kw):
    with tempfile.TemporaryDirectory() as tmp:
        t = as1_toy(tmp, **kw)
        with swapped(H, MANIFEST=t.manifest, AS1=t.root, PACK=t.pack, FAMILIES=t.fams), swapped(A, M0B=t.m0b), \
                swapped(L, committed=lambda paths: True):
            yield t


def snap(d):
    """Every file of a folder with its bytes and its time of change."""
    out = {}
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        with open(p, "rb") as f:
            out[name] = (f.read(), os.stat(p).st_mtime_ns)
    return out


class Copy(unittest.TestCase):
    def test_the_listed_files_byte_for_byte_nothing_else_and_the_source_unchanged(self):
        with copy_toy() as t:
            before = snap(t.src)
            seen = []
            with swapped(L, committed=lambda paths: seen.append(list(paths)) or True):
                r, out = quiet(H.cmd_copy, CELL)
            self.assertEqual((r, seen), (0, [[t.manifest]]))
            self.assertEqual(sorted(os.listdir(t.dst)), sorted(t.files))
            for name, raw in t.files.items():
                with open(os.path.join(t.dst, name), "rb") as f:
                    self.assertEqual(f.read(), raw, name)
            self.assertEqual(snap(t.src), before)
            self.assertEqual(json.loads(out), {
                "cell": CELL, "from": L.rel(t.src), "to": L.rel(t.dst), "files": 3,
                "bytes": sum(len(v) for v in t.files.values()), "left": [CELL + ".obrussa-shm", CELL + ".obrussa-wal"],
                "pool_digest": "d" * 64, "n_run": 105, "n_cand": 1021})
            self.assertIn("exists", exits(self, H.cmd_copy, CELL))
            self.assertEqual(snap(t.src), before)
        with copy_toy(wal=None) as t:
            self.assertEqual(json.loads(quiet(H.cmd_copy, CELL)[1])["left"], [CELL + ".obrussa-shm"])

    def test_a_source_file_not_the_manifests_stops_the_copy_before_any_file_is_copied(self):
        for name in sorted((CELL + ".obrussa", "pool.l2.json", "table.n1.json")):
            for how in ("flip", "longer", "gone"):
                with copy_toy() as t:
                    p = os.path.join(t.src, name)
                    if how == "flip":                                       # same size, another byte
                        raw = bytearray(t.files[name])
                        raw[-2] ^= 1
                        with open(p, "wb") as f:
                            f.write(bytes(raw))
                    elif how == "longer":
                        with open(p, "ab") as f:
                            f.write(b" ")
                    else:
                        os.remove(p)
                    self.assertIn("is not the manifest's", exits(self, H.cmd_copy, CELL), (name, how))
                    self.assertFalse(os.path.exists(t.dst), (name, how))

    def test_a_write_ahead_log_with_pages_is_refused_and_an_empty_one_is_not(self):
        with copy_toy(wal=b"page") as t:
            self.assertIn("write-ahead log", exits(self, H.cmd_copy, CELL))
            self.assertFalse(os.path.exists(t.dst))
        with copy_toy(wal=b"") as t:
            self.assertEqual(quiet(H.cmd_copy, CELL)[0], 0)

    def test_another_cell_manifest_pack_or_registry_and_a_copy_not_the_manifests_are_refused(self):
        for cell in ("f1-n100-s21", "f1-n100-s9", "f6-n25-s100", "f6-n100-s104", "f6-n250-s100", "f9-n100-s100"):
            with copy_toy() as t:
                self.assertIn("not a held-out", exits(self, H.cmd_copy, cell), cell)
        tags, pack, fams = "is not M-1b's manifest", "is not the pack", "is not the family registry"
        cell_of, names = "is not of family", "are not names in its folder"
        cases = [(lambda m: m.update(format="obrussa-as2-manifest"), tags), (lambda m: m.update(pool_tag="l3"), tags),
                 (lambda m: m.update(table_tag="n2"), tags), (lambda m: m.update(pack_sha256="0" * 64), pack),
                 (lambda m: m.update(families_sha256="0" * 64), fams),
                 (lambda m: m["cells"].append(m["cells"][1]), "in the manifest 2 times"),
                 (lambda m: m["cells"].pop(1), "in the manifest 0 times"),
                 (lambda m: m["cells"][1].update(family="f7"), cell_of), (lambda m: m["cells"][1].update(seed=101), cell_of),
                 (lambda m: m["cells"][1].update(runs_target=25), cell_of), (lambda m: m["cells"][1].update(files={}), names)]
        cases += [(lambda m, n=n: m["cells"][1]["files"].update({n: {"bytes": 1, "sha256": "0" * 64}}), names)
                  for n in ("../x.json", "sub/x.json", "sub\\x.json", ".", "..")]
        for i, (fn, why) in enumerate(cases):
            with copy_toy() as t:
                m = json.loads(json.dumps(t.m))
                fn(m)
                write_json(t.manifest, m)
                self.assertIn(why, exits(self, H.cmd_copy, CELL), i)
                self.assertFalse(os.path.exists(t.dst), i)
        with copy_toy() as t, swapped(L, committed=lambda paths: False):
            self.assertIn("is not committed", exits(self, H.cmd_copy, CELL))
            self.assertFalse(os.path.exists(t.dst))
        for which, why in (("pack", pack), ("fams", fams)):
            with copy_toy() as t:
                with open(getattr(t, which), "ab") as f:
                    f.write(b" ")
                self.assertIn(why, exits(self, H.cmd_copy, CELL), which)
                self.assertFalse(os.path.exists(t.dst), which)
        with copy_toy() as t:
            real = shutil.copyfile

            def worse(a, b):
                real(a, b)
                if b.endswith("pool.l2.json"):
                    with open(b, "ab") as f:
                        f.write(b" ")
            with swapped(H.shutil, copyfile=worse):
                self.assertIn("the copy of %s is not the manifest's: pool.l2.json" % CELL, exits(self, H.cmd_copy, CELL))


# -- ready -------------------------------------------------------------------------------------------------------------
def held_cells(tmp, best=(79, 78), check=None):
    """The two toy held-out cells of 100 runs: ALL* 80, the best of the ten T4 at best, L3Z 79 (P room 0 and 1: G-N4p
    fails)."""
    for x, b in zip(TOY_HELD, best):
        T4.write_cell(tmp, x, 100, 80, (75, 70, 70, b), (70, 70, 70), (70, 70, 70), L3Z=79,
                      check=check if x == TOY_HELD[0] else None)


def gate_n3(tmp, cells=TOY_HELD, name="gate.n3.json"):
    p = os.path.join(tmp, name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(quiet(N.cmd_gate, list(cells))[1])
    return p


def ready(p):
    r, out = quiet(H.cmd_ready, p)
    o = json.loads(out)
    return r, o["why"], o


class Ready(unittest.TestCase):
    def test_ready_reports_g_n4p_and_the_room_and_needs_neither(self):
        with tempfile.TemporaryDirectory() as tmp, T4.roots(tmp), pinned_toy(tmp, HELDOUT=TOY_HELD):
            held_cells(tmp)
            r, why, o = ready(gate_n3(tmp))
            self.assertEqual((r, why, o["ready"]), (0, [], True))
            self.assertFalse(o["G-N4p"]["first"]["pass"])
            self.assertEqual(o["G-N4p"], json.loads(json.dumps(L.g_n4p(list(TOY_HELD)))))
            self.assertEqual(o["G-geo"], L.g_geo(list(TOY_HELD)))
            self.assertEqual((o["room"], o["need"], o["room_min"], o["room_enough"]), (1 + 2, 1, 2, True))
            held_cells(tmp, best=(79, 79))
            r, why, o = ready(gate_n3(tmp, name="g2.json"))
            self.assertEqual((r, why, o["room"], o["room_min"], o["room_enough"]), (0, [], 2, 2, True))   # R = room_min
            held_cells(tmp, best=(80, 79))
            r, why, o = ready(gate_n3(tmp, name="g3.json"))
            self.assertEqual((r, why, o["room"], o["room_enough"]), (0, [], 1, False))
            self.assertEqual((H.room_of(list(TOY_HELD)), H.need_of(list(TOY_HELD))), (1, 1))
            T4.write_cell(tmp, TOY_HELD[1], 1300, 80, (75, 70, 70, 79), (70, 70, 70), (70, 70, 70), L3Z=80)
            self.assertEqual(H.need_of(list(TOY_HELD)), 7)                    # ceil(0.005 x 1400) = 7

    def test_ready_needs_the_cells_the_recounts_g_geo_the_frozen_files_and_the_pins(self):
        with tempfile.TemporaryDirectory() as tmp, T4.roots(tmp), pinned_toy(tmp, HELDOUT=TOY_HELD) as z:
            held_cells(tmp)
            p = gate_n3(tmp)

            def alt(fn):
                g3 = A.load(p)
                fn(g3["scales"]["100"])
                write_json(p + ".x", g3)
                return ready(p + ".x")[:2]
            self.assertEqual(alt(lambda s: s.update(cells=list(TOY_HELD[::-1]))),
                             (1, ["gate.n3.json is not of the held-out cells"]))
            for k, v in (("room", 1), ("frac", 0.0001), ("lower", 0.0001)):
                self.assertEqual(alt(lambda s: s["G-N4p"].update({k: s["G-N4p"][k] + v})),
                                 (1, ["G-N4p recounted is not gate.n3.json's"]), k)
            self.assertEqual(alt(lambda s: s["G-N4p"].update({"pass": True})),
                             (1, ["G-N4p recounted is not gate.n3.json's"]))
            self.assertEqual(alt(lambda s: s["G-N4"].update(room=s["G-N4"]["room"] + 1)),
                             (1, ["the room recounted is not gate.n3.json's"]))
            self.assertEqual(alt(lambda s: s["G-geo"].update({"pass": False})), (1, ["G-geo fails"]))
            ck = os.path.join(tmp, "n3", TOY_HELD[0], "n3.check.u1.json")
            good = A.load(ck)
            write_json(ck, dict(good, wrong=500))                               # the files fail, gate.n3.json passes
            self.assertEqual(ready(p)[:2], (1, ["G-geo fails"]))
            write_json(ck, good)
            self.assertEqual(ready(p)[:2], (0, []))
            write_json(os.path.join(z.fz, "goff.json"), {"pass": False})
            self.assertEqual(ready(p)[:2], (1, ["G-off did not pass"]))
            write_json(os.path.join(z.fz, "goff.json"), {"pass": True})
            with swapped(L, committed=lambda paths: False):
                self.assertEqual(ready(p)[:2], (1, ["rl/data/n4 is not committed as in the tree"]))
            for k, v in (("MODEL_ID", "pq-0"), ("MODEL_SHA256", "0" * 64), ("KIND_SHA256", "0" * 64)):
                with swapped(H, **{k: v}):
                    self.assertEqual(ready(p)[:2], (1, ["the frozen model is not %s" % H.MODEL_ID]), k)
            self.assertEqual(ready(p)[:2], (0, []))
            os.rename(os.path.join(z.fz, "freeze.json"), os.path.join(z.fz, "freeze.x"))
            self.assertEqual(ready(p)[:2], (1, ["freeze.json missing"]))
            self.assertEqual(H.pinned(), ["freeze.json missing"])


# -- the gate, its row and the kernel's cell ---------------------------------------------------------------------------
def made(tmp, cell, z, **kw):
    """n4.make of a cell: only what the gate reads (the model's id and sha256, the kind table's sha256)."""
    mk = {"model": {"id": kw.get("id", z.id), "sha256": kw.get("sha", z.sha)}, "kind": {"sha256": kw.get("ksha", z.ksha)}}
    write_json(os.path.join(tmp, "n4", cell, "n4.make.u1.json"), mk)


class Gate(unittest.TestCase):
    def cells(self, tmp, z, arms1=(79, 77, 78), arms2=(71, 71, 69), all1=80, all2=80):
        """best10 78 and 70 (N-4's gate test): OM-L 79 and 71 lay one run more in each."""
        T4.write_cell(tmp, TOY_HELD[0], 100, all1, (70, 70, 70, 77), (70, 70, 78), (70, 70, 76), arms1)
        T4.write_cell(tmp, TOY_HELD[1], 100, all2, (60, 60, 60, 65), (66, 60, 60), (70, 60, 60), arms2)
        for x in TOY_HELD:
            made(tmp, x, z)
        r, out = quiet(H.cmd_gate)
        self.assertEqual(r, 0)
        return json.loads(out)

    def test_the_gate_is_n4s_with_the_room_room_min_row_and_model(self):
        with tempfile.TemporaryDirectory() as tmp, T4.roots(tmp), pinned_toy(tmp, HELDOUT=TOY_HELD) as z:
            g = self.cells(tmp, z)
            want = json.loads(json.dumps(L.gate(list(TOY_HELD))))
            self.assertEqual({k: v for k, v in g.items() if k not in ("room", "room_min", "row", "model")}, want)
            self.assertEqual((g["G"]["pass"], g["attribution"]["positive"]), (True, False))
            self.assertEqual((g["room"], g["room_min"], g["row"], g["model"]), (12, 2, "limited", z.id))
            self.assertEqual(g["room"], H.room_of(list(TOY_HELD)))
            self.assertEqual(self.cells(tmp, z, arms2=(71, 69, 69))["row"], "transfer")
            g = self.cells(tmp, z, arms1=(78, 77, 78), arms2=(70, 70, 69))
            self.assertEqual((g["G"]["pass"], g["room"], g["row"]), (False, 12, "no-transfer"))
            g = self.cells(tmp, z, arms1=(78, 77, 78), arms2=(70, 70, 69), all1=78, all2=71)
            self.assertEqual((g["room"], g["room_min"], g["row"]), (1, 2, "no-room"))
            g = self.cells(tmp, z, arms1=(78, 77, 78), arms2=(70, 70, 69), all1=78, all2=72)
            self.assertEqual((g["room"], g["room_min"], g["row"]), (2, 2, "no-transfer"))   # R = room_min

    def test_the_rows(self):
        def g(p, pos, room, rmin=14):
            return {"pass": p, "attribution": {"positive": pos}, "room": room, "room_min": rmin}
        self.assertEqual([H.row_of(g(True, True, 0)), H.row_of(g(True, False, 0)), H.row_of(g(True, True, 40))],
                         ["transfer", "limited", "transfer"])
        self.assertEqual([H.row_of(g(False, True, 14)), H.row_of(g(False, False, 13)), H.row_of(g(False, False, 15))],
                         ["no-transfer", "no-room", "no-transfer"])

    def test_the_gate_refuses_a_make_not_of_the_pinned_files_and_unpinned_files(self):
        with tempfile.TemporaryDirectory() as tmp, T4.roots(tmp), pinned_toy(tmp, HELDOUT=TOY_HELD) as z:
            self.cells(tmp, z)
            for kw in ({"id": "pq-0"}, {"sha": "0" * 64}, {"ksha": "0" * 64}):
                made(tmp, TOY_HELD[1], z, **kw)
                self.assertEqual(exits(self, H.cmd_gate), "not made by %s: %s" % (z.id, TOY_HELD[1]), kw)
                self.assertEqual(H.made_by_frozen(list(TOY_HELD)), [TOY_HELD[1]])
            made(tmp, TOY_HELD[1], z)
            self.assertEqual(H.made_by_frozen(list(TOY_HELD)), [])
            with swapped(H, MODEL_SHA256="0" * 64):
                self.assertIn("may not be used", exits(self, H.cmd_gate))
            self.assertEqual(quiet(H.cmd_gate)[0], 0)


def gate_file(tmp, ds=None, name="gate.n5.json", **kw):
    ds = ds if ds is not None else [0] * len(H.HELDOUT)
    p = os.path.join(tmp, name)
    write_json(p, dict({"cells": list(H.HELDOUT), "row": "transfer",
                        "cell": {x: {"d": d} for x, d in reversed(list(zip(H.HELDOUT, ds)))}}, **kw))
    return p


class Verify(unittest.TestCase):
    def test_the_kernels_cell_is_the_most_d_and_the_first_in_held_out_order_on_a_tie(self):
        def g(ds):
            return {"cell": {x: {"d": d} for x, d in reversed(list(zip(H.HELDOUT, ds)))}}
        self.assertEqual(H.vcell(g([0, 1, 3, 0, 2, 3, 0, 0, 0, 0, 0, 3])), H.HELDOUT[2])
        self.assertEqual(H.vcell(g([-2] * 7 + [-1] + [-3] * 4)), H.HELDOUT[7])
        self.assertEqual(H.vcell(g([0] * 12)), H.HELDOUT[0])
        self.assertEqual(H.vcell(g([0] * 11 + [1])), H.HELDOUT[11])

    def test_verify_checks_that_cell_once_with_the_frozen_files_and_gives_fresh_back(self):
        with tempfile.TemporaryDirectory() as tmp, pinned_toy(tmp):
            seen = []
            with swapped(L, cmd_verify=lambda cell: seen.append((cell, L.FRESH)) or 7):
                self.assertEqual(H.cmd_verify(gate_file(tmp, [0, 0, 0, 0, 2, 1, 2, 0, 0, 0, 0, 0])), 7)
                self.assertEqual(seen, [(H.HELDOUT[4], H.HELDOUT)])
                self.assertEqual(L.FRESH, N4_FRESH)
                for p in (gate_file(tmp, name="g1.json", row=None),
                          gate_file(tmp, name="g2.json", cells=list(H.HELDOUT[::-1])),
                          gate_file(tmp, name="g3.json", cells=list(N4_FRESH))):
                    g = A.load(p)
                    if g.get("row") is None:
                        g.pop("row")
                        write_json(p, g)
                    self.assertIn("is not this round's gate", exits(self, H.cmd_verify, p))
                with swapped(H, MODEL_ID="pq-0"):
                    self.assertIn("may not be used", exits(self, H.cmd_verify, gate_file(tmp)))
            self.assertEqual(len(seen), 1)


# -- make, repeat, read and pairs on a held-out cell -------------------------------------------------------------------
class Arms(unittest.TestCase):
    def test_make_repeat_and_read_of_a_held_out_cell_read_the_frozen_files_and_give_fresh_back(self):
        with T4.toy(T3.geo_cell(2), cell=CELL, n3=True) as t, pinned_toy(os.path.dirname(t.n4)) as z:
            self.assertIn("neither a dev 100-run cell nor a fresh one", exits(self, L.cmd_make, CELL))
            for k, v in (("MODEL_ID", "pq-0"), ("KIND_SHA256", "0" * 64)):
                with swapped(H, **{k: v}):
                    self.assertIn("may not be used", exits(self, H.cmd_make, CELL))
            self.assertFalse(os.path.exists(os.path.join(t.n4, CELL)))
            seen = []
            real = L.sources
            with swapped(L, sources=lambda cell: seen.append(L.FRESH) or real(cell)):
                self.assertEqual(quiet(H.cmd_make, CELL)[0], 0)
                self.assertEqual(L.FRESH, N4_FRESH)
                with swapped(H, MODEL_SHA256="0" * 64):
                    exits(self, H.cmd_repeat, CELL)
                    exits(self, H.cmd_read, CELL, 30.0, WORKERS, 1)
                self.assertEqual(sorted(os.listdir(os.path.join(t.n4, CELL))), ["n4.make.u1.json"])
                r, out = quiet(H.cmd_repeat, CELL)
                self.assertEqual(L.FRESH, N4_FRESH)
                self.assertEqual(quiet(H.cmd_read, CELL, 30.0, WORKERS, 1)[0], 0)
                self.assertEqual(L.FRESH, N4_FRESH)
            self.assertEqual(seen, [H.HELDOUT] * 3)
            rp = json.loads(out)
            self.assertEqual((r, rp["same"], rp["off_is_n3"]), (0, {a: True for a in L.ARMS}, True))
            mk = A.load(os.path.join(t.n4, CELL, "n4.make.u1.json"))
            self.assertEqual((mk["model"]["file"], mk["kind"]["file"]), (L.rel(z.model), L.rel(z.kind)))
            self.assertEqual((mk["model"]["id"], mk["model"]["sha256"], mk["kind"]["sha256"]), (z.id, z.sha, z.ksha))
            c, meta = T4.cell_meta(t)
            _, qt, _, _ = L.tables(c, meta, L.Model(z.model), A.load(z.kind))
            for a in L.ARMS:
                self.assertEqual(mk["arms"][a]["order"], L.run_arm(c, meta, mk["L"], qt[a])["order"], a)
            rd = A.load(os.path.join(t.n4, CELL, "n4.read.u1.json"))
            self.assertEqual((sorted(rd["arms"]), rd["legalized"], rd["inputs"]), (sorted(L.ARMS), 0, mk["inputs"]))
            self.assertIn("exists", exits(self, H.cmd_make, CELL))
            self.assertEqual(L.FRESH, N4_FRESH)                               # given back after an exit too
            for cell in ("f1-n100-s21", "f1-n100-s9", "f6-n25-s100", "f6-n100-s104"):
                for fn, a in ((H.cmd_make, ()), (H.cmd_repeat, ()), (H.cmd_read, (30.0, WORKERS, 1))):
                    self.assertIn("not a held-out", exits(self, fn, cell, *a), (cell, fn.__name__))

    def test_pairs_scores_the_frozen_model_the_kind_table_and_the_prior_over_the_whole_U_after_the_gate(self):
        with T4.toy(T3.geo_cell(2), cell=CELL, n3=True) as t, pinned_toy(os.path.dirname(t.n4)) as z:
            p = gate_file(os.path.dirname(t.n4))
            g = A.load(p)
            g.pop("row")
            write_json(p + ".x", g)
            self.assertIn("is not this round's gate", exits(self, H.cmd_pairs, CELL, p + ".x"))
            with swapped(H, MODEL_ID="pq-0"):
                self.assertIn("may not be used", exits(self, H.cmd_pairs, CELL, p))
            self.assertIn("not a held-out", exits(self, H.cmd_pairs, "f1-n100-s21", p))
            with pinned_toy(os.path.dirname(t.n4), name="frozen2", cells=list(L.DEV25) + ["f6-n25-s100"]):
                self.assertIn("is a training cell", exits(self, H.cmd_pairs, CELL, p))     # the held-out cell's twin
            self.assertFalse(os.path.exists(os.path.join(t.n4, CELL, "n5.pairs.u1.json")))
            r, out = quiet(H.cmd_pairs, CELL, p)
            self.assertEqual(r, 0)
            self.assertEqual(L.FRESH, N4_FRESH)
            o = A.load(os.path.join(t.n4, CELL, "n5.pairs.u1.json"))
            c, meta = T4.cell_meta(t, outputs=False)
            F = L.Feat(c, meta)
            y = L.labels(c, F)
            self.assertGreater(int(y.sum()), 0)
            self.assertLess(int(y.sum()), len(y))
            want = {"model": L.metrics(L.Model(z.model).proba(F.X), y), "kind": L.metrics(L.q_rows(F.X, T4.KIND_Q), y),
                    "prior": L.metrics(L.q_rows(F.X, L.prior_table()), y)}
            self.assertEqual(o["metrics"], json.loads(json.dumps(want)))
            self.assertEqual((o["U"], o["fails"], o["model"], o["kind_sha256"]), (len(y), int(y.sum()), z.id, z.ksha))
            self.assertEqual(o["kinds"], json.loads(json.dumps(L.kind_counts(F.X, y))))
            self.assertEqual(o["inputs"], L.inputs(c, meta, {"model": z.model, "kind": z.kind}))
            self.assertNotEqual(o["metrics"]["model"], o["metrics"]["kind"])
            self.assertEqual(json.loads(out)["U"], len(y))
            self.assertIn("exists", exits(self, H.cmd_pairs, CELL, p))


class Pairsum(unittest.TestCase):
    def test_the_means_the_cells_below_the_kind_table_the_families_and_the_sums(self):
        with tempfile.TemporaryDirectory() as tmp, swapped(L, N4=tmp):
            p = gate_file(tmp)
            mets = {}
            for i, x in enumerate(H.HELDOUT):
                met = {k: {"logloss": 0.1 * (i + 1) + j, "brier": 0.01 * i + 0.2 * j, "auc": 0.5 + 0.01 * i + 0.1 * j}
                       for j, k in enumerate(H.METRICS)}
                if i == 5:
                    met["model"]["logloss"] = 9.0                               # above the kind table's
                if i == 7:
                    met["kind"]["auc"] = None                                   # one label only
                if i == 9:
                    met["model"]["logloss"] = met["kind"]["logloss"]           # equal: not below
                mets[x] = met
                write_json(os.path.join(tmp, x, "n5.pairs.u1.json"), {"model": H.MODEL_ID, "metrics": met, "U": 10 + i,
                                                                      "fails": i})
            o = json.loads(quiet(H.cmd_pairsum, p)[1])

            def mean(xs, k, f):
                v = [mets[x][k][f] for x in xs]
                return None if None in v else round(sum(v) / len(v), 6)
            fam = {f: [x for x in H.HELDOUT if x.startswith(f + "-")] for f in ("f6", "f7", "f8")}
            self.assertEqual([len(v) for v in fam.values()], [4, 4, 4])
            self.assertEqual(o["mean"], {k: mean(H.HELDOUT, k, "logloss") for k in H.METRICS})
            self.assertEqual(o["auc"], {"model": mean(H.HELDOUT, "model", "auc"), "kind": None,
                                        "prior": mean(H.HELDOUT, "prior", "auc")})
            self.assertEqual(o["below_kind"], 10)
            self.assertEqual(o["by_family"], {f: {"logloss": {k: mean(xs, k, "logloss") for k in H.METRICS},
                                                  "auc": {k: mean(xs, k, "auc") for k in H.METRICS}}
                                              for f, xs in fam.items()})
            self.assertIsNone(o["by_family"]["f7"]["auc"]["kind"])
            self.assertIsNotNone(o["by_family"]["f6"]["auc"]["kind"])
            self.assertEqual(o["table"], mets)
            self.assertEqual((o["U"], o["fails"], o["cells"], o["model"]), (186, 66, list(H.HELDOUT), H.MODEL_ID))
            d = os.path.join(tmp, H.HELDOUT[3], "n5.pairs.u1.json")
            write_json(d, dict(A.load(d), model="pq-0"))
            self.assertIn("were not read with", exits(self, H.cmd_pairsum, p))
            g = A.load(p)
            g.pop("row")
            write_json(p, g)
            self.assertIn("is not this round's gate", exits(self, H.cmd_pairsum, p))


# -- the reproduction of N-4 -------------------------------------------------------------------------------------------
N4_CELL = "f1-n100-s21"


class N4Toy:
    """A toy N-4 under tmp/base: N-1's ceiling and rules, N-2's make and read, N-3's make, read and check and N-4's make and
    read of one of N-4's fresh cells with the toy's frozen files; N-4's logs gate.n3.json and gate.n4.json in tmp/logs."""

    def __init__(self, tmp):
        self.base, self.logs = os.path.join(tmp, "base"), os.path.join(tmp, "logs")
        with swapped(A, cmd_ceil=T4.two(A.cmd_ceil, 4), cmd_tgen=T4.two(A.cmd_tgen, 4)), \
                swapped(G, cmd_read=T4.two(G.cmd_read, 2)):
            self.t = T3.GeoToy(self.base, T3.geo_cell(2)[:5], cell=N4_CELL, n2=True)
        self.was4 = L.N4
        L.N4 = os.path.join(self.base, "n4")
        quiet(N.cmd_make, N4_CELL)
        quiet(N.cmd_read, N4_CELL, 30.0, WORKERS, 1)
        quiet(N.cmd_check, N4_CELL)
        quiet(L.cmd_make, N4_CELL)
        quiet(L.cmd_read, N4_CELL, 30.0, WORKERS, 1)
        os.makedirs(self.logs)
        for name, fn in (("gate.n3.json", N.cmd_gate), ("gate.n4.json", L.cmd_gate)):
            with open(os.path.join(self.logs, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(quiet(fn, [N4_CELL])[1])

    def close(self):
        L.N4 = self.was4
        self.t.close()


@contextlib.contextmanager
def elsewhere(tmp):
    """The roots of the ladder's environment (N-5's) in place of the toy's, and N-4's fresh cells the toy's cell."""
    e = os.path.join(tmp, "n5")
    with swapped(A, M0B=os.path.join(e, "m0b"), N1=os.path.join(e, "n1")), swapped(G, N2=os.path.join(e, "n2")), \
            swapped(N, N3=os.path.join(e, "n3")), swapped(H, N4_FRESH=(N4_CELL,)):
        yield e


def copier(n4t, kind, edit=None, rc=0):
    """A make or read that writes N-4's file of the cell (edited) into the new root and returns rc."""
    def fn(cell, *a):
        x = A.load(os.path.join(n4t.base, "n4", cell, "n4.%s.u1.json" % kind))
        if edit:
            edit(x)
        write_json(os.path.join(L.N4, cell, "n4.%s.u1.json" % kind), x)
        return rc
    return fn


class Repro(unittest.TestCase):
    def run_repro(self, tmp, n4t, root, logs=None, make=None, read=None, cell=N4_CELL):
        kw = {k: v for k, v in (("cmd_make", make), ("cmd_read", read)) if v}
        with swapped(L, N4=os.path.join(tmp, root), **kw):
            r, out = quiet(H.cmd_repro, cell, n4t.base, logs or n4t.logs, 30.0, WORKERS, 1)
        return r, json.loads(out.strip().splitlines()[-1])

    def test_n4s_gate_is_recounted_and_its_cell_made_and_read_again_under_another_root(self):
        with tempfile.TemporaryDirectory() as tmp, pinned_toy(tmp):
            n4t = N4Toy(tmp)
            try:
                with elsewhere(tmp) as e:
                    seen = []
                    real = {"make": L.cmd_make, "read": L.cmd_read}

                    def spy(k):
                        def fn(cell, *a):
                            seen.append((k, a, A.M0B, A.N1, G.N2, N.N3, L.N4, L.FRESH))
                            return real[k](cell, *a)
                        return fn
                    r, o = self.run_repro(tmp, n4t, "r0", make=spy("make"), read=spy("read"))
                    b = n4t.base
                    roots = tuple(os.path.join(b, x) for x in ("m0b", "n1", "n2", "n3")) + (os.path.join(tmp, "r0"),
                                                                                             (N4_CELL,))
                    self.assertEqual(seen, [("make", ()) + roots, ("read", (30.0, WORKERS, 1)) + roots])
                    self.assertEqual((A.M0B, A.N1, G.N2, N.N3, L.FRESH),
                                     tuple(os.path.join(e, x) for x in ("m0b", "n1", "n2", "n3")) + (N4_FRESH,))
                    self.assertEqual((r, o["ok"]), (0, True))
                    self.assertEqual(o["recount"], {"gate": True, "cells": True, "room": True, "G-N4p": True,
                                                    "G-geo": True})
                    self.assertEqual(o["rc"], {"make": 0, "read": 0})
                    self.assertEqual(o["same_make"], {"arms": {a: True for a in L.ARMS}, "inputs": True, "model": True,
                                                      "kind": True, "L": True})
                    self.assertTrue(all(all(v.values()) for v in o["same_read"].values()))
                    self.assertEqual(sorted(o["same_read"]["OM-L"]), sorted(list(A.BUDGETS) + ["cost"]))
                    self.assertEqual(A.load(os.path.join(tmp, "r0", "repro.%s.json" % N4_CELL)), o)
                    g4 = A.load(os.path.join(n4t.logs, "gate.n4.json"))
                    self.assertEqual((o["G"], o["attribution"], o["legalized"]), (g4["G"], g4["attribution"], 0))
                    with swapped(L, N4=os.path.join(tmp, "r0")):
                        self.assertEqual(exits(self, H.cmd_repro, N4_CELL, n4t.base, n4t.logs, 30.0, WORKERS, 1),
                                         "exists: %s" % os.path.join(tmp, "r0", "repro.%s.json" % N4_CELL))
                    mk = A.load(os.path.join(tmp, "r0", N4_CELL, "n4.make.u1.json"))
                    self.assertEqual(mk["arms"]["OM-L"]["digest"],
                                     A.load(os.path.join(b, "n4", N4_CELL, "n4.make.u1.json"))["arms"]["OM-L"]["digest"])
                    self.repro_variants(tmp, n4t)
            finally:
                n4t.close()

    def repro_variants(self, tmp, n4t):
        n = [0]

        def run(logs=None, make=None, read=None):
            n[0] += 1
            return self.run_repro(tmp, n4t, "v%d" % n[0], logs=logs, make=make or copier(n4t, "make"),
                                  read=read or copier(n4t, "read"))
        self.assertEqual(run()[0], 0)                                      # N-4's files again: the reproduction holds

        def logs_with(name, edit):
            d = os.path.join(tmp, "logs-%d" % (n[0] + 1))
            shutil.copytree(n4t.logs, d)
            p = os.path.join(d, name)
            x = A.load(p)
            edit(x)
            write_json(p, x)
            return d
        s100 = lambda f: lambda g: f(g["scales"]["100"])                     # noqa: E731
        for name, edit, key in (
                ("gate.n4.json", lambda g: g.update(runs=g["runs"] + 1), "gate"),
                ("gate.n4.json", lambda g: g["G"].update(lower=g["G"]["lower"] + 1e-6), "gate"),
                ("gate.n3.json", s100(lambda s: s.update(cells=["f2-n100-s21"])), "cells"),
                ("gate.n3.json", s100(lambda s: s["G-N4"].update(room=s["G-N4"]["room"] + 1)), "room"),
                ("gate.n3.json", s100(lambda s: s["G-N4p"].update(room=s["G-N4p"]["room"] + 1)), "G-N4p"),
                ("gate.n3.json", s100(lambda s: s["G-N4p"].update(frac=s["G-N4p"]["frac"] + 1e-4)), "G-N4p"),
                ("gate.n3.json", s100(lambda s: s["G-N4p"].update(lower=s["G-N4p"]["lower"] + 1e-4)), "G-N4p"),
                ("gate.n3.json", s100(lambda s: s["G-N4p"].update({"pass": not s["G-N4p"]["pass"]})), "G-N4p"),
                ("gate.n3.json", s100(lambda s: s["G-geo"].update({"pass": not s["G-geo"]["pass"]})), "G-geo"),
                ("gate.n3.json", s100(lambda s: s["G-geo"].update(fail_rows=s["G-geo"]["fail_rows"] + 1)), "G-geo"),
                ("gate.n3.json", s100(lambda s: s["G-geo"].update(wrong=s["G-geo"]["wrong"] + 1)), "G-geo"),
                ("gate.n3.json", s100(lambda s: s["G-geo"].update(unknown_fail=s["G-geo"]["unknown_fail"] + 1)),
                 "G-geo")):
            r, o = run(logs=logs_with(name, edit))
            self.assertEqual((r, o["ok"]), (1, False), (name, key))
            self.assertEqual([k for k, v in o["recount"].items() if not v], [key], (name, key))
        for edit, key in (
                (lambda m: m["arms"]["OM-K"].update(digest="0" * 16), "OM-K"),
                (lambda m: m["arms"]["OM-L"].update(order=m["arms"]["OM-L"]["order"] + [10 ** 6]), "OM-L"),
                (lambda m: m["arms"]["OM-A"].update(made=m["arms"]["OM-A"]["made"] + 1), "OM-A"),
                (lambda m: m["arms"]["OM-L"].update(outside=1), "OM-L"),
                (lambda m: m["inputs"].update(pool="0" * 16), "inputs"),
                (lambda m: m["model"].update(id="pq-0"), "model"),
                (lambda m: m["kind"].update(sha256="0" * 64), "kind"),
                (lambda m: m.update(L=m["L"] + 1), "L"),
                (lambda m: m.update(b_star=m["b_star"] + 1), "L")):
            r, o = run(make=copier(n4t, "make", edit))
            self.assertEqual((r, o["ok"]), (1, False), key)
            sm = o["same_make"]
            self.assertEqual([a for a, v in sm["arms"].items() if not v] + [k for k, v in sm.items()
                                                                            if k != "arms" and not v], [key], key)
        for edit, arm, b in (
                (lambda d: d["arms"]["OM-K"]["at"]["4b*"].update(budget=d["arms"]["OM-K"]["at"]["4b*"]["budget"] + 1),
                 "OM-K", "4b*"),
                (lambda d: d["arms"]["OM-L"]["at"]["8b*"].update(routed=d["arms"]["OM-L"]["at"]["8b*"]["routed"] + 1),
                 "OM-L", "8b*"),
                (lambda d: d["arms"]["OM-A"]["at"]["b*"].update(status="FEASIBLE"), "OM-A", "b*"),
                (lambda d: d["arms"]["OM-A"].update(cost={}), "OM-A", "cost")):
            r, o = run(read=copier(n4t, "read", edit))
            self.assertEqual((r, o["ok"]), (1, False), (arm, b))
            self.assertEqual([(a, x) for a, v in o["same_read"].items() for x, ok in v.items() if not ok], [(arm, b)])
        r, o = run(read=copier(n4t, "read", lambda d: d["arms"]["OM-L"]["at"].pop("8b*")))
        self.assertEqual((r, sorted(x for x, ok in o["same_read"]["OM-L"].items() if not ok)), (1, sorted(A.BUDGETS)))
        for edit in (lambda d: d.update(legalized=1), lambda d: d.update(above_all=["OM-L@8b*"])):
            r, o = run(read=copier(n4t, "read", edit))
            self.assertEqual((r, o["ok"]), (1, False))
            self.assertTrue(all(all(v.values()) for v in o["same_read"].values()))
        for make, read in ((copier(n4t, "make", rc=1), None), (None, copier(n4t, "read", rc=1))):
            r, o = run(make=make, read=read)
            self.assertEqual((r, o["ok"], sorted(o["rc"].values())), (1, False, [0, 1]))
        before = sorted(os.listdir(tmp))
        self.assertIn("not one of N-4's fresh cells", exits(self, H.cmd_repro, "f2-n100-s21", n4t.base, n4t.logs, 30.0,
                                                            WORKERS, 1))
        for root in (os.path.join(n4t.base, "n4"), os.path.join(n4t.base, "x", "y"), n4t.base, n4t.base.upper()):
            with swapped(L, N4=root):
                self.assertIn("may not write under", exits(self, H.cmd_repro, N4_CELL, n4t.base, n4t.logs, 30.0,
                                                            WORKERS, 1), root)
        with swapped(L, N4=os.path.join(tmp, "w")), swapped(H, MODEL_ID="pq-0"):
            self.assertIn("may not be used", exits(self, H.cmd_repro, N4_CELL, n4t.base, n4t.logs, 30.0, WORKERS, 1))
        self.assertEqual(sorted(os.listdir(tmp)), before)

    def test_under_and_the_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = os.path.join(tmp, "base")
            self.assertTrue(H.under(b, b))
            self.assertTrue(H.under(os.path.join(b, "n4"), b))
            self.assertTrue(H.under(os.path.join(b, "n4").upper(), b))
            self.assertTrue(H.under(os.path.join(b, "n4").replace("\\", "/"), b))
            self.assertFalse(H.under(b + "x", b))
            self.assertFalse(H.under(tmp, b))
            self.assertFalse(H.under(os.path.join(tmp, "n5", "repro"), b))
            other = "D:\\" if os.path.splitdrive(tmp)[0].upper() != "D:" else "C:\\"
            self.assertFalse(H.under(other + "base", b))
            self.assertFalse(H.under(b, other + "base"))
        old = {"arms": {a: {"order": [1, 2], "digest": "d" + a, "made": 2, "outside": 0, "wall_s": 1.0} for a in L.ARMS},
               "inputs": {"pool": "p"}, "model": {"id": "m"}, "kind": {"sha256": "k"}, "L": 8, "b_star": 1}
        new = json.loads(json.dumps(old))
        for a in L.ARMS:
            new["arms"][a]["wall_s"] = 9.0                                      # a clock is not compared
        self.assertEqual(H.same_make(new, old), {"arms": {a: True for a in L.ARMS}, "inputs": True, "model": True,
                                                 "kind": True, "L": True})
        rd = {"arms": {a: {"at": {b: {"budget": 1, "routed": 5, "status": "OPTIMAL", "sol": [1], "wall": 0.1}
                                  for b in A.BUDGETS}, "cost": {"2b*": 1}} for a in L.ARMS}}
        r2 = json.loads(json.dumps(rd))
        for a in L.ARMS:
            for b in A.BUDGETS:
                r2["arms"][a]["at"][b].update(sol=[2], wall=9.0)              # nor the set of an optimum, nor its clock
        self.assertTrue(all(all(v.values()) for v in H.same_read(r2, rd).values()))
        with tempfile.TemporaryDirectory() as tmp:
            was = (A.M0B, A.N1, G.N2, N.N3, L.N4)
            with self.assertRaises(FileNotFoundError):
                H.regate(tmp)
            self.assertEqual((A.M0B, A.N1, G.N2, N.N3, L.N4), was)
            with H.n4_roots(tmp):
                self.assertEqual((A.M0B, A.N1, G.N2, N.N3), tuple(os.path.join(tmp, x) for x in ("m0b", "n1", "n2", "n3")))
            self.assertEqual((A.M0B, A.N1, G.N2, N.N3, L.N4), was)
        with H.fresh(TOY_HELD):
            self.assertEqual(L.FRESH, TOY_HELD)
        self.assertEqual(L.FRESH, N4_FRESH)


if __name__ == "__main__":
    unittest.main()
