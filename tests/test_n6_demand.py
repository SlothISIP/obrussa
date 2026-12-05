"""Tests of scripts/n6_demand.py (docs/orders/n6-demand-order.md): the slots the union options enumerate, in the kernel's
order (enum_keys); the u1 mode as N-4's OM-L and, with q off, N-3's OM-G to the digit; the real mode on a cell whose every
slot has a candidate as the u1 mode; a slot without one refused once, an attempt, gone from the generator's slots; the
information model of the real mode (a slot the generator never made changes nothing it does, not even by having a
candidate or not); a run cut at a budget the prefix of a longer one; DUP; the kernel backend on a fake kernel (the kernel's
files and shapes, answered from the toy's union pool and table) as the u1 backend, its pool, table and run; G-K catching a
refusal, a changed candidate, a row either way and a timeout; G-E; stage; read and its m0b file; the gate's sums; demo.
No kernel; toy cells in temporary directories.
  python tests/test_n6_demand.py"""
import contextlib
import copy
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import unittest
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N6_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, os.path.join(REPO, "tests"))
import test_n4_learn as T4  # noqa: E402   n4_learn and N-1's to N-3's tools from scripts/; rl/ on the path
sys.path.insert(0, SCRIPTS)
import n6_demand as D  # noqa: E402
import ship_run  # noqa: E402
import m0b_table as MT  # noqa: E402

L, A, G, N, T2, T3 = T4.L, T4.A, T4.G, T4.N, T4.T2, T4.T3
quiet, swapped, write_json = T4.quiet, T4.swapped, T4.write_json
WORKERS = T4.WORKERS
CELL = "f9-n25-s0"
DEV = "f1-n25-s9"            # the hand model's training cell: neither the toy cell nor its twin
FIELDS = ("order", "made", "digest", "path", "asked", "pairs", "kinds", "outside", "looked", "accepted", "over",
          "refused")


def new_keys(made):
    return [A.key(c) for c in made[1]["cands"] if c["layer"] or abs(c["slot"]) > 2]


def without(made, drop):
    """geo_cell's (base, union, fails, runs, groups) with the union's candidates of the keys in drop taken out (none of B),
    the ids renumbered."""
    base, union, fails, runs, groups = copy.deepcopy(made)
    if any(A.key(c) in drop for c in base["cands"]):
        raise ValueError("a key of B")
    keep = [c for c in union["cands"] if A.key(c) not in drop]
    to = {c["id"]: i for i, c in enumerate(keep)}
    union = dict(union, cands=[dict(c, id=to[c["id"]]) for c in keep])
    fails = {(to[a], to[b]): w for (a, b), w in fails.items() if a in to and b in to}
    return base, union, fails, runs, groups


def incomplete(seed, frac=0.4):
    """geo_cell(seed) without about frac of its new slots: (made, the keys taken out)."""
    made = T3.geo_cell(seed)
    rnd = random.Random(seed)
    drop = {k for k in new_keys(made) if rnd.random() < frac}
    return without(made, drop), drop


class Toy(T4.Toy):
    """T4.Toy (N-1's outputs on the union pool, N-3's rules and pack, N-4's root) as N-6's source: the document and the
    scene files in M-0b's folder (and the document in N-1's), M-0b's BK (bk: l2 ids, by default N-1's sol_b; less its
    first bk_drop runs: a budget b_r of as many more), N-1's b* when
    b_star, N-4's and N-3's makes of OM-L and OM-G at 8 b* when published, the hand-made model and kind files, SRC[cell]
    the temporary directory, N6 its n6, and the cell staged when stage."""

    def __init__(self, tmp, made, cell=CELL, bk=None, bk_drop=0, b_star=None, published=False, stage=True, **kw):
        super().__init__(tmp, made, cell=cell, **kw)
        self.tmp = tmp
        for d in (self.bd, self.ud):
            with open(os.path.join(d, cell + ".obrussa"), "wb") as f:
                f.write(b"a toy document of " + cell.encode())
        for name in A.SCENE[1:]:
            shutil.copyfile(os.path.join(self.ud, name.format(c=cell)), os.path.join(self.bd, name.format(c=cell)))
        if b_star is not None:
            p = os.path.join(self.ud, "n1.tgen.u1.json")
            tg = A.load(p)
            tg["b_star"] = b_star
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                json.dump(tg, f)
        if bk is None:
            l2 = {A.key(c): c["id"] for c in self.base["cands"]}
            ceil = A.load(os.path.join(self.ud, "n1.ceil.u1.json"))
            bk = [l2[A.key(self.union["cands"][u])] for u in ceil["sol_b"]]
        self.bk = sorted(bk)[bk_drop:]
        write_json(os.path.join(self.bd, "m0b.m1.json"), {"methods": {"bk": {"sol": self.bk}},
                                                          "bk": {"method": "bk", "routed": len(self.bk)}})
        self.mp = T4.hand_model(os.path.join(tmp, "model.json"), cells=(DEV,), cut=-60.0)   # N-4's cut for a whole budget
        self.kp = os.path.join(tmp, "kind.json")
        write_json(self.kp, {"q": T4.KIND_Q, "cells": [DEV]})
        self.was6 = D.SRC, D.N6, D.model_files
        D.SRC, D.N6 = {cell: tmp}, os.path.join(tmp, "n6")
        D.model_files = lambda: (self.mp, self.kp)
        if published:
            self.publish()
        if stage:
            quiet(D.cmd_stage, cell)

    def publish(self):
        c, meta = T4.cell_meta(self)
        _F, qt, _st = T4.arm_tables(c, meta, self.mp)
        n = 8 * c.tgen["b_star"]
        write_json(os.path.join(self.tmp, "n4", self.cell, "n4.make.u1.json"),
                   {"arms": {"OM-L": L.run_arm(c, meta, n, qt["OM-L"])}, "L": n})
        write_json(os.path.join(self.tmp, "n3", self.cell, "n3.make.u1.json"),
                   {"gens": {"OM-G": N.run_gen("OM-G", c, meta, n)}, "L": n})

    def close(self):
        D.SRC, D.N6, D.model_files = self.was6
        super().close()


@contextlib.contextmanager
def toy(made, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        t = Toy(tmp, made, **kw)
        try:
            yield t
        finally:
            t.close()


def demand(t, mode, backend=None):
    dc = D.DemandCell(t.cell, mode, backend or D.U1Backend(t.cell))
    return dc, N.Meta(dc)


def run(t, mode, budget, q=True, backend=None):
    dc, meta = demand(t, mode, backend)
    qtab = D.q_table(dc, meta)[0] if q else None
    return D.run_demand(dc, meta, budget, qtab), dc


def attempts(r):
    return r["order"] + r["over"] + [c for c, _ in r["refused"] if c not in r["order"]]


def out(t, name):
    return A.load(os.path.join(D.N6, t.cell, name))


def clear(t, run_):
    d = os.path.join(D.N6, t.cell)
    for x in ("n6", "pool", "table"):
        os.remove(os.path.join(d, "%s.%s.json" % (x, run_)))
    if os.path.isdir(os.path.join(d, run_)):
        shutil.rmtree(os.path.join(d, run_))


def exits(test, fn, *a, why=None):
    with test.assertRaises(SystemExit) as e:
        quiet(fn, *a)
    if why is not None:
        test.assertIn(why, str(e.exception.code))


# -- the enumeration ---------------------------------------------------------------------------------------------------
class Enum(unittest.TestCase):
    def test_nth_is_the_kernels_order(self):
        self.assertEqual([D.nth(j) for j in range(7)], [0, 1, -1, 2, -2, 3, -3])

    def test_the_union_options_enumerate_a_complete_cell_in_its_order(self):
        for seed in (1, 2, 3):
            base, union, _f, _r, _g = T3.geo_cell(seed)
            self.assertEqual(D.enum_keys(base, 3, 1, 1), [A.key(c) for c in union["cands"]], seed)
            self.assertEqual(D.enum_keys(base, 2, 0, 0), [A.key(c) for c in base["cands"]], seed)

    def test_a_slot_of_bs_options_b_lacks_is_left_out_a_new_one_never_a_pipe_has_bs_routes_an_early_run_none(self):
        base, union, _f, _r, _g = T3.geo_cell(1)
        full = D.enum_keys(base, 3, 1, 1)
        drop = {(0, 1, 2, 0), (1, 1, 0, 0)}
        b2 = dict(base, cands=[dict(c, id=i) for i, c in enumerate(x for x in base["cands"] if A.key(x) not in drop)])
        self.assertEqual(D.enum_keys(b2, 3, 1, 1), [k for k in full if k != (0, 1, 2, 0) and k[:2] != (1, 1)])
        self.assertIn((0, 1, 3, 0), full)
        self.assertIn((0, 1, 2, 1), full)
        self.assertEqual((base["pairs"][0].get("kind"), base["pairs"][3].get("kind")), (None, "pipe"))
        for p in (0, 3):                         # a cable's run and a pipe's, refused early, their other fields kept
            b3 = copy.deepcopy(base)
            b3["pairs"][p]["early"] = "PN_WASTE"
            b3["cands"] = [dict(c, id=i) for i, c in enumerate(x for x in b3["cands"] if x["pair"] != p)]
            self.assertEqual(D.enum_keys(b3, 3, 1, 1), [k for k in full if k[0] != p], p)
        b4 = copy.deepcopy(base)
        b4["pairs"][0]["n_seq"] = 1
        with self.assertRaises(SystemExit):
            D.enum_keys(b4, 3, 1, 1)


# -- the modes ---------------------------------------------------------------------------------------------------------
class Modes(unittest.TestCase):
    def test_u1_mode_is_n4s_om_l_and_with_q_off_n3s_om_g(self):
        for seed in (1, 2):
            with toy(T3.geo_cell(seed)) as t:
                c, meta = T4.cell_meta(t)
                _F, qt, _st = T4.arm_tables(c, meta, t.mp)
                dc, dm = demand(t, "u1")
                self.assertEqual(dc.keys, [A.key(x) for x in t.union["cands"]])
                qtab, info = D.q_table(dc, dm)
                self.assertEqual(qtab, qt["OM-L"])
                self.assertEqual(info["U"], len(qtab))
                for q, ref in ((True, L.run_arm(c, meta, 24, qt["OM-L"])), (False, N.run_gen("OM-G", c, meta, 24))):
                    got, _ = run(t, "u1", 24, q)
                    for k in ("order", "made", "digest", "path", "asked", "pairs", "kinds"):
                        self.assertEqual(got[k], ref[k], (seed, q, k))
                    self.assertEqual((got["refused"], got["accepted"]), ([], got["order"]))
                    self.assertEqual(len(got["over"]), got["made"] - len(got["order"]))
                    if q:
                        self.assertEqual(len(got["order"]), 24, seed)

    def test_u1_mode_refuses_n1s_outputs_of_another_pool_and_q_a_model_of_the_cell(self):
        with toy(T3.geo_cell(1)) as t:
            for name in ("n1.ceil.u1.json", "n1.tgen.u1.json"):
                p = os.path.join(t.ud, name)
                good = A.load(p)
                write_json(p, dict(good, table="n1"))
                with self.assertRaises(SystemExit):
                    demand(t, "u1")
                write_json(p, good)
            dc, meta = demand(t, "u1")
            mine = T4.hand_model(os.path.join(t.tmp, "mine.json"), cells=(t.cell,), cut=-60.0)
            with swapped(D, model_files=lambda: (mine, t.kp)), self.assertRaises(SystemExit):
                D.q_table(dc, meta)

    def test_real_mode_on_a_cell_whose_every_slot_has_a_candidate_is_u1_mode(self):
        for seed in (1, 2):
            with toy(T3.geo_cell(seed)) as t:
                a, dca = run(t, "u1", 24)
                b, dcb = run(t, "real", 24)
                self.assertEqual(dca.keys, dcb.keys)
                self.assertEqual(sorted(dca.ceil["sol_b"]), sorted(dcb.ceil["sol_b"]))
                for k in FIELDS:
                    self.assertEqual(a[k], b[k], (seed, k))

    def test_a_slot_without_a_candidate_is_refused_once_is_an_attempt_and_leaves_the_generators_slots(self):
        seen = 0
        for seed in (1, 2, 3):
            made, drop = incomplete(seed)
            with toy(made) as t:
                be = D.U1Backend(t.cell)
                asked, build = [], be.build
                be.build = lambda keys, build=build: (asked.extend(keys), build(keys))[1]
                dc, meta = demand(t, "real", be)
                X0, ex0 = list(dc.X), {r: list(v) for r, v in dc.extras_of.items()}
                r = D.run_demand(dc, meta, 24, D.q_table(dc, meta)[0])
                self.assertEqual((dc.X, {k: v for k, v in dc.extras_of.items() if v}), (X0, ex0))
                ref = dict(r["refused"])
                self.assertEqual(len(asked), len(set(asked)))
                self.assertEqual(sorted(asked), sorted(dc.keys[c] for c in attempts(r)))
                self.assertEqual({dc.keys[c] for c in ref}, {k for k in asked if k in drop})
                self.assertEqual(set(ref.values()), {D.ABSENT} if ref else set())
                self.assertEqual(len(attempts(r)), r["made"])
                self.assertEqual(len(set(attempts(r))), r["made"])
                self.assertEqual(len(r["order"]), min(24, r["made"]))
                self.assertEqual(r["accepted"], [c for c in r["order"] if c not in ref])
                self.assertFalse(set(r["accepted"] + r["over"]) & set(ref))
                self.assertFalse({dc.keys[c] for c in r["accepted"] + r["over"]} & drop)
                self.assertEqual(dc.built, dc.built[:len(dc.base_ids)] + [c for c in attempts(r) if c not in ref])
                unmade = [x for x in dc.X if x not in set(dc.built)]
                self.assertTrue(unmade)
                self.assertTrue(all(set(dc.union["cands"][x]) == {"pair", "seq", "slot", "layer", "id"} for x in unmade))
                seen += len(ref)
        self.assertGreater(seen, 0)

    def test_in_real_mode_a_slot_never_made_changes_nothing_not_even_whether_it_has_a_candidate(self):
        for seed in (1, 2):
            made, drop = incomplete(seed)
            with toy(made) as t:
                a, dc = run(t, "real", 24)
                bk = t.bk
            tried = {dc.keys[c] for c in attempts(a)}
            flip = (drop & tried) | {k for k in new_keys(T3.geo_cell(seed)) if k not in tried and k not in drop}
            self.assertNotEqual(flip, drop)
            with toy(without(T3.geo_cell(seed), flip), bk=bk) as t:
                b, _ = run(t, "real", 24)
            for k in FIELDS:
                self.assertEqual(a[k], b[k], (seed, k))

    def test_a_run_cut_at_a_budget_is_the_prefix_of_a_longer_one(self):
        made, _drop = incomplete(1)
        with toy(made) as t:
            long_, _ = run(t, "real", 24)
            n = len(long_["path"])
            self.assertGreaterEqual(n, 2)
            cut = long_["path"][0]["made"] + 1
            short, _ = run(t, "real", cut)
            self.assertEqual(len(short["path"]), 2)
            self.assertEqual(short["order"], long_["order"][:cut])
            self.assertEqual(short["path"], long_["path"][:len(short["path"])])

    def test_a_make_is_built_when_made_or_the_order_is_read_and_a_refused_slot_leaves_the_known_slots(self):
        made, drop = incomplete(1)
        with toy(made) as t:
            for read in ("made", "order"):
                dc, meta = demand(t, "real")
                X0, ex0 = list(dc.X), {r: list(v) for r, v in dc.extras_of.items()}
                k = D.DemandKnown(dc, meta, D.q_table(dc, meta)[0])
                x = next(c for c in dc.X if dc.keys[c] not in drop)
                y = next(c for c in dc.X if dc.keys[c] in drop)
                n = dc.backend.calls["build"]
                k.make(x)
                k.make(y)
                self.assertEqual(dc.backend.calls["build"], n, read)          # queued: nothing built yet
                getattr(k, read)
                self.assertEqual(dc.backend.calls["build"], n + 1, read)      # the read built the queue, once
                self.assertEqual(k.order, [x, y])
                self.assertEqual((x in k.made, y in k.made, k.refused), (True, False, {y: D.ABSENT}))
                self.assertEqual((x in k.X, y in k.X, y in k.extras_of[dc.run_of[y]]), (True, False, False))
                self.assertEqual(len(k.X), len(X0) - 1)
                self.assertEqual((dc.X, {r: v for r, v in dc.extras_of.items() if v}), (X0, ex0))
                for c in (x, y):
                    with self.assertRaises(ValueError):
                        k.make(c)

    def test_a_built_candidate_has_its_slots_id_and_its_rows_are_in_the_adjacency_both_ways(self):
        base, union, fails, runs, groups = T3.geo_cell(1)
        bkeys = {A.key(c) for c in base["cands"]}
        uk = {c["id"]: A.key(c) for c in union["cands"]}
        a, b = next((a, b) for a, b in sorted(fails) if uk[a] not in bkeys and uk[b] in bkeys and (b, a) in fails)
        fails = {r: w for r, w in fails.items() if r != (b, a)}       # a row one way only
        with toy((base, union, fails, runs, groups)) as t:
            dc, _ = demand(t, "real")
            x, y = dc.id_of[uk[a]], dc.id_of[uk[b]]
            self.assertEqual(dc.build([x]), {x: None})
            self.assertEqual([c["id"] for c in dc.union["cands"]], list(range(dc.n)))
            self.assertEqual(((x, y) in dc.ufail, (y, x) in dc.ufail), (True, False))
            self.assertEqual((y in dc.adj[x], x in dc.adj[y]), (True, True))
            self.assertEqual({c: v for c, v in dc.adj.items() if v},
                             {c: v for c, v in A.adjacency(dc.ufail).items() if v})

    def test_a_slot_refused_in_the_last_batch_past_the_budget_is_refused_and_not_over(self):
        seen = 0
        for seed in (1, 2, 3):
            made, _drop = incomplete(seed)
            with toy(made) as t:
                long_, _ = run(t, "real", 24)
                ends = [e["made"] for e in long_["path"]]
                ref = dict(long_["refused"])
                # a refused slot inside a batch (not its first) that ends within the long run's order
                hit = [(p, c) for p, c in enumerate(long_["order"]) if c in ref
                       and max(e for e in [0] + ends if e <= p) < p and min(e for e in ends if e > p) <= 24]
                if not hit:
                    continue
                p, c = hit[0]
                end = min(e for e in ends if e > p)
                cut, _ = run(t, "real", p)
                self.assertEqual((cut["made"], len(cut["order"])), (end, p), seed)
                self.assertEqual(cut["order"], long_["order"][:p])
                self.assertIn(c, dict(cut["refused"]))
                self.assertNotIn(c, cut["over"])
                past = cut["over"] + [x for x, _ in cut["refused"] if x not in cut["order"]]
                self.assertEqual(sorted(past), sorted(long_["order"][p:end]))
                self.assertEqual(len(attempts(cut)), cut["made"])
                seen += 1
        self.assertGreater(seen, 0)

    def test_a_path_its_run_has_built_is_refused_as_dup_and_nothing_else_of_the_batch_is(self):
        base, union, fails, runs, groups = T3.geo_cell(1)
        at = {A.key(c): c for c in union["cands"]}
        at[(0, 0, 3, 0)]["segs"] = copy.deepcopy(at[(0, 0, 2, 0)]["segs"])
        with toy((base, union, fails, runs, groups)) as t:
            dc, _ = demand(t, "real")
            w, z = dc.id_of[(0, 0, 3, 0)], dc.id_of[(0, 0, 0, 1)]
            n = len(dc.built)
            self.assertEqual(dc.build([w, z]), {w: D.DUP, z: None})
            self.assertEqual(dc.built[n:], [z])
            self.assertEqual(set(dc.union["cands"][w]), {"pair", "seq", "slot", "layer", "id"})
            self.assertEqual(dc.union["cands"][z]["segs"], at[(0, 0, 0, 1)]["segs"])
            self.assertEqual((dc.batches[-1]["took"], dc.batches[-1]["refused"]), (1, 1))


# -- the kernel backend ------------------------------------------------------------------------------------------------
class FakeKernel:
    """The kernel's CandidatePool with slots and PairwiseCandidates, answered from a toy's union pool and table in the
    kernel's files and shapes: a pair without a key skipped, the candidates of the keys in the union's order (the
    kernel's) with ids from 0, the slots in the order asked (an id, else a code: `absent` for a key the union lacks,
    code[key] for one it has), its own clocks, the cost block; a row of a sub-pool by its pairs and paths. change: keys
    whose candidate has another score; pass_of, fail_of: a union id every row of which passes, fails; timeout: each
    table's n_timeout; header: root fields to change."""

    def __init__(self, t, absent="C-STRAIGHT", code=None, change=(), pass_of=None, fail_of=None, timeout=0, header=None):
        self.union, self.fails = t.union, t.fails
        self.uid = {(c["pair"], json.dumps(c["segs"])): c["id"] for c in t.union["cands"]}
        self.absent, self.code, self.change, self.header = absent, dict(code or {}), set(change), dict(header or {})
        self.pass_of, self.fail_of, self.timeout = pass_of, fail_of, timeout
        self.calls, self.slots, self.rows, self.pool_calls = Counter(), [], [], []
        self.lock = threading.Lock()

    def __call__(self, cmd, payload):
        if os.path.exists(payload["out"]):
            raise AssertionError("the kernel's output exists: %s" % payload["out"])
        ans = getattr(self, cmd)(payload)
        with self.lock:
            self.calls[cmd] += 1
        with open(payload["out"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(ans, f)
        return {"ok": True}, 1.5, 100.0

    def CandidatePool(self, p):
        if {k: p.get(k) for k in D.POOL_ARGS} != D.POOL_ARGS or set(p) != set(D.POOL_ARGS) | {"path", "out", "slots"}:
            raise AssertionError("not N-1's options: %s" % p)
        want = [tuple(k) for k in p["slots"]]
        asked, runs = set(want), {k[0] for k in want}
        with self.lock:
            self.slots += want
            self.pool_calls.append((os.path.basename(p["out"]), want))
        root = dict({k: v for k, v in self.union.items() if k not in ("pairs", "cands")}, **self.header)
        pairs = []
        for i, pr in enumerate(self.union["pairs"]):
            e = {x: pr[x] for x in ("a", "b", "spec", "seed")}
            if "kind" in pr:
                e["kind"] = pr["kind"]
            if i in runs:
                e.update(n_seq=pr["n_seq"], n_ok=0, fail={})
            else:
                e["early"] = "skipped"
            pairs.append(e)
        cands, took = [], {}
        for c in self.union["cands"]:
            k = A.key(c)
            if k in asked and k not in self.code:
                e = dict(c, id=len(cands), t_solve=0.25 * (1 + len(cands)), t_verify=0.5)   # the kernel's clocks
                if k in self.change:
                    e["S"] = e["S"] + 1.0
                took[k] = e["id"]
                cands.append(e)
        slots = [{"key": list(k), "id": took[k]} if k in took else {"key": list(k), "code": self.code.get(k, self.absent)}
                 for k in want]
        return dict(root, pairs=pairs, cands=cands, slots=slots,
                    cost={"t_solve": 0.5 * len(cands), "t_verify": 1.0 * len(cands), "cells_max": 7 + len(want),
                          "n_slots": len(want), "n_took": len(cands)})

    def PairwiseCandidates(self, p):
        sub, local = A.load(p["pool"]), A.load(p["pairs_file"])
        run_of = {(pr["a"], pr["b"]): i for i, pr in enumerate(self.union["pairs"])}
        uid = [self.uid[(run_of[(sub["pairs"][c["pair"]]["a"], sub["pairs"][c["pair"]]["b"])], json.dumps(c["segs"]))]
               for c in sub["cands"]]
        rows = []
        for n, q in local:
            u = (uid[n], uid[q])
            w = self.fails.get(u)
            if self.pass_of in u:
                w = None
            elif self.fail_of in u:
                w = "C-CLASH"
            rows.append([n, q, not w, 3, w or "", 0.01])
        with self.lock:
            self.rows += [(uid[n], uid[q]) for n, q in local]
        return dict(MT.EMPTY_TABLE, rows=rows, n_fail=sum(1 for r in rows if not r[2]), n_timeout=self.timeout,
                    n_t3=len(rows), t_t3=0.01 * len(rows))


def kernel_make(t, fk, run_="rL", shards=3):
    with swapped(ship_run, kernel_retry=fk):
        return quiet(D.cmd_make, t.cell, run_, shards)[0]


class Kernel(unittest.TestCase):
    def test_the_kernel_backend_on_the_kernels_answers_is_the_u1_backend_and_g_k_holds(self):
        for seed in (1, 2):
            made, _drop = incomplete(seed)
            with toy(made, bk_drop=2) as t:
                self.assertEqual(quiet(D.cmd_make, t.cell, "sL")[0], 0)
                fk = FakeKernel(t)
                self.assertEqual(kernel_make(t, fk), 0)
                a, b = out(t, "n6.rL.json"), out(t, "n6.sL.json")
                self.assertGreater(len(attempts(a)), 0)
                self.assertGreater(len(a["refused"]), 0, seed)
                for k in ("order", "path", "made", "accepted", "over", "digest", "keep", "start", "pos", "keys", "budget",
                          "pool_sha", "slots", "base"):
                    self.assertEqual(a[k], b[k], (seed, k))
                self.assertEqual([c for c, _ in a["refused"]], [c for c, _ in b["refused"]])
                self.assertEqual({w for _, w in a["refused"]}, {"C-STRAIGHT"})
                self.assertEqual({w for _, w in b["refused"]}, {D.ABSENT})
                d = os.path.join(D.N6, t.cell)
                with open(os.path.join(d, "pool.rL.json"), "rb") as f, open(os.path.join(d, "pool.sL.json"), "rb") as g:
                    self.assertEqual(f.read(), g.read())
                ta, tb = out(t, "table.rL.json"), out(t, "table.sL.json")
                self.assertEqual((ta.pop("pool"), tb.pop("pool")), ("rL", "sL"))
                self.assertEqual(ta, tb)
                self.assertEqual(len(fk.slots), len(set(fk.slots)))
                self.assertEqual(sorted(fk.slots), sorted(tuple(a["keys"][str(c)]) for c in attempts(a)))
                ck = D.check_k(t.cell, "rL", "sL")
                self.assertTrue(ck["holds"], ck)
                self.assertEqual((ck["made"], ck["refused"], ck["refused_in_u1"], ck["made_diff"]),
                                 (len(a["accepted"]) + len(a["over"]), len(a["refused"]), 0, 0))
                self.assertGreater(ck["rows_new"], 0)
                # every row the kernel was asked has a made candidate at an end and is near; each pair once each way
                made_u = {D.U1Backend(t.cell).at[tuple(a["keys"][str(c)])]["id"] for c in a["accepted"] + a["over"]}
                self.assertTrue(all(x in made_u or y in made_u for x, y in fk.rows))
                self.assertEqual(len(fk.rows), len(set(fk.rows)))
                self.assertEqual(set(fk.rows), {(y, x) for x, y in fk.rows})
                rep = a["backend_report"]
                self.assertEqual((rep["rows_asked"], rep["n_timeout"]), (len(fk.rows), 0))
                self.assertEqual(rep["cost"]["n_slots"], len(fk.slots))
                self.assertEqual(rep["cost"]["n_took"], len(a["accepted"]) + len(a["over"]))
                self.assertEqual(rep["pool_calls"], len(a["batches"]))
                # the header once with no slot; each batch dealt by run to three processes at most, a run in one
                self.assertEqual(fk.pool_calls[0], ("header.json", []))
                by = {}
                for name, want in fk.pool_calls[1:]:
                    by.setdefault(name.split(".")[1], []).append(want)
                self.assertEqual(len(by), len(a["batches"]))
                for (_b, calls), bt in zip(sorted(by.items()), a["batches"]):
                    runs = [{k[0] for k in w} for w in calls]
                    self.assertEqual(sum(len(w) for w in calls), bt["batch"])
                    self.assertEqual(len(calls), min(3, len(set().union(*runs))))
                    self.assertEqual(sum(len(x) for x in runs), len(set().union(*runs)))
                self.assertEqual(fk.calls["CandidatePool"], len(fk.pool_calls))
                self.assertEqual(rep["cost"]["cells_max"], max(7 + len(w) for _n, w in fk.pool_calls[1:]))
                # the rows of a batch dealt to three processes at most, the kernel asked only for a shard with rows
                work = os.path.join(d, "rL")
                near = sorted(f for f in os.listdir(work) if f.startswith("near.r"))
                per = Counter(f.split(".")[1] for f in near)
                asked = [bt["asked"] for bt in a["batches"] if "asked" in bt]
                self.assertEqual([per["r%03d" % (i + 1)] for i in range(len(asked))], [max(1, min(3, x)) for x in asked])
                self.assertGreater(max(asked), 3)
                self.assertEqual(fk.calls["PairwiseCandidates"], sum(1 for f in near if A.load(os.path.join(work, f))))

    def test_a_batch_is_dealt_to_the_shards_by_run_a_run_in_one(self):
        with toy(T3.geo_cell(1)) as t:
            fk = FakeKernel(t)
            work = os.path.join(t.tmp, "work")
            os.makedirs(work)
            by = {}
            for c in t.union["cands"]:
                by.setdefault(c["pair"], []).append(A.key(c))
            keys = [k for r in sorted(by)[:3] for k in by[r][:3]]          # three runs, three slots each, run by run
            self.assertEqual(len({k[0] for k in keys}), 3)
            with swapped(ship_run, kernel_retry=fk):
                got = D.KernelBackend(t.cell, work, shards=2).build(keys)
            self.assertEqual(set(got), set(keys))
            self.assertTrue(all(v[0] == "data" for v in got.values()))
            calls = [w for _n, w in fk.pool_calls]
            self.assertEqual(sorted(k for w in calls for k in w), sorted(keys))
            runs = [{k[0] for k in w} for w in calls]
            self.assertEqual((len(calls), runs[0] & runs[1]), (2, set()))

    def test_g_k_sees_a_refusal_a_changed_candidate_a_row_either_way_and_a_timeout(self):
        made, _drop = incomplete(1)
        with toy(made, bk_drop=2) as t:
            quiet(D.cmd_make, t.cell, "sL")
            s = out(t, "n6.sL.json")
            u1 = D.U1Backend(t.cell)
            tab = out(t, "table.sL.json")
            nb = s["base"]
            to_b = {a for a, b, _w in tab["fail"] if a >= nb and b < nb}
            c0 = next(c for c in s["accepted"] if s["pos"].index(c) in to_b)
            k0 = tuple(s["keys"][str(c0)])
            u0 = u1.at[k0]["id"]
            self.assertGreaterEqual(s["pos"].index(c0), nb)
            cases = (("code", {"code": {k0: "C-CLIP"}}, "refused_in_u1"), ("change", {"change": {k0}}, "made_diff"),
                     ("pass", {"pass_of": u0}, "only_u1"), ("fail", {"fail_of": u0}, "only_kernel"),
                     ("timeout", {"timeout": 1}, "timeouts"), ("vtimeout", {"code": {k0: "VERIFY_TIMEOUT"}}, "timeouts"),
                     ("etimeout", {"code": {k0: "EXTREMA_TIMEOUT"}}, "timeouts"))
            for name, kw, field in cases:
                kernel_make(t, FakeKernel(t, **kw))
                ck = D.check_k(t.cell, "rL", "sL")
                self.assertFalse(ck["holds"], name)
                self.assertGreater(ck[field], 0, (name, ck))
                clear(t, "rL")
            kernel_make(t, FakeKernel(t, header={"k": 5}))
            ck = D.check_k(t.cell, "rL", "sL")
            self.assertEqual((ck["header"], ck["holds"]), (False, False))
            clear(t, "rL")
            kernel_make(t, FakeKernel(t))
            self.assertTrue(D.check_k(t.cell, "rL", "sL")["holds"])
            quiet(D.cmd_make, t.cell, "sG")
            ck = D.check_k(t.cell, "rL", "sG")          # another run: only the run differs
            self.assertEqual((ck["same_run"], ck["holds"]), (False, False))
            self.assertTrue(ck["header"] and not (ck["made_diff"] or ck["refused_in_u1"] or ck["only_kernel"]
                                                  or ck["only_u1"]), ck)

    def test_g_k_holds_only_when_every_part_does_and_a_check_name_is_no_part(self):
        good = {"same_run": True, "header": True, "made_diff": 0, "refused_in_u1": 0, "timeouts": 0, "only_kernel": 0,
                "only_u1": 0, "names_differ": 3}
        self.assertIs(D.k_holds(good), True)
        for k, v in (("same_run", False), ("header", False), ("made_diff", 1), ("refused_in_u1", 2), ("timeouts", 1),
                     ("only_kernel", 1), ("only_u1", 4)):
            self.assertIs(D.k_holds(dict(good, **{k: v})), False, k)

    def test_the_kernel_must_build_nothing_in_a_pool_of_no_slot_and_answer_the_slots_and_rows_asked(self):
        made, _drop = incomplete(1)
        with toy(made) as t:
            class Built(FakeKernel):
                def CandidatePool(self, p):
                    o = super().CandidatePool(p)
                    o["pairs"][0].pop("early", None)
                    return o

            class Other(FakeKernel):
                def CandidatePool(self, p):
                    o = super().CandidatePool(p)
                    if o["slots"]:
                        o["slots"] = o["slots"][1:]
                    return o

            class Swapped(FakeKernel):          # a slot's id names a candidate of another key
                def CandidatePool(self, p):
                    o = super().CandidatePool(p)
                    if o["cands"]:
                        o["cands"][0]["slot"] += 100
                    return o

            class Short(FakeKernel):            # a table one row short
                def PairwiseCandidates(self, p):
                    o = super().PairwiseCandidates(p)
                    o["rows"] = o["rows"][:-1]
                    return o
            whys = ((Built, "a pool of no slot built something"), (Other, "the kernel's slots are not the ones asked"),
                    (Swapped, "is not of the key"), (Short, "rows, got"))
            for cls, why in whys:
                with self.subTest(fk=cls.__name__), swapped(ship_run, kernel_retry=cls(t)):
                    exits(self, D.cmd_make, t.cell, "rL", 3, why=why)
                    self.assertFalse(any(os.path.exists(os.path.join(D.N6, t.cell, "%s.rL.json" % x))
                                         for x in ("n6", "pool", "table")))
                shutil.rmtree(os.path.join(D.N6, t.cell, "rL"))

    def test_near_inputs_is_m0b_tables_ship_inputs_on_the_staged_files(self):
        with toy(T3.geo_cell(1)) as t:
            d = os.path.join(D.N6, t.cell)
            with swapped(MT, REPO=t.tmp), swapped(ship_run, SHIP=D.N6):
                want = MT.ship_inputs(d, t.cell, t.union)
            got = D.near_inputs(d, t.cell, t.union)
            self.assertEqual(got, want)
            self.assertTrue(got[3])


# -- G-E, stage, read --------------------------------------------------------------------------------------------------
class Published(unittest.TestCase):
    def test_g_e_holds_for_u1_runs_cut_at_2b_and_sees_another_order_or_path(self):
        for seed in (1, 2):
            with toy(T3.geo_cell(seed), b_star=3, published=True) as t:
                for r_ in ("uL", "uG"):
                    self.assertEqual(quiet(D.cmd_make, t.cell, r_)[0], 0)
                    self.assertEqual(out(t, "n6.%s.json" % r_)["budget"], 6)
                e = D.check_e(t.cell)
                self.assertTrue(all(e["uL"].values()) and all(e["uG"].values()), e)
                p = os.path.join(t.tmp, "n4", t.cell, "n4.make.u1.json")
                mk = A.load(p)
                good = copy.deepcopy(mk)
                o = mk["arms"]["OM-L"]["order"]
                o[0], o[1] = o[1], o[0]
                write_json(p, mk)
                self.assertFalse(D.check_e(t.cell)["uL"]["order"])
                mk = copy.deepcopy(good)
                mk["arms"]["OM-L"]["path"][0]["master"] += 1
                write_json(p, mk)
                self.assertFalse(D.check_e(t.cell)["uL"]["path"])
                write_json(p, good)
                self.assertTrue(all(D.check_e(t.cell)["uL"].values()))

    def test_same_prefix_ends_where_the_budget_is_reached_or_the_master_used_nothing(self):
        path = [{"made": 4, "used": 4}, {"made": 6, "used": 2}, {"made": 6, "used": 0}]
        order = list(range(10, 16))
        r = {"order": order[:5], "path": path[:2], "budget": 5, "outside": 0}
        self.assertTrue(all(D.same_prefix(r, order, path).values()))
        r = {"order": order[:3], "path": path[:1], "budget": 3, "outside": 0}
        self.assertTrue(all(D.same_prefix(r, order, path).values()))
        r = {"order": order, "path": path, "budget": 12, "outside": 0}
        self.assertTrue(all(D.same_prefix(r, order, path).values()))
        r = {"order": order[:5], "path": path[:1], "budget": 5, "outside": 0}
        self.assertFalse(D.same_prefix(r, order, path)["ends"])
        r = {"order": order[:5], "path": path[:2], "budget": 5, "outside": 1}
        self.assertFalse(D.same_prefix(r, order, path)["outside"])


class Stage(unittest.TestCase):
    def test_stage_copies_the_four_files_once_and_staged_sees_a_changed_json(self):
        with toy(T3.geo_cell(1)) as t:
            st = D.staged(t.cell)
            names = sorted(n.format(c=t.cell) for n in A.SCENE)
            self.assertEqual((sorted(st["files"]), st["n1_same"]), (names, names))
            for n in names:
                with open(os.path.join(D.N6, t.cell, n), "rb") as f, open(os.path.join(t.bd, n), "rb") as g:
                    self.assertEqual(f.read(), g.read())
            exits(self, D.cmd_stage, t.cell)
            with open(os.path.join(D.N6, t.cell, t.cell + ".groups.json"), "a") as f:
                f.write(" ")
            exits(self, D.staged, t.cell)
            exits(self, D.cmd_make, t.cell, "uL")

    def test_stage_refuses_a_log_with_pages_a_copy_unlike_n1s_another_cell_and_make_an_unstaged_cell(self):
        with toy(T3.geo_cell(1), stage=False) as t:
            exits(self, D.cmd_make, t.cell, "uL")
            exits(self, D.cmd_stage, "f9-n25-s1")
            wal = os.path.join(t.bd, t.cell + ".obrussa-wal")
            with open(wal, "wb") as f:
                f.write(b"page")
            exits(self, D.cmd_stage, t.cell)
            with open(wal, "wb"):
                pass
            with open(os.path.join(t.ud, t.cell + ".obrussa"), "wb") as f:
                f.write(b"another document")
            exits(self, D.cmd_stage, t.cell)
            shutil.rmtree(os.path.join(D.N6, t.cell))
            os.remove(os.path.join(t.ud, t.cell + ".obrussa"))
            self.assertEqual(quiet(D.cmd_stage, t.cell)[0], 0)
            self.assertEqual(len(D.staged(t.cell)["n1_same"]), 3)

    def test_make_refuses_another_run_and_writes_its_files_once(self):
        with toy(T3.geo_cell(1)) as t:
            exits(self, D.cmd_make, t.cell, "xL")
            quiet(D.cmd_make, t.cell, "sG")
            exits(self, D.cmd_make, t.cell, "sG")
            os.makedirs(os.path.join(D.N6, t.cell, "rG"))
            exits(self, D.cmd_make, t.cell, "rG")


class Read(unittest.TestCase):
    def test_read_solves_b_and_the_accepted_and_writes_the_m0b_file_once(self):
        made, _drop = incomplete(1)
        with toy(made, bk_drop=2, b_star=3, published=True) as t:     # N-4's make at 8 b* = 24 covers b_r
            bk = t.bk
            quiet(D.cmd_make, t.cell, "sL")
            self.assertEqual(quiet(D.cmd_read, t.cell, "sL", 30.0, WORKERS, 1)[0], 0)
            nr, rd, m = out(t, "n6.sL.json"), out(t, "n6.read.sL.json"), out(t, "m0b.sL.json")
            d = os.path.join(D.N6, t.cell)
            pool, _tab, fails = A.pool_table(d, "sL", "sL")
            sol = rd["sol"]
            self.assertTrue(set(sol) <= set(nr["keep"]))
            self.assertEqual(len({pool["cands"][x]["pair"] for x in sol}), len(sol))
            self.assertFalse([(x, y) for x in sol for y in sol if (x, y) in fails])
            self.assertGreaterEqual(rd["routed"], len(bk))
            self.assertEqual((rd["status"], rd["legalized"], rd["budget"]), ("OPTIMAL", 0, len(nr["accepted"])))
            self.assertEqual(m["methods"]["oml"]["sol"], sol)
            self.assertEqual(m["methods"]["bk"]["sol"], sorted(bk))
            self.assertEqual(m["b_star"], {"method": "oml"})
            self.assertEqual(sorted(nr["start"]), sorted(bk))            # the real mode starts at BK, in the pool's ids
            tab = out(t, "table.sL.json")
            _p, _t, bfail = A.pool_table(t.bd, "l2", "n1")
            nb = nr["base"]
            self.assertEqual(sorted((x, y) for x, y, _w in tab["fail"] if x < nb and y < nb), sorted(bfail))
            self.assertEqual(tab["fail_bb"], len(bfail))
            self.assertEqual((m["bk"], m["pool_sha"]), ({"method": "bk", "routed": len(bk)}, nr["pool_sha"]))
            l2 = A.load(os.path.join(t.bd, "pool.l2.json"))
            self.assertEqual([A.key(pool["cands"][x]) for x in sorted(bk)], [A.key(l2["cands"][x]) for x in sorted(bk)])
            exits(self, D.cmd_read, t.cell, "sL", 30.0, WORKERS, 1)
            # a run whose pool and table are another make's is not read, nor a pool changed since make
            quiet(D.cmd_make, t.cell, "sG")
            ng = os.path.join(D.N6, t.cell, "n6.sG.json")
            good = A.load(ng)
            write_json(ng, dict(good, pool_sha="0" * 16))
            exits(self, D.cmd_read, t.cell, "sG", 30.0, WORKERS, 1)
            write_json(ng, good)
            with open(os.path.join(D.N6, t.cell, "pool.sG.json"), "a") as f:
                f.write(" ")
            exits(self, D.cmd_read, t.cell, "sG", 30.0, WORKERS, 1)
            self.assertEqual(quiet(D.cmd_read, t.cell, "pub", 30.0, WORKERS, 1)[0], 0)
            pb = out(t, "n6.read.pub.json")
            b_r = len(l2["pairs"]) - len(bk)
            pub = A.load(os.path.join(t.tmp, "n4", t.cell, "n4.make.u1.json"))["arms"]["OM-L"]
            self.assertEqual((pb["b_r"], pb["budget"]), (b_r, min(b_r, len(pub["order"]))))
            self.assertGreaterEqual(pb["routed"], len(bk))
            # a published make that stops at its budget before b_r is not read
            mk = A.load(os.path.join(t.tmp, "n4", t.cell, "n4.make.u1.json"))
            short = dict(mk["arms"]["OM-L"], order=pub["order"][:b_r - 1], path=[dict(pub["path"][0], used=1)])
            write_json(os.path.join(t.tmp, "n4", t.cell, "n4.make.u1.json"), dict(mk, arms={"OM-L": short}))
            os.remove(os.path.join(D.N6, t.cell, "n6.read.pub.json"))
            with self.assertRaises(SystemExit) as cm:
                quiet(D.cmd_read, t.cell, "pub", 30.0, WORKERS, 1)
            self.assertIn("stops before b_r", str(cm.exception))


# -- the gate and the demo ---------------------------------------------------------------------------------------------
FULL = {"pool_s": 100.0, "row_s": 50.0, "rows": 1000}


class Gate(unittest.TestCase):
    def test_the_gate_holds_on_a_cell_whose_checks_hold_and_its_sums_are_the_cells(self):
        made, _drop = incomplete(2)
        with toy(made, bk_drop=2, b_star=3, published=True) as t, \
                swapped(D, OPENED=(t.cell,), full_cost=lambda cell: dict(FULL)):
            bk = t.bk
            for r_ in ("uL", "uG", "sL", "sG"):
                quiet(D.cmd_make, t.cell, r_)
            for r_ in ("rL", "rG"):
                kernel_make(t, FakeKernel(t), r_)
            self.assertEqual(quiet(D.cmd_check, t.cell)[0], 0)
            for r_ in ("rL", "sL", "sG", "pub", "pubG"):
                quiet(D.cmd_read, t.cell, r_, 30.0, WORKERS, 1)
            self.assertEqual(quiet(D.cmd_gate)[0], 0)
            g = A.load(os.path.join(D.N6, "gate.json"))
            row = g["rows"][0]
            self.assertEqual((g["e_pass"], g["k_pass"], g["e_fail"], g["k_fail"], g["holds"]), (1, 1, [], [], True))
            self.assertEqual(g["sum"]["routed"], row["routed"])
            self.assertEqual(g["sum"]["full"], FULL)
            self.assertEqual((row["b_r"], row["bk"]), (row["runs"] - len(bk), len(bk)))
            rl = out(t, "n6.rL.json")
            self.assertEqual(row["attempts"]["rL"], {"made": rl["made"], "accepted": len(rl["accepted"]),
                                                     "refused": len(rl["refused"]), "over": len(rl["over"])})
            self.assertEqual(row["cost"]["demand"]["rows"], rl["backend_report"]["rows_asked"])
            self.assertEqual(row["routed"]["rL"], row["routed"]["sL"])
            self.assertEqual((g["unproved"], g["legalized"]), ([], 0))
            os.remove(os.path.join(D.N6, "gate.json"))
            ck = out(t, "n6.check.json")
            ckp, gp = os.path.join(D.N6, t.cell, "n6.check.json"), os.path.join(D.N6, "gate.json")
            for e_, k_ in ((True, False), (False, True)):
                write_json(ckp, dict(ck, e_holds=e_, k_holds=k_))
                self.assertEqual(quiet(D.cmd_gate)[0], 1, (e_, k_))
                os.remove(gp)
            write_json(ckp, ck)
            rp = os.path.join(D.N6, t.cell, "n6.read.sL.json")
            write_json(rp, dict(A.load(rp), status="FEASIBLE"))
            self.assertEqual(quiet(D.cmd_gate)[0], 0)
            self.assertEqual(A.load(gp)["unproved"], ["%s@sL" % t.cell])
            exits(self, D.cmd_gate)

    def test_check_is_of_an_opened_cell_and_needs_both_g_e_and_g_k(self):
        made, _drop = incomplete(1)
        with toy(made, bk_drop=2, b_star=3, published=True) as t:
            exits(self, D.cmd_check, t.cell)                            # not an opened cell
            D.OPENED, was = (t.cell,), D.OPENED
            self.addCleanup(setattr, D, "OPENED", was)
            exits(self, D.cmd_check, D.DEMO)
            ckp = os.path.join(D.N6, t.cell, "n6.check.json")
            quiet(D.cmd_make, t.cell, "sL")
            kernel_make(t, FakeKernel(t))
            self.assertEqual(quiet(D.cmd_check, t.cell)[0], 1)          # no uL, uG: G-E has nothing to hold
            ck = out(t, "n6.check.json")
            self.assertEqual((ck["e_holds"], ck["k_holds"]), (False, True))
            os.remove(ckp)
            quiet(D.cmd_make, t.cell, "uL")
            self.assertEqual(quiet(D.cmd_check, t.cell)[0], 1)          # uL alone: G-E needs uG too
            ck = out(t, "n6.check.json")
            self.assertTrue(all(ck["G-E"]["uL"].values()))
            self.assertEqual((ck["G-E"]["uG"], ck["e_holds"], ck["k_holds"]), (None, False, True))
            os.remove(ckp)
            quiet(D.cmd_make, t.cell, "uG")
            clear(t, "rL")
            self.assertEqual(quiet(D.cmd_check, t.cell)[0], 1)          # no rL: G-K has nothing to hold
            ck = out(t, "n6.check.json")
            self.assertEqual((ck["e_holds"], ck["k_holds"]), (True, False))
            os.remove(ckp)
            kernel_make(t, FakeKernel(t))
            self.assertEqual(quiet(D.cmd_check, t.cell)[0], 0)
            ck = out(t, "n6.check.json")
            self.assertEqual((ck["e_holds"], ck["k_holds"], sorted(ck["G-K"])), (True, True, ["rL"]))
            exits(self, D.cmd_check, t.cell)


class Cost(unittest.TestCase):
    def test_the_full_cost_is_n1s_beyond_m0bs_and_the_demand_cost_the_kernels_report(self):
        with tempfile.TemporaryDirectory() as tmp, swapped(D, SRC={"x": tmp}):
            for sub, name, body in (("n1", "pool.u1.json", {"cost": {"t_solve": 10.0, "t_verify": 5.5, "n_try": 9}}),
                                    ("m0b", "pool.l2.json", {"cost": {"t_solve": 2.0, "t_verify": 1.0, "n_try": 3}}),
                                    ("n1", "table.v1.json", {"t_tier": [1.0, 2.0, 3.0, 0.0, 0.5], "rows": 50}),
                                    ("m0b", "table.n1.json", {"t_tier": [0.5, 0.5, 0.0, 0.0, 0.0], "rows": 20})):
                os.makedirs(os.path.join(tmp, sub, "x"), exist_ok=True)
                write_json(os.path.join(tmp, sub, "x", name), body)
            self.assertEqual(D.full_cost("x"), {"pool_s": 12.5, "row_s": 5.5, "rows": 30})
        nr = {"backend_report": {"cost": {"t_solve": 3.0, "t_verify": 1.5, "n_try": 7, "cells_max": 99},
                                 "t_tier": [0.25, 0.5, 0.25], "rows_asked": 40, "proc_s": 9.0,
                                 "wall_s": {"pool": 2.0, "rows": 1.5}}}
        self.assertEqual(D.demand_cost(nr), {"pool_s": 4.5, "row_s": 1.0, "rows": 40, "proc_s": 9.0, "wall_s": 3.5})


class Verify(unittest.TestCase):
    def test_verify_sends_the_runs_read_and_bk_in_its_pool_to_the_kernels_check_under_the_root_n6(self):
        import m0b_run
        made, _drop = incomplete(1)
        with toy(made, bk_drop=2) as t:
            quiet(D.cmd_make, t.cell, "sL")
            quiet(D.cmd_read, t.cell, "sL", 30.0, WORKERS, 1)
            rd, vp = out(t, "n6.read.sL.json"), os.path.join(D.N6, t.cell, "n6.verify.sL.json")
            calls, root = [], ship_run.SHIP

            def fake(ship, pool_f, pool, inst, res, k, seed, clean=(True, True), dis=0):
                calls.append({"ship": ship, "pool_f": pool_f, "root": ship_run.SHIP, "k": k, "seed": seed,
                              "run": res["methods"][res["bk"]["method"]]["sol"], "n": len(pool["cands"]),
                              "bk": res["methods"][res["b_star"]["method"]]["sol"], "inst": type(inst).__name__})
                return {"assignments": 2, "kinds": ["bk", "b_star"], "disagreements": dis, "kernel_clean": list(clean),
                        "wall_s": 1.0, "files": []}
            with swapped(m0b_run, verify=fake):
                self.assertEqual(quiet(D.cmd_verify, t.cell, "sL")[0], 0)
            self.assertEqual(ship_run.SHIP, root)
            c = calls[0]
            pool = A.load(os.path.join(D.N6, t.cell, "pool.sL.json"))
            self.assertEqual((c["ship"], c["pool_f"], c["root"], c["k"], c["seed"], c["n"], c["inst"]),
                             (t.cell, os.path.join(D.N6, t.cell, "pool.sL.json"), D.N6, 0, 1, len(pool["cands"]),
                              "SparseInstance"))
            self.assertEqual((c["run"], c["bk"]), (rd["sol"], sorted(t.bk)))
            v = out(t, "n6.verify.sL.json")
            self.assertEqual((v["names"], v["routed"], v["items"]),
                             (["sL", "BK"], [len(rd["sol"]), len(t.bk)], len(rd["sol"]) + len(t.bk)))
            exits(self, D.cmd_verify, t.cell, "sL")
            os.remove(vp)
            rp = os.path.join(D.N6, t.cell, "n6.read.sL.json")
            write_json(rp, dict(rd, pool_sha="0" * 16))                 # a read of another pool
            with swapped(m0b_run, verify=fake):
                exits(self, D.cmd_verify, t.cell, "sL", why="changed since make")
            write_json(rp, rd)
            self.assertEqual(len(calls), 1)
            with swapped(m0b_run, verify=fake):
                self.assertEqual(quiet(D.cmd_verify, t.cell, "sL")[0], 0)
            for kw in ({"clean": (True, False)}, {"dis": 1}):
                os.remove(vp)
                with swapped(m0b_run, verify=lambda *a, kw=kw: fake(*a, **kw)):
                    self.assertEqual(quiet(D.cmd_verify, t.cell, "sL")[0], 1, kw)
            os.remove(vp)

            def boom(*a):
                raise RuntimeError("the kernel died")
            with swapped(m0b_run, verify=boom), self.assertRaises(RuntimeError):
                quiet(D.cmd_verify, t.cell, "sL")
            self.assertEqual(ship_run.SHIP, root)


def demo_files(d, cell, run_, **edit):
    """A demo cell's files of run_ by hand: make, read, verify, realize, check; edit[name] updates one of them."""
    files = {"n6": {"backend_report": {"n_timeout": 0, "cost": {"t_solve": 1.0}, "t_tier": [1.0], "rows_asked": 5,
                                       "proc_s": 3.0, "wall_s": {"pool": 1.0}},
                    "refused": [[7, "C-CLIP"]], "pool_sha": "abc", "bk": 70, "budget": 30, "made": 12,
                    "accepted": list(range(11))},
             "read": {"status": "OPTIMAL", "legalized": 0, "routed": 75},
             "verify": {"kernel_clean": [True, True], "disagreements": 0, "items": 145, "wall_s": 9.0},
             "realize": {"refused": [], "recheck": True, "recheck_failed": [], "pool_sha": "abc", "accepted": 75},
             "check": {"failed": [], "runs": 75}}
    for k, v in edit.items():
        files[k].update(v)
    os.makedirs(os.path.join(d, cell), exist_ok=True)
    os.makedirs(os.path.join(d, "demo"), exist_ok=True)
    write_json(os.path.join(d, cell, "n6.%s.json" % run_), files["n6"])
    write_json(os.path.join(d, cell, "n6.read.%s.json" % run_), files["read"])
    write_json(os.path.join(d, cell, "n6.verify.%s.json" % run_), files["verify"])
    obrussa = os.path.join(d, "demo", "%s.%s.obrussa" % (cell, run_))
    write_json(obrussa + ".json", files["realize"])
    write_json(obrussa + ".check.json", files["check"])


class Demo(unittest.TestCase):
    def test_the_demo_is_clean_only_when_every_step_is(self):
        bad = {"make": {"n6": {"refused": [[7, "VERIFY_TIMEOUT"]]}},
               "read": {"read": {"status": "FEASIBLE"}},
               "verify": {"verify": {"disagreements": 1}},
               "realize": {"realize": {"pool_sha": "abd"}},
               "check": {"check": {"failed": [{"run": "x"}]}}}
        more = {"read": {"read": {"legalized": 1}}, "verify": {"verify": {"kernel_clean": [True, False]}},
                "realize": {"realize": {"refused": [{"c": 3}]}}, "check": {"check": {"runs": 74}},
                "make": {"n6": {"backend_report": {"n_timeout": 1, "cost": {}, "t_tier": [], "rows_asked": 0,
                                                   "proc_s": 0.0, "wall_s": {}}}}}
        with tempfile.TemporaryDirectory() as tmp, swapped(D, N6=tmp):
            demo_files(tmp, D.DEMO, "rL")
            self.assertEqual(quiet(D.cmd_demo, D.DEMO, "rL")[0], 0)
            got = A.load(os.path.join(tmp, D.DEMO, "demo.rL.json"))
            self.assertEqual((got["clean"], got["refused"], got["routed"]), (True, {"C-CLIP": 1}, 75))
            exits(self, D.cmd_demo, D.DEMO, "rL")
            rz = ({"realize": {"realize": {"recheck_failed": [{"run": 3}]}}}, {"realize": {"realize": {"recheck": False}}},
                  {"realize": {"realize": {"accepted": 74}}})
            for i, case in enumerate((bad, more) + rz):
                for step, edit in case.items():
                    run_ = "r%d%s" % (i, step)
                    demo_files(tmp, D.DEMO, run_, **edit)
                    self.assertEqual(quiet(D.cmd_demo, D.DEMO, run_)[0], 1, step)
                    st = A.load(os.path.join(tmp, D.DEMO, "demo.%s.json" % run_))["steps"]
                    self.assertEqual([k for k, v in st.items() if not v], [step], (i, step))


class Decide(unittest.TestCase):
    def test_the_row_is_g_e_first_then_g_k_then_the_demo_and_the_file_is_written_once(self):
        n = len(D.OPENED)
        gate = {"cells": list(D.OPENED), "e_pass": n, "k_pass": n, "e_fail": [], "k_fail": []}
        demo = {"cell": D.DEMO, "run": "rL", "clean": True, "steps": {"make": True}, "routed": 75, "bk": 70}
        self.assertEqual(D.ROWS, ("demand", "driver-fix", "kernel-fix", "demo-fail"))
        cases = (((n, n, True), "demand"), ((n, n, False), "demo-fail"), ((n, n - 1, True), "kernel-fix"),
                 ((n, n - 1, False), "kernel-fix"), ((n - 1, n, True), "driver-fix"), ((n - 1, n - 1, True), "driver-fix"),
                 ((n - 1, n - 1, False), "driver-fix"))
        with tempfile.TemporaryDirectory() as tmp, swapped(D, N6=tmp):
            os.makedirs(os.path.join(tmp, D.DEMO))
            gp, dp = os.path.join(tmp, "gate.json"), os.path.join(tmp, D.DEMO, "demo.rL.json")
            op = os.path.join(tmp, "decision.json")
            for (e_, k_, clean), row in cases:
                g = dict(gate, e_pass=e_, k_pass=k_, e_fail=["x"] * (n - e_), k_fail=["y"] * (n - k_))
                write_json(gp, g)
                write_json(dp, dict(demo, clean=clean))
                self.assertEqual(D.row_of(g, dict(demo, clean=clean)), row)
                self.assertEqual(quiet(D.cmd_decide)[0], 0 if row == "demand" else 1, row)
                got = A.load(op)
                self.assertEqual((got["row"], got["e_pass"], got["k_pass"], got["cells"], got["demo"]["clean"]),
                                 (row, e_, k_, n, clean))
                self.assertEqual((got["e_fail"], got["k_fail"], got["demo"]["routed"]), (g["e_fail"], g["k_fail"], 75))
                exits(self, D.cmd_decide)
                os.remove(op)
            write_json(gp, dict(gate, cells=list(D.OPENED)[1:]))
            exits(self, D.cmd_decide, why="not of the opened cells")
            write_json(gp, gate)
            for other in ({"run": "rG"}, {"cell": "f1-n100-s24"}):
                write_json(dp, dict(demo, **other))
                exits(self, D.cmd_decide, why="not the demo cell's rL")
            self.assertFalse(os.path.exists(op))


class Pins(unittest.TestCase):
    def test_the_constants_are_n1s_union_pool_and_the_rounds_cells(self):
        self.assertEqual(D.POOL_ARGS, {"k": 4, "lanes": 3, "via_window_mm": 1500.0, "grade_waste": True, "layers": 1,
                                       "pipe_lanes": 1})
        self.assertEqual(D.OPENED, tuple("%s-n100-s%d" % (f, s) for s in (21, 22) for f in ("f1", "f2", "f3", "f4", "f5"))
                         + tuple("%s-n100-s%d" % (f, s) for s in (100, 101, 102, 103) for f in ("f6", "f7", "f8")))
        self.assertEqual(D.DEMO, "f1-n100-s23")
        self.assertEqual(set(D.SRC), set(D.OPENED) | {D.DEMO})
        self.assertEqual(D.RUNS, {"uL": ("u1", "u1", "OM-L"), "uG": ("u1", "u1", "OM-G"), "sL": ("real", "u1", "OM-L"),
                                  "sG": ("real", "u1", "OM-G"), "rL": ("real", "kernel", "OM-L"),
                                  "rG": ("real", "kernel", "OM-G")})
        self.assertEqual((D.SHARDS, D.ABSENT, D.DUP), (8, "U1_ABSENT", "DUP"))
        self.assertEqual(D.TIMEOUTS, ("VERIFY_TIMEOUT", "EXTREMA_TIMEOUT"))
        build = os.path.join(REPO, "build")
        self.assertEqual(D.SRC, dict([(c, os.path.join(build, "n4")) for c in D.OPENED[:10]]
                                     + [(c, os.path.join(build, "n5")) for c in D.OPENED[10:]] + [(D.DEMO, D.N6)]))

    def test_the_script_is_the_one_under_test(self):
        self.assertEqual(os.path.dirname(os.path.abspath(D.__file__)), os.path.abspath(SCRIPTS))


if __name__ == "__main__":
    unittest.main()
