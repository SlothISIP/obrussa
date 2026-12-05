"""SB: the tightened masters (rl/gen_ptight.py). On toys: with nothing tightened the model is gen_omplan.master's (both
stages' protos are equal) and the planner is gen_omplan.gen_om_x; the fill rows are assign_sparse's; both encodings
are the surrogate's C-FILL on every assignment; f and p read the truth, and with both the master is the u1 model of the
planner's candidates (its optimum, legal under the truth); h hints a later master with the current solution; the seed
reaches both stages; plan_run's dispatch and errors. On a real 250-run cell: the untightened model is gen_omplan's.
Standard library, ortools.
  python tests/test_gen_ptight.py"""
import contextlib
from collections import defaultdict
import hashlib
import itertools
import os
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
import frozen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import gen_ptight as W
import gen_pnoise as Z
import test_n2_gen as T2
import assign_sparse
from ortools.sat.python import cp_model

P, E, G, L, C = W.P, W.E, W.G, W.L, W.C
A = E.A
c_, pools, sym, toy = T2.c_, T2.pools, T2.sym, T2.toy
REAL = cp_model.CpSolver


def digest(m):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.pb")
        if not m.ExportToFile(f):
            raise RuntimeError("the model did not export")
        return hashlib.sha256(Path(f).read_bytes()).hexdigest()


class Stop(Exception):
    pass


@contextlib.contextmanager
def spy(solve=True):
    """cp_model.CpSolver records each solve's (model digest, seed, det, workers), then solves (or raises Stop)."""
    seen = []

    class Spy(REAL):
        def Solve(self, model, *a, **kw):
            p = self.parameters
            seen.append((digest(model), p.random_seed, p.max_deterministic_time, p.num_workers))
            if not solve:
                raise Stop()
            return super().Solve(model, *a, **kw)

    cp_model.CpSolver = Spy
    try:
        yield seen
    finally:
        cp_model.CpSolver = REAL


def truth_of(c):
    """A toy's u1 truth: every candidate of the union is present (environment id = union id)."""
    return W.Truth({i: x for i, x in enumerate(c.union["cands"])}, c.adj, c.run_of)


@contextlib.contextmanager
def made_toy(seed, n_run=6, p_fail=0.3, n_make=4):
    """(cell, Known with n_make new candidates made, the unmade candidates with a parent, a pen of them) of
    test_n2_gen.random_toy(seed); six runs so that C-FILL rows bind (a tray holds four of the toys' areas)."""
    base, union, fails = T2.random_toy(seed, n_run=n_run, p_fail=p_fail)
    with toy(base, union, fails) as t:
        c = G.Cell(t.cell)
        k = G.Known(c)
        rnd = random.Random(seed)
        for x in rnd.sample(c.X, min(n_make, len(c.X))):
            k.make(x)
        unmade = [x for x in c.X if x not in k.made and c.P[x] is not None]
        pen = {x: rnd.choice((0.0, 0.5, 2.0, 50.0)) for x in unmade}
        yield c, k, unmade, pen


def every_of(k, unmade):
    return sorted(set(k.made) | set(unmade))


def sparse_rows(pool, fails, keep):
    """assign_sparse's C-FILL rows of the candidates keep (pool ids): (j, tray, own, other runs' holders, cap, closed)."""
    inst, old, _new = A.sub_instance(pool, fails, keep)
    return [(old[j], tray, own, sorted(old[i] for i in terms), capa, closed)
            for (j, tray, own, terms, capa, closed) in inst.fill_rows]


def grouped_rows(rows, groups, run_of):
    return [(j, tray, own, sorted(i for r, cs in groups[key] if r != run_of[j] for i in cs), capa, closed)
            for (j, tray, own, key, capa, closed) in rows]


def u1_optimum(c, every, unmade=None, cap=None):
    """The u1 model of the candidates every (the true pairs and C-FILL rows), solved to optimum: (runs, instance,
    new id of each)."""
    inst, old, new_of = A.sub_instance(c.union, c.ufail, every)
    capped = None if cap is None else ([new_of[x] for x in unmade], cap)
    s, info = A.solve(inst, workers=1, seed=1, det=60.0, cap=capped)
    if info["status"] != "OPTIMAL":
        raise RuntimeError("the toy's u1 model was not solved to optimum")
    return len(s), inst, new_of


class Registry(unittest.TestCase):
    def test_the_planners_compose_on_x100(self):
        self.assertEqual(W.PLANNERS, {"X100": "", "X100h": "h", "X100hf": "hf", "X100hfp": "hfp"})
        self.assertEqual(W.TRUTH, "fp")
        self.assertEqual(W.X100, dict(det=100., cap=True, det2=30., rule=None))
        self.assertEqual((W.TAU, W.SDET), (.75, .05))

    def test_cost_is_gen_omcosts(self):
        path = [dict(status2=None), dict(status2="FEASIBLE"), dict(status2=None, cost=7.0)]
        self.assertEqual(W.cost(path), 100. + 130. + 7.)
        self.assertEqual(W.cost(path), sum(C.spec_cost(C.ARMS["X100"], x) for x in path))


class TruthReads(unittest.TestCase):
    def test_fails_maps_every_slot_of_a_u1_candidate_back_and_skips_the_run(self):
        cands = {0: {"id": 10}, 1: {"id": 11}, 2: {"id": 11}, 3: {"id": 12}, 4: {"id": 13}}
        run_of = [0, 1, 1, 0, 2]
        adj = {10: {11, 12, 13}, 11: {10}, 12: {10}, 13: {10, 99}}
        t = W.Truth(cands, adj, run_of)
        self.assertEqual(t.back, {10: [0], 11: [1, 2], 12: [3], 13: [4]})
        self.assertEqual(t.fails(0), [1, 2, 4])        # 3 is run 0's; 1 and 2 are one u1 candidate
        self.assertEqual(t.fails(4), [0])              # u1 candidate 99 is no slot's
        self.assertEqual(t.fails(3), [])               # its one failing pair is with its own run
        self.assertEqual(t.fails(2), [0])
        self.assertIs(t.data(2), cands[2])
        self.assertEqual(dict(t.n), {"fails": 4, "data": 1})
        with self.assertRaises(KeyError):
            t.fails(5)                                 # a slot with no u1 candidate

    def test_of_env_keeps_the_slots_with_a_u1_candidate(self):
        env = types.SimpleNamespace(
            backend=types.SimpleNamespace(at={"k0": {"id": 5}, "k2": {"id": 7}, "kx": {"id": 9}}, adj={5: {7}, 7: {5}}),
            dc=types.SimpleNamespace(keys=["k0", "k1", "k2"], run_of=[0, 1, 2]))
        t = W.Truth.of_env(env)
        self.assertEqual(t.uid, {0: 5, 2: 7})
        self.assertEqual(t.back, {5: [0], 7: [2]})
        self.assertEqual((t.fails(0), t.fails(2)), ([2], [0]))


class FillRows(unittest.TestCase):
    def test_the_rows_are_assign_sparses_on_random_toys(self):
        n = 0
        for seed in (20, 21, 22, 23):
            base, union, fails = T2.random_toy(seed, n_run=6, p_fail=0.3)
            run_of = [x["pair"] for x in union["cands"]]
            rnd = random.Random(seed)
            ids = list(range(len(union["cands"])))
            for keep in (ids, sorted(rnd.sample(ids, len(ids) // 2))):
                rows, groups = W.fill_rows(keep, lambda c: union["cands"][c], W.spec_fn(union), run_of, union["eps"])
                self.assertEqual(grouped_rows(rows, groups, run_of), sparse_rows(union, fails, keep), seed)
                for g in groups.values():
                    self.assertEqual([r for r, _ in g], sorted({r for r, _ in g}))
                    self.assertTrue(all(cs == sorted(set(cs)) for _r, cs in g))
                self.assertEqual(set(groups), {key for _j, _t, _o, key, _c, _cl in rows})
                n += len(rows)
        self.assertGreater(n, 0)

    def test_a_closed_tray_is_a_row_and_a_repeated_tray_one_holder(self):
        base, union, fails = T2.random_toy(24, n_run=6, p_fail=0.3)
        cands = union["cands"]
        cands[3]["fill"]["own"][0]["closed"] = True
        cands[3]["fill"]["own"][0]["A"] = 1e9                # under its cap: only the closed flag writes the row
        for i in (5, 9, 40):
            mem = cands[i]["fill"]["mem"]["5"]
            mem.append(mem[0])                         # the tray twice in a candidate's members
        run_of = [x["pair"] for x in cands]
        ids = list(range(len(cands)))
        rows, groups = W.fill_rows(ids, lambda c: cands[c], W.spec_fn(union), run_of, union["eps"])
        self.assertEqual(grouped_rows(rows, groups, run_of), sparse_rows(union, fails, ids))
        self.assertIn((3, cands[3]["fill"]["own"][0]["c"]), [(j, t) for j, t, *_r, closed in rows if closed])
        self.assertTrue(all(len(cs) == len(set(cs)) for g in groups.values() for _r, cs in g))

    def test_the_groups_are_in_run_order_whatever_the_ids(self):
        base, union, fails = T2.random_toy(25, n_run=6, p_fail=0.3)
        cands = union["cands"]
        run_of = [5 - x["pair"] for x in cands]                 # the ids no longer increase with the run
        rows, groups = W.fill_rows(range(len(cands)), lambda c: cands[c], W.spec_fn(union), run_of, union["eps"])
        self.assertTrue(any(len(g) > 1 for g in groups.values()))
        for g in groups.values():
            self.assertEqual([r for r, _ in g], sorted({r for r, _ in g}))

    def test_a_tie_at_the_cap_is_the_dense_sums(self):
        """Four runs on one tray: run 3's cap is its dense worst (assign_sparse's sum, 1.2999999999999998) and the
        grouped worst (the total less its own share, 1.3) a rounding above it: no row, as assign_sparse; run 1 binds."""
        areas = (0.1, 0.2, 0.3, 0.7)
        limits = (10.0, 1.0, 10.0, areas[3] + sum(areas[:3]))  # the dense sum (sum() compensates since Python 3.12)
        specs = {"S%d" % r: {"area": a, "ds": "5", "limit": lim, "od": 10.0}
                 for r, (a, lim) in enumerate(zip(areas, limits))}
        pairs = [{"a": "A%d" % r, "b": "B%d" % r, "spec": "S%d" % r, "pair": r} for r in range(4)]
        cands = [{"id": r, "pair": r, "S": 100.0, "L": 1000.0, "B": 0,
                  "fill": {"mem": {"5": ["t0"]}, "own": [{"c": "t0", "A": 1.0, "closed": False}]}} for r in range(4)]
        pool = {"eps": 0.0, "specs": specs, "pairs": pairs, "cands": cands}
        run_of = [0, 1, 2, 3]
        rows, groups = W.fill_rows(range(4), lambda c: cands[c], W.spec_fn(pool), run_of, 0.0)
        self.assertEqual(grouped_rows(rows, groups, run_of), sparse_rows(pool, {}, run_of))
        self.assertEqual([r[0] for r in rows], [1])
        self.assertGreater(areas[3] + (sum(areas) - areas[3]), limits[3])   # the grouped worst alone would bind


def fill_pool(limit_t=0.4):
    """Four runs of two or three candidates on trays t0-t2: runs 0 and 2 of area 100, runs 1 and 3 of 160; caps 405
    (t0, t2) and 270 (t1), no sum of the areas on a cap; run 3's candidate on t1 alone is closed there. limit_t is
    runs 1 and 3's limit: at 0.15 their caps are 180 and 120, under what runs 0 and 2 load on t0 and t1 (200)."""
    specs = {"S": {"area": 100.0, "ds": "5", "limit": 0.4, "od": 20.0},
             "T": {"area": 160.0, "ds": "5", "limit": limit_t, "od": 25.0}}
    pairs = [{"a": "A%d" % r, "b": "B%d" % r, "spec": "ST"[r % 2], "pair": r} for r in range(4)]
    layout = {0: [(0, 1), (1,), (2,)], 1: [(0,), (0, 2)], 2: [(0, 1), (1, 2)], 3: [(0,), (1,), (0, 2)]}
    cands = []
    for r, opts in layout.items():
        for trays in opts:
            cands.append({"id": len(cands), "pair": r, "S": 100.0, "L": 1000.0, "B": 0,
                          "fill": {"mem": {"5": ["t%d" % t for t in trays]},
                                   "own": [{"c": "t%d" % t, "A": 600.0 if t == 1 else 900.0,
                                            "closed": (r, trays) == (3, (1,))} for t in trays]}})
    return {"eps": 0.05, "specs": specs, "pairs": pairs, "cands": cands}


def feasible(rows, groups, run_of, spec_of, ids, on, enc):
    m = cp_model.CpModel()
    every = {c: m.NewBoolVar("e%d" % c) for c in ids}
    by = defaultdict(list)
    for c in ids:
        by[run_of[c]].append(every[c])
    for r in sorted(by):
        m.AddAtMostOne(by[r])
    enc(m, rows, groups, every, run_of, spec_of, dict(clauses=0, fill_rows=0, fill_terms=0, closed=0))
    for c in ids:
        m.Add(every[c] == (1 if c in on else 0))
    s = REAL()
    s.parameters.num_workers = 1
    return s.Solve(m) in (cp_model.OPTIMAL, cp_model.FEASIBLE)


class Encodings(unittest.TestCase):
    def test_both_encodings_are_the_surrogates_c_fill_on_every_assignment(self):
        for limit_t in (0.4, 0.15):                     # at 0.15 a row binds only while its own candidate is routed
            pool = fill_pool(limit_t)
            ids = [x["id"] for x in pool["cands"]]
            run_of = [x["pair"] for x in pool["cands"]]
            spec_of = W.spec_fn(pool)
            rows, groups = W.fill_rows(ids, lambda c: pool["cands"][c], spec_of, run_of, pool["eps"])
            sur = assign_sparse.SparseSurrogate(pool, {})
            by = defaultdict(list)
            for c in ids:
                by[run_of[c]].append(c)
            seen = defaultdict(int)
            for pick in itertools.product(*[[None] + by[r] for r in sorted(by)]):
                on = [c for c in pick if c is not None]
                want = all(sur.fill_ok(j, [i for i in on if i != j])[0] for j in on)
                got = [feasible(rows, groups, run_of, spec_of, ids, set(on), enc)
                       for enc in (W.loads_encoding, W.sum_encoding)]
                self.assertEqual(got, [want, want], (limit_t, on))
                closed = any(c == 8 for c in on)
                seen[(want, closed)] += 1
            self.assertGreater(seen[(True, False)], 0)
            self.assertGreater(seen[(False, False)], 0)     # a load, not a closed tray, refuses these
            self.assertGreater(seen[(False, True)], 0)
            if limit_t < 0.4:                               # run 1's rows on t0 sit under runs 0 and 2's load (200)
                t0 = [r for r in rows if r[1] == "t0" and run_of[r[0]] == 1 and not r[5]]
                self.assertTrue(t0 and all(r[4] < 200 for r in t0))
                self.assertTrue(sur.fill_ok(0, [5])[0] and sur.fill_ok(5, [0])[0])

    def test_the_stats_count_rows_terms_and_loads(self):
        pool = fill_pool()
        ids = [x["id"] for x in pool["cands"]]
        run_of = [x["pair"] for x in pool["cands"]]
        spec_of = W.spec_fn(pool)
        rows, groups = W.fill_rows(ids, lambda c: pool["cands"][c], spec_of, run_of, pool["eps"])
        out = {}
        for enc in (W.loads_encoding, W.sum_encoding):
            m = cp_model.CpModel()
            every = {c: m.NewBoolVar("e%d" % c) for c in ids}
            stats = dict(clauses=0, fill_rows=0, fill_terms=0, closed=0)
            enc(m, rows, groups, every, run_of, spec_of, stats)
            out[enc.__name__] = stats
        n_closed = sum(1 for r in rows if r[5])
        self.assertEqual(n_closed, 1)
        for stats in out.values():
            self.assertEqual((stats["fill_rows"], stats["closed"]), (len(rows) - n_closed, n_closed))
        keys = {r[3] for r in rows if not r[5]}
        self.assertEqual(out["sum_encoding"]["loads"], len(keys))
        self.assertEqual(out["sum_encoding"]["fill_terms"], sum(len(cs) for key in keys for _r, cs in groups[key]))
        self.assertEqual(out["loads_encoding"]["fill_terms"],
                         sum(sum(1 for r, _cs in groups[key] if r != run_of[j]) for j, _t, _o, key, _c, cl in rows
                             if not cl))
        self.assertEqual(out["loads_encoding"]["loads"],
                         len({(r, key[1], key[0]) for j, _t, _o, key, _c, cl in rows if not cl
                              for r, _cs in groups[key] if r != run_of[j]}))

    def test_f_writes_the_rows_as_load_sums_and_the_rest_as_loads(self):
        with made_toy(30) as (c, k, unmade, pen):
            seen, was = [], (W.loads_encoding, W.sum_encoding)

            def named(name, fn):
                def f(*a):
                    seen.append(name)
                    return fn(*a)
                return f
            W.loads_encoding, W.sum_encoding = named("loads", was[0]), named("sum", was[1])
            try:
                tr = truth_of(c)
                for kw in (dict(), dict(truth=tr, pairs=True), dict(truth=tr, fill=True),
                           dict(truth=tr, fill=True, pairs=True)):
                    W.build(k, W.TAU, [], pen, **kw)
            finally:
                W.loads_encoding, W.sum_encoding = was
            self.assertEqual(seen, ["loads", "loads", "sum", "sum"])


class UntightenedIsGenOmplan(unittest.TestCase):
    """With nothing tightened, build() is gen_omplan.master's model in its order (equal protos, both stages) and
    gen_om_t is gen_omplan.gen_om_x."""

    def test_the_models_and_results_are_gen_omplans_on_random_toys(self):
        rows = calls2 = 0
        for seed in (30, 31, 32, 33, 34):
            with made_toy(seed) as (c, k, unmade, pen):
                hint = sorted(k.made)[:3]
                for cap, det2 in ((None, 0.), (2, 30.), (0, 30.)):
                    with spy() as a_seen:
                        a = P.master(k, W.TAU, hint, 30., pen, cap, det2)
                    with spy() as b_seen:
                        b = W.master(k, W.TAU, hint, 30., pen, cap, det2)
                    self.assertEqual(b_seen, a_seen, (seed, cap))
                    self.assertEqual(b[:5], a[:5], (seed, cap))
                    self.assertEqual({x: b[5][x] for x in a[5]}, a[5])
                    calls2 += len(a_seen) == 2
                *_, stats = W.build(k, W.TAU, hint, pen)
                rows += stats["fill_rows"]
        self.assertGreater(rows, 0)
        self.assertGreater(calls2, 0)

    def test_gen_om_t_without_tightening_is_gen_om_x(self):
        many = 0
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                for det, cap, det2 in ((30., False, 0.), (100., True, 30.)):
                    k1, k2 = G.Known(c), G.Known(c)
                    o1, p1 = P.gen_om_x(k1, 8, W.TAU, det, W.SDET, cap, det2)
                    o2, p2 = W.gen_om_t(k2, 8, W.TAU, det, W.SDET, cap, det2, "")
                    self.assertEqual(o2, o1, seed)
                    self.assertTrue(o1)
                    drop = {"master_s"}
                    self.assertEqual([{x: e[x] for x in e if x not in drop} for e in p1],
                                     [{x: e[x] for x in p1[i] if x not in drop} for i, e in enumerate(p2)])
                    self.assertTrue(all({"hint_n", "build_s", "fill_rows", "fill_terms", "loads", "closed"} <= set(e)
                                        for e in p2))
                    many += len(p1) > 1
        self.assertGreater(many, 0)

    def test_unknown_tightenings_and_a_missing_truth_raise(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            k = G.Known(G.Cell(t.cell))
            with self.assertRaises(KeyError):
                W.gen_om_t(k, 8, W.TAU, 30., W.SDET, True, 30., "hx")
            for kw in (dict(fill=True), dict(pairs=True)):
                with self.assertRaises(RuntimeError):
                    W.build(k, W.TAU, [], {}, **kw)
            self.assertEqual(k.order, [])


def lopsided_true():
    """test_rl_omplan.lopsided with the child of a (3) failing with b and d in truth: the prior keeps no row of 3's
    parent (Z, 0.596 < tau), so the master believes 3, b and d route all three runs."""
    cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 2, 0),
             c_(3, 0, 0, 0, 1), c_(4, 1, 0, 2, 1), c_(5, 2, 0, 2, 1)]
    base, union = pools(cands, 3)
    return base, union, sym([(0, 1), (0, 2), (3, 1), (3, 2)])


def full_tray():
    """Three runs on one tray of cap 225 (two of the areas): B is a, b, d; the child of d (3) holds the tray too."""
    cands = [c_(0, 0, 0, 0, 0, trays=(0,), A_=500.0), c_(1, 1, 0, 0, 0, trays=(0,), A_=500.0),
             c_(2, 2, 0, 0, 0, trays=(0,), A_=500.0), c_(3, 2, 0, 0, 1, trays=(0,), A_=500.0)]
    base, union = pools(cands, 3)
    return base, union, {}


class Tightened(unittest.TestCase):
    def test_p_sees_a_true_pair_the_prior_drops(self):
        base, union, fails = lopsided_true()
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            q = P.master(k, W.TAU, [1, 2], 30., {})
            self.assertEqual((q[1], q[2]), ([3], 3))               # the prior's plan: 3 with b and d
            tr = truth_of(c)
            got = W.master(k, W.TAU, [1, 2], 30., {}, truth=tr, pairs=True)
            self.assertEqual((sorted(got[1]), got[2], got[3]), ([4, 5], 3, "OPTIMAL"))
            self.assertEqual(tr.n["fails"], 3)
            self.assertEqual(got[4], 2 + 2)                        # B's two rows and 3's two true rows

    def test_p_skips_a_true_pair_with_a_candidate_the_planner_lacks(self):
        """A new candidate without a parent (6: B has no candidate of its run's sequence 1) is none of the master's
        candidates (N-3's: no prior), whatever its true pairs."""
        base, union, fails = lopsided_true()
        union["cands"].append(c_(6, 1, 1, 0, 1))
        fails.update(sym([(3, 6)]))
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            c = G.Cell(t.cell)
            self.assertIn(6, c.X)
            self.assertIsNone(c.P[6])
            k = G.Known(c)
            tr = truth_of(c)
            self.assertEqual(tr.fails(3), [1, 2, 6])
            m, every, y, price, stats = W.build(k, W.TAU, [1, 2], {}, truth=tr, pairs=True)
            self.assertEqual((sorted(every), sorted(y)), ([0, 1, 2, 3, 4, 5], [3, 4, 5]))
            self.assertEqual(stats["clauses"], 2 + 2)              # B's two rows and 3's rows with b and d, not 6

    def test_f_sees_an_unmade_candidates_load(self):
        base, union, fails = full_tray()
        with toy(base, union, fails, n1_outputs=False, sol_b=[0, 1], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            q = P.master(k, W.TAU, [0, 1], 30., {})
            self.assertEqual((q[1], q[2]), ([3], 3))               # the made rows do not count 3's load
            tr = truth_of(c)
            got = W.master(k, W.TAU, [0, 1], 30., {}, truth=tr, fill=True)
            self.assertEqual((got[1], got[2], got[3]), ([], 2, "OPTIMAL"))
            self.assertEqual(tr.n["data"], 2)
            self.assertEqual(got[2], u1_optimum(c, [0, 1, 2, 3])[0])

    def test_with_f_and_p_the_master_is_the_u1_optimum_of_its_candidates(self):
        for seed in (40, 41, 42, 43, 44):
            with made_toy(seed, p_fail=0.35) as (c, k, unmade, pen):
                every = every_of(k, unmade)
                for cap in (None, 1, 3):
                    tr = truth_of(c)
                    ux, uy, val, st, clauses, info = W.master(k, W.TAU, [], 60., pen, cap, 0., tr, True, True)
                    self.assertEqual(st, "OPTIMAL")
                    want, inst, new_of = u1_optimum(c, every, unmade, cap)
                    self.assertEqual(val, want, (seed, cap))
                    chosen = [new_of[x] for x in ux + uy]
                    self.assertEqual(len(inst.legalize(chosen)), len(chosen))
                    if cap is not None:
                        self.assertLessEqual(len(uy), cap)
                    self.assertEqual(clauses, inst.n_conflicts)
                    self.assertEqual((tr.n["fails"], tr.n["data"]), (len(unmade), 2 * len(unmade)))
                    self.assertEqual(info["fill_rows"] + info["closed"], len(inst.fill_rows))


class Hint(unittest.TestCase):
    def run_hints(self, c, tight):
        """gen_om_t with tight on the toy, the hint of every master and the solution after every plan."""
        k = G.Known(c)
        hints, sols, chosen = [], [], []
        orig, solve = W.master, k.solve

        def m_spy(k_, tau, hint, *a, **kw):
            hints.append(list(hint))
            out = orig(k_, tau, hint, *a, **kw)
            chosen.append(out[0] + out[1])
            return out

        def s_spy(det, hint):
            s, info = solve(det, hint)
            sols.append(list(s))
            return s, info

        W.master, k.solve = m_spy, s_spy
        try:
            order, path = W.gen_om_t(k, 8, W.TAU, 30., W.SDET, True, 30., tight)
        finally:
            W.master = orig
        return k, hints, sols, chosen, path

    def test_h_hints_a_later_master_with_the_current_solution(self):
        many = 0
        for seed in (16, 17):
            base, union, fails = T2.hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                for tight in ("h", ""):
                    k, hints, sols, chosen, path = self.run_hints(c, tight)
                    self.assertEqual(hints[0], list(k.sol_b))
                    sol = list(k.sol_b)
                    for i in range(1, len(hints)):
                        if len(sols[i - 1]) >= len(sol):
                            sol = sols[i - 1]
                        self.assertEqual(hints[i], sol if tight else chosen[i - 1], (seed, tight, i))
                        self.assertEqual(path[i]["hint_n"], path[i - 1]["routed"] if tight else path[i - 1]["master"])
                    self.assertEqual(path[0]["hint_n"], len(k.sol_b))
                    many += len(hints) > 1 and any(hints[i] != chosen[i - 1] for i in range(1, len(hints)))
        self.assertGreater(many, 0)                                # h changed a hint somewhere

    def test_a_shorter_solve_keeps_the_solution(self):
        """A solve that routes fewer runs than the solution is not kept (gen_omplan.gen_om_x's rule): every record's
        routed and every h hint are the solution's."""
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            k = G.Known(G.Cell(t.cell))
            solve, orig, hints = k.solve, W.master, []

            def short(det, hint):
                _s, info = solve(det, hint)
                return list(hint)[:-1], info

            def m_spy(k_, tau, hint, *a, **kw):
                hints.append(list(hint))
                return orig(k_, tau, hint, *a, **kw)
            k.solve, W.master = short, m_spy
            try:
                _order, path = W.gen_om_t(k, 8, W.TAU, 30., W.SDET, True, 30., "h")
            finally:
                W.master = orig
            self.assertTrue(any(x["used"] for x in path))
            self.assertEqual({x["routed"] for x in path}, {len(k.sol_b)})
            self.assertEqual(hints, [list(k.sol_b)] * len(path))

    def test_the_letters_and_the_truth_reach_every_master(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            orig = W.master
            for tight in ("h", "hf", "hfp"):
                k, seen = G.Known(c), []
                tr = truth_of(c) if set(tight) & set(W.TRUTH) else None

                def m_spy(k_, tau, hint, det, pen, cap=None, det2=0., truth=None, fill=False, pairs=False):
                    seen.append((det, cap, det2, truth, fill, pairs))
                    return orig(k_, tau, hint, det, pen, cap, det2, truth, fill, pairs)

                W.master = m_spy
                try:
                    W.gen_om_t(k, 8, W.TAU, 30., W.SDET, True, 20., tight, tr)
                finally:
                    W.master = orig
                self.assertTrue(seen, tight)
                self.assertEqual({x[3:] for x in seen}, {(tr, "f" in tight, "p" in tight)}, tight)
                self.assertEqual(seen[0][:3], (30., 8, 20.), tight)
                if tr is not None:
                    self.assertGreater(tr.n["data" if "f" in tight else "fails"], 0, tight)


class Seed(unittest.TestCase):
    def test_the_seed_reaches_both_stages_with_one_worker(self):
        base, union, fails = lopsided_true()
        with toy(base, union, fails, n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            for seed, kw in ((1, {}), (7, {}), (7, dict(truth=truth_of(c), fill=True, pairs=True))):
                with spy() as seen:
                    if seed == 1:
                        out = W.master(k, W.TAU, [1, 2], 30., {3: 50.0}, None, 20., **kw)
                    else:
                        with Z.seeded(seed):
                            out = W.master(k, W.TAU, [1, 2], 30., {3: 50.0}, None, 20., **kw)
                self.assertEqual(out[5]["status2"], "OPTIMAL")
                self.assertEqual([x[1:] for x in seen], [(seed, 30., 1), (seed, 20., 1)])
            self.assertEqual(G.SEED, 1)


class PlanRun(unittest.TestCase):
    def setUp(self):
        self.calls, self.inside, self.learned_at = [], [], []
        self.was = (W.E.Known, P.gen_om_x, W.gen_om_t, W.L.learned)

        @contextlib.contextmanager
        def learned():                                       # n4_learn.learned: OM-L's q_of inside the block
            self.inside.append(True)
            try:
                yield
            finally:
                self.inside.append(False)

        def known(env, meta, qtab):
            k = G.Known(self.cell)
            k.state = ("state", qtab)
            self.k = k
            return k

        def om_x(k, L_, tau, det, sdet, cap=False, det2=0., path=None):
            self.calls.append(("x", L_, tau, det, sdet, cap, det2, list(k.X)))
            self.learned_at.append(self.inside[-1:] == [True])
            path.append({"made": 0})
            raise E.BudgetDone()

        def om_t(k, L_, tau, det, sdet, cap, det2, tight, truth=None, path=None):
            self.calls.append(("t", L_, tau, det, sdet, cap, det2, tight, truth))
            self.learned_at.append(self.inside[-1:] == [True])
            path.append({"made": 1})
            return [], path

        W.E.Known, P.gen_om_x, W.gen_om_t, W.L.learned = known, om_x, om_t, learned

    def tearDown(self):
        W.E.Known, P.gen_om_x, W.gen_om_t, W.L.learned = self.was

    def test_dispatch_drop_and_the_end_of_budget(self):
        base, union, fails = T2.hard(16)
        with toy(base, union, fails) as t:
            self.cell = G.Cell(t.cell)
            env = types.SimpleNamespace(budget=5)
            drop = [self.cell.X[0], self.cell.X[3], 10 ** 6]
            st, path = W.plan_run(env, None, "Q", "X100", drop)
            self.assertEqual(st, ("state", "Q"))
            self.assertEqual(path, [{"made": 0}])
            self.assertEqual(self.calls[0][:7], ("x", 5, W.TAU, 100., W.SDET, True, 30.))
            self.assertNotIn(drop[0], self.calls[0][7])
            self.assertNotIn(drop[1], self.k.extras_of[self.k.run_of[drop[1]]])
            truth = object()
            st, path = W.plan_run(env, None, "Q", "X100hfp", (), truth)
            self.assertEqual(self.calls[1], ("t", 5, W.TAU, 100., W.SDET, True, 30., "hfp", truth))
            self.assertEqual(path, [{"made": 1}])
            W.plan_run(env, None, "Q", "X100h")
            self.assertEqual(self.calls[2][7:], ("h", None))
            self.assertEqual(self.learned_at, [True, True, True])     # every planner reads OM-L's q_of
            self.assertEqual(self.inside, [True, False] * 3)

    def test_a_planner_that_reads_the_truth_needs_it(self):
        for planner in ("X100hf", "X100hfp"):
            with self.assertRaises(RuntimeError):
                W.plan_run(None, None, None, planner)
        with self.assertRaises(KeyError):
            W.plan_run(None, None, None, "X100p")
        self.assertEqual(self.calls, [])


class RealCell(unittest.TestCase):
    @frozen.needs("n7")
    def test_the_untightened_model_is_gen_omplans_on_a_250_run_cell(self):
        import gen_oracle as O
        import rl_search as RS
        env = RS.env_of("f2-n250-s9")
        meta = E.D.N3.Meta(env.dc)
        qtab = O.Truth(env, P.NoLearned())
        k = E.Known(env, meta, qtab)
        for x in O.absent(env):
            if x in k.X:
                k.X.remove(x)
        with L.learned():
            for step in range(2):
                sol = list(k.state.sol)
                bp = G.by_parent(k, sol)
                pen = {x: -G.exp_block(k, x, bp)[0] for x in k.X if x not in k.made and k.P[x] is not None}
                with spy(solve=False) as seen:
                    with self.assertRaises(Stop):
                        P.master(k, W.TAU, sol, 100., pen, 50, 30.)
                m, *_ = W.build(k, W.TAU, sol, pen, 50)
                self.assertEqual(digest(m), seen[0][0], step)
                if step == 0:
                    for x in [x for x in k.X if x not in k.made and k.P[x] is not None][::400][:12]:
                        k.make(x)
        self.assertGreater(len(k.order), 0)
        self.assertFalse(qtab.n.get("learned"))


if __name__ == "__main__":
    unittest.main()
