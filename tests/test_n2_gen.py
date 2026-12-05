"""Tests of scripts/n2_gen.py (docs/orders/n2-rivals-order.md): the prior and its counts, what a generator knows (Known), the
information model of the three generators PF, CG and OM (a row or a datum of a candidate a generator never made changes
nothing it does), that what a generator makes first never depends on where it stops, each generator's own rule on hand-made
cells, make (T4 is N-1's rule and its path N-1's), read (N-1's reading, the kernel seconds), repeat and the gates G-N3 and
G-N3z. No
kernel; toy cells in a temporary directory. Standard library, ortools, scipy.
  python tests/test_n2_gen.py"""
import contextlib
import copy
import io
import itertools
import json
import os
import random
import sys
import tempfile
import unittest
from collections import defaultdict
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N2_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(1, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "tests"))
import n2_gen as G  # noqa: E402
import n1_arms as A  # noqa: E402
import test_n1_arms as T1  # noqa: E402


def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a)
    return r, buf.getvalue()


def c_(i, pair, seq, slot, layer, S=100.0, trays=(), A_=900.0):
    return {"id": i, "pair": pair, "seq": seq, "slot": slot, "layer": layer, "S": S, "L": 1000.0, "B": 0,
            "h": "%d" % i, "segs": [[i]], "t_solve": 0.5, "t_verify": 1.0 + i / 100.0,
            "fill": {"mem": {"5": ["t%d" % t for t in trays]},
                     "own": [{"c": "t%d" % t, "A": A_, "closed": False} for t in trays]}}


def pools(cands, n_run, pipes=()):
    """(base, union) of hand-made candidates: B is the union's candidates at |slot| <= 2 and layer 0, renumbered."""
    pairs = [{"a": "A%d" % r, "b": "B%d" % r, "spec": "S", "seed": r, "n_seq": 2, "n_ok": 0, "fail": {}, "pair": r}
             for r in range(n_run)]
    for r in pipes:
        pairs[r]["kind"] = "pipe"
    root = {"eps": 0.05, "format": "obrussa-pool", "ver": 1, "k": 2, "pitch_mm": 40, "tray_fill_max": 0.4,
            "specs": {"S": {"area": 100.0, "ds": "5", "limit": 0.4, "od": 20.0}}, "trays": {"t0": {}, "t1": {}, "t2": {}},
            "via_window_mm": 1500, "via_cell_mm": 20, "grade_waste": True}
    union = dict(root, lanes=3, layers=1, layer_pitch_mm=30, pipe_lanes=1, pipe_lane_gap_mm=10, pairs=pairs,
                 cands=cands)
    bc = []
    for c in cands:
        if c["layer"] == 0 and abs(c["slot"]) <= 2:
            b = {k: v for k, v in c.items() if k != "layer"}
            b["id"] = len(bc)
            bc.append(b)
    base = dict(root, lanes=2, pairs=[dict(p) for p in pairs], cands=bc)
    return base, union


def sym(pairs):
    out = {}
    for a, b in pairs:
        out[(a, b)] = out[(b, a)] = "C-CLASH"
    return out


class Toy:
    """A toy cell on disk: M0B/<cell>/pool.l2 (+ table.n1), N1/<cell>/{pool.u1, table.v1, pairs.v1.s0}, N-1's ceiling and
    rules (n1_arms ceil and tgen on it, or a hand-made ceiling with sol_b), and N2 for the outputs."""

    def __init__(self, tmp, base, union, fails, cell="f9-n25-s0", n1_outputs=True, sol_b=None, b_star=None):
        self.cell, self.base, self.union, self.fails = cell, base, union, fails
        self.m0b, self.n1, self.n2 = (os.path.join(tmp, x) for x in ("m0b", "n1", "n2"))
        self.bd, self.ud = os.path.join(self.m0b, cell), os.path.join(self.n1, cell)
        os.makedirs(self.bd)
        os.makedirs(self.ud)
        T1.write_pool(os.path.join(self.bd, "pool.l2.json"), base)
        T1.write_table(os.path.join(self.bd, "table.n1.json"), os.path.join(self.bd, "pool.l2.json"),
                       T1.base_fails(base, union, fails))
        self.write_union(fails)
        self.was = A.N1, A.M0B, G.N2
        A.N1, A.M0B, G.N2 = self.n1, self.m0b, self.n2
        if n1_outputs:
            quiet(A.cmd_ceil, cell, "u1", "v1", 30.0, 8, 1)
            quiet(A.cmd_tgen, cell, "u1", "v1", 30.0, 8, 30.0, 6, 1)
        else:
            with open(os.path.join(self.ud, "n1.ceil.u1.json"), "w") as f:
                json.dump({"pool": "u1", "table": "v1", "sol_b": sol_b or []}, f)
            with open(os.path.join(self.ud, "n1.tgen.u1.json"), "w") as f:
                json.dump({"pool": "u1", "table": "v1", "b_star": b_star or 0, "rules": {}}, f)

    def write_union(self, fails):
        T1.write_pool(os.path.join(self.ud, "pool.u1.json"), self.union)
        T1.write_table(os.path.join(self.ud, "table.v1.json"), os.path.join(self.ud, "pool.u1.json"), fails)
        rows = [[n, q, 0, 4, w, 0.25 + (n * 7 + q) % 5 / 10.0] for (n, q), w in sorted(fails.items()) if n < q]
        rows += [[n, q, 1, 3, "", 0.01] for n, q in itertools.combinations(range(len(self.union["cands"])), 2)
                 if (n, q) not in fails and (n + q) % 3 == 0]
        with open(os.path.join(self.ud, "pairs.v1.s0.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "obrussa-pairs", "rows": rows}, f)
        self.rows = rows

    def close(self):
        A.N1, A.M0B, G.N2 = self.was


@contextlib.contextmanager
def toy(base, union, fails, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        t = Toy(tmp, base, union, fails, **kw)
        try:
            yield t
        finally:
            t.close()


def random_toy(seed, n_run=6, p_fail=0.3, subset=True):
    """T1.toy_cell with its failing rows thinned to the subset property (a row only where the parents' row is) when
    subset, so the prior has something to say. hard(seed) are the toys whose B leaves a run unrouted."""
    rnd = random.Random(seed)
    base, union, fails = T1.toy_cell(rnd, n_run=n_run, p_fail=p_fail)
    if subset:
        K = A.kinds(union, base["lanes"])
        par = A.parents(union, K, base["lanes"])
        P = [c if K[c] == 0 else par.get(c) for c in range(len(union["cands"]))]
        fails = {(a, b): w for (a, b), w in fails.items()
                 if P[a] is not None and P[b] is not None and ((P[a], P[b]) in fails or (K[a] == 0 and K[b] == 0))}
    return base, union, fails


def hard(seed):
    """Six runs at p_fail 0.6: seeds 16 and 17 give B 5 and 4 of ALL 6 (b* 2), and each of PF, CG and OM makes some."""
    return random_toy(seed, n_run=6, p_fail=0.6)


def two_runs(children, extra_fails=(), pipes=()):
    """Run 0 holds a (id 0, B), run 1 holds b (id 1, B, slot 2); a and b clash, so B routes one run. children: [(slot,
    layer)] of new candidates of run 1 (ids 2...), each a child of b (slot 3 or 2, any layer), failing with nothing unless
    extra_fails says so."""
    cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0)]
    for slot, layer in children:
        cands.append(c_(len(cands), 1, 0, slot, layer))
    base, union = pools(cands, 2, pipes)
    return base, union, sym([(0, 1)] + list(extra_fails))


# -- the prior -------------------------------------------------------------------------------------------------------
class Prior(unittest.TestCase):
    def test_the_counts_are_what_the_definition_says(self):
        base, union, fails = random_toy(3, subset=False)
        # a failing row between two candidates of B of one run: their children are of that run and never counted
        b0 = [c["id"] for c in union["cands"] if c["pair"] == 0 and c["layer"] == 0 and abs(c["slot"]) <= 2][:2]
        fails[(b0[0], b0[1])] = fails[(b0[1], b0[0])] = "C-CLASH"
        with toy(base, union, fails, n1_outputs=False) as t:
            c = G.Cell(t.cell, outputs=False)
            st, broken, orphans = G.prior_counts(c)
            want, bad = {}, 0
            for x in c.X:
                if c.P[x] is None:
                    continue
                for e in range(c.n):
                    if c.run_of[e] == c.run_of[x] or c.P[e] is None or c.P[e] not in c.adj.get(c.P[x], ()):
                        continue
                    k = (G.NAME[c.K[x]], G.NAME[c.K[e]], c.layer[x] == c.layer[e])
                    v = want.setdefault(k, [0, 0])
                    v[0] += 1
                    v[1] += (x, e) in fails
            for (a, b) in fails:
                if c.run_of[a] != c.run_of[b] and c.P[a] is not None and c.P[b] is not None and \
                        (c.P[a], c.P[b]) not in fails and c.P[a] != c.P[b]:
                    bad += 1
            self.assertEqual({k: list(v) for k, v in st.items()}, want)
            self.assertGreater(len(want), 5)
            self.assertEqual(broken, bad)
            self.assertGreater(bad, 0)
            self.assertEqual(orphans, sum(1 for x in c.X if c.P[x] is None))

    def test_a_cell_with_the_subset_property_breaks_none_and_prior_prints_the_pooled_counts(self):
        base, union, fails = random_toy(4)
        with toy(base, union, fails, n1_outputs=False) as t:
            c = G.Cell(t.cell, outputs=False)
            st, broken, _ = G.prior_counts(c)
            self.assertEqual(broken, 0)
            r, out = quiet(G.cmd_prior, [(t.n1, t.m0b, t.cell), (t.n1, t.m0b, t.cell)])
            o = json.loads(out)
            self.assertEqual(o["prior"], sorted([kc, ke, s, 2 * n, 2 * k] for (kc, ke, s), (n, k) in st.items()))
            self.assertFalse(o["same_as_frozen"])

    def test_q_reads_the_kinds_and_the_layer_and_is_one_for_a_key_never_seen(self):
        class K:
            K = [0, 2, 1, 4]
            layer = [0, 1, 0, 1]
        was = dict(G.Q)
        try:
            G.Q.clear()
            G.Q.update({("Z", "B", False): 0.25, ("Z", "W", False): 0.5})
            self.assertEqual(G.q_of(K, 1, 0), 0.25)
            self.assertEqual(G.q_of(K, 1, 2), 0.5)
            self.assertEqual(G.q_of(K, 2, 1), 1.0)
            self.assertEqual(G.q_of(K, 3, 1), 1.0)
        finally:
            G.Q.clear()
            G.Q.update(was)

    def test_the_frozen_prior_is_its_counts_and_symmetric_between_new_candidates(self):
        self.assertEqual(len(G.PRIOR), 29)
        for (kc, ke, s), (n, k) in G.PRIOR.items():
            self.assertEqual(G.Q[(kc, ke, s)], k / n)
            self.assertLessEqual(k, n)
            if ke != "B":
                self.assertEqual(G.PRIOR[(ke, kc, s)], (n, k))
        self.assertEqual(G.PRIOR[("Z", "B", False)], (437088, 260406))
        self.assertEqual(G.PRIOR[("W", "B", True)], (91712, 83669))
        self.assertEqual(G.digest(sorted([kc, ke, s, n, k] for (kc, ke, s), (n, k) in G.PRIOR.items())),
                         "c2787e8520c9037d")


# -- what a generator knows ------------------------------------------------------------------------------------------
class Knowing(unittest.TestCase):
    def test_making_shows_the_rows_with_the_made_ones_and_nothing_else(self):
        base, union, fails = random_toy(5, subset=False)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            B = set(c.base_ids)
            for x in c.base_ids:
                self.assertEqual(k.conf(x), {e for e in c.adj.get(x, ()) if e in B and c.run_of[e] != c.run_of[x]})
            x = c.X[3]
            with self.assertRaises(KeyError):
                k.conf(x)
            with self.assertRaises(KeyError):
                k.score(x)
            k.make(x)
            self.assertEqual(k.order, [x])
            self.assertEqual(k.conf(x), {e for e in c.adj.get(x, ()) if e in B and c.run_of[e] != c.run_of[x]})
            for e in k.conf(x):
                self.assertIn(x, k.conf(e))
            k.make(c.X[7])
            inst, old, new_of = k.instance()
            full, fold, _ = A.sub_instance(c.union, c.ufail, k.made)
            self.assertEqual(old, fold)
            self.assertEqual({a: inst.conf[a] for a in inst.ids}, {a: full.conf[a] for a in full.ids})
            self.assertEqual(sorted(map(repr, inst.fill_rows)), sorted(map(repr, full.fill_rows)))
            self.assertGreater(len(inst.fill_rows), 0)

    def test_a_candidate_is_made_once_and_a_candidate_of_B_is_never_made(self):
        base, union, fails = random_toy(5)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            with self.assertRaises(ValueError):
                k.make(c.base_ids[0])
            k.make(c.X[0])
            with self.assertRaises(ValueError):
                k.make(c.X[0])


def scrambled(cell, keep, rnd):
    """A copy of cell where every row with an end outside keep is drawn again and every candidate outside keep has
    another score and another tray fill."""
    s = copy.copy(cell)
    s.union = dict(cell.union)
    s.union["cands"] = [dict(x) for x in cell.union["cands"]]
    for x in s.union["cands"]:
        if x["id"] not in keep:
            x["S"] = rnd.uniform(1.0, 1000.0)
            t = rnd.randrange(3)
            x["fill"] = {"mem": {"5": ["t%d" % t]}, "own": [{"c": "t%d" % t, "A": rnd.uniform(50, 900), "closed": False}]}
    fails = {k: w for k, w in cell.ufail.items() if k[0] in keep and k[1] in keep}
    for a, b in itertools.combinations(range(cell.n), 2):
        if (a not in keep or b not in keep) and cell.run_of[a] != cell.run_of[b] and rnd.random() < 0.5:
            fails[(a, b)] = fails[(b, a)] = "C-CLASH"
    s.ufail = fails
    s.adj = A.adjacency(fails)
    return s


class Information(unittest.TestCase):
    def test_no_generator_reads_a_row_or_a_datum_of_a_candidate_it_never_made(self):
        for seed in (16, 17):
            base, union, fails = hard(seed)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                self.assertLess(len(c.ceil["sol_b"]), len(c.runs))
                for g in G.GENS:
                    got = G.run_gen(g, c, 12)
                    if seed == 17:
                        self.assertGreater(len(got["order"]), 0, (seed, g))
                    keep = set(c.base_ids) | set(got["order"])
                    for r in range(2):
                        s = scrambled(c, keep, random.Random(100 * seed + r))
                        self.assertNotEqual(s.ufail, c.ufail)
                        again = G.run_gen(g, s, 12)
                        self.assertEqual(again["order"], got["order"], (seed, g, r))


class Anytime(unittest.TestCase):
    def test_what_a_generator_makes_first_does_not_depend_on_where_it_stops_and_it_repeats(self):
        base, union, fails = hard(17)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            for g in G.GENS:
                small, big = G.run_gen(g, c, 3), G.run_gen(g, c, 14)
                self.assertEqual(len(small["order"]), 3, g)
                self.assertGreater(len(big["order"]), 3, g)
                if g == "PF":
                    self.assertEqual(small["made"], 3)               # PathFinder makes no more than it may
                self.assertEqual(big["order"][:len(small["order"])], small["order"], g)
                self.assertEqual(G.run_gen(g, c, 14)["digest"], big["digest"])
                self.assertEqual(big["digest"], G.digest(big["order"]))
                self.assertEqual(G.run_gen(g, c, 0)["order"], [])


# -- the generators' own rules ---------------------------------------------------------------------------------------
class PathFinder(unittest.TestCase):
    def test_a_cell_whose_best_routes_every_run_makes_nothing(self):
        base, union, fails = two_runs([(2, 1), (3, 0)])
        fails = {}
        with toy(base, union, fails, n1_outputs=False, sol_b=[0, 1], b_star=1) as t:
            c = G.Cell(t.cell)
            for g in G.GENS:
                self.assertEqual(G.run_gen(g, c, 8)["order"], [], g)
            self.assertEqual(G.run_gen("PF", c, 8)["path"], [{"it": 0, "made": 0, "clashing": 0}])
            self.assertEqual(G.run_gen("OM", c, 8)["path"],
                             [{"made": 0, "master": 2, "used": 0, "routed": 2, "master_status": "OPTIMAL"}])

    def test_a_clashing_run_makes_its_cheapest_unmade_option_and_stops_when_the_clash_is_gone(self):
        # b's children: w (2) at lane 3 (W, keeps 0.912 of b's rows with B), z (3) a layer up (Z, 0.596); neither fails.
        # z costs b's (1 + pf 0.596) 1.5 against b's own (1 + pf): it is made once pf > 4.70, at iteration 9 (pf 5.30)
        base, union, fails = two_runs([(3, 0), (2, 1)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            got = G.run_gen("PF", c, 8)
            self.assertEqual(got["order"], [3])
            self.assertEqual([p["clashing"] for p in got["path"]], [2] * 9 + [0])
            self.assertEqual(got["path"][-1]["made"], 1)
            self.assertEqual(G.run_gen("PF", c, 1)["order"], [3])

    def test_a_child_that_fails_as_its_parent_does_is_left_and_its_sibling_made(self):
        # z1 (2) a layer up and z2 (3) a layer down are b's children of one price: z1 (the smaller id) is made at
        # iteration 9 and fails with a; z2 once z1's own history has outgrown b's premium, at iteration 17
        base, union, fails = two_runs([(2, 1), (2, -1)], extra_fails=[(2, 0)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            got = G.run_gen("PF", c, 8)
            self.assertEqual(got["order"], [2, 3])
            self.assertEqual([p["made"] for p in got["path"]], [0] * 9 + [1] * 8 + [2])
            self.assertEqual(got["path"][-1]["clashing"], 0)

    def test_two_runs_that_make_in_one_iteration_make_no_more_than_L(self):
        # a clashes with b and d; b's child z1 (a layer up) and d's child z2 (a layer down) are free, each made once
        # 1.5 (1 + 0.596 pf) < 1 + pf, pf > 4.70: both at iteration 9 (pf 5.30). With L 1 only z1 is, and d still clashes
        cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 2, 0), c_(3, 1, 0, 2, 1), c_(4, 2, 0, 2, -1)]
        base, union = pools(cands, 3)
        with toy(base, union, sym([(0, 1), (0, 2)]), n1_outputs=False, sol_b=[1, 2], b_star=1) as t:
            c = G.Cell(t.cell)
            got = G.run_gen("PF", c, 8)
            self.assertEqual(got["order"], [3, 4])
            self.assertEqual([p["made"] for p in got["path"]], [0] * 9 + [2])
            self.assertEqual([p["clashing"] for p in got["path"]], [3] * 9 + [0])
            one = G.run_gen("PF", c, 1)
            self.assertEqual((one["order"], one["made"]), ([3], 1))
            self.assertEqual(one["path"][-1], {"it": 9, "made": 1, "clashing": 2})

    def test_a_made_candidate_pays_for_each_of_its_conflicts(self):
        # b clashes with a and d: its free child z (a layer up) is made once 1.5 (1 + 2 0.596 pf) < 1 + 2 pf, pf > 2.35,
        # at iteration 6 (pf 2.41); priced as if b had one conflict, z would never be made
        cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 0, 0), c_(3, 1, 0, 2, 1)]
        base, union = pools(cands, 3)
        with toy(base, union, sym([(0, 1), (1, 2)]), n1_outputs=False, sol_b=[0, 2], b_star=1) as t:
            got = G.run_gen("PF", G.Cell(t.cell), 8)
            self.assertEqual(got["order"], [3])
            self.assertEqual([p["made"] for p in got["path"]], [0] * 6 + [1])
            self.assertEqual([p["clashing"] for p in got["path"]], [3] * 6 + [0])

    def test_it_starts_from_the_best_solution_of_B(self):
        # B's best {a, b2, d2} routes every run: iteration 0 keeps it. From the cheapest of each run (a, b1, d1) run b
        # would keep b1 (150 against b2's 187.5 while d1 is picked) and a and b1 would clash
        cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 0, 0), c_(2, 1, 0, 1, 0, S=125.0), c_(3, 2, 0, 0, 0),
                 c_(4, 2, 0, 1, 0, S=120.0)]
        base, union = pools(cands, 3)
        with toy(base, union, sym([(0, 1), (2, 3)]), n1_outputs=False, sol_b=[0, 2, 4], b_star=1) as t:
            got = G.run_gen("PF", G.Cell(t.cell), 8)
            self.assertEqual(got["path"], [{"it": 0, "made": 0, "clashing": 0}])

    def test_a_child_that_keeps_more_of_its_parents_rows_than_one_in_one_plus_mu_is_never_made_against_it(self):
        # w keeps 0.912 of b's rows with B > 1 / 1.5: its price 1.5 (1 + 0.912 pf) never falls under b's own (1 + pf)
        base, union, fails = two_runs([(3, 0)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            got = G.run_gen("PF", c, 8)
            self.assertEqual(got["order"], [])
            self.assertEqual(len(got["path"]), G.PF_ARGS["iters"])
            self.assertEqual(got["path"][-1]["clashing"], 2)


class ColumnGeneration(unittest.TestCase):
    def test_the_LP_bound_is_at_least_the_best_solution_of_the_made_set(self):
        base, union, fails = hard(17)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            covered, cl = set(), []
            for x in sorted(k.made):
                cl.extend(G.cover_star(k, x, covered))
            pairs = {(min(a, b), max(a, b)) for a in k.made for b in k.conf(a)}
            self.assertGreater(len(pairs), 20)
            self.assertEqual(covered & pairs, pairs)
            for q in cl:
                for a, b in itertools.combinations(q, 2):
                    self.assertIn(b, k.conf(a))
            self.assertGreater(max(len(q) for q in cl), 2)
            val, pi, sigma, nit = G.lp_master(k, cl)
            self.assertGreater(nit, 0)
            self.assertLess(len(c.ceil["sol_b"]), len(c.runs))
            self.assertGreaterEqual(val + 1e-9, len(c.ceil["sol_b"]))
            self.assertLessEqual(val, len(c.runs) + 1e-9)

    def test_the_columns_that_price_in_are_made_best_first_and_it_stops_when_none_does(self):
        # the clique {a, b} has dual 1, the runs' duals 0: z (Z, q 0.596) prices at 0.404, w (W, 0.912) at 0.088
        base, union, fails = two_runs([(3, 0), (2, 1)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            got = G.run_gen("CG", c, 8)
            self.assertEqual(got["order"], [3, 2])
            self.assertAlmostEqual(got["path"][0]["best_rc"], 1 - G.Q[("Z", "B", False)], places=5)
            self.assertEqual([p["lp"] for p in got["path"]], [1.0, 2.0])
            self.assertEqual([p["priced"] for p in got["path"]], [2, 0])
            with mock.patch.dict(G.CG_ARGS, {"m": 1}):
                one = G.run_gen("CG", c, 8)
            # with z made the LP routes both runs and run b's row has dual 1: w no longer prices in
            self.assertEqual(one["order"], [3])
            self.assertEqual([p["lp"] for p in one["path"]], [1.0, 2.0])
            self.assertEqual(one["path"][-1]["priced"], 0)

    def test_the_clique_cover_grows_a_clique_as_far_as_it_goes(self):
        # four runs that clash pairwise: one clique of four, and the LP's best is 1 (cliques of three would give 2)
        cands = [c_(i, i, 0, 0, 0) for i in range(4)]
        base, union = pools(cands, 4)
        with toy(base, union, sym(itertools.combinations(range(4), 2)), n1_outputs=False, sol_b=[0], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            covered = set()
            cl = G.cover_star(k, 0, covered)
            self.assertEqual(cl, [[0, 1, 2, 3]])
            self.assertEqual(len(covered), 6)
            self.assertAlmostEqual(G.lp_master(k, cl)[0], 1.0, places=6)

    def test_what_it_makes_enters_the_LP_with_its_conflicts(self):
        # z (b's child a layer up) fails with a as b does: once z is made the LP holds the triangle a, b, z (1.5), not 2
        base, union, fails = two_runs([(2, 1)], extra_fails=[(2, 0)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            got = G.run_gen("CG", G.Cell(t.cell), 8)
            self.assertEqual(got["order"], [2])
            self.assertEqual([p["lp"] for p in got["path"]], [1.0, 1.5])

    def test_the_LP_holds_the_C_FILL_rows(self):
        # a and b share a tray that takes one of them (150 of 333.3 at 0.45): x_a = x_b = 0.875 is the LP's best
        cands = [c_(0, 0, 0, 0, 0, trays=(0,), A_=1000.0 / 3), c_(1, 1, 0, 0, 0, trays=(0,), A_=1000.0 / 3)]
        base, union = pools(cands, 2)
        with toy(base, union, {}, n1_outputs=False, sol_b=[0], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            self.assertEqual(len(k.instance()[0].fill_rows), 2)
            val, pi, sigma, _ = G.lp_master(k, [])
            self.assertAlmostEqual(val, 1.75, places=6)
            self.assertEqual(sigma, [])

    def test_an_LP_that_stops_at_the_iteration_limit_stops_CG_and_says_so(self):
        # HiGHS needs some tens of iterations on this toy's first LP: at a limit of 10 it stops there, and so does CG
        base, union, fails = hard(17)
        with toy(base, union, fails) as t:
            c = G.Cell(t.cell)
            L = 8 * c.tgen["b_star"]
            full = G.run_gen("CG", c, L)
            self.assertGreater(len(full["order"]), 0)
            self.assertGreater(full["path"][0]["nit"], 10)
            self.assertTrue(all(p.get("stopped") is None for p in full["path"]))
            with mock.patch.dict(G.CG_ARGS, {"lp_maxiter": 10}):
                cut = G.run_gen("CG", c, L)
            self.assertEqual(cut["order"], [])
            self.assertEqual(cut["path"], [{"made": 0, "lp": None, "cliques": full["path"][0]["cliques"],
                                            "priced": None, "best_rc": None, "stopped": "lp_maxiter"}])

    def test_the_iteration_limit_reaches_HiGHS_and_a_stop_keeps_what_was_made_before_it(self):
        # the limit is CG's argument and lp_master hands it to linprog; an LP that stops at it after the first keeps what
        # CG made before it, as when no candidate prices in (the second LP here would price none)
        import scipy.optimize as so
        base, union, fails = two_runs([(3, 0), (2, 1)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            real, seen = so.linprog, []

            def limited(*a, **kw):
                seen.append(kw.get("options"))
                r = real(*a, **kw)
                if len(seen) == 2:
                    r.status = 1
                return r
            with mock.patch("scipy.optimize.linprog", limited):
                got = G.run_gen("CG", c, 8)
            self.assertEqual(G.CG_ARGS["lp_maxiter"], 500000)
            self.assertEqual(seen, [{"maxiter": 500000}] * 2)
            self.assertEqual(got["order"], [3, 2])
            self.assertEqual([p.get("stopped") for p in got["path"]], [None, "lp_maxiter"])
            self.assertEqual(got["path"][1]["made"], 2)


class OptimisticMaster(unittest.TestCase):
    def test_the_master_keeps_the_rows_the_prior_keeps_and_drops_the_others(self):
        # w (2) keeps b's row with a with 0.912 >= tau: w and a are never used together; z (3) with 0.596: they may be
        base, union, fails = two_runs([(3, 0), (2, 1)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            c = G.Cell(t.cell)
            k = G.Known(c)
            ux, uy, val, st, clauses = G.om_master(k, 0.75, [0], 30.0, {})
            self.assertEqual((ux, uy, val, st), ([0], [3], 2, "OPTIMAL"))
            self.assertEqual(clauses, 2)                     # a-b, w-a
            ux, uy, val, st, _ = G.om_master(k, 0.5, [0], 30.0, {})
            self.assertEqual((val, uy), (1, []))
            got = G.run_gen("OM", c, 8)
            self.assertEqual(got["order"], [3])
            self.assertEqual([p["routed"] for p in got["path"]], [2, 2])
            self.assertEqual([p["used"] for p in got["path"]], [1, 0])

    def test_the_most_runs_come_first_whatever_the_price(self):
        # a, b, d clash in a triangle; b's child z1 (layer up) and d's child z2 (layer down) are free and each costs 510:
        # all three runs with both (1020) beat one run with none
        cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 2, 0), c_(3, 1, 0, 2, 1), c_(4, 2, 0, 2, -1)]
        base, union = pools(cands, 3)
        with toy(base, union, sym([(0, 1), (0, 2), (1, 2)]), n1_outputs=False, sol_b=[0], b_star=2) as t:
            k = G.Known(G.Cell(t.cell))
            ux, uy, val, st, _ = G.om_master(k, 0.75, [0], 30.0, {3: 50.0, 4: 50.0})
            self.assertEqual((ux, uy, val, st), ([0], [3, 4], 3, "OPTIMAL"))

    def test_what_the_master_uses_is_made_the_likeliest_free_first(self):
        # z1 (Z, a layer up) of b and w2 (WZ, lane 3 a layer down) of d: w2 keeps fewer of its parent's rows (0.478 of
        # d's with a, 0.466 of d's with b's child z1) than z1 (0.596, 0.466), so it is made first
        cands = [c_(0, 0, 0, 0, 0), c_(1, 1, 0, 2, 0), c_(2, 2, 0, 2, 0), c_(3, 1, 0, 2, 1), c_(4, 2, 0, 3, -1)]
        base, union = pools(cands, 3)
        with toy(base, union, sym([(0, 1), (0, 2), (1, 2)]), n1_outputs=False, sol_b=[0], b_star=2) as t:
            got = G.run_gen("OM", G.Cell(t.cell), 8)
            self.assertEqual(got["order"], [4, 3])
            self.assertEqual([(p["used"], p["routed"]) for p in got["path"]], [(2, 3), (0, 3)])

    def test_the_master_holds_the_C_FILL_rows(self):
        # a and b share a tray that takes one of them: the master routes one run
        cands = [c_(0, 0, 0, 0, 0, trays=(0,), A_=1000.0 / 3), c_(1, 1, 0, 0, 0, trays=(0,), A_=1000.0 / 3)]
        base, union = pools(cands, 2)
        with toy(base, union, {}, n1_outputs=False, sol_b=[0], b_star=1) as t:
            k = G.Known(G.Cell(t.cell))
            ux, uy, val, st, _ = G.om_master(k, 0.75, [0], 30.0, {})
            self.assertEqual((len(ux), uy, val, st), (1, [], 1, "OPTIMAL"))

    def test_a_solve_of_the_made_set_worse_than_the_solution_is_not_taken(self):
        # the master uses z (3) and routes both runs; a solve of the made set that routes none leaves B's best in place
        base, union, fails = two_runs([(3, 0), (2, 1)])
        with toy(base, union, fails, n1_outputs=False, sol_b=[0], b_star=1) as t:
            with mock.patch.object(G.Known, "solve", lambda self, det, hint: ([], {"status": "FEASIBLE", "legalized": 0})):
                got = G.run_gen("OM", G.Cell(t.cell), 8)
            self.assertEqual(got["order"], [3])
            self.assertEqual([p["routed"] for p in got["path"]], [1, 1])

    def test_the_master_routes_the_most_runs_and_then_pays_the_least(self):
        seen = 0
        for seed in (10, 11, 12, 13):
            base, union, fails = random_toy(seed, n_run=3, p_fail=0.95)
            with toy(base, union, fails) as t:
                c = G.Cell(t.cell)
                k = G.Known(c)
                rnd = random.Random(seed)
                for x in rnd.sample(c.X, 3):
                    k.make(x)
                unmade = [x for x in c.X if x not in k.made and c.P[x] is not None]
                pen = {x: rnd.choice((0.0, 0.5, 2.0, 50.0)) for x in unmade}
                ux, uy, val, st, _ = G.om_master(k, 0.75, [], 60.0, pen)
                self.assertEqual(st, "OPTIMAL")
                best = self.brute(k, c, unmade, pen)
                self.assertEqual((val, sum(round(10 * (1 + pen[x])) for x in uy)), best, seed)
                seen += len(uy) > 0
        self.assertGreater(seen, 0)

    def brute(self, k, c, unmade, pen):
        """(most runs, least price) of the optimistic model by enumeration: one candidate or none per run."""
        inst, old, new_of = k.instance()
        opts = defaultdict(list)
        for x in sorted(k.made) + unmade:
            opts[c.run_of[x]].append(x)
        best = None
        for pick in itertools.product(*[[None] + opts[r] for r in sorted(opts)]):
            s = [x for x in pick if x is not None]
            ok = True
            for a, b in itertools.combinations(s, 2):
                if a in k.made and b in k.made:
                    ok = b not in k.conf(a)
                else:
                    u, e = (a, b) if a not in k.made else (b, a)
                    if a not in k.made and b not in k.made:
                        u, e = min(a, b), max(a, b)
                    ok = not (c.P[e] in k.conf(c.P[u]) and G.q_of(k, u, e) >= 0.75)
                if not ok:
                    break
            if not ok:
                continue
            made_s = [new_of[x] for x in s if x in k.made]
            if any(not inst.sur.fill_ok(j, [i for i in made_s if i != j])[0] for j in made_s):
                continue
            v = (len(s), -sum(round(10 * (1 + pen[x])) for x in s if x not in k.made))
            best = v if best is None or v > best else best
        return best[0], -best[1]


# -- make, read, repeat ----------------------------------------------------------------------------------------------
class Make(unittest.TestCase):
    def test_make_writes_the_orders_T4_is_N1s_rule_and_nothing_is_overwritten(self):
        base, union, fails = hard(17)
        with toy(base, union, fails) as t:
            tg = A.load(os.path.join(t.ud, "n1.tgen.u1.json"))
            self.assertGreater(tg["b_star"], 0)
            r, out = quiet(G.cmd_make, t.cell)
            mk = A.load(os.path.join(t.n2, t.cell, "n2.make.u1.json"))
            self.assertEqual(mk["L"], 8 * tg["b_star"])
            self.assertIs(mk["gens"]["T4"]["n1_path_same"], True)
            self.assertEqual(mk["gens"]["T4"]["path"], tg["rules"]["T4"]["path"])
            for g in ("T4",) + G.GENS:
                self.assertLessEqual(len(mk["gens"][g]["order"]), mk["L"])
                self.assertEqual(mk["gens"][g]["digest"], G.digest(mk["gens"][g]["order"]))
            self.assertEqual(mk["inputs"], G.Cell(t.cell).inputs())
            self.assertEqual(sorted(mk["inputs"]), ["base", "ceil", "pool", "table", "tgen"])
            with self.assertRaises(SystemExit):
                quiet(G.cmd_make, t.cell)

    def test_a_path_of_T4_that_is_not_N1s_is_seen(self):
        base, union, fails = hard(16)
        with toy(base, union, fails) as t:
            p = os.path.join(t.ud, "n1.tgen.u1.json")
            tg = A.load(p)
            tg["rules"]["T4"]["path"][-1]["routed"] += 1
            with open(p, "w") as f:
                json.dump(tg, f)
            quiet(G.cmd_make, t.cell)
            self.assertIs(A.load(os.path.join(t.n2, t.cell, "n2.make.u1.json"))["gens"]["T4"]["n1_path_same"], False)

    def test_a_reading_of_T4_that_is_not_N1s_is_seen(self):
        base, union, fails = hard(16)
        with toy(base, union, fails) as t:
            p = os.path.join(t.ud, "n1.tgen.u1.json")
            tg = A.load(p)
            tg["rules"]["T4"]["at"]["4b*"]["routed"] -= 1
            with open(p, "w") as f:
                json.dump(tg, f)
            quiet(G.cmd_make, t.cell)
            quiet(G.cmd_read, t.cell, 30.0, 8, 1)
            self.assertIs(A.load(os.path.join(t.n2, t.cell, "n2.read.u1.json"))["t4_same"], False)


class Read(unittest.TestCase):
    def test_a_reading_is_N1s_reading_of_B_and_the_first_b_and_T4_reads_as_in_N1(self):
        base, union, fails = hard(16)
        with toy(base, union, fails) as t:
            quiet(G.cmd_make, t.cell)
            quiet(G.cmd_read, t.cell, 30.0, 8, 1)
            rd = A.load(os.path.join(t.n2, t.cell, "n2.read.u1.json"))
            mk = A.load(os.path.join(t.n2, t.cell, "n2.make.u1.json"))
            c = G.Cell(t.cell)
            b = mk["b_star"]
            for g in ("T4",) + G.GENS:
                for name, bb in (("b*", b), ("2b*", 2 * b), ("4b*", 4 * b), ("8b*", 8 * b)):
                    s, info = A.solve_set(c.union, c.ufail, c.base_ids + mk["gens"][g]["order"][:bb], c.ceil["sol_b"],
                                          30.0, 8, 1)
                    self.assertEqual(info["status"], "OPTIMAL")
                    self.assertEqual(rd["gens"][g]["at"][name]["routed"], len(s), (g, name))
                    self.assertEqual(rd["gens"][g]["at"][name]["bound"], info["bound"], (g, name))
                    self.assertEqual(rd["gens"][g]["at"][name]["budget"], min(bb, len(mk["gens"][g]["order"])))
            self.assertIs(rd["t4_same"], True)
            self.assertEqual(rd["above_all"], [])
            self.assertEqual(rd["legalized"], 0)
            self.assertEqual(rd["all_known"], A.load(os.path.join(t.ud, "n1.tgen.u1.json"))["all_known"])
            with self.assertRaises(SystemExit):
                quiet(G.cmd_read, t.cell, 30.0, 8, 1)

    def test_the_costs_are_the_pool_seconds_and_the_rows_between_the_made_ones(self):
        base, union, fails = random_toy(15, n_run=7)
        with toy(base, union, fails, n1_outputs=False, b_star=2) as t:
            c = G.Cell(t.cell)
            order = c.X[::3][:9]
            rows = G.new_rows(c)
            got = G.costs(c, order, {"a": 0, "b": 4, "c": 9}, rows)
            for name, b in (("a", 0), ("b", 4), ("c", 9)):
                made = set(c.base_ids) | set(order[:b])
                sel = [r for r in t.rows if r[0] in made and r[1] in made and (c.K[r[0]] or c.K[r[1]])]
                self.assertEqual(got[name]["rows"], len(sel), name)
                self.assertAlmostEqual(got[name]["row_s"], sum(r[5] for r in sel), delta=0.051)
                self.assertEqual(got[name]["tiers"], [sum(1 for r in sel if r[3] == k) for k in range(5)])
                self.assertAlmostEqual(got[name]["pool_s"], sum(c.union["cands"][x]["t_solve"] +
                                                                c.union["cands"][x]["t_verify"] for x in order[:b]),
                                       delta=0.051)
            self.assertEqual(got["a"]["rows"], 0)
            self.assertGreater(got["c"]["rows"], got["b"]["rows"])

    def test_read_refuses_inputs_that_changed_since_make(self):
        base, union, fails = hard(16)
        with toy(base, union, fails, n1_outputs=False, b_star=2) as t:
            quiet(G.cmd_make, t.cell)
            p = os.path.join(t.ud, "n1.ceil.u1.json")
            ceil = A.load(p)
            ceil["note"] = 1
            with open(p, "w") as f:
                json.dump(ceil, f)
            with self.assertRaises(SystemExit):
                quiet(G.cmd_read, t.cell, 30.0, 2, 1)
            with self.assertRaises(SystemExit):
                quiet(G.cmd_repeat, t.cell)

    def test_repeat_finds_the_same_orders_and_says_when_it_does_not(self):
        base, union, fails = hard(17)
        with toy(base, union, fails, n1_outputs=False, b_star=2) as t:
            quiet(G.cmd_make, t.cell)
            mk = A.load(os.path.join(t.n2, t.cell, "n2.make.u1.json"))
            self.assertTrue(all(mk["gens"][g]["order"] for g in G.GENS))
            r, out = quiet(G.cmd_repeat, t.cell)
            self.assertEqual(r, 0)
            self.assertEqual(json.loads(out)["same"], {g: True for g in G.GENS})
            os.remove(os.path.join(t.n2, t.cell, "n2.repeat.u1.json"))
            p = os.path.join(t.n2, t.cell, "n2.make.u1.json")
            mk = A.load(p)
            mk["gens"]["CG"]["digest"] = "0" * 16
            with open(p, "w") as f:
                json.dump(mk, f)
            r, out = quiet(G.cmd_repeat, t.cell)
            self.assertEqual(r, 1)
            self.assertEqual(json.loads(out)["same"], {"PF": True, "CG": False, "OM": True})


# -- the gate --------------------------------------------------------------------------------------------------------
class Gate(unittest.TestCase):
    def write(self, tmp, cell, runs, ALL, T, gens, b_star=2, L3Z=None):
        """N-1's tgen (rules T1-T4 at 2 b*, one less at b*, more after) and ceiling (L3Z, default ALL) and N-2's read
        (generators the same way)."""
        def at(v):
            return {b: {"routed": v + i - 1, "status": "OPTIMAL", "budget": 0} for i, b in enumerate(A.BUDGETS)}
        d = os.path.join(tmp, "n1", cell)
        os.makedirs(d)
        with open(os.path.join(d, "n1.tgen.u1.json"), "w") as f:
            json.dump({"runs": runs, "B": ALL - 10, "all_known": ALL, "b_star": b_star,
                       "rules": {r: {"at": at(v)} for r, v in zip(A.RULES, T)}}, f)
        with open(os.path.join(d, "n1.ceil.u1.json"), "w") as f:
            json.dump({"arms": {"ALL": {"routed": ALL}, "L3Z": {"routed": ALL if L3Z is None else L3Z}}}, f)
        d = os.path.join(tmp, "n2", cell)
        os.makedirs(d)
        cost = {b: {"pool_s": 1.0, "rows": 2, "row_s": 3.0} for b in A.BUDGETS}
        with open(os.path.join(d, "n2.read.u1.json"), "w") as f:
            json.dump({"gens": {g: {"at": at(v), "cost": cost} for g, v in zip(("T4",) + G.GENS, (T[3],) + gens)},
                       "t4_same": True, "above_all": [], "legalized": 0, "unproved": 0,
                       "full": {"pool_s": 10.0, "rows": 20, "row_s": 30.0}}, f)

    def run_gate(self, tmp, cells):
        was = A.N1, G.N2
        A.N1, G.N2 = os.path.join(tmp, "n1"), os.path.join(tmp, "n2")
        try:
            return json.loads(quiet(G.cmd_gate, cells)[1])
        finally:
            A.N1, G.N2 = was

    def test_the_room_is_what_the_best_of_the_seven_leaves_at_2b_and_the_gate_on_its_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 25 runs: the best leaves 2 of 200 runs (1 %, fail); 100 runs: 19 of 2000 (fail). Without the pipe
            # height lanes the ceiling of f1-n25-s9 is 78, under its best (79): it leaves none of it, f2-n25-s9 one
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 78), (77, 70, 79), L3Z=78)   # OM 79: 1 left
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 79), (70, 70, 70))      # T4 79: 1 left
            self.write(tmp, "f1-n100-s9", 1000, 800, (780, 700, 700, 790), (791, 700, 700))   # PF 791: 9
            self.write(tmp, "f2-n100-s9", 1000, 800, (780, 700, 700, 789), (700, 700, 790))   # OM 790: 10
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9", "f1-n100-s9", "f2-n100-s9"])
            s25, s100 = out["scales"]["25"], out["scales"]["100"]
            self.assertEqual(s25["G-N3"], {"room": 2, "frac": 0.01, "lower": 0.01, "pass": False})
            self.assertEqual(s100["G-N3"]["room"], 19)
            self.assertFalse(s100["G-N3"]["pass"])
            self.assertEqual(s25["room"]["2b*"], {"room": 2, "frac": 0.01, "room T": 3, "closed": 1, "room noP": 1,
                                                  "room P": 1})
            self.assertEqual(s25["G-N3z"], {"room": 1, "frac": 0.005, "lower": 0.0, "pass": False})
            self.assertEqual(s25["room"]["8b*"]["room noP"], 0)          # 81 and 81 against 78 and 80
            self.assertEqual(s25["L3Z*"], 158)
            self.assertEqual(s100["room"]["2b*"]["closed"], 2)
            self.assertEqual(s100["room"]["2b*"]["room noP"], 19)
            self.assertEqual(s25["at"]["2b*"]["OM"], 149)
            self.assertEqual(s25["at"]["2b*"]["max"], 158)
            self.assertEqual(s25["at"]["b*"]["max"], 156)
            self.assertEqual(s25["best_at_2b*"], {"f1-n25-s9": ["OM"], "f2-n25-s9": ["T4"]})
            self.assertEqual(s25["cost_2b*"]["OM"], {"pool_s": 2.0, "rows": 4, "row_s": 6.0})
            self.assertEqual(s25["cost_full"], {"pool_s": 20.0, "rows": 40, "row_s": 60.0})
            self.assertTrue(s25["t4_same"])

    def test_a_share_of_two_percent_with_a_lower_bound_at_zero_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 80), (70, 70, 70))      # 0 left
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 80), (70, 70, 70))      # 0 left
            self.write(tmp, "f3-n25-s9", 100, 80, (70, 70, 70, 74), (70, 70, 70))      # 6 left
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9", "f3-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N3"], {"room": 6, "frac": 0.02, "lower": 0.0, "pass": False})

    def test_G_N3z_is_the_room_under_L3Z_and_passes_on_its_share_and_lower_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 2 under L3Z in each cell (one more above it in the first): 4 of 200, lower 0.02
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 77), (70, 70, 70), L3Z=79)
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70))
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N3z"], {"room": 4, "frac": 0.02, "lower": 0.02, "pass": True})
            self.assertEqual((out["room"]["2b*"]["room noP"], out["room"]["2b*"]["room P"]), (4, 1))
        with tempfile.TemporaryDirectory() as tmp:
            # 4 under L3Z in one cell, 4 above it in the other: G-N3 passes, G-N3z has the share and a lower bound of 0
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 76), (70, 70, 70))
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 76), (70, 70, 70), L3Z=76)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N3"], {"room": 8, "frac": 0.04, "lower": 0.04, "pass": True})
            self.assertEqual(out["G-N3z"], {"room": 4, "frac": 0.02, "lower": 0.0, "pass": False})
            self.assertEqual(out["room"]["2b*"]["room P"], 4)

    def test_a_share_of_two_percent_with_a_lower_bound_above_zero_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 80, (75, 70, 70, 78), (77, 70, 70))      # 2 left
            self.write(tmp, "f2-n25-s9", 100, 80, (75, 70, 70, 78), (70, 70, 70))      # 2 left
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N3"], {"room": 4, "frac": 0.02, "lower": 0.02, "pass": True})
            self.assertEqual(out["best_at_2b*"], {"f1-n25-s9": ["T4"], "f2-n25-s9": ["T4"]})


if __name__ == "__main__":
    unittest.main()
