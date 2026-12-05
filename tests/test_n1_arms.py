"""Tests of scripts/n1_arms.py (docs/orders/n1-slots-order.md): the kinds of new candidate, the renumbered sub-instance, the
CP-SAT model with a cap and a fewest-new objective, the pool and table check against the M-0b cell, the arms' ceilings, the
generation rules T1-T4 and their budgets, the kernel's check (a fake kernel), the stage guards, the gate. No kernel;
toy cells in a temporary directory. Standard library, ortools.
  python tests/test_n1_arms.py"""
import hashlib
import itertools
import json
import os
import random
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.environ.get("N1_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(1, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "rl"))
import n1_arms as N  # noqa: E402
import assign_scale  # noqa: E402
import assign_sparse  # noqa: E402

SLOTS = (0, 1, -1, 2, -2, 3, -3)
LAYERS = (0, 1, -1)


def cand(rnd, pair, seq, slot, layer, trays):
    tr = sorted(rnd.sample(range(trays), rnd.randint(1, 2)))
    return {"pair": pair, "seq": seq, "slot": slot, "layer": layer, "S": round(100.0 + rnd.random() * 400, 3),
            "L": 1000.0, "B": rnd.randint(0, 4), "h": "%d.%d.%d.%d" % (pair, seq, slot, layer),
            "fill": {"mem": {"5": ["t%d" % t for t in tr]}, "own": [{"c": "t%d" % t, "A": 900.0, "closed": False} for t in tr]},
            "segs": [[pair, seq, slot, layer]], "t_solve": 0.01, "t_verify": round(rnd.random(), 3)}


def toy_cell(rnd, n_run=6, seqs=2, trays=3, p_fail=0.25, pipe_every=3):
    """(base pool, union pool, union fails {(n, q): why}): the union holds lanes 3, a layer up and down for cables and a height
    lane for pipes, layer-major per run as the kernel writes it; B is its subset |slot| <= 2, layer 0, in B's order."""
    pairs = []
    for r in range(n_run):
        p = {"a": "A%d" % r, "b": "B%d" % r, "spec": "S", "seed": r, "n_seq": seqs, "n_ok": 0, "fail": {}, "pair": r}
        if r % pipe_every == pipe_every - 1:
            p["kind"] = "pipe"
        pairs.append(p)
    uc = []
    for r in range(n_run):
        pipe = pairs[r].get("kind") == "pipe"
        for layer in LAYERS:
            for seq in range(seqs):
                for slot in ((0,) if pipe else SLOTS):
                    uc.append(cand(rnd, r, seq, slot, layer, trays))
    for i, c in enumerate(uc):
        c["id"] = i
    root = {"eps": 0.05, "format": "obrussa-pool", "ver": 1, "k": seqs, "pitch_mm": 40, "tray_fill_max": 0.4,
            "specs": {"S": {"area": 100.0, "ds": "5", "limit": 0.4, "od": 20.0}}, "trays": {"t0": {}, "t1": {}, "t2": {}},
            "via_window_mm": 1500, "via_cell_mm": 20, "grade_waste": True}
    union = dict(root, lanes=3, layers=1, layer_pitch_mm=30, pipe_lanes=1, pipe_lane_gap_mm=10, pairs=pairs, cands=uc)
    bc = []
    for c in uc:
        if c["layer"] == 0 and abs(c["slot"]) <= 2:
            b = {k: v for k, v in c.items() if k != "layer"}
            b["id"] = len(bc)
            bc.append(b)
    base = dict(root, lanes=2, pairs=[dict(p) for p in pairs], cands=bc)
    fails = {}
    for a, b in itertools.combinations(uc, 2):
        if a["pair"] != b["pair"] and rnd.random() < p_fail:
            fails[(a["id"], b["id"])] = fails[(b["id"], a["id"])] = "C-CLASH"
    return base, union, fails


def base_fails(base, union, fails):
    at = {N.key(c): c["id"] for c in base["cands"]}
    to = {c["id"]: at[N.key(c)] for c in union["cands"] if N.key(c) in at}
    return {(to[n], to[q]): w for (n, q), w in fails.items() if n in to and q in to}


def write_pool(path, pool):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(pool, f)


def write_table(path, pool_path, fails, rows=None):
    with open(pool_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]
    tab = {"format": "obrussa-pairs-near", "pool_sha": sha, "rows": rows if rows is not None else len(fails),
           "fail": [[n, q, w] for (n, q), w in sorted(fails.items())]}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(tab, f)


class Cell:
    """A toy cell on disk: M0B/<cell>/{pool.l2, table.n1, m0b.m1} and N1/<cell>/{pool.u, table.v, pairs.v.s0}."""

    def __init__(self, tmp, rnd, cell="f9-n25-s0", bk=True, made=None, **kw):
        self.cell = cell
        self.base, self.union, self.fails = made if made is not None else toy_cell(rnd, **kw)
        self.m0b, self.n1 = os.path.join(tmp, "m0b"), os.path.join(tmp, "n1")
        self.bd, self.ud = os.path.join(self.m0b, cell), os.path.join(self.n1, cell)
        os.makedirs(self.bd)
        os.makedirs(self.ud)
        self.write()
        if bk:
            inst = assign_sparse.SparseInstance(self.base, base_fails(self.base, self.union, self.fails))
            sol, info = assign_scale.cpsat(inst, 30, workers=1, seed=1)
            with open(os.path.join(self.bd, "m0b.m1.json"), "w", encoding="utf-8") as f:
                json.dump({"bk": {"method": "cp8", "routed": len(sol), "proved_optimal": True},
                           "methods": {"cp8": {"sol": sorted(sol)}}}, f)
            self.bk = len(sol)

    def write(self, union_fails=None, base_table_fails=None):
        for p in ("pool.l2.json", "table.n1.json"):
            if os.path.exists(os.path.join(self.bd, p)):
                os.remove(os.path.join(self.bd, p))
        for p in ("pool.u.json", "table.v.json", "pairs.v.s0.json"):
            if os.path.exists(os.path.join(self.ud, p)):
                os.remove(os.path.join(self.ud, p))
        uf = self.fails if union_fails is None else union_fails
        bf = base_fails(self.base, self.union, self.fails) if base_table_fails is None else base_table_fails
        write_pool(os.path.join(self.bd, "pool.l2.json"), self.base)
        write_table(os.path.join(self.bd, "table.n1.json"), os.path.join(self.bd, "pool.l2.json"), bf)
        write_pool(os.path.join(self.ud, "pool.u.json"), self.union)
        write_table(os.path.join(self.ud, "table.v.json"), os.path.join(self.ud, "pool.u.json"), uf)
        rows = [[n, q, 0, 3, w, 0.0] for (n, q), w in sorted(uf.items())]
        rows += [[0, c["id"], 1, 4, "", 0.5] for c in self.union["cands"] if c["pair"] != 0][:7]
        with open(os.path.join(self.ud, "pairs.v.s0.json"), "w", encoding="utf-8") as f:
            json.dump({"format": "obrussa-pairs", "rows": rows}, f)

    def __enter__(self):
        self.was = N.N1, N.M0B
        N.N1, N.M0B = self.n1, self.m0b
        return self

    def __exit__(self, *a):
        N.N1, N.M0B = self.was


def quiet(fn, *a):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


class Kinds(unittest.TestCase):
    def test_every_new_candidate_has_its_kind_and_B_has_none(self):
        base, union, _ = toy_cell(random.Random(1))
        K = N.kinds(union, 2)
        for c in union["cands"]:
            pipe = union["pairs"][c["pair"]].get("kind") == "pipe"
            want = (N.W if abs(c["slot"]) == 3 else 0) | ((N.P if pipe else N.Z) if c["layer"] else 0)
            self.assertEqual(K[c["id"]], want, c)
        self.assertEqual(sum(1 for k in K if k == 0), len(base["cands"]))
        self.assertEqual({k for k in K}, {0, N.W, N.Z, N.P, N.W | N.Z})

    def test_a_pool_without_layer_keys_is_all_layer_zero(self):
        base, _, _ = toy_cell(random.Random(2))
        self.assertEqual(set(N.kinds(base, 2)), {0})
        self.assertEqual({N.kinds(base, 1)[c["id"]] for c in base["cands"] if abs(c["slot"]) == 2}, {N.W})


class SubInstance(unittest.TestCase):
    def test_a_subset_is_the_instance_of_a_pool_of_only_those_candidates(self):
        rnd = random.Random(3)
        for trial in range(6):
            _, union, fails = toy_cell(rnd, n_run=5)
            keep = sorted(rnd.sample(range(len(union["cands"])), 40))
            inst, old, new_of = N.sub_instance(union, fails, keep)
            self.assertEqual(old, keep)
            self.assertEqual(inst.ids, list(range(len(keep))))
            for n, o in enumerate(old):
                self.assertEqual(new_of[o], n)
                self.assertEqual(inst.run_of[n], union["cands"][o]["pair"])
            conf = {(old[a], old[b]) for a in inst.ids for b in inst.conf[a]}
            want = {(n, q) for (n, q) in fails if n in new_of and q in new_of}
            self.assertEqual(conf, want)
            # C-FILL of a choice inside the subset is what the whole pool says of it
            whole = assign_sparse.SparseInstance(union, fails)
            for _ in range(30):
                pick = [rnd.choice(inst.by_run[r]) for r in inst.runs]
                for j in pick:
                    others = [i for i in pick if i != j]
                    self.assertEqual(inst.sur.fill_ok(j, others), whole.sur.fill_ok(old[j], [old[i] for i in others]))
            # the pool itself is not changed
            self.assertEqual([c["id"] for c in union["cands"]], list(range(len(union["cands"]))))

    def test_the_ceiling_of_a_subset_is_the_ceiling_of_the_whole_when_it_is_the_whole(self):
        rnd = random.Random(4)
        _, union, fails = toy_cell(rnd, n_run=6)
        ids = list(range(len(union["cands"])))
        inst, _, _ = N.sub_instance(union, fails, ids)
        ref = assign_sparse.SparseInstance(union, fails)
        a, ia = N.solve(inst, 30, workers=1)
        b, ib = assign_scale.cpsat(ref, 30, workers=1, seed=1)
        self.assertEqual(ia["status"], "OPTIMAL")
        self.assertEqual(len(a), len(b))
        self.assertEqual(ia["legalized"], 0)


def brute(inst, cap_ids=None, cap=None):
    """Most runs routed (and among those the fewest of cap_ids) over every choice of at most one candidate per run."""
    best = (-1, 0)
    choices = [[None] + inst.by_run[r] for r in inst.runs]
    for pick in itertools.product(*choices):
        s = [c for c in pick if c is not None]
        if any(b in inst.conf[a] for a, b in itertools.combinations(s, 2)):
            continue
        if not all(inst.sur.fill_ok(c, [o for o in s if o != c])[0] for c in s):
            continue
        n_new = sum(1 for c in s if cap_ids and c in cap_ids)
        if cap is not None and n_new > cap:
            continue
        v = (len(s), -n_new)
        if v > best:
            best = v
    return best[0], -best[1]


class Solve(unittest.TestCase):
    def tiny(self, rnd):
        _, union, fails = toy_cell(rnd, n_run=4, seqs=1, p_fail=0.45)
        keep = [c["id"] for c in union["cands"] if abs(c["slot"]) <= 1]
        return N.sub_instance(union, fails, keep), N.kinds(union, 0)

    def test_a_cap_on_the_new_ones_and_the_fewest_new_ones_are_what_every_choice_says(self):
        rnd = random.Random(5)
        for trial in range(8):
            (inst, old, new_of), K = self.tiny(rnd)
            new = [n for n, o in enumerate(old) if K[o] != 0]
            top, few = brute(inst, set(new))
            s, info = N.solve(inst, 30, workers=1)
            self.assertEqual(len(s), top)
            s, info = N.solve(inst, 30, workers=1, fewest=(new, top))
            self.assertEqual(info["status"], "OPTIMAL")
            self.assertEqual(len(s), top)
            self.assertEqual(sum(1 for c in s if c in set(new)), few)
            for b in range(0, few + 1):
                want, _ = brute(inst, set(new), cap=b)
                s, info = N.solve(inst, 30, workers=1, cap=(new, b))
                self.assertEqual(len(s), want, (trial, b))
                self.assertLessEqual(sum(1 for c in s if c in set(new)), b)
            if few > 0:
                s, _ = N.solve(inst, 30, workers=1, cap=(new, few - 1))
                self.assertLess(len(s), top)

    def test_one_worker_under_a_deterministic_limit_repeats(self):
        rnd = random.Random(6)
        _, union, fails = toy_cell(rnd, n_run=8)
        inst, _, _ = N.sub_instance(union, fails, range(len(union["cands"])))
        a, ia = N.solve(inst, workers=1, det=0.5, seed=1)
        b, ib = N.solve(inst, workers=1, det=0.5, seed=1)
        self.assertEqual(ia["status"], ib["status"])
        self.assertEqual(a, b)


class Check(unittest.TestCase):
    def test_the_union_holds_the_M0b_pool_and_its_rows(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(7), bk=False) as c:
            self.assertEqual(quiet(N.cmd_check, c.cell, "u", "v"), 0)
            out = N.load(os.path.join(c.ud, "n1.check.u.json"))
            self.assertTrue(out["pool_same"])
            self.assertTrue(out["table_same"])
            self.assertEqual(out["name_differs"], 0)
            self.assertEqual(out["base_cands"], sum(1 for k in N.kinds(c.union, 2) if k == 0))

    def test_a_candidate_of_B_that_moved_is_seen(self):
        for what in ("segs", "fill", "S", "seq", "order"):
            with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(8), bk=False) as c:
                b = c.base["cands"]
                if what == "segs":
                    b[3]["segs"] = [[9, 9, 9, 9]]
                elif what == "fill":
                    b[3]["fill"] = {"mem": {"5": []}, "own": []}
                elif what == "S":
                    b[3]["S"] += 1e-9
                elif what == "seq":
                    c.base["pairs"][1]["n_seq"] += 1
                else:
                    r0 = [x for x in b if x["pair"] == 0]
                    r0[0]["segs"], r0[1]["segs"] = r0[1]["segs"], r0[0]["segs"]
                c.write()
                self.assertEqual(quiet(N.cmd_check, c.cell, "u", "v"), 1, what)
                out = N.load(os.path.join(c.ud, "n1.check.u.json"))
                self.assertFalse(out["pool_same"], what)
                self.assertTrue(out["table_same"], what)

    def test_a_row_between_two_candidates_of_B_that_is_not_in_the_M0b_table_is_seen(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(9), bk=False) as c:
            K = N.kinds(c.union, 2)
            bb = [(n, q) for n in range(len(K)) for q in range(len(K)) if K[n] == 0 and K[q] == 0
                  and c.union["cands"][n]["pair"] != c.union["cands"][q]["pair"] and (n, q) not in c.fails]
            f = dict(c.fails)
            f[bb[0]] = "C-CLASH"
            c.write(union_fails=f)
            self.assertEqual(quiet(N.cmd_check, c.cell, "u", "v"), 1)
            out = N.load(os.path.join(c.ud, "n1.check.u.json"))
            self.assertTrue(out["pool_same"])
            self.assertFalse(out["table_same"])
            self.assertEqual((out["n_only_union"], out["n_only_base"]), (1, 0))
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(9), bk=False) as c:
            bf = base_fails(c.base, c.union, c.fails)
            nb = len(c.base["cands"])
            free = [(n, q) for n in range(nb) for q in range(nb) if (n, q) not in bf
                    and c.base["cands"][n]["pair"] != c.base["cands"][q]["pair"]]
            bf[free[0]] = "C-CLASH"
            c.write(base_table_fails=bf)
            self.assertEqual(quiet(N.cmd_check, c.cell, "u", "v"), 1)
            out = N.load(os.path.join(c.ud, "n1.check.u.json"))
            self.assertEqual((out["n_only_union"], out["n_only_base"]), (0, 1))

    def test_a_row_of_a_new_candidate_is_no_concern_of_the_check_and_a_name_is_counted_apart(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(10), bk=False) as c:
            K = N.kinds(c.union, 2)
            f = dict(c.fails)
            new = [k for k in f if K[k[0]] or K[k[1]]]
            for k in new[:5]:
                del f[k]
            bb = [k for k in f if not K[k[0]] and not K[k[1]]]
            f[bb[0]] = "C-SEP"
            c.write(union_fails=f)
            self.assertEqual(quiet(N.cmd_check, c.cell, "u", "v"), 0)
            out = N.load(os.path.join(c.ud, "n1.check.u.json"))
            self.assertTrue(out["table_same"])
            self.assertEqual(out["name_differs"], 1)

    def test_it_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(11), bk=False) as c:
            quiet(N.cmd_check, c.cell, "u", "v")
            with self.assertRaises(SystemExit):
                quiet(N.cmd_check, c.cell, "u", "v")

    def test_a_table_of_another_pool_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(12), bk=False) as c:
            tp = os.path.join(c.ud, "table.v.json")
            tab = N.load(tp)
            for fmt, read in (("frozen-pairs-near", True), ("obrussa-pairs", False), ("pairs-near", False), (tab["format"], True)):
                with open(tp, "w", encoding="utf-8", newline="\n") as f:
                    json.dump(dict(tab, format=fmt), f)
                if read:                                 # a cell frozen under another product word: the kind is what is compared
                    self.assertEqual(N.pool_table(c.ud, "u", "v")[1]["format"], fmt)
                else:
                    with self.assertRaises(SystemExit):
                        N.pool_table(c.ud, "u", "v")
            c.union["cands"][0]["S"] += 1.0
            write_pool(os.path.join(c.ud, "pool.u.json"), c.union)
            with self.assertRaises(SystemExit):
                quiet(N.cmd_check, c.cell, "u", "v")


class Ceil(unittest.TestCase):
    def test_every_arm_holds_the_arms_inside_it_and_B_is_the_best_known(self):
        rnd = random.Random(13)
        for trial in range(3):
            with tempfile.TemporaryDirectory() as tmp, Cell(tmp, rnd, n_run=5, seqs=1) as c:
                quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
                out = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
                A = out["arms"]
                self.assertEqual(A["B"]["routed"], c.bk)
                self.assertTrue(out["b_equals_bk"])
                K = N.kinds(c.union, 2)
                for name, allow in N.ARMS:
                    self.assertEqual(A[name]["status"], "OPTIMAL")
                    self.assertEqual(A[name]["cands"], sum(1 for k in K if k & ~allow == 0))
                    for inner, al in N.ARMS:
                        if al & ~allow == 0:
                            self.assertGreaterEqual(A[name]["routed"], A[inner]["routed"], (name, inner))
                    self.assertTrue(all(int(k) & ~allow == 0 for k in A[name]["uses"]), name)
                    self.assertEqual(sum(A[name]["uses"].values()), A[name]["routed"])
                    inst, _, _ = N.sub_instance(c.union, c.fails, N.arm_of(allow, K, range(len(K))))
                    s, info = N.solve(inst, 30, workers=1)
                    self.assertEqual(len(s), A[name]["routed"], name)
                self.assertEqual(len(out["sol_all"]), A["ALL"]["routed"])
                self.assertEqual(A["ALL"]["rows"], len(c.fails) + 7)
                seven = [y["id"] for y in c.union["cands"] if y["pair"] != 0][:7]
                self.assertEqual(A["B"]["rows"], sum(1 for (n, q) in c.fails if not K[n] and not K[q]) +
                                 sum(1 for i in seven if not K[i]))
                self.assertEqual(A["Z"]["tiers"][4], sum(1 for i in seven if K[i] & ~N.Z == 0))
                self.assertEqual(A["ALL"]["tiers"][4], 7)
                self.assertAlmostEqual(A["ALL"]["row_s"], 3.5)

    def test_a_cell_without_a_best_known_solution_is_measured_without_a_hint(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(14), bk=False) as c:
            quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
            out = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
            self.assertIsNone(out["bk"])
            self.assertIsNone(out["b_equals_bk"])
            self.assertEqual(out["arms"]["B"]["hint"], 0)

    def test_a_solve_that_finds_nothing_keeps_the_hint(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(15), n_run=5, seqs=1) as c:
            real = N.solve
            N.solve = lambda inst, *a, **k: ([], {"status": "UNKNOWN", "routed": 0, "bound": None, "wall": 0.0,
                                                  "legalized": 0})
            try:
                quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
            finally:
                N.solve = real
            out = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
            for name, _ in N.ARMS:
                self.assertEqual(out["arms"][name]["routed"], c.bk, name)
                self.assertEqual(out["arms"][name]["status"], "UNKNOWN", name)
            self.assertEqual(len(out["sol_all"]), c.bk)
            self.assertFalse(out["b_equals_bk"])

    def test_b_bk_keeps_the_best_known_solution_where_the_solve_meets_another_as_good(self):
        """N-8: with --b-bk sol_b is BK itself when the solve's B has as many runs; more runs win; without it the solve's."""
        def fake(extra):
            def solve(inst, *a, hint=None, **k):
                n = len(hint or []) + extra
                return sorted(inst.ids)[-n:] if n else [], {"status": "OPTIMAL", "routed": n, "bound": float(n),
                                                            "wall": 0.0, "legalized": 0}
            return solve
        for extra, flag, want_bk in ((0, True, True), (0, False, False), (1, True, False)):
            with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(16), n_run=5, seqs=1) as c:
                base = N.load(os.path.join(c.bd, "pool.%s.json" % N.BASE_POOL))
                hint0, _ = N.bk_solution(c.cell, base, c.union)
                real = N.solve
                N.solve = fake(extra)
                try:
                    quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1, flag)
                finally:
                    N.solve = real
                out = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
                is_bk = sorted(out["sol_b"]) == sorted(hint0)
                self.assertEqual(is_bk, want_bk, (extra, flag))
                self.assertEqual(len(out["sol_b"]), len(hint0) + extra)
                if flag:
                    self.assertTrue(out["b_bk"])
                    self.assertEqual(out["sol_b_is_bk"], want_bk)
                else:
                    self.assertNotIn("b_bk", out)

    def test_b_bk_refuses_a_cell_without_a_best_known_solution(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(14), bk=False) as c:
            with self.assertRaises(SystemExit):
                quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1, True)
            self.assertFalse(os.path.exists(os.path.join(c.ud, "n1.ceil.u.json")))

    def test_a_set_solve_that_finds_less_than_its_hint_keeps_the_hint(self):
        pool, fails, _ = chain_cell([1])
        real = N.solve
        N.solve = lambda inst, *a, **k: ([0], {"status": "FEASIBLE", "routed": 1, "bound": 3.0, "wall": 0.0,
                                              "legalized": 0})
        try:
            s, info = N.solve_set(pool, fails, [0, 2, 3], [0, 2], 30.0, 1, 1)
        finally:
            N.solve = real
        self.assertEqual(sorted(s), [0, 2])
        self.assertEqual(info["status"], "FEASIBLE")
        s, info = N.solve_set(pool, fails, [0, 1, 2, 3], [0, 2], 30.0, 1, 1)
        self.assertEqual(sorted(s), [0, 2, 3])
        self.assertEqual(info["status"], "OPTIMAL")


def chain_cell(new_runs):
    """Three cable runs of one candidate of B each, a0-a1 and a1-a2 clash, so every best solution of B is {a0, a2} and run 1
    is left unrouted; each run in new_runs has one new candidate a layer up that clashes with nothing."""
    def c(i, pair, layer):
        return {"id": i, "pair": pair, "seq": 0, "slot": 0, "layer": layer, "S": 1.0, "L": 1.0, "B": 0, "h": "",
                "fill": {"mem": {"5": []}, "own": []}, "segs": [[i]], "t_solve": 0.0, "t_verify": 0.0}
    cands = [c(0, 0, 0), c(1, 1, 0), c(2, 2, 0)]
    for r in new_runs:
        cands.append(c(len(cands), r, 1))
    pool = {"eps": 0.05, "lanes": 3, "pairs": [{"spec": "S"} for _ in range(3)],
            "specs": {"S": {"area": 1.0, "ds": "5", "limit": 0.4, "od": 1.0}}, "cands": cands}
    fails = {(0, 1): "C-CLASH", (1, 0): "C-CLASH", (1, 2): "C-CLASH", (2, 1): "C-CLASH"}
    extras = {}
    for x in cands[3:]:
        extras.setdefault(x["pair"], []).append(x["id"])
    return pool, fails, extras


def chain_pools(new_runs):
    """chain_cell as the two pools of a cell (base, union, fails): the union (lanes 3, layers 1) and its B, a0 a1 a2."""
    pool, fails, _ = chain_cell(new_runs)
    pairs = [{"a": "A%d" % r, "b": "B%d" % r, "spec": "S", "seed": r, "n_seq": 1, "n_ok": 0, "fail": {}, "pair": r}
             for r in range(3)]
    root = {k: v for k, v in pool.items() if k not in ("cands", "pairs", "lanes")}
    union = dict(root, lanes=3, layers=1, pairs=pairs, cands=pool["cands"])
    base = dict(root, lanes=2, pairs=[dict(p) for p in pairs],
                cands=[{k: v for k, v in c.items() if k != "layer"} for c in pool["cands"][:3]])
    return base, union, fails


def wide_pools():
    """chain_pools with two new candidates of run 1, in the pool's order: w1 (id 3) at lane 3 (W), which clashes with a0 and a2
    as a1 does, then z1 (id 4) a layer up (Z), which clashes with nothing. ALL routes 3 with z1 alone: b* 1."""
    base, union, fails = chain_pools([])

    def c(i, slot, layer):
        return {"id": i, "pair": 1, "seq": 0, "slot": slot, "layer": layer, "S": 1.0, "L": 1.0, "B": 0, "h": "",
                "fill": {"mem": {"5": []}, "own": []}, "segs": [[i]], "t_solve": 0.0, "t_verify": 0.0}
    union["cands"] = union["cands"] + [c(3, 3, 0), c(4, 0, 1)]
    for q in (0, 2):
        fails[(3, q)] = fails[(q, 3)] = "C-CLASH"
    return base, union, fails


class Rules(unittest.TestCase):
    def test_T1_makes_nothing_for_a_run_with_no_new_candidate_and_T2_moves_its_blockers(self):
        pool, fails, extras = chain_cell([0, 2])           # z0 = 3, z2 = 4; run 1 has none
        p1, o1 = N.run_rule("T1", pool, fails, [0, 1, 2], extras, 5.0, 6, 1)
        self.assertEqual(o1, [])
        self.assertEqual([x["routed"] for x in p1], [2])
        p4, o4 = N.run_rule("T4", pool, fails, [0, 1, 2], extras, 5.0, 6, 1, wide=frozenset({3}))
        self.assertEqual(o4, [])                           # T4 makes for the unrouted runs only, as T1
        self.assertEqual([x["routed"] for x in p4], [2])
        p2, o2 = N.run_rule("T2", pool, fails, [0, 1, 2], extras, 5.0, 6, 1)
        self.assertEqual(o2, [3, 4])
        self.assertEqual([x["routed"] for x in p2], [2, 3])
        self.assertEqual([x["budget"] for x in p2], [0, 2])

    def test_T2_moves_the_blockers_of_the_unrouted_runs_only(self):
        # the chain a0-a1-a2 and a run 3 of one candidate a3; run 0's other candidate b0 clashes with a3. The best of B is
        # {a0, a2, a3} and run 1 is left: runs 0 and 2 block it, run 3 blocks only b0, which is no candidate of an
        # unrouted run, so T2 makes z1 and not z3
        def c(i, pair, seq, layer):
            return {"id": i, "pair": pair, "seq": seq, "slot": 0, "layer": layer, "S": 1.0, "L": 1.0, "B": 0, "h": "",
                    "fill": {"mem": {"5": []}, "own": []}, "segs": [[i]], "t_solve": 0.0, "t_verify": 0.0}
        cands = [c(0, 0, 0, 0), c(1, 1, 0, 0), c(2, 2, 0, 0), c(3, 3, 0, 0), c(4, 0, 1, 0), c(5, 1, 0, 1), c(6, 3, 0, 1)]
        pool = {"eps": 0.05, "lanes": 3, "pairs": [{"spec": "S"} for _ in range(4)],
                "specs": {"S": {"area": 1.0, "ds": "5", "limit": 0.4, "od": 1.0}}, "cands": cands}
        fails = {}
        for a, b in ((0, 1), (1, 2), (4, 3)):
            fails[(a, b)] = fails[(b, a)] = "C-CLASH"
        p, o = N.run_rule("T2", pool, fails, [0, 1, 2, 3, 4], {1: [5], 3: [6]}, 5.0, 6, 1)
        self.assertEqual(o, [5])
        self.assertEqual([x["routed"] for x in p], [3, 4])

    def test_a_rule_is_read_at_the_first_b_of_what_it_made(self):
        # z0, z1, z2 a layer up clash with nothing: z1 alone routes run 1 (b* 1). T2 makes z0, z1, z2 (run 1 and its
        # blockers, runs 0 and 2), so at b* it has z0 only and routes 2, at 2 b* z0 and z1 and routes 3; T1 and T3 make z1.
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, None, made=chain_pools([0, 1, 2])) as c:
            quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
            quiet(N.cmd_tgen, c.cell, "u", "v", 30.0, 1, 5.0, 6, 1)
            t = N.load(os.path.join(c.ud, "n1.tgen.u.json"))
        self.assertEqual((t["B"], t["all_best"], t["b_star"], t["new"]), (2, 3, 1, 3))
        self.assertEqual(t["rules"]["T2"]["made"], 3)
        self.assertEqual({b: (x["budget"], x["routed"]) for b, x in t["rules"]["T2"]["at"].items()},
                         {"b*": (1, 2), "2b*": (2, 3), "4b*": (3, 3), "8b*": (3, 3)})
        for r in ("T1", "T3", "T4"):
            self.assertEqual(t["rules"][r]["made"], 1, r)
            self.assertEqual({b: (x["budget"], x["routed"]) for b, x in t["rules"][r]["at"].items()},
                             {b: (1, 3) for b in N.BUDGETS}, r)
            self.assertEqual([(x["budget"], x["routed"]) for x in t["rules"][r]["path"]], [(0, 2), (1, 3)], r)
        self.assertEqual([x["budget"] for x in t["rules"]["R"]["at"]["b*"]], [1, 1, 1])
        self.assertEqual([x["budget"] for x in t["rules"]["R"]["at"]["2b*"]], [2, 2, 2])

    def test_T1_makes_the_new_candidates_of_an_unrouted_run(self):
        pool, fails, extras = chain_cell([1])              # z1 = 3
        for rule in N.RULES:
            p, o = N.run_rule(rule, pool, fails, [0, 1, 2], extras, 5.0, 6, 1, parent={3: 1})
            self.assertEqual(o, [3], rule)
            self.assertEqual([x["routed"] for x in p], [2, 3], rule)

    def test_blockers_are_found_either_way_round(self):
        run_of = [0, 1, 2, 3]
        adj = N.adjacency({(0, 1): "C-CLASH", (2, 0): "C-CLASH", (3, 1): "C-SEP"})
        self.assertEqual(N.blockers(adj, {0}, {1, 2, 3}, run_of), {1, 2})
        self.assertEqual(N.blockers(adj, {1}, {0, 3}, run_of), {0, 3})
        self.assertEqual(N.blockers(adj, {1}, {2}, run_of), set())

    def test_a_round_makes_the_runs_new_candidates_in_turn(self):
        extras = {1: [10, 11, 12], 3: [20, 21], 4: [30]}
        for rule in N.RULES:
            self.assertEqual(N.made_order(rule, {3, 1}, extras, set(), [], {}, {}), [10, 20, 11, 21, 12], rule)
            self.assertEqual(N.made_order(rule, {1, 3}, extras, {11}, [], {}, {}), [10, 20, 12, 21], rule)
            self.assertEqual(N.made_order(rule, {2}, extras, set(), [], {}, {}), [], rule)

    def test_T3_makes_first_the_children_of_the_parent_the_solution_blocks_least(self):
        extras = {1: [10, 11, 12, 13], 3: [20, 21]}
        parent = {10: 0, 11: 1, 12: None, 13: 0, 20: 2, 21: 3}
        adj = N.adjacency({(0, 5): "C-CLASH", (6, 0): "C-CLASH", (1, 5): "C-CLASH", (1, 7): "C-CLASH", (3, 6): "C-SEP"})
        sol = [5, 6]                                        # 0 is blocked twice, 1 once (7 is not chosen), 2 never, 3 once
        self.assertEqual(N.made_order("T3", {1, 3}, extras, set(), sol, adj, parent), [11, 20, 10, 21, 13, 12])
        self.assertEqual(N.made_order("T1", {1, 3}, extras, set(), sol, adj, parent), [10, 20, 11, 21, 12, 13])

    def test_T4_makes_the_layers_and_pipe_lanes_before_the_wider_lanes(self):
        extras = {1: [10, 11, 12, 13], 3: [20, 21]}
        parent = {10: 0, 11: 1, 12: None, 13: 0, 20: 2, 21: 3}
        adj = N.adjacency({(0, 5): "C-CLASH", (6, 0): "C-CLASH", (1, 5): "C-CLASH", (1, 7): "C-CLASH", (3, 6): "C-SEP"})
        sol, wide = [5, 6], frozenset({10, 11, 21})
        self.assertEqual(N.made_order("T4", {1, 3}, extras, set(), sol, adj, parent, wide), [12, 20, 13, 21, 10, 11])
        self.assertEqual(N.made_order("T4", {1, 3}, extras, {12}, sol, adj, parent, wide), [13, 20, 10, 21, 11])
        self.assertEqual(N.made_order("T4", {1, 3}, extras, set(), sol, adj, parent), [10, 20, 11, 21, 12, 13])
        for rule in ("T1", "T2"):                          # the other rules do not read wide
            self.assertEqual(N.made_order(rule, {1, 3}, extras, set(), sol, adj, parent, wide), [10, 20, 11, 21, 12, 13])
        self.assertEqual(N.made_order("T3", {1, 3}, extras, set(), sol, adj, parent, wide), [11, 20, 10, 21, 13, 12])

    def test_T4_at_b_star_makes_the_layer_where_T1_makes_the_wider_lane(self):
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, None, made=wide_pools()) as c:
            self.assertEqual(N.kinds(c.union, 2), [0, 0, 0, N.W, N.Z])
            quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
            quiet(N.cmd_tgen, c.cell, "u", "v", 30.0, 1, 5.0, 6, 1)
            t = N.load(os.path.join(c.ud, "n1.tgen.u.json"))
        self.assertEqual((t["B"], t["all_best"], t["b_star"], t["new"]), (2, 3, 1, 2))
        at = lambda r: {b: (x["budget"], x["routed"]) for b, x in t["rules"][r]["at"].items()}  # noqa: E731
        self.assertEqual(at("T1"), {"b*": (1, 2), "2b*": (2, 3), "4b*": (2, 3), "8b*": (2, 3)})
        self.assertEqual(at("T4"), {"b*": (1, 3), "2b*": (2, 3), "4b*": (2, 3), "8b*": (2, 3)})
        self.assertEqual([(x["budget"], x["routed"]) for x in t["rules"]["T4"]["path"]], [(0, 2), (2, 3)])

    def test_the_parent_of_a_new_candidate_is_its_run_and_sequence_at_the_nearest_slot_of_B(self):
        base, union, _ = toy_cell(random.Random(3))
        K = N.kinds(union, 2)
        par = N.parents(union, K, 2)
        self.assertEqual(sorted(par), [i for i, k in enumerate(K) if k])
        for n, p in par.items():
            c, q = union["cands"][n], union["cands"][p]
            self.assertEqual(K[p], 0)
            self.assertEqual((q["pair"], q["seq"], q["layer"]), (c["pair"], c["seq"], 0))
            self.assertEqual(q["slot"], max(-2, min(2, c["slot"])))
        gone = [c for c in union["cands"] if c["slot"] == -2 and c["layer"] == 0 and c["pair"] == 0]
        cut = dict(union, cands=[c for c in union["cands"] if c not in gone])
        for i, c in enumerate(cut["cands"]):
            c = cut["cands"][i] = dict(c, id=i)
        Kc = N.kinds(cut, 2)
        pc = N.parents(cut, Kc, 2)
        lost = [n for n, p in pc.items() if p is None]
        self.assertTrue(lost)
        for n in lost:
            c = cut["cands"][n]
            self.assertEqual((c["pair"], max(-2, min(2, c["slot"]))), (0, -2))

    def test_the_rules_never_go_down_and_the_oracle_is_the_fewest(self):
        rnd = random.Random(15)
        for trial in range(2):
            with tempfile.TemporaryDirectory() as tmp, Cell(tmp, rnd, n_run=5, seqs=1, p_fail=0.35) as c:
                quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
                quiet(N.cmd_tgen, c.cell, "u", "v", 30.0, 1, 5.0, 6, 1)
                t = N.load(os.path.join(c.ud, "n1.tgen.u.json"))
                ceil = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
                self.assertEqual(t["legalized"], 0)                     # the model holds every C-FILL row (D5)
                self.assertEqual(t["all_best"], ceil["arms"]["ALL"]["routed"])
                self.assertEqual(t["all_known"], t["all_best"])        # every solve of the toy is proved
                self.assertFalse(t["all_improved"])
                self.assertEqual(t["B"], ceil["arms"]["B"]["routed"])
                K = N.kinds(c.union, 2)
                X = [i for i, k in enumerate(K) if k]
                base_ids = [i for i, k in enumerate(K) if not k]
                inst, old, new_of = N.sub_instance(c.union, c.fails, range(len(K)))
                if t["b_star"] > 0:
                    s, _ = N.solve(inst, 30, workers=1, cap=([new_of[x] for x in X], t["b_star"] - 1))
                    self.assertLess(len(s), t["all_best"])
                s, _ = N.solve(inst, 30, workers=1, cap=([new_of[x] for x in X], t["b_star"]))
                self.assertEqual(len(s), t["all_best"])
                self.assertEqual(sorted(t["rules"]), sorted(N.RULES + ("R",)))
                for rule in N.RULES:
                    path = t["rules"][rule]["path"]
                    self.assertEqual(path[0]["budget"], 0)
                    self.assertEqual(path[0]["routed"], t["B"])
                    for a, b in zip(path, path[1:]):
                        self.assertGreaterEqual(b["routed"], a["routed"])
                        self.assertGreater(b["budget"], a["budget"])
                    self.assertLessEqual(path[-1]["routed"], t["all_best"])
                    at = t["rules"][rule]["at"]
                    self.assertEqual(sorted(at), sorted(N.BUDGETS))
                    for b in N.BUDGETS:
                        self.assertLessEqual(at[b]["routed"], t["all_best"])
                        self.assertGreaterEqual(at[b]["routed"], t["B"])
                        self.assertEqual(at[b]["budget"], min({"b*": 1, "2b*": 2, "4b*": 4, "8b*": 8}[b] * t["b_star"],
                                                              t["rules"][rule]["made"]))
                    for a, b in zip(N.BUDGETS, N.BUDGETS[1:]):
                        self.assertGreaterEqual(at[b]["routed"], at[a]["routed"])
                for b in ("b*", "2b*"):
                    self.assertEqual([x["seed"] for x in t["rules"]["R"]["at"][b]], [1, 2, 3])
                    self.assertEqual([x["budget"] for x in t["rules"]["R"]["at"][b]],
                                     [min({"b*": 1, "2b*": 2}[b] * t["b_star"], len(X))] * 3)
                self.assertEqual(t["new"], len(X))
                self.assertEqual(t["base"], len(base_ids))

    def test_every_solve_of_tgen_says_what_legalize_dropped(self):
        # D5 reads legalized from every solve of ceil and tgen: here every solve says it dropped one candidate
        with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(15), n_run=5, seqs=1, p_fail=0.35) as c:
            quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
            real, calls = N.solve, []

            def one_dropped(*a, **k):
                s, info = real(*a, **k)
                calls.append(1)
                return s, dict(info, legalized=1)
            N.solve = one_dropped
            try:
                quiet(N.cmd_tgen, c.cell, "u", "v", 30.0, 1, 5.0, 6, 1)
            finally:
                N.solve = real
            t = N.load(os.path.join(c.ud, "n1.tgen.u.json"))
            self.assertEqual(t["b_star_legalized"], 1)
            n_path = 0
            for rule in N.RULES:
                path = t["rules"][rule]["path"]
                n_path += len(path)
                self.assertEqual([x["legalized"] for x in path], [1] * len(path), rule)
                self.assertEqual({b: t["rules"][rule]["at"][b]["legalized"] for b in N.BUDGETS}, dict.fromkeys(N.BUDGETS, 1))
            for b in ("b*", "2b*"):
                self.assertEqual([x["legalized"] for x in t["rules"]["R"]["at"][b]], [1, 1, 1])
            self.assertEqual(len(calls), 1 + n_path + 4 * 4 + 2 * 3)    # the oracle, the paths, the rules' b, R
            self.assertEqual(t["legalized"], len(calls))


class Gate(unittest.TestCase):
    def write(self, tmp, cell, runs, B, ALL, T1, T2, T3=None, known=None, status="OPTIMAL", T4=None):
        d = os.path.join(tmp, cell)
        os.makedirs(d)
        with open(os.path.join(d, "n1.ceil.u.json"), "w") as f:
            json.dump({"runs": runs, "arms": {a: {"routed": ALL if a == "ALL" else B,
                                                  "status": status if a == "ALL" else "OPTIMAL"} for a, _ in N.ARMS}}, f)
        rule = lambda v: {"made": 3, "path": [{"routed": v}],  # noqa: E731   # v at 2 b*, one less at b*, more after
                          "at": {b: {"routed": v + i - 1, "status": "OPTIMAL"} for i, b in enumerate(N.BUDGETS)}}
        with open(os.path.join(d, "n1.tgen.u.json"), "w") as f:
            json.dump({"all_best": ALL, "all_known": ALL if known is None else known, "all_improved": (known or 0) > ALL,
                       "b_star_status": "OPTIMAL", "b_star": 2, "new": 10, "rules": {
                "T1": rule(T1), "T2": rule(T2), "T3": rule(B if T3 is None else T3), "T4": rule(B if T4 is None else T4),
                "R": {"at": {"b*": [{"routed": B}] * 3, "2b*": [{"routed": B}] * 3}}}}, f)

    def run_gate(self, tmp, cells):
        import contextlib
        import io
        was = N.N1
        N.N1 = tmp
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                N.cmd_gate("u", cells)
            return json.loads(buf.getvalue())
        finally:
            N.N1 = was

    def test_the_gates_on_their_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 25 runs: ALL - B is 5 % of the runs exactly, the rules leave 2 % exactly; 100 runs: just under both
            self.write(tmp, "f1-n25-s9", 100, 70, 75, 73, 72)
            self.write(tmp, "f2-n25-s9", 100, 70, 75, 73, 71)
            self.write(tmp, "f1-n100-s9", 1000, 700, 749, 730, 731)
            self.write(tmp, "f2-n100-s9", 1000, 700, 749, 729, 729)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9", "f1-n100-s9", "f2-n100-s9"])
            s25, s100 = out["scales"]["25"], out["scales"]["100"]
            self.assertEqual(s25["G-N1"]["gain"], 10)
            self.assertTrue(s25["G-N1"]["pass"])
            self.assertEqual(s25["G-N2"]["room"], 4)
            self.assertTrue(s25["G-N2"]["pass"])
            self.assertAlmostEqual(s25["G-N1"]["lower"], 0.05)
            self.assertFalse(s100["G-N1"]["pass"])
            self.assertEqual(s100["G-N2"]["room"], 18 + 20)
            self.assertFalse(s100["G-N2"]["pass"])
            self.assertEqual(s25["runs"], 200)
            self.assertEqual(s25["at"]["2b*"], {"T1": 146, "T2": 143, "T3": 140, "T4": 140})
            self.assertEqual(s25["at"]["b*"], {"T1": 144, "T2": 141, "T3": 138, "T4": 138})
            self.assertEqual(s25["at"]["8b*"], {"T1": 150, "T2": 147, "T3": 144, "T4": 144})
            self.assertEqual(s25["made"], {"T1": 6, "T2": 6, "T3": 6, "T4": 6})

    def test_the_room_is_what_the_best_of_the_rules_leaves(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 70, 80, 72, 71, 78)
            self.write(tmp, "f2-n25-s9", 100, 70, 80, 75, 79, 71)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])
            self.assertEqual(out["scales"]["25"]["G-N2"]["room"], 2 + 1)
            self.assertEqual(out["scales"]["25"]["final"], {"T1": 147, "T2": 150, "T3": 149, "T4": 140})
        with tempfile.TemporaryDirectory() as tmp:          # T4 the best of one cell
            self.write(tmp, "f1-n25-s9", 100, 70, 80, 72, 71, 78, T4=80)
            self.write(tmp, "f2-n25-s9", 100, 70, 80, 75, 79, 71, T4=74)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])
            self.assertEqual(out["scales"]["25"]["G-N2"]["room"], 0 + 1)
            self.assertEqual(out["scales"]["25"]["final"]["T4"], 154)

    def test_a_better_solution_found_on_a_subset_of_an_unproved_union_is_ALL_star(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 70, 80, 82, 71, known=82, status="FEASIBLE")
            self.write(tmp, "f2-n25-s9", 100, 70, 80, 75, 79)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])["scales"]["25"]
            self.assertEqual(out["G-N1"]["gain"], 12 + 10)
            self.assertEqual(out["G-N2"]["room"], 0 + 1)
            self.assertEqual(out["arms"]["ALL"], 160)
            self.assertEqual(out["arms"]["ALL*"], 162)
            self.assertEqual(out["improved"], 1)
            self.assertEqual(out["unproved"], {"B": 0, "ALL": 1, "b*": 0, "at": 0})

    def test_a_lower_bound_at_zero_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, "f1-n25-s9", 100, 70, 90, 70, 70)
            self.write(tmp, "f2-n25-s9", 100, 70, 70, 70, 70)
            out = self.run_gate(tmp, ["f1-n25-s9", "f2-n25-s9"])
            g = out["scales"]["25"]["G-N1"]
            self.assertEqual(g["frac"], 0.1)
            self.assertEqual(g["lower"], 0.0)
            self.assertFalse(g["pass"])


class Verify(unittest.TestCase):
    def fake(self, inst, flip):
        def kernel(cmd, payload):
            self.assertEqual(cmd, "AssignCheck")
            with open(payload["assigns_file"], encoding="utf-8") as f:
                assigns = json.load(f)
            with open(payload["out"], "w", encoding="utf-8") as f:
                for i, a in enumerate(assigns):
                    rows, acc = inst.sur.sequential([x["c"] for x in a])
                    items = [{"c": c, "ok": ok, "code": "" if ok else why} for c, ok, why in rows]
                    if i == flip:
                        items[0]["ok"] = not items[0]["ok"]
                        items[0]["code"] = "" if items[0]["ok"] else "C-CLASH"
                    rc = [{"c": c, "ok": ok} for c, (ok, _why) in inst.sur.recheck(acc).items()]
                    f.write(json.dumps({"items": items, "recheck": rc}) + "\n")
            return {"ok": True}, 1.0, 1.0
        return kernel

    def test_the_kernel_is_asked_about_ALL_and_B_and_random_ones_and_a_disagreement_is_counted(self):
        import ship_run
        for flip, want in ((None, 0), (0, 1)):
            with tempfile.TemporaryDirectory() as tmp, Cell(tmp, random.Random(16), n_run=5, seqs=1) as c:
                with open(os.path.join(c.ud, c.cell + ".obrussa.pairs.json"), "w") as f:
                    json.dump({"pairs": [{"tag": "t%d" % i} for i in range(5)]}, f)
                with open(os.path.join(c.ud, c.cell + ".groups.json"), "w") as f:
                    json.dump({"groups": {"g1": ["t1", "t3"]}}, f)
                quiet(N.cmd_ceil, c.cell, "u", "v", 30.0, 1, 1)
                ceil = N.load(os.path.join(c.ud, "n1.ceil.u.json"))
                inst = assign_sparse.SparseInstance(c.union, c.fails)
                real = ship_run.kernel
                ship_run.kernel = self.fake(inst, flip)
                try:
                    quiet(N.cmd_verify, c.cell, "u", "v", 4, 1)
                    with self.assertRaises(SystemExit):
                        quiet(N.cmd_verify, c.cell, "u", "v", 4, 1)
                finally:
                    ship_run.kernel = real
                v = N.load(os.path.join(c.ud, "n1.verify.u.json"))
                self.assertEqual(v["disagreements"], want)
                self.assertEqual(v["assignments"], 6)
                self.assertEqual(v["names"], ["all", "b", "random", "greedy", "random", "greedy"])
                K = N.kinds(c.union, 2)
                self.assertEqual(v["items"][:2], [ceil["arms"]["ALL"]["routed"], ceil["arms"]["B"]["routed"]])
                self.assertEqual(v["new_items"][:2], [sum(1 for x in ceil["sol_all"] if K[x]), 0])
                self.assertEqual(v["items"][2:], [5] * 4)
                with open(os.path.join(c.ud, v["files"][0]), encoding="utf-8") as f:
                    sent = json.load(f)
                self.assertEqual(sorted(x["c"] for x in sent[0]), ceil["sol_all"])
                self.assertEqual({x["c"]: x["g"] for x in sent[0] if x["g"]},
                                 {x: "g1" for x in ceil["sol_all"] if c.union["cands"][x]["pair"] in (1, 3)})


class Stage(unittest.TestCase):
    def test_it_copies_the_scene_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "m0b", "f1-n25-s9")
            os.makedirs(src)
            for f in N.SCENE:
                with open(os.path.join(src, f.format(c="f1-n25-s9")), "w") as fh:
                    fh.write(f)
            was = N.N1, N.M0B
            N.N1, N.M0B = os.path.join(tmp, "n1"), os.path.join(tmp, "m0b")
            try:
                quiet(N.cmd_stage, "f1-n25-s9")
                for f in N.SCENE:
                    with open(os.path.join(tmp, "n1", "f1-n25-s9", f.format(c="f1-n25-s9"))) as fh:
                        self.assertEqual(fh.read(), f)
                with self.assertRaises(SystemExit):
                    quiet(N.cmd_stage, "f1-n25-s9")
            finally:
                N.N1, N.M0B = was

    def test_a_document_with_pages_left_in_its_write_ahead_log_is_not_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "m0b", "f1-n25-s9")
            os.makedirs(src)
            for f in N.SCENE:
                with open(os.path.join(src, f.format(c="f1-n25-s9")), "w") as fh:
                    fh.write(f)
            with open(os.path.join(src, "f1-n25-s9.obrussa-wal"), "wb") as fh:
                fh.write(b"\0" * 32)
            was = N.N1, N.M0B
            N.N1, N.M0B = os.path.join(tmp, "n1", "x"), os.path.join(tmp, "m0b")
            try:
                with self.assertRaises(SystemExit):
                    quiet(N.cmd_stage, "f1-n25-s9")
                self.assertFalse(os.path.exists(os.path.join(tmp, "n1", "x", "f1-n25-s9", "f1-n25-s9.obrussa")))
                with open(os.path.join(src, "f1-n25-s9.obrussa-wal"), "wb"):
                    pass
                quiet(N.cmd_stage, "f1-n25-s9")
                self.assertTrue(os.path.exists(os.path.join(tmp, "n1", "x", "f1-n25-s9", "f1-n25-s9.obrussa")))
            finally:
                N.N1, N.M0B = was


if __name__ == "__main__":
    unittest.main()
