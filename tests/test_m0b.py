"""M-0b tests (docs/orders/m0b-scale-order.md): the near-pair prefilter, the sparse instance, the scalable baselines, the
pool shard merge. No kernel, no file under build/. Standard library, numpy, ortools.
  python tests/test_m0b.py
`scripts/m0b_ablate.py` runs this file against mutated copies of the sources (M0B_RL and M0B_SCRIPTS name the directories)."""
import contextlib
import io
import itertools
import os
import random
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("M0B_RL") or os.path.join(REPO, "rl")
SCRIPTS = os.environ.get("M0B_SCRIPTS") or os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, RL)
import assign_methods as M  # noqa: E402
import assign_near  # noqa: E402
import assign_scale as S  # noqa: E402
import assign_sparse  # noqa: E402
import m0b_gate  # noqa: E402
import m0b_pool  # noqa: E402
import m0b_table  # noqa: E402

CLEAR = {"lv_power": {"lv_power": 0, "lv_signal": 50, "water_potable": 100, "water_waste": 100},
         "lv_signal": {"lv_power": 50, "lv_signal": 0, "water_potable": 100, "water_waste": 100},
         "water_potable": {"lv_power": 100, "lv_signal": 100, "water_potable": 0, "water_waste": 50},
         "water_waste": {"lv_power": 100, "lv_signal": 100, "water_potable": 50, "water_waste": 0}}
EPS = 0.05


def line(a, b):
    return {"a": list(a), "b": list(b), "arc_center": [0, 0, 0], "kind": "line", "radius": 0, "elbow_deg": 0}


def arc(a, b, c, r):
    return {"a": list(a), "b": list(b), "arc_center": list(c), "kind": "arc", "radius": r, "elbow_deg": 90}


def near_of(cands, sys_of_run, groups=None, od=20.0):
    """cands: [(run, [segs])]. Returns the set of (lo, hi) the prefilter keeps."""
    pool = {"pairs": [{"spec": "S%d" % r} for r in range(len(sys_of_run))],
            "cands": [{"id": i, "pair": run, "segs": segs} for i, (run, segs) in enumerate(cands)]}
    od_of = {"S%d" % r: od for r in range(len(sys_of_run))}
    kept, _ = assign_near.near_pairs(pool, od_of, sys_of_run, CLEAR, EPS, groups)
    return {(int(a), int(b)) for a, b in kept}


class Near(unittest.TestCase):
    PP = {0: "lv_power", 1: "lv_power"}

    def test_a_pair_inside_the_far_margin_is_kept_and_a_far_one_is_not(self):
        # two 20 mm power cables, centres d apart: each box reaches 10 + 0.5 from its centre, the gap is d - 21; far is 1.05
        for d, want in ((21.0, True), (22.02, True), (22.2, False), (30.0, False)):
            got = near_of([(0, [line((0, 0, 0), (1000, 0, 0))]), (1, [line((0, d, 0), (1000, d, 0))])], self.PP)
            self.assertEqual(got == {(0, 1)}, want, (d, got))
        got = near_of([(0, [line((0, 0, 0), (1000, 0, 0))]), (1, [line((0, 0, 3000), (1000, 0, 3000))])], self.PP)
        self.assertEqual(got, set())

    def test_the_far_depends_on_the_systems(self):
        sysr = {0: "lv_power", 1: "lv_signal"}
        a = [(0, [line((0, 0, 0), (1000, 0, 0))]), (1, [line((0, 70, 0), (1000, 70, 0))])]    # boxes 50 - 1 (pads) apart
        self.assertEqual(near_of(a, sysr), {(0, 1)})                                             # inside 50 + eps + 1
        b = [(0, [line((0, 0, 0), (1000, 0, 0))]), (1, [line((0, 140, 0), (1000, 140, 0))])]
        self.assertEqual(near_of(b, sysr), set())

    def test_pairs_across_a_cell_boundary_are_found(self):
        sysr = {0: "lv_power", 1: "lv_signal"}                # far 51.05; the boxes reach 10.5 from the centre
        cell = assign_near.CELL_MM
        for x1, x2 in ((cell - 35, cell + 20), (cell - 25, cell + 25)):
            c = [(0, [line((x1, 0, 0), (x1, 500, 0))]), (1, [line((x2, 0, 0), (x2, 500, 0))])]
            self.assertEqual(near_of(c, sysr), {(0, 1)}, (x1, x2))
        far = [(0, [line((cell - 60, 0, 0), (cell - 60, 500, 0))]), (1, [line((cell + 60, 0, 0), (cell + 60, 500, 0))])]
        self.assertEqual(near_of(far, sysr), set())

    def test_a_waste_pipe_above_a_potable_pipe_is_kept_by_its_plan_view_gap(self):
        sysr = {0: "water_waste", 1: "water_potable"}
        stack = [(0, [line((0, 0, 5000), (1000, 0, 5000))]), (1, [line((0, 0, 0), (1000, 0, 0))])]
        self.assertEqual(near_of(stack, sysr, od=50.0), {(0, 1)})                                 # 5 m apart in z, 0 in plan
        aside = [(0, [line((0, 0, 5000), (1000, 0, 5000))]), (1, [line((0, 400, 0), (1000, 400, 0))])]
        self.assertEqual(near_of(aside, sysr, od=50.0), set())                                    # 400 mm aside: far in plan
        pw = {0: "lv_power", 1: "lv_power"}
        two_power = [(0, [line((0, 0, 5000), (1000, 0, 5000))]), (1, [line((0, 0, 0), (1000, 0, 0))])]
        self.assertEqual(near_of(two_power, pw), set())                                           # no plan rule for power

    def test_redundant_pairs_are_kept_wherever_they_are(self):
        sysr = {0: "lv_power", 1: "lv_power", 2: "lv_power"}
        far = [(0, [line((0, 0, 0), (100, 0, 0))]), (1, [line((90000, 0, 0), (90100, 0, 0))]),
               (2, [line((0, 90000, 0), (100, 90000, 0))])]
        self.assertEqual(near_of(far, sysr), set())
        self.assertEqual(near_of(far, sysr, groups={0: "g", 1: "g"}), {(0, 1)})
        self.assertEqual(near_of(far, sysr, groups={0: "g", 1: "h", 2: "g"}), {(0, 2)})

    def test_candidates_of_one_run_are_never_paired(self):
        sysr = {0: "lv_power", 1: "lv_power"}
        c = [(0, [line((0, 0, 0), (1000, 0, 0))]), (0, [line((0, 5, 0), (1000, 5, 0))]), (1, [line((0, 3000, 0), (1000, 3000, 0))])]
        self.assertEqual(near_of(c, sysr), set())
        self.assertEqual(near_of(c, sysr, groups={0: "g", 1: "g"}), set())             # one run's two candidates, one group
        self.assertEqual(near_of(c, sysr, groups={0: "g", 2: "g"}), {(0, 2)})

    def test_the_bulge_of_an_arc_counts(self):
        # 120 degrees about the origin, radius 500, from (500, 0) to (-250, 433): the arc passes (0, 500), 67 mm above the
        # endpoints' box, and its sagitta is 250. A cable through (0, 515) lies on it; one through (0, 800) is 290 mm off.
        sysr = {0: "lv_power", 1: "lv_power"}
        a = arc((500, 0, 0), (-250, 433.0127018922193, 0), (0, 0, 0), 500.0)
        on = line((0, 515, -1000), (0, 515, 1000))
        off = line((0, 800, -1000), (0, 800, 1000))
        self.assertEqual(near_of([(0, [a]), (1, [on])], sysr), {(0, 1)})
        self.assertEqual(near_of([(0, [a]), (1, [off])], sysr), set())

    def test_the_grid_finds_what_a_brute_force_over_the_boxes_finds(self):
        rnd = random.Random(11)
        names = ["lv_power", "lv_signal", "water_potable", "water_waste"]
        for trial in range(6):
            n_run = 14
            sysr = {r: rnd.choice(names) for r in range(n_run)}
            cands = []
            for r in range(n_run):
                for _ in range(rnd.randint(1, 3)):
                    x, y, z = rnd.uniform(0, 6000), rnd.uniform(0, 6000), rnd.uniform(0, 1500)
                    segs = []
                    for _s in range(rnd.randint(1, 4)):
                        nx = x + rnd.choice((-1, 1)) * rnd.uniform(0, 2500)
                        segs.append(line((x, y, z), (nx, y, z)))
                        ny = y + rnd.choice((-1, 1)) * rnd.uniform(0, 2500)
                        segs.append(line((nx, y, z), (nx, ny, z)))
                        x, y = nx, ny
                    cands.append((r, segs))
            od = rnd.choice((13.0, 22.5, 50.0, 90.0))
            got = near_of(cands, sysr, od=od)
            want3 = brute_near(cands, sysr, od, 3)
            want2 = {p for p in brute_near(cands, sysr, od, 2, plan_only=True)}
            self.assertEqual(got, want3 | want2)
            self.assertGreater(len(want3), 0)


def brute_near(cands, sysr, od, dims, plan_only=False):
    """The near rule by brute force over the module's own segment boxes. dims 3: the Euclidean gap under far;
    dims 2 with plan_only: the plan-view gap of waste-potable pairs under their far."""
    import numpy as np
    pool = {"pairs": [{"spec": "S%d" % r} for r in range(len(sysr))],
            "cands": [{"id": i, "pair": run, "segs": segs} for i, (run, segs) in enumerate(cands)]}
    mn, mx, cd = assign_near.segment_boxes(pool, {"S%d" % r: od for r in range(len(sysr))})
    out = set()
    for i in range(mn.shape[0]):
        for j in range(i + 1, mn.shape[0]):
            ci, cj = int(cd[i]), int(cd[j])
            ri, rj = cands[ci][0], cands[cj][0]
            if ri == rj:
                continue
            si, sj = sysr[ri], sysr[rj]
            if plan_only and {si, sj} != {"water_waste", "water_potable"}:
                continue
            d = np.maximum(0.0, np.maximum(mn[i, :dims] - mx[j, :dims], mn[j, :dims] - mx[i, :dims]))
            if float(np.sqrt((d * d).sum())) < CLEAR[si][sj] + EPS + 1.0:
                out.add((min(ci, cj), max(ci, cj)))
    return out


# -- toy pools for the sparse instance and the methods -------------------------------------------------------------
def toy(rnd, n_run, k, p_fail=0.2, symmetric=True, trays=3, fill=True, tray_area=250.0, closed_p=0.0):
    cands = []
    for r in range(n_run):
        for _ in range(rnd.randint(1, k)):
            tr = sorted(rnd.sample(range(trays), rnd.randint(1, 2))) if fill else []
            cands.append({"id": len(cands), "pair": r, "S": 100.0 + rnd.random() * 400, "L": 1000.0 + rnd.random() * 100,
                          "B": rnd.randint(0, 4),
                          "fill": {"mem": {"5": ["t%d" % t for t in tr]},
                                   "own": [{"c": "t%d" % t, "A": tray_area, "closed": closed_p > 0 and rnd.random() < closed_p} for t in tr]}, "segs": []})
    pool = {"eps": 0.05, "cands": cands, "pairs": [{"spec": "S"} for _ in range(n_run)],
            "specs": {"S": {"area": 100.0, "ds": "5", "limit": 0.4, "od": 20.0}}}
    table = {}
    for a, b in itertools.combinations(cands, 2):
        if a["pair"] == b["pair"]:
            continue
        x, y = rnd.random() < p_fail, rnd.random() < p_fail
        if symmetric:
            y = x
        table[(a["id"], b["id"])] = (not x, 4 if x else 0, "C-CLASH" if x else "")
        table[(b["id"], a["id"])] = (not y, 4 if y else 0, "C-CLASH" if y else "")
    return pool, table


def one_per_run(rnd, inst):
    return [rnd.choice(inst.by_run[r]) for r in inst.runs]


class Sparse(unittest.TestCase):
    def test_the_sparse_instance_is_the_dense_instance(self):
        rnd = random.Random(5)
        for symmetric in (True, False):
            for trial in range(12):
                pool, table = toy(rnd, rnd.randint(4, 12), 4, symmetric=symmetric, tray_area=(250.0, 450.0, 700.0, 1000.0)[trial % 4])
                dense = M.Instance(pool, table)
                sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
                self.assertEqual(dense.conf, sp.conf)
                self.assertEqual(dense.n_conflicts, sp.n_conflicts)
                self.assertEqual(dense.fill_rows, sp.fill_rows)
                self.assertEqual(dense.by_run, sp.by_run)
                for _ in range(20):
                    order = one_per_run(rnd, dense)
                    rnd.shuffle(order)
                    a, b = dense.sur.sequential(order), sp.sur.sequential(order)
                    self.assertEqual(a, b)
                    self.assertEqual(dense.sur.recheck(a[1]), sp.sur.recheck(a[1]))
                    self.assertEqual(dense.legalize(order), sp.legalize(order))
                    acc = []
                    for c in order:
                        ok = sp.sur.check(c, acc)[0]
                        self.assertEqual(sp.sur.accepts(c, set(acc)), ok)
                        if ok:
                            acc.append(c)

    def test_the_toys_exercise_the_fill_rows(self):
        rnd = random.Random(5)
        rows = 0
        for trial in range(8):
            pool, table = toy(rnd, 10, 4)
            rows += len(M.Instance(pool, table).fill_rows)
        self.assertGreater(rows, 50)

    def test_a_pair_with_no_row_passes(self):
        rnd = random.Random(2)
        pool, table = toy(rnd, 5, 3, p_fail=0.0, fill=False)
        sp = assign_sparse.SparseInstance(pool, {})
        order = [sp.by_run[r][0] for r in sp.runs]
        self.assertEqual(sp.sur.sequential(order)[1], order)
        self.assertTrue(sp.sur.accepts(order[0], set(order[1:])))


def brute_opt(inst):
    """The optimum number of routed runs by exhaustive search (runs in order, a candidate or none)."""
    best = 0
    runs = inst.runs

    def rec(i, chosen):
        nonlocal best
        if len(chosen) + (len(runs) - i) <= best:
            return
        if i == len(runs):
            best = max(best, len(chosen))
            return
        for c in inst.by_run[runs[i]]:
            if inst.conf[c].isdisjoint(chosen):
                chosen.add(c)
                rec(i + 1, chosen)
                chosen.discard(c)
        rec(i + 1, chosen)

    rec(0, set())
    return best


def fill_free_inst(rnd, n_run, k, p):
    pool, table = toy(rnd, n_run, k, p_fail=p, fill=False)
    return assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table)), M.Instance(pool, table)


class Methods(unittest.TestCase):
    def test_every_method_gives_a_conflict_free_choice_with_one_candidate_per_run(self):
        rnd = random.Random(8)
        for trial in range(10):
            sp, _ = fill_free_inst(rnd, rnd.randint(5, 13), 4, 0.25)
            sols = {"queue": S.queue_greedy(sp)[0], "rand": S.random_orders(sp, 20, 1)[0], "mk": S.min_kill(sp, "mk")[0],
                    "mrv": S.min_kill(sp, "mrv")[0], "mkw": S.min_kill(sp, "mkw")[0], "hrest": S.h_restarts(sp, 6, 1)[0],
                    "swap": S.swap_search(sp, S.min_kill(sp, "mk")[0], 60, 1)[0], "pf": S.pathfinder(sp, 20)[0]}
            for name, sol in sols.items():
                self.assertEqual(len({sp.run_of[c] for c in sol}), len(sol), name)
                self.assertTrue(sp.independent(sol), name)
                self.assertTrue(sp.evaluate(sol)["valid"], name)

    def test_nothing_beats_the_optimum_and_cpsat_finds_it(self):
        rnd = random.Random(21)
        for trial in range(10):
            sp, _ = fill_free_inst(rnd, rnd.randint(5, 11), 3, 0.3)
            opt = brute_opt(sp)
            sol, info = S.cpsat(sp, 20, workers=1)
            self.assertEqual(info["status"], "OPTIMAL")
            self.assertEqual(len(sol), opt)
            for name, f in (("mk", lambda: S.min_kill(sp, "mk")[0]), ("rand", lambda: S.random_orders(sp, 30, 1)[0]),
                            ("swap", lambda: S.swap_search(sp, S.queue_greedy(sp)[0], 200, 3)[0])):
                self.assertLessEqual(len(f()), opt, name)

    def test_the_local_search_does_not_lose_what_it_starts_with(self):
        rnd = random.Random(33)
        for trial in range(10):
            sp, _ = fill_free_inst(rnd, rnd.randint(6, 14), 4, 0.3)
            start = S.queue_greedy(sp)[0]
            got = S.swap_search(sp, start, 100, 2)[0]
            self.assertGreaterEqual(len(got), len(start))

    def test_the_local_search_gets_to_the_optimum_on_small_toys(self):
        rnd = random.Random(44)
        hit = 0
        for trial in range(12):
            sp, _ = fill_free_inst(rnd, rnd.randint(6, 10), 3, 0.3)
            hit += len(S.swap_search(sp, S.queue_greedy(sp)[0], 400, 5)[0]) == brute_opt(sp)
        self.assertGreaterEqual(hit, 10)

    def test_pathfinder_with_running_counts_is_the_pathfinder_of_m0a(self):
        rnd = random.Random(55)
        for trial in range(8):
            pool, table = toy(rnd, rnd.randint(6, 14), 4, p_fail=0.25, fill=False)
            dense = M.Instance(pool, table)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            old, oi = M.pathfinder(dense, iters=25)
            new, ni = S.pathfinder(sp, iters=25)
            self.assertEqual(old, new)
            self.assertEqual(oi["best_iteration"], ni["best_iteration"])

    def test_first_fit_is_the_greedy_of_m0a_when_the_conflicts_are_symmetric(self):
        rnd = random.Random(66)
        n_fill = 0
        for trial in range(12):
            fill = trial % 2 == 0
            pool, table = toy(rnd, rnd.randint(6, 14), 4, p_fail=0.25, fill=fill, trays=2)
            dense = M.Instance(pool, table)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            n_fill += len(sp.fill_rows)
            order = list(dense.runs)
            rnd.shuffle(order)
            self.assertEqual(M.greedy(dense, order), sp.legalize(S.first_fit(sp, order, {})))
        self.assertGreater(n_fill, 10)

    def test_the_fill_rows_bind_in_the_methods_and_in_cpsat(self):
        rnd = random.Random(77)
        n_bound = 0
        for trial in range(10):
            pool, table = toy(rnd, rnd.randint(5, 9), 3, p_fail=0.1, trays=2)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            dense = M.Instance(pool, table)
            sol, info = S.cpsat(sp, 20, workers=1)
            self.assertTrue(sp.evaluate(sol)["valid"])
            ref, _ = M.cpsat(dense, time_limit=20, cost_pass=False)
            self.assertEqual(len(sol), len(ref))
            n_bound += len(sp.fill_rows) > 0 and len(sol) < len(sp.runs)
            for name, f in (("mk", S.min_kill(sp, "mk")[0]), ("swap", S.swap_search(sp, S.min_kill(sp, "mk")[0], 50, 1)[0])):
                self.assertTrue(sp.evaluate(f)["valid"], name)
        self.assertGreater(n_bound, 3)


GOLDEN = {   # per toy: queue, random orders (20, seed 1), mk, mrv, mkw, h restarts (6, seed 1), swap search (60, seed 1) from mk, pathfinder (20)
    0: ["8:7ff5ea0c", "8:e8c515c9", "8:7fa7c4aa", "7:763cc527", "8:387c0f4e", "9:070964e2", "9:070964e2", "9:2e71e438"],
    1: ["8:ed4024a6", "9:434ad527", "9:f4942bac", "8:18e6ba47", "9:434ad527", "9:f4942bac", "9:f4942bac", "9:434ad527"],
    2: ["8:58fd1b4e", "9:04847039", "10:6495b97f", "9:e9ec8c6b", "9:4d916814", "10:6495b97f", "10:6495b97f", "9:8a263f03"],
    3: ["7:a7de90ff", "7:bd8a7211", "5:32c7333c", "6:b5569504", "6:bc07b319", "7:7bcc06e9", "5:32c7333c", "5:f5d5d905"],
    4: ["6:1c852c0d", "6:57fa4f3a", "4:a32e3906", "6:6fc48e6d", "4:2e7ea844", "5:a6558400", "5:797b6d78", "5:797b6d78"],
    5: ["7:2479689f", "8:67807bff", "7:db86cea2", "7:2479689f", "8:1e7ea06f", "8:83e1a8af", "8:e5373bf0", "6:fb0c7412"]}


def digest(sol):
    import hashlib
    return "%d:%s" % (len(sol), hashlib.sha256(",".join(map(str, sorted(sol))).encode()).hexdigest()[:8])


class Golden(unittest.TestCase):
    """The answers of the heuristics on seeded toys, measured on the prototype and pinned to the letter: a change that
    keeps every answer legal but moves one (a stale count, a swapped tie rule) shows here and nowhere else."""

    def test_the_heuristics_answer_as_measured(self):
        rnd = random.Random(2026)
        for t in range(6):
            pool, table = toy(rnd, 12, 4, p_fail=0.25, fill=t >= 3, trays=3, tray_area=700.0)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            self.assertEqual(len(sp.fill_rows) > 0, t >= 3)
            mk = S.min_kill(sp, "mk")[0]
            got = [S.queue_greedy(sp)[0], S.random_orders(sp, 20, 1)[0], mk, S.min_kill(sp, "mrv")[0], S.min_kill(sp, "mkw")[0],
                   S.h_restarts(sp, 6, 1)[0], S.swap_search(sp, mk, 60, 1)[0], S.pathfinder(sp, 20)[0]]
            self.assertEqual([digest(g) for g in got], GOLDEN[t], t)

    def test_the_swap_search_never_ends_below_its_start_when_c_fill_binds(self):
        rnd = random.Random(2026)
        for t in range(3, 6):
            pool, table = toy(rnd, 12, 4, p_fail=0.25, fill=True, trays=3, tray_area=700.0)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            start = S.min_kill(sp, "mk")[0]
            got = S.swap_search(sp, start, 60, 1)[0]
            self.assertGreaterEqual(len(got), len(start))
            self.assertTrue(sp.evaluate(got)["valid"])


class Load(unittest.TestCase):
    def test_a_table_of_another_pool_is_refused_and_the_right_one_loads(self):
        import hashlib
        import json
        import tempfile
        rnd = random.Random(9)
        pool, table = toy(rnd, 6, 3, fill=False)
        with tempfile.TemporaryDirectory() as d:
            pf, pf2, tf = (os.path.join(d, n) for n in ("pool.json", "pool2.json", "table.json"))
            with open(pf, "w", encoding="utf-8") as f:
                json.dump(pool, f)
            pool2 = dict(pool, eps=0.06)
            with open(pf2, "w", encoding="utf-8") as f:
                json.dump(pool2, f)
            with open(pf, "rb") as g:
                sha = hashlib.sha256(g.read()).hexdigest()[:16]
            fails = [[n, q, v[2]] for (n, q), v in sorted(table.items()) if not v[0]]
            with open(tf, "w", encoding="utf-8") as f:
                json.dump({"format": "obrussa-pairs-near", "pool_sha": sha, "fail": fails}, f)
            inst, _pool, _tab = assign_sparse.load_near(pf, tf)
            self.assertEqual(inst.conf, M.Instance(pool, table).conf)
            with self.assertRaises(ValueError):
                assign_sparse.load_near(pf2, tf)
            with open(tf, "w", encoding="utf-8") as f:
                json.dump({"format": "obrussa-pairs", "pool_sha": sha, "fail": fails}, f)
            with self.assertRaises(ValueError):
                assign_sparse.load_near(pf, tf)
            with open(tf, "w", encoding="utf-8") as f:           # a cell frozen under another product word: the kind is what is compared
                json.dump({"format": "frozen-pairs-near", "pool_sha": sha, "fail": fails}, f)
            self.assertEqual(assign_sparse.load_near(pf, tf)[0].conf, inst.conf)
            with open(tf, "w", encoding="utf-8") as f:
                json.dump({"format": "pairs-near", "pool_sha": sha, "fail": fails}, f)
            with self.assertRaises(ValueError):
                assign_sparse.load_near(pf, tf)


class Closed(unittest.TestCase):
    """A candidate whose own tray is closed (a run that cannot be there at all) is never routed."""

    def test_a_closed_tray_row_keeps_its_candidate_out_of_every_method_and_cpsat(self):
        rnd = random.Random(14)
        n_closed = 0
        for trial in range(8):
            pool, table = toy(rnd, 8, 3, p_fail=0.15, trays=3, tray_area=700.0, closed_p=0.3)
            dense = M.Instance(pool, table)
            sp = assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))
            self.assertEqual(dense.fill_rows, sp.fill_rows)
            closed = {c["id"] for c in pool["cands"] if any(e["closed"] for e in c["fill"]["own"])}
            n_closed += len(closed)
            sol, info = S.cpsat(sp, 20, workers=1)
            ref, _ = M.cpsat(dense, time_limit=20, cost_pass=False)
            self.assertEqual(info["status"], "OPTIMAL")
            self.assertFalse(closed & set(sol))
            self.assertEqual(len(sol), len(ref))
            self.assertTrue(sp.evaluate(sol)["valid"])
        self.assertGreater(n_closed, 10)


class Table(unittest.TestCase):
    def test_a_shard_names_the_groups_of_its_own_candidates_only(self):
        groups = {0: "ENG-A", 1: "ENG-A", 2: "ENG-B", 5: "ENG-C", 9: "ENG-A"}
        got = m0b_table.shard_groups(groups, [(0, 1), (2, 3), (3, 0)])
        self.assertEqual(got, {"0": "g0", "1": "g0", "2": "g1"})                   # 3 has no group, 5 and 9 are in no row
        self.assertEqual(m0b_table.shard_groups(groups, [(5, 9)]), {"5": "g0", "9": "g1"})
        self.assertEqual(m0b_table.shard_groups(groups, []), {})
        self.assertEqual(m0b_table.shard_groups(groups, [(0, 1), (2, 3)], owned={"ENG-B"}), {"2": "g0"})

    def test_a_shard_sees_a_same_group_row_as_the_whole_ship_does(self):
        rnd = random.Random(31)
        for trial in range(20):
            n_c = rnd.randint(20, 60)
            names = ["G%d" % k for k in range(rnd.randint(1, 7))]
            groups = {c: rnd.choice(names) for c in range(n_c) if rnd.random() < 0.5}
            ordered = [(a, b) for a in range(n_c) for b in range(n_c) if a != b and rnd.random() < 0.3]
            shards = rnd.randint(1, 6)
            for split in (1, 2, 3, 7):
                rows, owned = m0b_table.deal(ordered, groups, shards, split)
                self.assertEqual(sorted(r for rs in rows for r in rs), sorted(ordered))      # every row once
                for s in range(shards):
                    payload = m0b_table.shard_groups(groups, rows[s], owned[s])
                    for n, q in rows[s]:
                        truth = n in groups and groups.get(n) == groups.get(q)
                        kernel = str(n) in payload and payload.get(str(n)) == payload.get(str(q))   # what the kernel can read
                        self.assertEqual(kernel, truth, (trial, split, s, n, q))
        # the payload of a shard names the groups it owns and nothing else
        groups = {c: "G%d" % (c % 4) for c in range(40)}
        ordered = [(a, b) for a in range(40) for b in range(40) if a != b]
        rows, owned = m0b_table.deal(ordered, groups, 4)
        for s in range(4):
            self.assertTrue(set(m0b_table.shard_groups(groups, rows[s], owned[s]).keys()) <= {str(c) for c in range(40) if groups[c] in owned[s]})

    def test_free_rows_go_to_contiguous_blocks_and_group_rows_to_their_owner(self):
        ordered = [(a, b) for a in range(30) for b in range(a + 1, 30)]
        for shards in (1, 3, 7):
            rows, _ = m0b_table.deal(ordered, {}, shards)
            self.assertEqual([r for rs in rows for r in rs], ordered)           # the shards, in order, are the sorted rows
            sizes = [len(rs) for rs in rows]
            self.assertLessEqual(max(sizes) - min(sizes), 1)
        groups = {c: "G%d" % (c % 3) for c in range(0, 30, 2)}
        same = {r for r in ordered if r[0] in groups and groups.get(r[0]) == groups.get(r[1])}
        self.assertGreater(len(same), 5)
        rows, owned = m0b_table.deal(ordered, groups, 4)
        free = [r for r in ordered if r not in same]
        self.assertEqual([r for rs in rows for r in rs if r not in same], free)  # the free rows are still one stretch per shard
        for s in range(4):
            self.assertTrue(all(groups[r[0]] in owned[s] for r in rows[s] if r in same))
        # nothing but group rows: a shard may be empty, nothing divides by zero
        rows, _ = m0b_table.deal([(0, 2), (2, 0)], {0: "G", 2: "G"}, 5)
        self.assertEqual(sorted(r for rs in rows for r in rs), [(0, 2), (2, 0)])

    def test_split_groups_spreads_a_groups_rows_over_shards_that_own_it_and_split_1_deals_as_before(self):
        groups = {0: "A", 1: "A", 2: "B", 3: "B"}
        ordered = [(0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (1, 3)]
        # split 1 (the default) is the dealing of every table before N-1: a group's rows in the one shard that owns it
        self.assertEqual(m0b_table.deal(ordered, groups, 3),
                         ([[(0, 1), (1, 0), (0, 2)], [(2, 3), (3, 2), (1, 3)], []], [{"A"}, {"B"}, set()]))
        self.assertEqual(m0b_table.deal(ordered, groups, 3, 1), m0b_table.deal(ordered, groups, 3))
        self.assertEqual(m0b_table.deal(ordered, groups, 4, 2),
                         ([[(0, 1), (0, 2)], [(1, 0)], [(2, 3), (1, 3)], [(3, 2)]], [{"A"}, {"A"}, {"B"}, {"B"}]))
        # a big group: its rows in turn over `split` shards, each of which owns it, none of the other group's shards
        groups = {c: "G0" for c in range(12)}
        groups.update({c: "G1" for c in range(12, 18)})
        ordered = [(a, b) for a in range(18) for b in range(18) if a != b]
        same = [r for r in ordered if groups[r[0]] == groups[r[1]]]
        for split in (2, 4):
            rows, owned = m0b_table.deal(ordered, groups, 16, split)
            for g, first in (("G0", 0), ("G1", split)):
                mine = [s for s in range(16) if g in owned[s]]
                self.assertEqual(mine, list(range(first, first + split)), (g, split))
                got = [sum(1 for r in rows[s] if r in same and groups[r[0]] == g) for s in mine]
                n = sum(1 for r in same if groups[r[0]] == g)
                self.assertEqual(sum(got), n)
                self.assertLessEqual(max(got) - min(got), 1, (g, split, got))
            self.assertEqual(sorted(r for rs in rows for r in rs), sorted(ordered))

    def test_a_block_of_neighbouring_rows_makes_a_small_subpool(self):
        # a ship of 40 stretches of 10 candidates, each stretch near only its neighbour stretches
        pool = {"tray_fill_max": 0.4, "pairs": [{"a": "a", "b": "b", "spec": "s", "seed": 0} for _ in range(40)],
                "cands": [{"pair": c // 10, "segs": [line((c, 0, 0), (c, 1, 0))]} for c in range(400)]}
        ordered = []
        for lo in range(400):
            for hi in range(lo + 1, min(400, lo + 25)):
                if lo // 10 != hi // 10:
                    ordered += [(lo, hi), (hi, lo)]
        ordered.sort()
        rows, _ = m0b_table.deal(ordered, {}, 16)
        for rs in rows:
            sub, ids, _local = m0b_table.subpool(pool, rs)
            self.assertLess(len(sub["cands"]), 0.2 * len(pool["cands"]), len(sub["cands"]))

    def test_a_subpool_holds_the_candidates_of_its_rows_and_their_pairs(self):
        pool = {"format": "obrussa-pool", "tray_fill_max": 0.4,
                "pairs": [{"a": "A%d" % p, "b": "B%d" % p, "spec": "S%d" % p, "seed": p, "kind": "x", "fail": {}} for p in range(5)],
                "cands": [{"id": c, "pair": c // 3, "segs": [line((c, 0, 0), (c, 1, 0))], "fill": {"mem": {"T": [c]}}, "S": 1.0}
                          for c in range(15)]}
        sub, ids, local = m0b_table.subpool(pool, [(13, 4), (4, 7), (7, 13), (13, 0)])
        self.assertEqual(ids, [0, 4, 7, 13])
        self.assertEqual(local, [(3, 1), (1, 2), (2, 3), (3, 0)])
        self.assertEqual(len(sub["pairs"]), 4)                                       # the pairs of candidates 0, 4, 7, 13
        for i, c in enumerate(ids):
            sc = sub["cands"][i]
            self.assertEqual(set(sc), {"pair", "segs"})
            self.assertEqual(sc["segs"], pool["cands"][c]["segs"])
            self.assertEqual(sub["pairs"][sc["pair"]], {k: pool["pairs"][pool["cands"][c]["pair"]][k] for k in ("a", "b", "spec", "seed")})
        self.assertEqual((sub["format"], sub["tray_fill_max"]), ("obrussa-pool", 0.4))

    def test_the_kernel_is_asked_through_a_subpool_and_its_rows_come_back_in_the_global_numbers(self):
        import json
        import tempfile
        from unittest import mock
        pool = {"format": "obrussa-pool", "tray_fill_max": 0.4,
                "pairs": [{"a": "A%d" % p, "b": "B%d" % p, "spec": "S%d" % p, "seed": p} for p in range(6)],
                "cands": [{"pair": c // 3, "segs": [line((c, 0, 0), (c, 1, 0))]} for c in range(18)]}
        groups = {2: "G", 12: "G", 5: "H"}
        calls = []

        def fake(cmd, payload):
            calls.append((cmd, payload))
            with open(payload["pool"], encoding="utf-8") as f:
                sub = json.load(f)
            with open(payload["pairs_file"], encoding="utf-8") as f:
                rows = json.load(f)
            out = []
            for n, q in rows:
                gn, gq = payload["groups"].get(str(n)), payload["groups"].get(str(q))
                sep = gn is not None and gn == gq
                a, b = sub["cands"][n]["segs"][0]["a"][0], sub["cands"][q]["segs"][0]["a"][0]    # the global numbers, by content
                ok = (a + b) % 2 == 0 and not sep
                out.append([n, q, int(ok), 4, "" if ok else ("C-SEP" if sep else "C-CLASH"), 0.1])
            with open(payload["out"], "w", encoding="utf-8") as f:
                json.dump({"format": "obrussa-pairs", "ver": 1, "rows": out, "n_timeout": 0, **{"n_t%d" % t: 0 for t in range(5)},
                           **{"t_t%d" % t: 0.0 for t in range(5)}}, f)
            return {}, 1.5, 100.0

        rows = [(2, 12), (12, 2), (2, 4), (13, 7), (5, 9)]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(m0b_table.ship_run, "kernel_retry", fake):
            rows_f, out_f = os.path.join(d, "near.json"), os.path.join(d, "pairs.json")
            tab, wall, peak = m0b_table.ask_kernel("scene.obrussa", pool, rows, groups, None, rows_f, out_f, exact=True)
            self.assertEqual([r[:2] for r in tab["rows"]], [list(r) for r in rows])
            want = [[2, 12, 0, 4, "C-SEP"], [12, 2, 0, 4, "C-SEP"], [2, 4, 1, 4, ""], [13, 7, 1, 4, ""], [5, 9, 1, 4, ""]]
            self.assertEqual([r[:5] for r in tab["rows"]], want)
            self.assertEqual((wall, peak), (1.5, 100.0))
            self.assertTrue(calls[0][1]["exact"])
            self.assertEqual(sorted(os.listdir(d)), ["near.json", "pairs.json"])         # the sub-pool and the local files are gone
            with open(rows_f, encoding="utf-8") as f:
                self.assertEqual(json.load(f), [list(r) for r in rows])                  # the rows file keeps the global numbers
            with open(out_f, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["rows"], tab["rows"])
            with self.assertRaises(SystemExit):                                          # never overwrites
                m0b_table.ask_kernel("scene.obrussa", pool, rows, groups, None, rows_f, out_f)
            self.assertEqual(len(calls), 1)
            # no rows: no kernel, an empty table
            tab, wall, peak = m0b_table.ask_kernel("scene.obrussa", pool, [], groups, None, os.path.join(d, "n2.json"), os.path.join(d, "p2.json"))
            self.assertEqual((tab["rows"], tab["n_timeout"], wall, len(calls)), ([], 0, 0.0, 1))
            # a shard that owns only group H names no G candidate: the pair (2, 12) is no same-group row to the kernel
            tab, _w, _p = m0b_table.ask_kernel("scene.obrussa", pool, [(2, 12)], groups, {"H"}, os.path.join(d, "n3.json"), os.path.join(d, "p3.json"))
            self.assertEqual([r[2] for r in tab["rows"]], [1])

    def test_compare_says_whether_two_tables_fail_the_same_pairs(self):
        import json
        import tempfile

        def doc(fail, sha="abc", rows=10):
            return {"format": "obrussa-pairs-near", "pool_sha": sha, "rows": rows, "fail": fail}

        with tempfile.TemporaryDirectory() as d:
            def write(name, content):
                path = os.path.join(d, name)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(content, f)
                return path

            a = write("a.json", doc([[1, 2, "C-CLASH"], [2, 1, "C-CLASH"]]))
            same = write("same.json", doc([[2, 1, "C-SEP"], [1, 2, "C-CLASH"]], rows=40))
            more = write("more.json", doc([[1, 2, "C-CLASH"], [2, 1, "C-CLASH"], [3, 4, "C-FILL"]]))
            less = write("less.json", doc([[1, 2, "C-CLASH"]]))
            other = write("other.json", doc([[1, 2, "C-CLASH"], [2, 1, "C-CLASH"]], sha="def"))
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(m0b_table.cmd_compare(a, same), 0)
                said = json.loads(printed.getvalue())
                self.assertEqual((said["same_fail_rows"], said["first_check_differs"], said["dense_rows"]), (True, 1, 40))
                self.assertEqual(m0b_table.cmd_compare(a, more), 1)
                self.assertEqual(m0b_table.cmd_compare(a, less), 1)
            with self.assertRaises(SystemExit):
                m0b_table.cmd_compare(a, other)


class Gate(unittest.TestCase):
    def test_the_bootstrap_bound_is_pinned(self):
        for values, want in (([1, 2, 3, 4, 5], 2.0), ([0, 0, 0, 0, 5], 0.0), ([2] * 5, 2.0), ([3, 1], 1.0), ([0, 0, 3, 3, 3], 0.6), ([6, 5, 3, 1, 4], 2.6)):
            self.assertEqual(m0b_gate.bootstrap_lower(values), want, values)
            self.assertEqual(m0b_gate.bootstrap_lower(values), m0b_gate.bootstrap_lower(values))

    def test_g1b_needs_a_positive_bound_and_a_mean_of_one_run_or_one_percent(self):
        v = m0b_gate.verdict
        self.assertFalse(v([0] * 6, [100] * 6)[0])                    # nothing to gain
        self.assertTrue(v([2] * 5, [100] * 5)[0])                     # a sure two runs
        self.assertFalse(v([0, 0, 0, 0, 5], [100] * 5)[0])            # one lucky instance: the bound is 0
        self.assertFalse(v([3] * 5, [500] * 5)[0])                    # sure, but under 1 % of 500 runs
        self.assertFalse(v([0.5] * 5, [25] * 5)[0])                   # sure, but under one run
        self.assertTrue(v([5] * 5, [500] * 5)[0])
        ok, mean, lb, need = v([1, 3], [100, 100])                    # two instances: the bound is the smaller one
        self.assertEqual((mean, lb, need), (2.0, 1.0, 1.0))
        self.assertTrue(ok)
        self.assertFalse(v([0, 3], [100, 100])[0])

    def test_the_report_files_make_the_table_the_curve_and_the_verdict(self):
        import csv
        import json
        import tempfile

        def report(runs, bk, bstar, h, proved=True):
            def m(n, k):
                return {"routed": n, "cost": 1.0, "valid": True, "wall": 0.5, "over_budget": False, "trace": [[0.1, n]]}
            return {"runs": runs, "cands": runs * 10, "conflicts": 5, "fill_rows": 0, "budget_s": 0.1 * runs,
                    "bk": {"routed": bk, "method": "cp8", "proved_optimal": proved, "bound": bk},
                    "b_star": {"routed": bstar, "method": "swap"}, "headroom": bk - bstar, "h_best": h,
                    "methods": {"mk": m(h, 0), "swap": m(bstar, 0), "cp8": m(bk, 0)}}

        with tempfile.TemporaryDirectory() as root:
            for inst, rep in (("f1-n100-s9", report(105, 70, 70, 66)), ("f2-n100-s9", report(100, 61, 61, 58)),
                              ("f3-n100-s9", report(99, 55, 53, 50, proved=False)), ("f1-n250-s9", report(240, 150, 140, 120))):
                os.makedirs(os.path.join(root, inst))
                with open(os.path.join(root, inst, "m0b.m1.json"), "w", encoding="utf-8") as f:
                    json.dump(rep, f)
            os.makedirs(os.path.join(root, "f9-n25-s9"))                   # no report: left out
            argv, sys.argv = sys.argv, ["m0b_gate.py", root]
            try:
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    self.assertEqual(m0b_gate.main(), 0)
            finally:
                sys.argv = argv
            self.assertIn("holds at scale 250", printed.getvalue())
            with open(os.path.join(root, "g1b.json"), encoding="utf-8") as f:
                g = json.load(f)
            self.assertEqual(sorted(g["scales"]), ["100", "250"])
            s100, s250 = g["scales"]["100"], g["scales"]["250"]
            self.assertEqual((s100["instances"], s100["headroom"], s100["proved"], s100["passes"]), (3, [0, 0, 2], 2, False))
            self.assertEqual((s250["instances"], s250["headroom"], s250["passes"], s250["weak_power"]), (1, [10], True, True))
            self.assertAlmostEqual(s100["mean_gap_to_h"], (4 + 3 + 5) / 3)
            self.assertTrue(g["m2_may_start"])
            with open(os.path.join(root, "scale_curve.csv"), encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 1 + 4 * 3)
            self.assertEqual(rows[0][:6], ["instance", "family", "scale", "seed", "runs", "method"])
            with open(os.path.join(root, "scale_curve.json"), encoding="utf-8") as f:
                c = json.load(f)
            self.assertEqual([i["instance"] for i in c["instances"]], ["f1-n100-s9", "f1-n250-s9", "f2-n100-s9", "f3-n100-s9"])


class Merge(unittest.TestCase):
    def shards(self, n_shard, n_run=7):
        def pool_of(owned):
            pairs, cands = [], []
            for i in range(n_run):
                e = {"pair": i, "a": "a%d" % i, "b": "b%d" % i, "spec": "S", "seed": i}
                if i in owned:
                    e["n_ok"] = 2
                    for j in range(2):
                        cands.append({"id": len(cands), "pair": i, "seq": j, "slot": 0, "S": 10.0 * i + j, "t_verify": 0.1 * len(cands),
                                      "segs": [line((i, j, 0), (i + 1, j, 0))]})
                else:
                    e["early"] = "skipped"
                pairs.append(e)
            return {"format": "obrussa-pool", "ver": 1, "eps": 0.05, "specs": {"S": {"area": 1}}, "trays": [], "pairs": pairs,
                    "cands": cands, "cost": {"n_try": 2 * len(owned), "t_verify": 0.5 * len(owned), "cells_max": 10 * len(owned)}}
        return [pool_of({i for i in range(n_run) if i % n_shard == s}) for s in range(n_shard)], pool_of(set(range(n_run)))

    def test_shards_merge_into_the_pool_a_single_call_writes(self):
        for n_shard in (1, 2, 3, 7):
            shards, full = self.shards(n_shard)
            got = m0b_pool.merge(shards, 7)
            self.assertEqual(m0b_pool.strip(got), m0b_pool.strip(full))
            self.assertEqual(got["cost"]["n_try"], full["cost"]["n_try"])
            self.assertEqual(got["cost"]["cells_max"], max(s["cost"]["cells_max"] for s in shards))
            self.assertEqual([c["id"] for c in got["cands"]], list(range(len(got["cands"]))))

    def test_shards_that_disagree_on_the_header_are_refused(self):
        shards, _ = self.shards(2)
        shards[1]["eps"] = 0.06
        with self.assertRaises(SystemExit):
            m0b_pool.merge(shards, 7)


if __name__ == "__main__":
    unittest.main()
