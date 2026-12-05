"""SC: the driver of the public fill estimate at 500 runs (scripts/rl_fill500.py): its constants, tasks, pins and
preserve set, the heavy limit, the worker, the guards on a row and across the rows, the draws and means on explicit
seeds, the gate's two rows and its readings, and the pool. The estimate is rl/gen_pfill.py's (tests/test_gen_pfill.py);
the tightened masters, SB's draws, means and guards are rl/gen_ptight.py's and scripts/rl_tighten500.py's
(tests/test_gen_ptight.py, tests/test_rl_tighten500.py, whose fixtures give SB's, RV's, RW's, RZ's and RX's rows here).
  python tests/test_rl_fill500.py"""
from collections import Counter
import contextlib
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
import frozen
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts"), str(ROOT / "tests")]
import rl_fill500 as X
import test_rl_tighten500 as TB

SB, PF, N, W = X.SB, X.PF, X.N, X.W
CELLS = X.RV500
F1, F3, F5 = CELLS
RUNS, START, ALL, BASE_CLAUSES = TB.RUNS, TB.START, TB.ALL, TB.BASE_CLAUSES   # theta = 3 runs
rung, rec = TB.rung, TB.rec
# A new row's F300 (SB's fixture: L/X100 63, Best6 = Best7 65, OC 70, L/X100h 63, TA/X100 66, TA/X100hf 68, TA4 69).
VAL = {"L/X100hfe": 64, "L/X100fe": 62, "L/X100hf": 66, "TA/X100f": 67, "TA/X100": 64, "TA/X100hf": 70,
       "L/X100h": 63}                                            # L/X100h: only a row of no task (SB's value)


# ---------------------------------------------------------------- rows
def path_of(cell, arm, seed):
    """test_rl_tighten500.path_of with gen_pfill's planners: two plans and a stop; the first plan's runs and new
    candidates are f's (any data) or not, its clauses TA/X100's on table TA and L/X100's (1000 + seed) on L; an h arm
    hints the later masters with the routed runs, an f arm without h with the plan's runs, X100 records no hint."""
    table, planner = arm.split("/")
    tight = PF.PLANNERS[planner][0]
    clauses = BASE_CLAUSES[cell] if table == "TA" else 1000 + seed
    m0, u0 = (68 + seed, 2) if "f" in tight else (70 + seed, 3)
    h = "h" in tight

    def hint(routed, master):
        return None if not tight else routed if h else master
    p0 = rec(0, 5, m0, u0, START + 2, clauses, hint(START, START))
    p1 = rec(u0, 5 - u0, START + 4, 1, START + 3, clauses + 1, hint(START + 2, m0))
    p2 = rec(u0 + 1, 4 - u0, START + 3, 0, START + 3, None, hint(START + 3, START + 4))
    return [p0, p1, p2]


def prow(cell, arm, seed, f300=None, f3=None, path=None):
    """A new row: F300 VAL's unless given, F3 two less; its attempts the plans' new candidates; the reads its planner's
    (the u1 truth's data for a u1 planner, the estimate for f on the L table and for a public planner)."""
    table, planner = arm.split("/")
    tight, src = PF.PLANNERS[planner]
    f300 = VAL[arm] if f300 is None else f300
    f3 = f300 - 2 if f3 is None else f3
    path = path_of(cell, arm, seed) if path is None else path
    n = sum(x["used"] for x in path)
    attempts = list(range(10, 10 + n))
    r = dict(type="plan", cell=cell, arm=arm, table=table, planner=planner, seed=seed, runs=RUNS[cell], budget=5,
             start=START, start_ids=[0, 1], attempts=attempts, accepted=list(attempts), refused=[],
             refusal_hist={X.FOUND: 0}, before_final_read=f3, routed=f3, sol=list(range(f3)), valid=True,
             final_read=dict(status="UNKNOWN", legalized=0), kinds={"Z": n}, path=path, cost=W.cost(path), plan_s=7.,
             state_runs=f3, visible_n=900, f3=rung(X.BASE_DET, f3), f300={"1": rung(X.PRIMARY, f300)}, absent=4,
             absent_tried=0, truth_reads={"data": 5} if src == "u1" else {},
             est_reads={"est": 4} if "f" in tight and (src == "est" or table == "L") else {}, task_s=20., peak_mb=100)
    if table == "TA":
        r.update(lookups={"truth": 10, "fail": 2}, agree_pairs=7, agree_bad=0)
    return r


def stuck_row(cell, arm, seed, f300=None):
    """A row whose first plan made nothing: gen_om_t's one record (no clauses), the start's state, F3 the start's,
    F300 one more unless given."""
    tight = PF.PLANNERS[arm.split("/")[1]][0]
    path = [rec(0, 5, START, 0, START, None, START if tight else None)]
    return prow(cell, arm, seed, f300=START + 1 if f300 is None else f300, f3=START, path=path)


def sb_rows(v=None):
    """SB's rows (test_rl_tighten500.rows_of): SB's arms' F300 v(cell, arm, seed), test_rl_tighten500.VAL's unless
    given."""
    return TB.rows_of(v)


def sb_gate(sb=None, rx=None):
    return SB.gate(sb or sb_rows(), rx or TB.rx_rows(), TB.rz_rows(), TB.rz_gate(), TB.rw_frows(), TB.ceils(),
                   TB.rv_rows())


def ref_of(sb=None, rx=None, rz=None):
    return X.refs(TB.rv_rows(), TB.rw_frows(), rz or TB.rz_rows(), rx or TB.rx_rows(), sb or sb_rows())


def guard_row(ref, cell, arm, seed):
    """A guard row: SB's row (attempts, solution, plans, F3, F300 and the truth's reads)."""
    x, f3, f300 = X.old_row(ref, cell, arm, seed)
    r = prow(cell, arm, seed, f300=f300["routed"], f3=f3["routed"], path=copy.deepcopy(x["path"]))
    r["attempts"], r["accepted"], r["sol"] = list(x["attempts"]), list(x["attempts"]), list(x["sol"])
    r["f3"]["sol"], r["f300"]["1"]["sol"] = list(f3["sol"]), list(f300["sol"])
    r["truth_reads"] = dict(x["truth_reads"])
    return r


def rows_of(v=None, ref=None, stuck=()):
    """Every task's row: a guard row is SB's, a stuck task's (cell, arm, seed) stuck_row's, a new row's F300
    v(cell, arm, seed) (VAL's unless given)."""
    ref = ref or ref_of()
    out = []
    for t in X.tasks():
        _, c, a, s = t
        f300 = None if v is None else v(c, a, s)
        out.append(guard_row(ref, c, a, s) if t in X.GUARDS else stuck_row(c, a, s, f300) if (c, a, s) in stuck
                   else prow(c, a, s, f300))
    return out


def gate_of(v=None, sb=None, gate_sb=None, gate_rz=None, rx=None, rows=None):
    sb = sb or sb_rows()
    rx = rx or TB.rx_rows()
    rows = rows or rows_of(v, ref_of(sb, rx))
    return X.gate(rows, sb, gate_sb or sb_gate(sb, rx), rx, TB.rz_rows(), gate_rz or TB.rz_gate(), TB.rw_frows(),
                  TB.ceils(), TB.rv_rows())


def only(arm, v):
    """v(cell, arm, seed) with v(cell, seed) for arm and VAL's for the rest."""
    return lambda c, a, s: v(c, s) if a == arm else VAL[a]


def means_of(rows, sb=None, rx=None):
    return X.means(*X.draws(rows, sb or sb_rows(), rx or TB.rx_rows(), TB.rz_rows(), TB.rw_frows()), TB.ceils(),
                   stuck=X.stuck_of(rows))


# ---------------------------------------------------------------- driver
class Driver(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(X.CELLS, ("f1-n500-s9", "f5-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.RV500, ("f1-n500-s9", "f3-n500-s9", "f5-n500-s9"))
        self.assertEqual((X.HEAVY_CELL, X.MAX_HEAVY), ("f5-n500-s9", 2))
        self.assertEqual(X.ARMS, ("L/X100hfe", "L/X100fe", "L/X100hf", "TA/X100f"))
        self.assertEqual((X.PUBLIC, X.DECISION_ARM), (("L/X100hfe", "L/X100fe"), "L/X100hfe"))
        self.assertEqual(X.READ_ARMS, ("TA/X100", "TA/X100hf"))
        self.assertEqual((X.SEEDS, X.READ_SEEDS), ((1, 2), (3, 4)))
        self.assertEqual(X.SAME_FIRST, {"L/X100hfe": "L/X100fe", "TA/X100f": "TA/X100hf"})
        self.assertEqual(X.L_F, ("L/X100hfe", "L/X100fe", "L/X100hf"))
        self.assertEqual((X.GUARD_L, X.GUARD_TA), ("f1-n500-s9", "f3-n500-s9"))
        self.assertEqual(X.GUARDS, (("plan", F3, "TA/X100hf", 1), ("plan", F1, "L/X100h", 1)))
        self.assertEqual((X.FINISH_SEED, X.BASE_DET, X.PRIMARY), (1, 3, 300))
        self.assertEqual((X.ARM_WORKERS, X.LIMIT_S, X.TH), (5, 24 * 3600, .01))
        self.assertEqual(X.SKIP, ("master_s", "build_s"))
        self.assertEqual(X.EXTRA, (("plan", F3, "L/X100hf", 3),))
        self.assertEqual((X.E_ARMS, X.MADE), (("L/X100hf", "L/X100hfe"), ("L/X100hf@m", "L/X100hfe@m")))
        self.assertEqual(X.DIFFS, {"Db": ("L/X100hfe", "Best7"), "E": ("L/X100hf@m", "L/X100hfe@m")})
        self.assertEqual(X.READ_DIFFS, {
            "E12": ("L/X100hf", "L/X100hfe"), "Db_fe": ("L/X100fe", "Best7"), "Dl": ("L/X100hfe", "L/X100"),
            "Dfe": ("L/X100fe", "L/X100"), "Du": ("L/X100hf@m", "L/X100"), "Dhe": ("L/X100hfe", "L/X100fe"),
            "Dfe_h": ("L/X100hfe", "L/X100h"), "Df_L": ("L/X100hf@m", "L/X100h"), "Rp": ("OC", "L/X100hfe"),
            "Rr7": ("OC", "Best7"), "Rr9": ("OC", "Best9"), "Best9-Best7": ("Best9", "Best7"),
            "I_hf": ("TA/X100hf", "L/X100hf@m"), "Df_TA": ("TA/X100f", "TA/X100"),
            "Dh_TA_f": ("TA/X100hf", "TA/X100f"), "S_f": ("OC", "TA/X100f"), "S0@4": ("OC", "TA/X100@4"),
            "S_hf@4": ("OC", "TA/X100hf@4"), "Dt@4": ("TA/X100hf@4", "TA/X100@4")})
        self.assertEqual(X.FOUR, ("TA/X100@4", "TA/X100hf@4"))
        self.assertEqual(X.COLS, SB.COLS + X.ARMS + ("Best9", "L/X100hf@m", "L/X100hfe@m", "TA/X100@4", "TA/X100hf@4"))
        self.assertEqual((X.FOUND, X.STATUSES), ("U1_ABSENT_OR_DUP", ("OPTIMAL", "FEASIBLE", "UNKNOWN")))
        self.assertEqual((X.SB_OUT, X.SB_FILES), (ROOT / "build/sb-tighten500",
                                                  ("rows.json", "gate.json", "run.json", "inputs.json")))
        self.assertEqual((X.RV_OUT, X.RW_OUT, X.RX_OUT, X.RZ_OUT, X.SA_OUT),
                         (SB.RV_OUT, SB.RW_OUT, SB.RX_OUT, SB.RZ_OUT, SB.SA_OUT))
        self.assertEqual((X.ENVS, X.Q_DIRS, X.SB_ARMS), (N.ENVS, N.Q_DIRS, SB.ARMS))

    def test_the_prototype_is_its_rows_and_first_masters(self):
        for routed, d in X.PROTO.values():
            self.assertIsInstance(routed, int)
            self.assertRegex(d, r"^[0-9a-f]{16}$")
        self.assertEqual(list(X.PROTO.items()), [(("plan", F1, "L/X100hfe", 1), (350, "72c4b4ab6fa9224a")),
                                                 (("plan", F5, "L/X100hfe", 1), (314, "1a7fe1b171e9092c")),
                                                 (("plan", F3, "L/X100hf", 1), (330, "ce38580fc31f34c5"))])
        self.assertEqual(X.PROTO_FIRST, {
            ("plan", F1, "L/X100fe", 1): (350, 111), ("plan", F3, "L/X100fe", 1): (355, 132),
            ("plan", F5, "L/X100fe", 1): (324, 130), ("plan", F1, "L/X100fe", 2): (344, 112),
            ("plan", F3, "L/X100fe", 2): (354, 136), ("plan", F5, "L/X100fe", 2): (321, 118),
            ("plan", F1, "L/X100hf", 1): (352, 118), ("plan", F3, "L/X100hf", 1): (330, 0),
            ("plan", F5, "L/X100hf", 1): (318, 135), ("plan", F1, "L/X100hf", 2): (352, 110),
            ("plan", F3, "L/X100hf", 2): (357, 144), ("plan", F5, "L/X100hf", 2): (313, 122),
            ("plan", F3, "L/X100hf", 3): (359, 124)})
        # EXTRA is the seed after the prototype's stuck row: its first plan made nothing and its F300 is the start's
        stuck = [k for k, (_m, used) in X.PROTO_FIRST.items() if used == 0]
        self.assertEqual(stuck, [("plan", F3, "L/X100hf", 1)])
        self.assertEqual(X.PROTO[stuck[0]][0], 330)
        self.assertEqual(X.EXTRA, (stuck[0][:3] + (max(X.SEEDS) + 1,),))
        self.assertIn(X.EXTRA[0], X.PROTO_FIRST)

    def test_every_arm_is_a_planner_of_gen_pfill_and_the_public_ones_read_no_truth(self):
        self.assertTrue({a.split("/")[1] for a in X.ARMS + X.READ_ARMS} <= set(PF.PLANNERS))
        self.assertEqual({a.split("/")[1] for a in X.PUBLIC}, {p for p in PF.PUBLIC if "f" in PF.PLANNERS[p][0]})
        self.assertTrue(all(a.startswith("L/") for a in X.PUBLIC))
        self.assertTrue(all(PF.PLANNERS[a.split("/")[1]][1] == "u1" for a in X.ARMS if a not in X.PUBLIC))
        self.assertIn(X.DECISION_ARM, X.PUBLIC)
        keys = set(X.PROTO) | set(X.PROTO_FIRST)
        self.assertTrue(keys <= set(X.tasks()))
        self.assertTrue(all(X.is_new(k) for k in keys))
        self.assertTrue(all(X.is_new(t) for t in X.EXTRA))
        self.assertTrue(all(t[2] in X.E_ARMS for t in X.EXTRA))

    def test_a_new_row_is_an_arm_at_seeds_1_and_2_a_reading_at_3_and_4_or_extra(self):
        self.assertTrue(all(X.is_new(("plan", c, a, s)) for a in X.ARMS for s in (1, 2) for c in CELLS))
        self.assertTrue(all(X.is_new(("plan", c, a, s)) for a in X.READ_ARMS for s in (3, 4) for c in CELLS))
        self.assertTrue(X.is_new(("plan", F3, "L/X100hf", 3)))
        for a, s in (("L/X100hfe", 3), ("TA/X100f", 4), ("TA/X100", 1), ("TA/X100", 2), ("TA/X100hf", 1),
                     ("TA/X100hf", 2), ("TA/X100hf", 5), ("L/X100h", 1), ("L/X100", 1), ("TA/X100hfp", 1),
                     ("L/X100hf", 4)):
            self.assertFalse(X.is_new(("plan", F3, a, s)))
        for c in (F1, F5):
            self.assertFalse(X.is_new(("plan", c, "L/X100hf", 3)))

    def test_tasks_put_the_guards_then_the_prototypes_then_the_heavy_cell(self):
        ts = X.tasks()
        self.assertEqual((len(ts), len(set(ts))), (39, 39))
        self.assertEqual(ts[:2], list(X.GUARDS))
        p = [t for t in X.PROTO if t not in X.GUARDS]
        self.assertEqual(ts[2:2 + len(p)], p)
        new = {("plan", c, a, s) for a in X.ARMS for s in X.SEEDS for c in CELLS}
        new |= {("plan", c, a, s) for a in X.READ_ARMS for s in X.READ_SEEDS for c in CELLS}
        new |= set(X.EXTRA)
        self.assertEqual(len(new), 37)
        self.assertEqual(set(ts), new | set(X.GUARDS))
        rest = [("plan", c, a, s) for a in X.ARMS for s in X.SEEDS for c in X.CELLS] + list(X.EXTRA)
        rest += [("plan", c, a, s) for a in X.READ_ARMS for s in X.READ_SEEDS for c in X.CELLS]
        order = [t for t in rest if t[1] == F5] + [t for t in rest if t[1] != F5]
        self.assertEqual(ts[2 + len(p):], [t for t in order if t not in X.PROTO])
        self.assertEqual(X.tasks(cells=(F1,), proto={})[:1], [X.GUARDS[1]])
        proto = {("plan", F3, "L/X100hf", 2): (1, "0")}
        self.assertEqual(X.tasks(proto=proto)[2], ("plan", F3, "L/X100hf", 2))
        self.assertEqual(len(X.tasks(proto=proto)), 39)
        self.assertNotIn(X.EXTRA[0], X.tasks(cells=(F1, F5)))

    def test_a_rows_key_is_its_tasks(self):
        self.assertEqual(X.key(prow(F3, "L/X100hf", 2)), ("plan", F3, "L/X100hf", 2))
        self.assertEqual(X.key(("plan", F3, "L/X100hf", 2)), ("plan", F3, "L/X100hf", 2))

    @frozen.needs("m0b")
    def test_pins_hold_sbs_pins_and_outputs_and_the_code(self):
        names = [X.rel(p) for p in X.pin_paths()]
        for p in SB.pin_paths():
            self.assertIn(X.rel(p), names)
        for n in X.SB_FILES:
            self.assertIn(f"build/sb-tighten500/{n}", names)
        for n in ("scripts/rl_fill500.py", "rl/gen_pfill.py", "scripts/rl_tighten500.py", "rl/gen_ptight.py",
                  "build/rx-info500/rows.json", "build/rz-noise500/gate.json"):
            self.assertIn(n, names)
        self.assertEqual(len(names), len(set(names)))

    def test_preserve_holds_sbs_and_the_earlier_rounds_outputs(self):
        self.assertTrue(set(SB.PRESERVE) < set(X.PRESERVE))
        self.assertIn(ROOT / "build/sb-tighten500", X.PRESERVE)
        self.assertNotIn(ROOT / "build/sc-fill500", X.PRESERVE)
        self.assertNotIn(ROOT / "build/as1", X.PRESERVE)

    def test_the_digest_is_sbs(self):
        self.assertEqual(X.digest([3, 1, 2]), SB.digest([3, 1, 2]))


class Heavy(unittest.TestCase):
    def test_a_heavy_task_waits_while_two_are_in_flight(self):
        q = [("plan", F5, "L/X100fe", 2), ("plan", F1, "L/X100fe", 2), ("plan", F3, "L/X100fe", 2)]
        two = {1: ("plan", F5, "L/X100hfe", 1), 2: ("plan", F5, "L/X100hf", 1)}
        self.assertEqual(X.next_task(q, two), ("plan", F1, "L/X100fe", 2))
        self.assertEqual(X.next_task(q, two), ("plan", F3, "L/X100fe", 2))
        self.assertIsNone(X.next_task(q, two))
        self.assertEqual(q, [("plan", F5, "L/X100fe", 2)])
        self.assertEqual(X.next_task(q, {1: two[1]}), ("plan", F5, "L/X100fe", 2))

    def test_every_task_on_the_heavy_cell_is_heavy(self):
        self.assertEqual({t for t in X.tasks() if X.heavy(t)}, {t for t in X.tasks() if t[1] == F5})
        self.assertEqual(sum(X.heavy(t) for t in X.tasks()), 12)


# ---------------------------------------------------------------- worker
class Worker(unittest.TestCase):
    def setUp(self):
        self.envs, self.plans, self.reads, self.tables, self.truths, self.seed = [], [], [], [], [], [1]
        old_envs, old_q = dict(X.ENVS), dict(X.Q_DIRS)
        self.addCleanup(lambda: (X.ENVS.clear(), X.ENVS.update(old_envs), X.Q_DIRS.clear(), X.Q_DIRS.update(old_q)))

        def make(cell):
            e = TB.FakeEnv(cell)
            self.envs.append(e)
            return e
        X.ENVS["fake"] = make
        X.Q_DIRS["fake"] = Path("qdir")

        @contextlib.contextmanager
        def seeded(seed):
            self.seed.append(seed)
            try:
                yield
            finally:
                self.seed.append(1)

        class Truth:                                            # gen_ptight.Truth (the u1 data): u1 planners only
            def __init__(me, env):
                me.env, me.n = env, Counter(data=3)
                self.truths.append(me)

        class Table:                                            # table TA (gen_oracle.Truth with NoLearned)
            def __init__(me, env, nl):
                self.tables.append((env.cell, nl))
                env.work["table"] += 1
                me.n = Counter(truth=4)

        def absent(env):                                        # gen_oracle.absent: not the plan's work
            env.work["absent"] += 1
            return [7, 8, 9]

        def fake_plan(env, meta, qtab, planner, drop=(), truth=None):
            self.plans.append((meta, qtab, planner, list(drop), truth, self.seed[-1]))
            env.work["plan"] += 1
            est = Counter(est=6) if "f" in PF.PLANNERS[planner][0] else Counter()
            return TB.St((5, 6, 7), (0, 1, 5, 6)), [rec(0, 5, 9, 2, 4), rec(2, 3, 8, 0, 4)], est

        def fake_finish(env, st, seed):
            env.seen.append(("z", env.final_det, seed))
            extra = int(env.final_det) // 10 + seed
            fin = TB.St(st.attempted, st.sol + tuple(200 + i for i in range(extra)))
            return fin, dict(status="FEASIBLE", routed=len(fin.sol), bound=None, wall=env.final_det, legalized=0,
                             total_s=env.final_det + 2)

        def read_q(path, digest):
            self.reads.append((path, digest))
            return "LTAB"
        for name, new in (("W", types.SimpleNamespace(cost=W.cost, Truth=types.SimpleNamespace(of_env=Truth))),
                          ("PF", types.SimpleNamespace(PLANNERS=PF.PLANNERS, plan_run=fake_plan)),
                          ("O", types.SimpleNamespace(Truth=Table, absent=absent,
                                                      truth_agrees=lambda env, st, q: (11, 0))),
                          ("E", types.SimpleNamespace(D=types.SimpleNamespace(
                              N3=types.SimpleNamespace(Meta=lambda dc: "meta")))),
                          ("P", types.SimpleNamespace(NoLearned=lambda: "NL")),
                          ("Z", types.SimpleNamespace(seeded=seeded, finish=fake_finish)),
                          ("T", types.SimpleNamespace(read_q=read_q)),
                          ("V", types.SimpleNamespace(kind_name=lambda bits: f"k{bits % 2}"))):
            p = mock.patch.object(X, name, new)
            p.start()
            self.addCleanup(p.stop)

    def test_a_public_l_row_reads_rvs_q_table_and_plans_with_its_seed_and_no_truth(self):
        for planner in ("X100hfe", "X100fe"):
            self.plans.clear()
            self.reads.clear()
            r = X._body(("plan", "c", f"L/{planner}", 2), {"sha256": "abc"}, source="fake")
            self.assertEqual(self.reads, [(Path("qdir") / "q" / "c.npz", "abc")])
            self.assertEqual(self.plans, [("meta", "LTAB", planner, [], None, 2)])
            self.assertEqual((r["truth_reads"], r["est_reads"]), ({}, {"est": 6}))
        self.assertEqual((self.tables, self.truths), ([], []))
        e = self.envs[-1]
        self.assertEqual(e.seen, [("env", 3.), ("z", 300., 1)])
        self.assertEqual(e.final_det, 3.)
        self.assertEqual((r["type"], r["arm"], r["table"], r["planner"], r["seed"]), ("plan", "L/X100fe", "L", "X100fe", 2))
        self.assertEqual((r["f3"]["routed"], r["f3"]["status"], r["f3"]["det"]), (5, "FEASIBLE", 3))
        self.assertEqual((r["f3"]["sol"], r["routed"]), (r["sol"], 5))
        self.assertEqual(sorted(r["f300"]), ["1"])
        self.assertEqual((r["f300"]["1"]["routed"], r["f300"]["1"]["det"]), (4 + 31, 300))
        self.assertEqual((r["state_runs"], r["visible_n"], r["absent"], r["absent_tried"]), (4, 4, 3, 1))
        self.assertEqual(r["kinds"], {"k1": 2, "k0": 1})
        self.assertEqual(r["cost"], W.cost(r["path"]))
        self.assertNotIn("lookups", r)
        self.assertEqual(self.seed, [1, 2, 1, 2, 1])
        self.assertEqual(r["work"], {"plan": 1})                     # the plan's and F3's, not absent()'s

    def test_the_l_control_reads_the_u1_truth_and_keeps_every_slot(self):
        r = X._body(("plan", "c", "L/X100hf", 1), {"sha256": "abc"}, source="fake")
        (meta, qtab, planner, drop, truth, seed), = self.plans
        self.assertEqual((qtab, planner, drop, seed), ("LTAB", "X100hf", [], 1))
        self.assertIs(truth, self.truths[0])
        self.assertIs(truth.env, self.envs[0])
        self.assertEqual((r["truth_reads"], r["est_reads"], self.tables), ({"data": 3}, {"est": 6}, []))

    def test_a_ta_row_plans_on_its_table_without_the_absent_slots(self):
        r = X._body(("plan", "c", "TA/X100f", 1), {"sha256": "abc"}, source="fake")
        self.assertEqual(self.reads, [])
        self.assertEqual(self.tables, [("c", "NL")])
        (meta, qtab, planner, drop, truth, seed), = self.plans
        self.assertEqual((planner, drop, seed), ("X100f", [7, 8, 9], 1))
        self.assertIs(truth.env, self.envs[0])
        self.assertEqual((r["lookups"], r["agree_pairs"], r["agree_bad"]), ({"truth": 4}, 11, 0))
        self.assertEqual(r["truth_reads"], {"data": 3})
        self.assertEqual(r["work"], {"plan": 1})                     # not the table's or absent()'s
        for planner, seed in (("X100", 3), ("X100hf", 4)):
            self.plans.clear()
            r = X._body(("plan", "c", f"TA/{planner}", seed), {"sha256": "abc"}, source="fake")
            (_m, _q, got, drop, truth, s), = self.plans
            self.assertEqual((got, drop, s), (planner, [7, 8, 9], seed))
            self.assertEqual(truth is None, planner == "X100")
            self.assertEqual(r["est_reads"], {} if planner == "X100" else {"est": 6})

    def test_an_unknown_table_or_finish_stops(self):
        with self.assertRaisesRegex(RuntimeError, "no table"):
            X._body(("plan", "c", "Q/X100fe", 1), {"sha256": "abc"}, source="fake")
        X.ENVS["fake"] = lambda cell: TB.FakeEnv(cell, start_det=10.)
        with self.assertRaisesRegex(RuntimeError, "not det 3"):
            X._body(("plan", "c", "L/X100hfe", 1), {"sha256": "abc"}, source="fake")

    def test_plan_s_is_the_plans_seconds(self):
        fast = X.PF.plan_run

        def slow(*a, **kw):
            time.sleep(.05)
            return fast(*a, **kw)
        X.PF.plan_run = slow
        r = X._body(("plan", "c", "L/X100hfe", 1), {"sha256": "abc"}, source="fake")
        self.assertGreaterEqual(r["plan_s"], .05)
        self.assertLessEqual(r["plan_s"], r["task_s"])

    def test_the_final_det_is_the_tasks(self):
        r = X._body(("plan", "c", "L/X100hfe", 1), {"sha256": "abc"}, source="fake", final=100)
        self.assertEqual(self.envs[0].seen, [("env", 3.), ("z", 100., 1)])
        self.assertEqual(r["f300"]["1"]["det"], 100)

    def test_the_wrapper_turns_a_worker_exit_into_an_error(self):
        def leave(*a):
            raise SystemExit(3)
        with mock.patch.object(X, "_body", leave):
            with self.assertRaisesRegex(RuntimeError, "worker exit"):
                X._task(("plan", "c", "L/X100hfe", 1), {"sha256": "abc"}, "fake")


# ---------------------------------------------------------------- guards
class Guards(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()

    def check(self, r, **kw):
        kw.setdefault("proto", {})
        kw.setdefault("proto_first", {})
        return X.check_plan(r, self.ref, **kw)

    def bad(self, r, pattern, **kw):
        with self.assertRaisesRegex(RuntimeError, pattern):
            self.check(r, **kw)

    def test_a_good_row_passes_and_counts(self):
        n = self.check(prow(F1, "L/X100hfe", 2))
        self.assertEqual((n["mechanical"], n["start"], n["capped_plans"], n["second_stage"], n["finishes"], n["hints"]),
                         (1, 1, 3, 2, 2, 3))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"]), (0, 1, 0))
        n = self.check(prow(F1, "L/X100hf", 1))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"]), (1, 1, 0))
        n = self.check(prow(F5, "TA/X100f", 2))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"], n["truth_pairs"]), (1, 0, 1, 7))
        n = self.check(prow(F3, "TA/X100", 3))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"]), (0, 0, 1))
        n = self.check(prow(F3, "TA/X100hf", 4))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"]), (1, 0, 1))

    def test_a_row_of_no_task_stops(self):
        for c, a, s in ((F1, "TA/X100", 1), (F1, "TA/X100", 2), (F1, "TA/X100hf", 2), (F1, "TA/X100hf", 1),
                        (F3, "L/X100h", 1), (F1, "L/X100h", 2), (F1, "L/X100hfe", 3), (F1, "TA/X100f", 4),
                        (F1, "TA/X100", 5), (F1, "L/X100hf", 3), (F3, "L/X100hfe", 3), (F3, "L/X100hf", 4)):
            self.bad(prow(c, a, s), "no task")
        for k, v in (("planner", "X100hf"), ("table", "TA"), ("type", "finish")):
            r = prow(F1, "L/X100hfe", 1)
            r[k] = v
            self.bad(r, "no task")

    def test_a_first_plan_that_made_nothing_ends_the_row_at_the_start(self):
        for c, a, s in ((F3, "L/X100hf", 1), (F3, "L/X100hf", 3), (F1, "L/X100hfe", 2), (F5, "TA/X100", 3)):
            n = self.check(stuck_row(c, a, s))
            self.assertEqual((n["stuck"], n["hints"], n["capped_plans"], n["second_stage"]), (1, 1, 1, 0))
        self.assertNotIn("stuck", self.check(prow(F3, "L/X100hf", 1)))
        r = stuck_row(F3, "L/X100hf", 1)
        r["path"].append(rec(0, 5, START, 0, START, None, START))
        r["cost"] = W.cost(r["path"])
        self.bad(r, "made nothing but")
        r = stuck_row(F3, "L/X100hf", 1)
        r["attempts"] = r["accepted"] = [10]
        self.bad(r, "made nothing but")
        r = stuck_row(F3, "L/X100hf", 1)
        r["start"] = START - 1                                          # the hint follows the start: state > start
        r["path"][0]["hint_n"] = START - 1
        self.bad(r, "made nothing but")

    def test_an_illegal_or_over_budget_row_stops(self):
        for hurt in (lambda r: r.update(valid=False), lambda r: r["final_read"].update(legalized=1),
                     lambda r: r.update(attempts=list(range(10, 16))), lambda r: r.update(attempts=[10, 10, 11])):
            r = prow(F1, "L/X100hfe", 2)
            hurt(r)
            self.bad(r, "illegal or over-budget")

    def test_another_start_or_refusal_stops(self):
        r = prow(F1, "L/X100fe", 2)
        r["start_ids"] = [0, 2]
        self.bad(r, "start")
        r = prow(F1, "L/X100hf", 2)
        r["refusal_hist"] = {X.FOUND: 0, "OTHER": 1}
        self.bad(r, "refusal")

    def test_a_capped_plan_over_the_budget_left_or_a_second_stage_below_its_first_stops(self):
        r = prow(F1, "L/X100hfe", 2)
        r["path"][1]["used"] = 4
        self.bad(r, "budget left")
        r = prow(F1, "L/X100hfe", 2)
        r["path"][0]["runs1"] = r["path"][0]["master"] + 1
        self.bad(r, "second stage")
        r = prow(F1, "L/X100hfe", 2)
        r["path"][0].update(status2=None, used2=None, runs1=r["path"][0]["master"] + 1)
        r["cost"] = W.cost(r["path"])
        self.check(r)                                                    # no second stage: nothing to compare
        r = prow(F1, "L/X100hfe", 1, path=[rec(0, 5, 69, 2, 42, 1001, START), rec(2, 3, 44, 3, 43, 1002, 42)])
        n = self.check(r)                         # a plan may use all the budget left (the prototype's f5 seed 1)
        self.assertEqual((n["capped_plans"], len(r["attempts"]), r["budget"]), (2, 5, 5))

    def test_a_guard_of_an_unknown_planner_is_no_task(self):
        r = prow(F1, "L/X100hfe", 1)
        r.update(arm="L/X100zz", planner="X100zz")
        self.bad(r, "no task", guards=(("plan", F1, "L/X100zz", 1),))

    def test_a_cost_that_is_not_the_calls_stops(self):
        r = prow(F1, "TA/X100f", 2)
        r["cost"] += 30.
        self.bad(r, "cost")

    def test_a_missing_illegal_or_low_finish_or_another_own_finish_stops(self):
        for hurt, pattern in ((lambda r: r["f3"].update(sol=r["sol"][:-1]), "own finish"),
                              (lambda r: r["f3"].update(routed=r["routed"] + 1), "own finish"),
                              (lambda r: r["f300"].update({"2": r["f300"]["1"]}), "finish seed"),
                              (lambda r: r["f300"].update({"2": r["f300"].pop("1")}), "finish seed"),
                              (lambda r: r["f300"]["1"].update(legalized=1), "illegal F300"),
                              (lambda r: r["f3"].update(status="MODEL_INVALID"), "illegal F3"),
                              (lambda r: r.update(state_runs=r["f300"]["1"]["routed"] + 1), "fewer runs")):
            r = prow(F3, "L/X100hf", 2)
            hurt(r)
            self.bad(r, pattern)

    def test_a_rows_hints_are_its_planners(self):
        for a in ("L/X100hfe", "L/X100hf"):                         # h: the start, then each plan's solution
            r = prow(F5, a, 2)
            r["path"][1]["hint_n"] = r["path"][0]["master"]
            self.bad(r, "hint")
        for a in ("L/X100fe", "TA/X100f"):                          # f alone: the start, then each plan's runs
            r = prow(F5, a, 2)
            r["path"][1]["hint_n"] = r["path"][0]["routed"]
            self.bad(r, "hint")
        r = prow(F5, "TA/X100", 3)                                  # gen_om_x records none
        r["path"][0]["hint_n"] = START
        self.bad(r, "hint")
        for a, s in (("L/X100hfe", 1), ("TA/X100f", 1), ("TA/X100hf", 4), ("L/X100fe", 2)):
            r = prow(F5, a, s)
            r["path"][0]["hint_n"] += 1
            self.bad(r, "hint")
            r = prow(F5, a, s)
            del r["path"][2]["hint_n"]
            self.bad(r, "hint")

    def test_the_reads_are_the_planners(self):
        for a, s, truth, est in (("L/X100hfe", 1, {"data": 1}, {"est": 4}),     # a public arm reads no truth
                                 ("L/X100hfe", 1, {}, {}),                       # f reads its estimate
                                 ("L/X100fe", 2, {}, {"est": 0}),
                                 ("L/X100fe", 2, {"data": 0}, {"est": 4}),       # a truth handed to it and not read
                                 ("L/X100hf", 1, {"data": 5}, {}),               # L keeps the slots no u1 candidate has
                                 ("L/X100hf", 1, {}, {"est": 4}),
                                 ("TA/X100f", 2, {"data": 5}, {"est": 1}),       # TA drops them
                                 ("TA/X100f", 2, {}, {}),
                                 ("TA/X100hf", 3, {"data": 5, "fails": 1}, {}),  # p's reads
                                 ("TA/X100", 4, {"data": 1}, {}), ("TA/X100", 4, {}, {"est": 1}),
                                 ("L/X100hfe", 2, {}, {"est": 4, "other": 1})):
            r = prow(F1, a, s)
            r["truth_reads"], r["est_reads"] = truth, est
            self.bad(r, "reads")

    def test_a_ta_row_tries_no_absent_slot_and_agrees_with_the_truth(self):
        for hurt, pattern in ((lambda r: r.update(absent_tried=1), "no u1 candidate"),
                              (lambda r: r.update(refused=[3]), "no u1 candidate"),
                              (lambda r: r.update(agree_bad=1), "disagrees"),
                              (lambda r: r.update(agree_pairs=0), "disagrees"),
                              (lambda r: r["lookups"].update(truth=0), "disagrees"),
                              (lambda r: r["lookups"].update(learned=2), "disagrees")):
            r = prow(F5, "TA/X100f", 1)
            hurt(r)
            self.bad(r, pattern)

    def test_an_l_row_has_no_lookups(self):
        for a in ("L/X100hfe", "L/X100hf"):
            r = prow(F5, a, 1)
            r["lookups"] = {"truth": 1}
            self.bad(r, "L row")

    def test_the_guard_rows_must_be_sbs_rows(self):
        for g in X.GUARDS:
            self.assertEqual(self.check(guard_row(self.ref, *g[1:]))["guards"], 1)
        for g in X.GUARDS:
            for hurt, pattern in ((lambda r: r.update(attempts=r["attempts"][::-1]), "round's row"),
                                  (lambda r: r.update(sol=r["sol"][:-1], routed=r["routed"] - 1,
                                                      state_runs=r["state_runs"] - 1,
                                                      f3=dict(r["f3"], sol=r["sol"][:-1], routed=r["routed"] - 1)),
                                   "round's row"),
                                  (lambda r: r.update(routed=r["routed"] - 1, state_runs=r["state_runs"] - 1,
                                                      f3=dict(r["f3"], routed=r["routed"] - 1)), "round's row"),
                                  (lambda r: r["path"][1].update(master=r["path"][1]["master"] + 1), "plans"),
                                  (lambda r: r["path"][0].update(fill_rows=1), "plans"),
                                  (lambda r: r["path"].pop(), "plans"),
                                  (lambda r: r["f300"]["1"].update(routed=r["f300"]["1"]["routed"] + 1), "F300"),
                                  (lambda r: r["f300"]["1"].update(sol=r["f300"]["1"]["sol"][::-1]), "F300")):
                r = guard_row(self.ref, *g[1:])
                hurt(r)
                if len(r["path"]) < 3:
                    r["cost"] = W.cost(r["path"])
                self.bad(r, pattern)
        r = guard_row(self.ref, *X.GUARDS[0][1:])
        r["truth_reads"] = {"data": 6}
        self.bad(r, "truth reads")
        r = guard_row(self.ref, *X.GUARDS[1][1:])
        r["truth_reads"] = {"data": 6}                                   # X100h reads no truth at all
        self.bad(r, "reads are not")
        for g in X.GUARDS:
            r = guard_row(self.ref, *g[1:])
            for x in r["path"]:
                x["master_s"], x["build_s"] = 999., 999.                 # the seconds are not the plan
            self.check(r)

    def test_the_earlier_rows_are_sbs_after_rvs_rzs_and_rxs(self):
        x, f3, f300 = X.old_row(self.ref, F3, "TA/X100hf", 1)
        self.assertIs(x, self.ref["sb"][(F3, "TA/X100hf", 1)])
        self.assertEqual((f3, f300), (x["f3"], x["f300"]["1"]))
        self.assertIs(X.old_row(self.ref, F1, "L/X100h", 2)[0], self.ref["sb"][(F1, "L/X100h", 2)])
        self.assertIs(X.old_row(self.ref, F1, "L/X100", 1)[0], self.ref["rv"][(F1, "L/X100")])
        self.assertIs(X.old_row(self.ref, F5, "L/X100", 2)[0], self.ref["rz"][(F5, "L/X100", 2)])
        self.assertIs(X.old_row(self.ref, F3, "TA/X100", 1)[0], self.ref["rx"][(F3, "TA/X100")])
        self.assertIs(X.old_row(self.ref, F3, "TA/X100", 2)[0], self.ref["sb"][(F3, "TA/X100", 2)])
        for c, a, s in ((F1, "L/X100hfe", 1), (F1, "TA/X100", 3), (F1, "TA/X100f", 1), (F1, "L/X100", 3)):
            self.assertIsNone(X.old_row(self.ref, c, a, s))

    def test_a_guard_with_no_earlier_row_stops(self):
        r = guard_row(self.ref, F3, "TA/X100hf", 1)
        del self.ref["sb"][(F3, "TA/X100hf", 1)]
        self.bad(r, "no earlier row")

    def test_the_prototypes_finish_and_first_master_must_be_reproduced(self):
        k = ("plan", F5, "L/X100hfe", 1)
        r = prow(F5, "L/X100hfe", 1)
        n = self.check(r, proto={k: (64, X.digest(range(64)))}, proto_first={k: (69, 2)})
        self.assertEqual((n["prototype"], n["prototype_first"]), (1, 1))
        self.bad(r, "prototype's F300", proto={k: (65, X.digest(range(64)))})
        self.bad(r, "prototype's F300", proto={k: (64, X.digest(range(63)))})
        self.bad(r, "prototype's first master", proto_first={k: (69, 3)})
        self.bad(r, "prototype's first master", proto_first={k: (70, 2)})

    def test_the_module_prototype_is_the_default(self):
        k = ("plan", F1, "L/X100fe", 1)
        self.assertIn(k, X.PROTO_FIRST)
        with self.assertRaisesRegex(RuntimeError, "prototype"):
            X.check_plan(prow(F1, "L/X100fe", 1), self.ref)


class Across(unittest.TestCase):
    def setUp(self):
        self.ref = ref_of()
        self.rows = rows_of(ref=self.ref)

    def row(self, rows, c, a, s):
        return next(r for r in rows if X.key(r) == ("plan", c, a, s))

    def test_good_rows_pass_and_count(self):
        self.assertEqual(X.check_across(self.rows, self.ref), {"same_first": 12, "clauses": 37})
        n = X.check_rows(self.rows, self.ref, proto={}, proto_first={})
        self.assertEqual((n["rows"], n["guards"], n["L_rows"], n["TA_rows"]), (39, 2, 20, 19))
        self.assertEqual((n["same_first"], n["clauses"], n["finishes"], n["hints"]), (12, 37, 78, 117))
        self.assertEqual((n["truth_reads"], n["est_reads"], n["ta"]), (20, 19, 19))
        self.assertNotIn("stuck", n)
        self.assertNotIn("no_clauses", n)

    def test_a_first_plan_that_made_nothing_has_no_clauses_to_check(self):
        rows = rows_of(ref=self.ref, stuck={(F3, "L/X100hf", 1), (F5, "TA/X100hf", 4)})
        self.assertEqual(X.check_across(rows, self.ref), {"same_first": 12, "clauses": 35, "no_clauses": 2})
        n = X.check_rows(rows, self.ref, proto={}, proto_first={})
        self.assertEqual((n["stuck"], n["no_clauses"], n["clauses"], n["hints"]), (2, 2, 35, 113))
        for c, a, s in ((F3, "L/X100hf", 1), (F5, "TA/X100hf", 4)):
            for clauses in (12345, None):
                rows = rows_of(ref=self.ref, stuck={(c, a, s)})
                x = self.row(rows, c, a, s)["path"][0]
                if clauses is None:                                       # made something and recorded none
                    x["used"] = 1
                else:                                                     # made nothing, recorded others
                    x["clauses"] = clauses
                with self.assertRaisesRegex(RuntimeError, "clauses"):
                    X.check_across(rows, self.ref)

    def test_an_arms_first_plan_must_be_its_twins(self):
        for c, a, s in ((F1, "L/X100hfe", 1), (F3, "L/X100fe", 2), (F5, "TA/X100f", 1), (F3, "TA/X100hf", 1)):
            rows = copy.deepcopy(self.rows)
            self.row(rows, c, a, s)["path"][0]["used"] += 1               # (F3, TA/X100hf, 1) is the guard row
            with self.assertRaisesRegex(RuntimeError, "first plan"):
                X.check_across(rows, self.ref)
        sb = sb_rows()
        next(r for r in sb if (r["cell"], r["arm"], r["seed"]) == (F5, "TA/X100hf", 2))["path"][0]["used"] += 1
        ref = ref_of(sb)
        with self.assertRaisesRegex(RuntimeError, "TA/X100f's first plan is not TA/X100hf's at seed 2 on f5"):
            X.check_across(rows_of(ref=ref), ref)
        rows = copy.deepcopy(self.rows)
        self.row(rows, F1, "L/X100hfe", 2)["path"][0]["master_s"] = 999.  # the seconds are not the plan
        self.row(rows, F1, "L/X100hfe", 2)["path"][0]["build_s"] = 999.
        X.check_across(rows, self.ref)

    def test_the_first_clauses_are_their_tables_x100s(self):
        for hurt in ((F5, "L/X100hf", 2), (F3, "TA/X100hf", 3), (F1, "TA/X100", 4), (F3, "L/X100hf", 3),
                     (F1, "L/X100hfe", 1, "L/X100fe"), (F3, "TA/X100f", 1, "TA/X100hf")):
            rows = copy.deepcopy(self.rows)
            for a in hurt[1:2] + hurt[3:]:                               # an arm and its twin: the twins agree
                self.row(rows, hurt[0], a, hurt[2])["path"][0]["clauses"] += 1
            with self.assertRaisesRegex(RuntimeError, "clauses"):
                X.check_across(rows, self.ref)
        rz = TB.rz_rows()
        next(r for r in rz if r["type"] == "plan" and (r["cell"], r["arm"], r["seed"]) == (F5, "L/X100", 2)
             )["path"][0]["clauses"] += 1
        ref = ref_of(rz=rz)
        with self.assertRaisesRegex(RuntimeError, "L/X100hfe's first master's clauses are not its table's X100's at "
                                                  "seed 2 on f5"):
            X.check_across(rows_of(ref=ref), ref)
        rz = TB.rz_rows()
        next(r for r in rz if r["type"] == "plan" and (r["cell"], r["arm"], r["seed"]) == (F3, "L/X100", 3)
             )["path"][0]["clauses"] += 1
        ref = ref_of(rz=rz)
        with self.assertRaisesRegex(RuntimeError, "L/X100hf's first master's clauses are not its table's X100's at "
                                                  "seed 3 on f3"):
            X.check_across(rows_of(ref=ref), ref)
        rz = [r for r in TB.rz_rows() if (r["cell"], r["arm"], r.get("seed")) != (F3, "L/X100", 3)]
        ref = ref_of(rz=rz)
        with self.assertRaisesRegex(RuntimeError, "no first plan of RZ's L/X100 at seed 3 on f3"):
            X.check_across(rows_of(ref=ref), ref)
        rx = TB.rx_rows()
        rx[0]["path"][0]["clauses"] += 1                                 # f1's TA/X100 seed 1 is RX's row: read
        ref = ref_of(rx=rx)
        with self.assertRaisesRegex(RuntimeError, "TA/X100f's first master's clauses are not its table's X100's at "
                                                  "seed 1 on f1"):
            X.check_across(rows_of(ref=ref), ref)

    def test_a_first_plan_that_made_nothing_stops(self):
        rx = TB.rx_rows()
        del rx[1]["path"][0]["clauses"]
        ref = ref_of(rx=rx)
        with self.assertRaisesRegex(RuntimeError, "made nothing"):
            X.check_across(rows_of(ref=ref), ref)

    def test_a_missing_or_repeated_row_stops(self):
        with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
            X.check_rows(self.rows[:-1], self.ref, proto={}, proto_first={})
        with self.assertRaisesRegex(RuntimeError, "missing or repeated"):
            X.check_rows(self.rows + self.rows[-1:], self.ref, proto={}, proto_first={})

    def test_rows_check_each_rows_guards_and_the_guards_across_rows(self):
        rows = copy.deepcopy(self.rows)
        rows[-1]["valid"] = False
        with self.assertRaisesRegex(RuntimeError, "illegal"):
            X.check_rows(rows, self.ref, proto={}, proto_first={})
        with self.assertRaisesRegex(RuntimeError, "first master"):
            X.check_rows(self.rows, self.ref, proto={}, proto_first={("plan", F3, "L/X100fe", 1): (0, 0)})
        rows = copy.deepcopy(self.rows)
        self.row(rows, F5, "L/X100hf", 1)["path"][0]["clauses"] += 1
        with self.assertRaisesRegex(RuntimeError, "clauses"):
            X.check_rows(rows, self.ref, proto={}, proto_first={})


# ---------------------------------------------------------------- draws and gate
class Draws(unittest.TestCase):
    def test_draws_add_the_new_rows_to_sbs(self):
        rows = rows_of(lambda c, a, s: 60 + s + X.ARMS.index(a) if a in X.ARMS else 50 + s)
        plan, fin = X.draws(rows, sb_rows(), TB.rx_rows(lambda c: 49), TB.rz_rows(), TB.rw_frows())
        for c in CELLS:
            self.assertEqual(plan[(c, "TA/X100")], {1: 49, 2: 66, 3: 53, 4: 54})
            self.assertEqual(plan[(c, "TA/X100hf")], {1: 68, 2: 68, 3: 53, 4: 54})
            self.assertEqual(plan[(c, "L/X100hfe")], {1: 61, 2: 62})
            self.assertEqual(plan[(c, "TA/X100f")], {1: 64, 2: 65})
            self.assertEqual(plan[(c, "L/X100hf")], {1: 63, 2: 64, 3: 65} if c == F3 else {1: 63, 2: 64})
            self.assertEqual(plan[(c, "L/X100h")], {1: 63, 2: 63})
            self.assertEqual(plan[(c, "L/X100")], {s: 63 for s in range(1, 10)})
            self.assertEqual(fin[(c, "OC")], {1: 70, 2: 70, 3: 70})

    def test_the_guard_rows_are_not_read(self):
        rows = rows_of()
        for g in X.GUARDS:
            next(r for r in rows if X.key(r) == g)["f300"]["1"]["routed"] = 1
        plan, _ = X.draws(rows, sb_rows(), TB.rx_rows(), TB.rz_rows(), TB.rw_frows())
        self.assertEqual((plan[(F3, "TA/X100hf")][1], plan[(F1, "L/X100h")][1]), (68, 63))

    def test_means_keep_sbs_columns_on_sbs_seeds(self):
        by = means_of(rows_of(only("TA/X100", lambda c, s: 50)))
        for c in CELLS:
            self.assertEqual((by[(c, "TA/X100")], by[(c, "TA/X100@4")], by[(c, "TA4")]), (66., 58., 69.))
            self.assertEqual((by[(c, "TA/X100hf")], by[(c, "TA/X100hf@4")]), (68., 69.))
            self.assertEqual((by[(c, "L/X100hfe")], by[(c, "L/X100hf")], by[(c, "TA/X100f")]), (64., 66., 67.))
            self.assertEqual((by[(c, "L/X100hfe@m")], by[(c, "L/X100hf@m")]), (64., 66.))
            self.assertEqual((by[(c, "Best6")], by[(c, "Best7")], by[(c, "Best9")], by[(c, "OC")]), (65., 65., 65., 70.))

    def test_best9_is_best7_and_the_public_arms(self):
        for arm, v, want in (("L/X100hfe", lambda c, s: 70 + s, 71.5), ("L/X100fe", lambda c, s: 69, 69.),
                             ("L/X100hf", lambda c, s: 90, 65.), ("TA/X100f", lambda c, s: 90, 65.)):
            by = means_of(rows_of(only(arm, v)))
            self.assertEqual({by[(c, "Best9")] for c in CELLS}, {want})

    def test_every_mean_needs_its_seeds(self):
        for k, pattern in ((("plan", F5, "L/X100hfe", 2), r"L/X100hfe on f5-n500-s9 has seeds \[1\], not \[1, 2\]"),
                           (("plan", F1, "TA/X100hf", 4), r"TA/X100hf on f1-n500-s9 has seeds \[1, 2, 3\]"),
                           (X.EXTRA[0], r"L/X100hf on f3-n500-s9 has seeds \[1, 2\], not \[1, 2, 3\]")):
            plan, fin = X.draws([r for r in rows_of() if X.key(r) != k], sb_rows(), TB.rx_rows(), TB.rz_rows(),
                                TB.rw_frows())
            with self.assertRaisesRegex(RuntimeError, pattern):
                X.means(plan, fin, TB.ceils())
        sb = [r for r in sb_rows() if (r["cell"], r["arm"], r["seed"]) != (F3, "TA/X100h", 2)]
        plan, fin = X.draws(rows_of(), sb, TB.rx_rows(), TB.rz_rows(), TB.rw_frows())
        with self.assertRaisesRegex(RuntimeError, r"TA/X100h on f3-n500-s9 has seeds \[1\], not \[1, 2\]"):
            X.means(plan, fin, TB.ceils())
        plan, fin = X.draws(rows_of(), sb_rows(), TB.rx_rows(), TB.rz_rows(), TB.rw_frows())
        plan[(F1, "L/X100fe")][3] = 1
        with self.assertRaisesRegex(RuntimeError, "has seeds"):
            X.means(plan, fin, TB.ceils())


    def test_e_reads_the_seeds_whose_first_plan_made_something(self):
        rows = rows_of(only("L/X100hf", lambda c, s: 41 if (c, s) == (F3, 1) else 60 + s), stuck={(F3, "L/X100hf", 1)})
        by = means_of(rows)
        self.assertEqual((by[(F3, "L/X100hf")], by[(F3, "L/X100hf@m")]), ((41 + 62) / 2, 62.5))
        self.assertEqual((by[(F1, "L/X100hf")], by[(F1, "L/X100hf@m")]), (61.5, 61.5))
        self.assertEqual(by[(F3, "L/X100hfe@m")], 64.)
        plan, _ = X.draws(rows, sb_rows(), TB.rx_rows(), TB.rz_rows(), TB.rw_frows())
        stuck = X.stuck_of(rows)
        self.assertEqual(stuck, {(F3, "L/X100hf", 1)})
        self.assertEqual((X.made_seeds(plan, stuck, F3, "L/X100hf"), X.made_seeds(plan, stuck, F1, "L/X100hf")),
                         ([2, 3], [1, 2]))
        for stuck, pattern in (({(F1, "L/X100hf", 2)}, "L/X100hf on f1-n500-s9 has 1 seeds"),
                               ({(F3, "L/X100hfe", 2)}, "L/X100hfe on f3-n500-s9 has 1 seeds"),
                               ({(F3, "L/X100hf", 1), (F3, "L/X100hf", 3)}, "L/X100hf on f3-n500-s9 has 1 seeds")):
            with self.assertRaisesRegex(RuntimeError, pattern):
                means_of(rows_of(stuck=stuck))
            with self.assertRaisesRegex(RuntimeError, pattern):
                gate_of(rows=rows_of(stuck=stuck))
        rows = rows_of(stuck={(F1, "L/X100fe", 1), (F5, "TA/X100f", 2), (F3, "TA/X100", 3)})
        by = means_of(rows)                                              # other arms read every seed
        self.assertEqual((by[(F1, "L/X100fe")], by[(F5, "TA/X100f")], by[(F3, "TA/X100@4")]), (51.5, 54., (66 + 66 + 41 + 64) / 4))


class Gate(unittest.TestCase):
    def test_flat_rows_are_below_the_bar_with_an_estimate_gap(self):
        g = gate_of()
        self.assertEqual(g["decision"], {"bar": "below-bar", "est": "estimate-gap"})
        self.assertEqual(g["checks"], {"above_bar": False, "estimate_gap": True})
        d = g["diffs"]
        self.assertEqual((d["Db"]["sum"], d["E"]["sum"], d["E"]["rel"]), (-3., 6., .02))
        self.assertEqual((g["theta"], g["bar"], g["seeds"], g["read_seeds"]), (3., 198., [1, 2], [3, 4]))
        self.assertEqual((g["sums"]["L/X100hfe"], g["sums"]["Best7"], g["sums"]["Best9"]), (192., 195., 195.))
        self.assertEqual((g["stuck"], g["made_seeds"][F3]), ([], {"L/X100hf": [1, 2], "L/X100hfe": [1, 2]}))

    def test_above_the_bar_needs_one_percent_and_a_positive_lower_bound(self):
        g = gate_of(only("L/X100hfe", lambda c, s: 66))
        self.assertEqual((g["diffs"]["Db"]["sum"], g["decision"]), (3., {"bar": "above-bar", "est": "no-gap"}))
        self.assertEqual(g["sums"]["L/X100hfe"], g["bar"])
        g = gate_of(only("L/X100hfe", lambda c, s: 80 if c == F1 else 60))
        self.assertEqual(g["diffs"]["Db"]["sum"], 5.)
        self.assertLessEqual(g["diffs"]["Db"]["lower"], 0)
        self.assertEqual(g["decision"]["bar"], "below-bar")
        g = gate_of(only("L/X100hfe", lambda c, s: 65 + (s == 1)))
        self.assertEqual(g["diffs"]["Db"]["sum"], 1.5)
        self.assertGreater(g["diffs"]["Db"]["lower"], 0)
        self.assertEqual(g["decision"]["bar"], "below-bar")             # every cell up, but 0.5 %

    def test_an_estimate_gap_needs_one_percent_and_a_positive_lower_bound(self):
        g = gate_of(only("L/X100hf", lambda c, s: 64))
        self.assertEqual((g["diffs"]["E"]["sum"], g["decision"]["est"]), (0., "no-gap"))
        g = gate_of(only("L/X100hf", lambda c, s: 80 if c == F1 else 60))
        self.assertEqual(g["diffs"]["E"]["sum"], 8.)
        self.assertLessEqual(g["diffs"]["E"]["lower"], 0)
        self.assertEqual(g["decision"]["est"], "no-gap")
        g = gate_of(only("L/X100hf", lambda c, s: 64 + (s == 1)))
        self.assertEqual(g["diffs"]["E"]["sum"], 1.5)
        self.assertGreater(g["diffs"]["E"]["lower"], 0)
        self.assertEqual(g["decision"]["est"], "no-gap")
        g = gate_of(only("L/X100hf", lambda c, s: 60))                  # the estimate above the u1 data
        self.assertEqual((g["diffs"]["E"]["sum"], g["decision"]["est"]), (-12., "no-gap"))

    def test_a_stuck_control_seed_is_read_again_at_the_next_seed(self):
        g = gate_of(rows=rows_of(stuck={(F3, "L/X100hf", 1)}))
        self.assertEqual((g["diffs"]["E"]["sum"], g["decision"]["est"]), (6., "estimate-gap"))
        self.assertEqual(g["readings"]["diffs"]["E12"]["sum"], 2 + 2 + ((41 + 66) / 2 - 64))
        self.assertEqual(g["stuck"], [f"{F3} L/X100hf 1"])
        self.assertEqual(g["made_seeds"][F3], {"L/X100hf": [2, 3], "L/X100hfe": [1, 2]})
        self.assertEqual(g["cells"][F3]["L/X100hf"], (41 + 66) / 2)
        self.assertEqual(g["readings"]["diffs"]["I_hf"]["sum"], 6.)
        self.assertEqual(g["draws"][F3]["L/X100hf"], {1: 41, 2: 66, 3: 66})
        m = g["readings"]["masters"][f"{F3} L/X100hf 1"]
        self.assertEqual((m["first_used"], m["calls"], m["state"], m["clauses"], m["f300"]), (0, 1, START, None, 41))
        g = gate_of(rows=rows_of(only("L/X100hf", lambda c, s: 62 if s == 3 else 66), stuck={(F3, "L/X100hf", 1)}))
        self.assertEqual(g["diffs"]["E"]["sum"], 4.)                     # seed 3 is read, not seed 1

    def test_the_means_must_give_rzs_and_sbs(self):
        for col in ("OC", "Best6"):
            gz = TB.rz_gate()
            gz["cells"][F5][col] += 1
            with self.assertRaisesRegex(RuntimeError, "RZ's"):
                gate_of(gate_rz=gz)
        for c, col in ((F3, "TA/X100hf"), (F1, "Best7"), (F5, "TA4"), (F1, "L/X100h")):
            gs = sb_gate()
            gs["cells"][c][col] += 1
            with self.assertRaisesRegex(RuntimeError, "SB's"):
                gate_of(gate_sb=gs)
        g = gate_of(only("TA/X100", lambda c, s: 50))                   # seeds 3 and 4 leave SB's TA/X100 alone
        self.assertEqual((g["cells"][F1]["TA/X100"], g["cells"][F1]["TA/X100@4"]), (66., 58.))

    def test_the_bar_is_best7_plus_theta(self):
        sb = sb_rows(lambda c, a, s: 70 if (c, a) == (F1, "L/X100h") else TB.VAL[a])
        g = gate_of(sb=sb)
        self.assertEqual((g["cells"][F1]["Best6"], g["cells"][F1]["Best7"], g["cells"][F1]["Best9"]), (65., 70., 70.))
        self.assertEqual(g["bar"], 70 + 65 + 65 + 3.)                   # Best7 + theta, not Best6 + theta
        self.assertEqual(g["diffs"]["Db"]["sum"], 3 * 64 - (70 + 65 + 65))

    def test_the_gate_writes_as_json(self):
        g = gate_of()
        self.assertEqual(json.loads(json.dumps(g))["decision"], g["decision"])
        self.assertEqual(set(g["cells"][F1]), set(X.COLS))
        self.assertEqual(set(g["draws"][F5]), set(X.ARMS + X.READ_ARMS + ("L/X100h", "L/X100")))
        self.assertEqual(g["draws"][F1]["TA/X100hf"], {1: 68, 2: 68, 3: 70, 4: 70})
        self.assertEqual(g["draws"][F3]["L/X100hf"], {1: 66, 2: 66, 3: 66})
        self.assertEqual(g["draws"][F3]["L/X100"], {s: 63 for s in range(1, 10)})


class Readings(unittest.TestCase):
    def test_each_rows_masters(self):
        ms = gate_of()["readings"]["masters"]
        self.assertEqual(len(ms), 39)
        m = ms[f"{F1} L/X100hfe 1"]
        self.assertEqual((m["calls"], m["first"], m["first_used"], m["all_star"], m["first_above_all"]),
                         (3, 69, 2, ALL, False))
        self.assertEqual((m["first_minus_state"], m["state"], m["f3"], m["f300"]), (7, 62, 62, 64))
        self.assertEqual((m["later_below"], m["later_same"], m["later_above"]), (0, 1, 1))
        self.assertEqual((m["stopped_left"], m["attempts"], m["budget"], m["refused"]), (True, 3, 5, 0))
        self.assertEqual((m["truth_reads"], m["est_reads"], m["clauses"], m["build_s"]), ({}, {"est": 4}, 1001, 3.))
        self.assertEqual(m["master_s"], 6.)                              # every plan's seconds
        self.assertEqual(ms[f"{F3} TA/X100hf 1"]["f300"], 68)              # the guard: SB's row
        self.assertEqual((ms[f"{F5} TA/X100 3"]["clauses"], ms[f"{F5} TA/X100 3"]["build_s"]), (BASE_CLAUSES[F5], 0.))

    def test_a_later_master_is_read_against_the_state_before_it(self):
        rows = rows_of()
        for r in rows:
            if X.key(r) == ("plan", F3, "L/X100fe", 2):
                r["path"] = [rec(0, 5, 71, 3, 42), rec(3, 2, 42, 1, 45), rec(4, 1, 44, 0, 45)]
        m = gate_of(rows=rows)["readings"]["masters"][f"{F3} L/X100fe 2"]
        self.assertEqual((m["later_below"], m["later_same"], m["later_above"]), (1, 1, 0))   # 42 = 42; 44 < 45

    def test_a_first_master_above_all_star_is_marked(self):
        rows = rows_of()
        for r in rows:
            if X.key(r) == ("plan", F5, "L/X100fe", 1):
                r["path"] = [rec(0, 5, ALL + 1, 3, 42), rec(3, 2, 42, 0, 42)]
        ms = gate_of(rows=rows)["readings"]["masters"]
        m = ms[f"{F5} L/X100fe 1"]
        self.assertEqual((m["first"], m["all_star"], m["first_above_all"], m["first_minus_state"]),
                         (ALL + 1, ALL, True, ALL + 1 - 60))
        self.assertFalse(ms[f"{F5} L/X100fe 2"]["first_above_all"])

    def test_the_made_sets(self):
        rows = rows_of()
        for r in rows:
            if X.key(r) == ("plan", F3, "L/X100hfe", 2):
                r["attempts"] = [10, 11, 50]
            if X.key(r) == ("plan", F3, "L/X100hf", 2):
                r["attempts"] = [10, 50, 51, 52]
        made = gate_of(rows=rows)["readings"]["made"]
        self.assertEqual(len(made), 3 * 2 * 5)
        self.assertEqual(made[f"{F3} L/X100hfe 2 vs L/X100hf"], {"n": 3, "other": 4, "with_": 2})   # seed 2's
        self.assertEqual(made[f"{F3} L/X100hfe 2 vs L/X100fe"], {"n": 3, "other": 3, "with_": 2})
        self.assertEqual(made[f"{F3} L/X100hfe 2 vs L/X100h"], {"n": 3, "other": 4, "with_": 2})
        self.assertEqual(made[f"{F1} L/X100fe 1 vs L/X100h"], {"n": 3, "other": 4, "with_": 3})
        self.assertEqual(made[f"{F5} TA/X100f 2 vs TA/X100hf"], {"n": 3, "other": 3, "with_": 3})

    def test_the_four_seed_draws(self):
        n = gate_of()["readings"]["noise"]
        self.assertEqual(set(n), {f"{c} {a}" for c in CELLS for a in X.READ_ARMS})
        x = n[f"{F1} TA/X100"]
        self.assertEqual((x["draws"], x["mean12"], x["mean34"]), ([66, 66, 64, 64], 66., 64.))
        self.assertAlmostEqual(x["sd"], (4 / 3) ** .5)
        x = n[f"{F5} TA/X100hf"]
        self.assertEqual((x["draws"], x["mean12"], x["mean34"]), ([68, 68, 70, 70], 68., 70.))

    def test_the_differences(self):
        d = gate_of()["readings"]["diffs"]
        want = {"E12": 6, "Db_fe": -9, "Dl": 3, "Dfe": -3, "Du": 9, "Dhe": 6, "Dfe_h": 3, "Df_L": 9, "Rp": 18, "Rr7": 15,
                "Rr9": 15, "Best9-Best7": 0, "I_hf": 6, "Df_TA": 3, "Dh_TA_f": 3, "S_f": 9, "S0@4": 15, "S_hf@4": 3,
                "Dt@4": 12}
        self.assertEqual({k: d[k]["sum"] for k in want}, want)
        self.assertEqual(set(d), set(X.READ_DIFFS))

    def test_the_arms_reads_and_time(self):
        rows = rows_of()
        for row in rows:
            if X.key(row) == ("plan", F5, "L/X100hf", 2):
                row.update(task_s=55., peak_mb=999)
        r = gate_of(rows=rows)["readings"]
        self.assertEqual(r["arms"]["L/X100hfe"]["sum"], 192.)
        self.assertEqual(r["arms"]["TA/X100"]["draws"][F1], {1: 66, 2: 66, 3: 64, 4: 64})
        self.assertEqual(r["reads"]["L/X100hfe"], {"est": 24, "truth": 0})
        self.assertEqual(r["reads"]["L/X100hf"], {"est": 28, "truth": 35})
        self.assertEqual(r["reads"]["TA/X100f"], {"est": 0, "truth": 30})
        self.assertEqual(r["reads"]["TA/X100"], {"est": 0, "truth": 0})
        self.assertEqual(r["reads"]["TA/X100hf"], {"est": 0, "truth": 35})   # six readings and the guard
        t = r["time"]
        self.assertEqual((t["L/X100hfe"]["rows"], t["TA/X100hf"]["rows"], t["L/X100h"]["rows"]), (6, 7, 1))
        self.assertEqual((t["L/X100hf"]["rows"], t["L/X100hf"]["task_s"], t["L/X100hf"]["f300_wall"]), (7, 175., 2100.))
        self.assertEqual((t["L/X100hf"]["task_s_max"], t["L/X100hf"]["peak_mb_max"]), (55., 999))
        self.assertEqual((t["L/X100hfe"]["task_s_max"], t["L/X100hfe"]["peak_mb_max"]), (20., 100))
        self.assertEqual(t["TA/X100"]["f300_status"], {"FEASIBLE": 6})


# ---------------------------------------------------------------- pool
class Done:
    """A task that ends at its lag + 1st ready()."""
    def __init__(self, fn, args, pool, lag=0):
        self.fn, self.args, self.pool, self.lag = fn, args, pool, lag

    def ready(self):
        self.lag -= 1
        return self.lag < 0

    def get(self):
        self.pool.flight.remove(self.args[0])
        return self.fn(*self.args)


class FakePool:
    """Heavy tasks end at their lag + 1st ready(), the rest at the first; most_heavy is the most heavy tasks in flight."""
    def __init__(self, lag=0):
        self.sent, self.flight, self.terminated, self.lag, self.most_heavy, self.most = [], [], False, lag, 0, 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def apply_async(self, fn, args):
        if len(self.sent) >= 80:                                # 38 at most; a runaway queue fails, not hangs
            raise RuntimeError("runaway queue")
        self.sent.append(args[0])
        self.flight.append(args[0])
        self.most_heavy = max(self.most_heavy, sum(X.heavy(t) for t in self.flight))
        self.most = max(self.most, len(self.flight))
        return Done(fn, args, self, self.lag if X.heavy(args[0]) else 0)

    def terminate(self):
        self.terminated = True


class Pool(unittest.TestCase):
    def run_pool(self, workers=5, limit_s=X.LIMIT_S, hurt=None, lag=0, max_heavy=X.MAX_HEAVY, source="rv",
                 proto=None):
        self.infos, sleeps = [], []
        self.ref = ref_of()

        def sleep(s):                                           # a queue that never empties fails, not hangs
            sleeps.append(s)
            if len(sleeps) > 5000:
                raise RuntimeError("runaway loop")

        def task(t, info, source):
            self.infos.append((t, info, source))
            _, c, a, s = t
            r = guard_row(self.ref, c, a, s) if t in X.GUARDS else prow(c, a, s)
            if hurt:
                hurt(r)
            return r
        proto = {k: (VAL[k[2]], X.digest(range(VAL[k[2]]))) for k in X.PROTO} if proto is None else proto
        self.pool = FakePool(lag)
        self.out = Path(tempfile.mkdtemp())
        q = {c: {"sha256": c} for c in CELLS}
        with mock.patch("builtins.print"), mock.patch.object(X.time, "sleep", sleep):
            return X.run_tasks(self.out, q, self.ref, workers=workers, limit_s=limit_s, source=source, task_fn=task,
                               pool=self.pool, poll=0., max_heavy=max_heavy, proto=proto, proto_first={})

    def test_the_pool_sends_the_queue_in_order_and_sorts_the_rows(self):
        rows = self.run_pool(max_heavy=len(X.tasks()))                  # no heavy wait: the queue's order
        self.assertEqual(self.pool.sent, X.tasks())
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        rows = self.run_pool()                                          # the heavy wait reorders the sends, not the rows
        self.assertNotEqual(self.pool.sent, X.tasks())
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.assertEqual(X.check_rows(rows, self.ref, proto={}, proto_first={})["rows"], 39)

    def test_a_task_gets_its_cells_q_and_the_source(self):
        self.run_pool()
        t, info, source = self.infos[0]
        self.assertEqual((t, info, source), (X.GUARDS[0], {"sha256": F3}, "rv"))
        self.run_pool(source="ru")
        self.assertEqual({x[2] for x in self.infos}, {"ru"})

    def test_no_more_than_two_heavy_tasks_are_in_flight(self):
        rows = self.run_pool(lag=10)
        self.assertEqual(self.pool.most_heavy, 2)
        self.assertEqual(sorted(self.pool.sent), sorted(X.tasks()))
        self.assertEqual([X.key(r) for r in rows], [X.key(t) for t in X.tasks()])
        self.run_pool(lag=10, max_heavy=4)
        self.assertGreater(self.pool.most_heavy, 2)
        self.run_pool(lag=10, max_heavy=1)
        self.assertEqual(self.pool.most_heavy, 1)
        with self.assertRaises(ValueError):
            self.run_pool(max_heavy=0)

    def test_no_more_than_the_workers_are_in_flight(self):
        for workers in (1, 3, 5):
            self.run_pool(lag=10, workers=workers)
            self.assertEqual(self.pool.most, workers)

    def test_one_worker_keeps_the_same_rows(self):
        self.assertEqual(self.run_pool(workers=1), self.run_pool())

    def test_a_bad_row_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F1, "L/X100hf", 2):
                r["valid"] = False
        with self.assertRaises(RuntimeError):
            self.run_pool(hurt=hurt, workers=1)
        self.assertTrue(self.pool.terminated)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(X.key(part[-1]), ("plan", F1, "L/X100hf", 2))

    def test_a_bad_guard_row_stops_first(self):
        def hurt(r):
            if X.key(r) == X.GUARDS[0]:
                r["attempts"] = r["attempts"][::-1]
        with self.assertRaisesRegex(RuntimeError, "round's row"):
            self.run_pool(hurt=hurt)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), 1)

    def test_a_prototype_that_is_not_reproduced_stops(self):
        k = ("plan", F1, "L/X100hfe", 1)
        with self.assertRaisesRegex(RuntimeError, "prototype"):
            self.run_pool(proto={k: (VAL["L/X100hfe"] + 1, X.digest(range(VAL["L/X100hfe"])))}, workers=1)

    def test_a_row_that_is_not_its_tasks_stops(self):
        def hurt(r):
            if X.key(r) == ("plan", F5, "TA/X100f", 2):
                r["seed"] = 1
        with self.assertRaisesRegex(RuntimeError, "not its task's"):
            self.run_pool(hurt=hurt)

    def test_a_worker_error_stops_and_keeps_the_rows_so_far(self):
        def hurt(r):
            if X.key(r) == ("plan", F3, "L/X100hf", 2):
                raise RuntimeError("worker")
        with self.assertRaisesRegex(RuntimeError, "worker"):
            self.run_pool(hurt=hurt, workers=1)
        part = json.loads((self.out / "rows.partial.json").read_text(encoding="utf-8"))
        self.assertEqual(len(part), X.tasks().index(("plan", F3, "L/X100hf", 2)))

    def test_s3_stops_past_the_limit(self):
        with self.assertRaisesRegex(RuntimeError, "S3"):
            self.run_pool(limit_s=-1.)
        self.assertTrue((self.out / "rows.partial.json").exists())


if __name__ == "__main__":
    unittest.main()
