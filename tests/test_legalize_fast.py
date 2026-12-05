"""Tests of the incremental legalize (docs/orders/m3g-bk-order.md section 12.1): Instance.legalize drops the failing run with the
largest score until every run passes. It used to recheck the whole document per dropped run (O(n^2) each, 31.6 s of the 33.6 s of
min_kill at 1000 runs); on a set without pair failures it now keeps the C-FILL totals as running sums.
No kernel, no file under build/. Standard library, ortools.
  python tests/test_legalize_fast.py"""
import os
import random
import sys
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.environ.get("LEG_RL") or os.path.join(REPO, "rl")
sys.path.insert(0, RL)
sys.path.insert(0, os.path.join(REPO, "tests"))
import assign_methods as M  # noqa: E402
import assign_sparse  # noqa: E402
from test_m0b import toy  # noqa: E402


def reference(inst, final):
    """The loop Instance.legalize had before: a whole-document recheck per dropped run."""
    final = list(final)
    while True:
        ok = inst.recheck_ok(final)
        bad = [c for c in final if not ok[c]]
        if not bad:
            return final
        bad.sort(key=lambda c: (-inst.score[c], c))
        final.remove(bad[0])


def independent_picks(rnd, inst):
    """One candidate of each run in a random order, kept when it clashes with none kept before: a set without pair failures."""
    runs = list(inst.runs)
    rnd.shuffle(runs)
    out = []
    for r in runs:
        c = rnd.choice(inst.by_run[r])
        if all(b not in inst.conf[c] for b in out):
            out.append(c)
    return out


def edge_pool(areas):
    """One tray of 1000 with len(areas) runs of one candidate each; run r has the area areas[r] (limit + eps = 0.45); no pair fails."""
    n = len(areas)
    cands = [{"id": r, "pair": r, "S": 100.0 + r, "L": 1000.0, "B": 0,
              "fill": {"mem": {"5": ["t0"]}, "own": [{"c": "t0", "A": 1000.0, "closed": False}]}, "segs": []} for r in range(n)]
    pool = {"eps": 0.05, "cands": cands, "pairs": [{"spec": "S%d" % r} for r in range(n)],
            "specs": {"S%d" % r: {"area": a, "ds": "5", "limit": 0.4, "od": 20.0} for r, a in enumerate(areas)}}
    table = {(a, b): (True, 0, "") for a in range(n) for b in range(n) if a != b}
    return M.Instance(pool, table), assign_sparse.SparseInstance(pool, {})


def instances(rnd, trial):
    """A dense and a sparse instance of one toy pool; the tray area walks from loose to binding, some trays are closed."""
    area = (250.0, 450.0, 700.0, 1000.0)[trial % 4]
    pool, table = toy(rnd, rnd.randint(6, 16), 4, p_fail=(0.0, 0.1, 0.2)[trial % 3], symmetric=trial % 2 == 0, tray_area=area,
                      closed_p=0.1 if trial % 5 == 0 else 0.0)
    return M.Instance(pool, table), assign_sparse.SparseInstance(pool, assign_sparse.fail_rows(table))


class Legalize(unittest.TestCase):
    def test_it_is_the_recheck_loop_on_sets_without_pair_failures(self):
        rnd = random.Random(11)
        drops = multi = 0
        for trial in range(40):
            for inst in instances(rnd, trial):
                for _ in range(6):
                    chosen = independent_picks(rnd, inst)
                    got = inst.legalize(chosen)
                    self.assertEqual(got, reference(inst, chosen))
                    drops += len(chosen) - len(got)
                    multi += len(chosen) - len(got) >= 2
        self.assertGreater(drops, 100)                # the toys do bind C-FILL
        self.assertGreater(multi, 40)                 # and often drop several runs, the case the incremental sums have to get right

    def test_it_is_the_recheck_loop_on_sets_with_pair_failures(self):
        rnd = random.Random(12)
        pair_drops = 0
        for trial in range(40):
            for inst in instances(rnd, trial):
                for _ in range(6):
                    picks = [rnd.choice(inst.by_run[r]) for r in inst.runs]
                    got = inst.legalize(picks)
                    self.assertEqual(got, reference(inst, picks))
                    pair_drops += len(picks) - len(got) if not inst.independent(picks) else 0
        self.assertGreater(pair_drops, 100)           # the fallback (the old loop) is exercised, not skipped

    def test_the_result_is_valid(self):
        rnd = random.Random(13)
        for trial in range(30):
            for inst in instances(rnd, trial):
                got = inst.legalize(independent_picks(rnd, inst))
                self.assertTrue(all(inst.recheck_ok(got).values()))

    def test_a_dropped_set_costs_no_whole_document_recheck(self):
        """A set that needs several drops used to cost one recheck of the document per drop."""
        rnd = random.Random(14)
        for trial in range(60):
            dense, sparse = instances(rnd, trial)
            for inst in (dense, sparse):
                chosen = independent_picks(rnd, inst)
                if len(chosen) - len(reference(inst, chosen)) < 3:
                    continue
                with mock.patch.object(type(inst.sur), "recheck", autospec=True, side_effect=type(inst.sur).recheck) as rc:
                    inst.legalize(chosen)
                self.assertLessEqual(rc.call_count, 1)
                return
        self.fail("no toy needed three drops")

    def test_a_tray_exactly_at_its_edge_keeps_its_runs(self):
        """Three runs of area 150 on a tray of 1000: 450 / 1000 = 0.45 = limit + eps passes; a fourth makes every run on it fail."""
        for inst in edge_pool([150.0] * 4):
            self.assertEqual(inst.legalize([0, 1, 2]), [0, 1, 2])
            self.assertEqual(inst.legalize([0, 1, 2, 3]), reference(inst, [0, 1, 2, 3]))
            self.assertEqual(inst.legalize([0, 1, 2, 3]), [0, 1, 2])      # the largest score (candidate 3) goes first

    def test_a_tray_just_over_its_edge_is_decided_by_the_exact_check(self):
        """450.0000000005 / 1000 is 5e-13 over the edge: inside the tolerance of the sums, so fill_ok decides, and it says fail."""
        for inst in edge_pool([150.0, 150.0, 150.0000000005]):
            self.assertEqual(reference(inst, [0, 1, 2]), [0, 1])
            self.assertEqual(inst.legalize([0, 1, 2]), [0, 1])

    def test_a_closed_tray_drops_its_run(self):
        cands = [{"id": r, "pair": r, "S": 100.0 + r, "L": 1000.0, "B": 0,
                  "fill": {"mem": {"5": ["t%d" % r]}, "own": [{"c": "t%d" % r, "A": 1000.0, "closed": r == 1}]}, "segs": []} for r in range(3)]
        pool = {"eps": 0.05, "cands": cands, "pairs": [{"spec": "S"} for _ in range(3)],
                "specs": {"S": {"area": 10.0, "ds": "5", "limit": 0.4, "od": 20.0}}}
        table = {(a, b): (True, 0, "") for a in range(3) for b in range(3) if a != b}
        for inst in (M.Instance(pool, table), assign_sparse.SparseInstance(pool, {})):
            self.assertEqual(inst.legalize([0, 1, 2]), [0, 2])

    def test_a_repeated_candidate_is_the_old_loop(self):
        rnd = random.Random(17)
        for inst in instances(rnd, 1):
            c, d = inst.ids[0], inst.ids[-1]
            for chosen in ([c, c], [c, d, c], [c, c, d, d]):
                self.assertEqual(inst.legalize(chosen), reference(inst, chosen))

    def test_a_repeated_candidate_that_matters_is_the_old_loop(self):
        """With a repeated candidate the old recheck leaves out both copies of the run under test (i != j) but counts the copies of the others."""
        for inst in edge_pool([150.0] * 4):
            for chosen in ([3, 3, 0, 1], [0, 0, 1, 2], [1, 3, 3, 0]):
                self.assertEqual(inst.legalize(chosen), reference(inst, chosen))
        self.assertEqual(reference(edge_pool([150.0] * 4)[0], [3, 3, 0, 1]), [3, 3, 0])

    def test_an_empty_and_a_single_set(self):
        rnd = random.Random(15)
        dense, sparse = instances(rnd, 1)
        for inst in (dense, sparse):
            self.assertEqual(inst.legalize([]), [])
            c = inst.ids[0]
            self.assertEqual(inst.legalize([c]), reference(inst, [c]))

    def test_the_input_list_is_not_changed(self):
        rnd = random.Random(16)
        for trial in range(10):
            for inst in instances(rnd, trial):
                chosen = independent_picks(rnd, inst)
                before = list(chosen)
                inst.legalize(chosen)
                self.assertEqual(chosen, before)


if __name__ == "__main__":
    unittest.main()
