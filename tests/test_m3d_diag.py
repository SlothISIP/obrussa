"""Tests of scripts/m3d_diag.py (the post-hoc diagnostic of docs/orders/m3d-screen-order.md section 10.9): the window statistics and the offline
window table on toy data. No kernel, no file under build/. Needs numpy, scipy.
  python tests/test_m3d_diag.py"""
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "rl"))
import numpy as np  # noqa: E402
import m3d_diag as D  # noqa: E402


def curve(gains, start=10, t=1.0):
    """A run: one second per iteration, routed = start + the running sum; an iteration with gain 0 changes the picks when its flag is on."""
    out, r = [], start
    for i, (g, ch) in enumerate(gains):
        r += g
        out.append([round((i + 1) * t, 4), r, g, ch])
    return out


class WindowStats(unittest.TestCase):
    def test_routed_at(self):
        c = curve([(1, True), (0, False), (2, True)])
        self.assertEqual([D.routed_at(c, 10, n) for n in (0, 1, 2, 3, 99)], [10, 11, 11, 13, 13])

    def test_window(self):
        c = curve([(1, True), (0, True), (0, False), (2, True), (0, True)])
        w = D.window_stats(c, 10, 1, 4)
        self.assertEqual(w, {"gain": 2, "iters": 3, "gains": 1, "plateau": 1, "seconds": 3.0})
        w0 = D.window_stats(c, 10, 0, 2)
        self.assertEqual((w0["gain"], w0["iters"], w0["gains"], w0["plateau"]), (1, 2, 1, 1))

    def test_window_past_the_end(self):
        c = curve([(1, True)] * 3)
        self.assertIsNone(D.window_stats(c, 10, 3, 5))
        self.assertEqual(D.window_stats(c, 10, 1, 9)["iters"], 2)

    def test_pooled_skips_short_runs(self):
        runs = [{"curve": curve([(1, True)] * 4), "start": 10}, {"curve": curve([(1, True)]), "start": 10}]
        acc, n = D.pooled(runs, 2, 4)
        self.assertEqual((n, acc["gain"], acc["iters"]), (1, 2, 2))

    def test_cell_means(self):
        rs = {"c": {"B2": [{"v": 1}, {"v": 3}], "B3": [{"v": 5}]}}
        self.assertEqual(D.cell_means(rs, "B2", lambda r: r["v"]), {"c": 2.0})

    def test_family(self):
        self.assertEqual(D.family("f5-n500-s9"), "f5")


class OfflineWindows(unittest.TestCase):
    def data(self):
        # two states: t = 40 (weight 4) and t = 120 (weight 20); four neighbourhoods; coverage in hand[:, :, 0], g_gain in ggain
        gain = np.array([[0, 2, 0, 1], [0, 0, 3, 0]], dtype=np.int16)
        hand = np.zeros((2, 4, 9), dtype=np.float32)
        hand[0, :, 0] = [4, 1, 3, 2]
        hand[1, :, 0] = [1, 2, 4, 3]
        ggain = np.array([[0, 5, 0, 1], [0, 0, 7, 0]], dtype=np.int16)
        return {"gain": gain, "hand": hand, "ggain": ggain, "t": np.array([40, 120]), "w": np.array([4, 20])}

    def test_windows(self):
        d = self.data()
        perms = np.array([[np.arange(4)] * 3] * 2)                     # (S, N_PERM, G): the draw order 0 1 2 3, three times
        rows = D.offline_windows(d, perms, 2, windows=((0, 50), (50, 100), (100, 200)))
        self.assertEqual([(r[0], r[1]) for r in rows], [(0, 50), (100, 200)])      # the window 50-100 has no state
        # state 0: B2 takes the largest coverage (neighbourhood 0, gain 0); B3 keeps coverage survivors {0, 2} and takes the larger g_gain (a tie
        # at 0: the first, neighbourhood 0)
        self.assertEqual(rows[0][2], 0.0)
        self.assertEqual(rows[0][3], 0.0)
        # state 1: B2 takes the coverage 4 (neighbourhood 2, gain 3); B3 survivors {2, 3}, the larger g_gain is neighbourhood 2
        self.assertEqual(rows[1][2], 3.0)
        self.assertEqual(rows[1][3], 3.0)

    def test_draw_count_restricts_the_pool(self):
        d = self.data()
        perms = np.array([[np.arange(4)] * 2] * 2)
        rows = D.offline_windows(d, perms, 1, windows=((0, 50),), n_draws=2)       # only the draws 0 and 1 of state 0
        self.assertEqual(rows[0][2], 0.0)                                          # coverage 4 vs 1: neighbourhood 0, gain 0
        self.assertEqual(rows[0][3], 0.0)                                          # one survivor (coverage 4): neighbourhood 0

    def test_window_edges_belong_to_the_lower_window(self):
        gain = np.array([[0, 2, 0, 1]] * 2, dtype=np.int16)
        hand = np.zeros((2, 4, 9), dtype=np.float32)
        hand[:, :, 0] = [4, 1, 3, 2]
        d = {"gain": gain, "hand": hand, "ggain": np.zeros((2, 4), dtype=np.int16), "t": np.array([50, 100]), "w": np.array([4, 20])}
        perms = np.array([[np.arange(4)] * 2] * 2)
        rows = D.offline_windows(d, perms, 2, windows=((0, 50), (50, 100), (100, 200)))
        self.assertEqual([(r[0], r[1]) for r in rows], [(0, 50), (50, 100)])         # t = 50 in (0, 50], t = 100 in (50, 100]

    def test_draw_count_changes_the_pick(self):
        gain = np.array([[0, 2, 5, 0]], dtype=np.int16)
        hand = np.zeros((1, 4, 9), dtype=np.float32)
        hand[0, :, 0] = [1, 2, 4, 3]
        d = {"gain": gain, "hand": hand, "ggain": np.zeros((1, 4), dtype=np.int16), "t": np.array([10]), "w": np.array([4])}
        perms = np.array([[np.arange(4)] * 2])
        full = D.offline_windows(d, perms, 1, windows=((0, 50),))
        part = D.offline_windows(d, perms, 1, windows=((0, 50),), n_draws=2)
        self.assertEqual(full[0][2], 5.0)                                            # the coverage 4 of neighbourhood 2
        self.assertEqual(part[0][2], 2.0)                                            # only the draws 0 and 1: coverage 2, neighbourhood 1


class HitsAndProjection(unittest.TestCase):
    def data3(self):
        # states at t = 40 (weight 4), 120 (20) and 300 (20); the third is one where the cascade finds the hit that the coverage pick passes by
        gain = np.array([[0, 2, 0, 1], [0, 0, 3, 0], [1, 0, 2, 0]], dtype=np.int16)
        hand = np.zeros((3, 4, 9), dtype=np.float32)
        hand[0, :, 0] = [4, 1, 3, 2]
        hand[1, :, 0] = [1, 2, 4, 3]
        hand[2, :, 0] = [4, 1, 3, 2]
        ggain = np.array([[0, 5, 0, 1], [0, 0, 7, 0], [0, 0, 5, 0]], dtype=np.int16)
        return {"gain": gain, "hand": hand, "ggain": ggain, "t": np.array([40, 120, 300]), "w": np.array([4, 20, 20])}

    def test_state_rows(self):
        d = self.data3()
        perms = np.array([[np.arange(4)] * 2] * 3)
        rows = D.state_rows(d, perms, 2)
        self.assertEqual(rows[0], (40, 4.0, 2, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(rows[1], (120, 20.0, 1, 1.0, 1.0, 3.0, 3.0))
        self.assertEqual(rows[2], (300, 20.0, 2, 1.0, 1.0, 1.0, 2.0))

    def test_hit_summary(self):
        d = self.data3()
        rows = D.state_rows(d, np.array([[np.arange(4)] * 2] * 3), 2)
        hs = D.hit_summary(rows, windows=((0, 50), (100, 200), (200, 400)))
        self.assertEqual([(h["lo"], h["states"], h["with_hit"]) for h in hs], [(0, 1, 1), (100, 1, 1), (200, 1, 1)])
        self.assertEqual([h["wdiff"] for h in hs], [0.0, 0.0, 20.0])
        self.assertEqual(hs[0]["hits_per_state"], 2.0)

    def test_late_concentration(self):
        d = self.data3()
        rows = D.state_rows(d, np.array([[np.arange(4)] * 2] * 3), 2)
        c = D.late_concentration(rows, after=100, top=1)
        self.assertEqual((c["states"], c["sum"], c["top_sum"], c["above"], c["below"], c["equal"]), (2, 20.0, 20.0, 1, 0, 1))

    def test_project(self):
        runs = {"c": {"B2": [{"curve": curve([(3, True), (0, True), (0, True), (0, True)]), "start": 10}],
                      "B3": [{"curve": curve([(1, True)] * 4), "start": 10}]}}
        out = D.project(runs, 4, 2)
        self.assertEqual(out["clock-equivalent (B3 at 2, B2 at 4)"][0], -1.0)       # 12 against 13
        self.assertEqual(out["B3 free (both at 4)"][0], 1.0)                          # 14 against 13
        self.assertEqual(out["same count (both at 2)"][0], -1.0)                      # 12 against 13
        self.assertEqual(out["B3 free (both at 4)"][3:], (1, 0, 0))

    def test_bootstrap_interval_brackets_the_mean(self):
        lo, hi = D.bootstrap_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLessEqual(lo, 3.0)
        self.assertGreaterEqual(hi, 3.0)
        self.assertEqual(D.bootstrap_interval([2.0]), (2.0, 2.0))


if __name__ == "__main__":
    unittest.main()
