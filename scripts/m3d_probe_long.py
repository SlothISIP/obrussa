"""B2 for many iterations on a spent cell: the routed count at iteration checkpoints, the iterations that gained and how much.
  python scripts/m3d_probe_long.py <root> <cell> <seed> <iters> <out.json>"""
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import as1  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m3b_run as B  # noqa: E402
import m3d_run as R  # noqa: E402

root, cell, seed, iters, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
assert (root, cell) in R.SPENT and cell not in R.JUDGING
cfg, _ = R.load_frozen()
inst, pool, tab = as1.load_cell(root, cell)
curve = []


def on_iter(d):
    curve.append([round(d["t"], 3), len(d["cur"]), int(d["gain"]), bool(d["changed"])])


t0 = time.perf_counter()
sol, info = L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                    max_iters=iters, on_iter=on_iter)
cps = [100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000]
row = {n: curve[n - 1][1] for n in cps if n <= len(curve)}
late = [(i, g) for i, (t, r, g, ch) in enumerate(curve) if g > 0 and i >= 500]
print("%s seed %d: start %d, routed at %s; gains after 500: %s; %.0f s" % (cell, seed, info["start"], row, late, time.perf_counter() - t0), flush=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump({"cell": cell, "seed": seed, "start": info["start"], "curve": curve, "n_runs": len(inst.runs)}, f)
