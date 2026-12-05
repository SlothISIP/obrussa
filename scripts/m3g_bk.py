"""M-3g measurement (docs/orders/m3g-bk-order.md section 3; measurement tool, no tests): the best known solution of the 1000-run design
cell f5-n1000-s20. Step 1: B2 (frozen rl/data/m3e/config.json, seed 1) from the cell's start solution to CPU 500 s, keeping its last
solution (the hint). Step 2: scripts' assign_scale.cpsat with 8 workers and that hint, one solve of --limit seconds (default 3000).
Writes build/m3g-es/bk1000.json (both solutions, status, bound, trace) and prints the section 3 quantities.
  python scripts/m3g_bk.py run [--limit 3000]"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m3e_pot as P
import m3f_headroom as H

OUT = os.path.join(P.REPO, "build", "m3g-es")
B2_AT_100 = 446.6667     # build/m3f-es/head1000.json, B2 seeds 1-3 at CPU 100 s
B2_AT_500 = 449.3333


def lns_hint(T=500.0, seed=1):
    import assign_lns2 as L2
    import m3b_run as B
    import m3d_run as R
    cfg, _ = R.load_frozen()
    inst, prep, start = H.load()
    state = {"cur": list(start), "curve": []}
    c0 = time.process_time()

    def on_iter(d):
        cpu = time.process_time() - c0
        state["cur"] = list(d["cur"])
        state["curve"].append([round(cpu, 4), len(d["cur"])])
        if cpu >= T:
            raise P._Stop()
    try:
        L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, start=start, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                prep=prep, sub=None, on_iter=on_iter)
    except P._Stop:
        pass
    return inst, state["cur"], state["curve"]


def main(argv):
    limit = float(argv[argv.index("--limit") + 1]) if "--limit" in argv else 3000.0
    final = os.path.join(OUT, "bk1000.json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    import assign_scale as S
    t0 = time.perf_counter()
    inst, hint, curve = lns_hint()
    routed_h = len(inst.legalize(list(hint)))
    print("hint: B2 seed 1 to CPU 500 s, %d runs routed (curve end %d), %.0f s wall" % (routed_h, curve[-1][1], time.perf_counter() - t0), flush=True)
    t1 = time.perf_counter()
    sol, info = S.cpsat(inst, limit, workers=8, seed=1, hint=hint)
    ev = inst.evaluate(sol)
    bk = max(routed_h, ev["routed"])
    print("cpsat 8 workers %.0f s wall: status %s routed %d valid %s bound %.2f" % (time.perf_counter() - t1, info["status"], ev["routed"], ev["valid"], info["bound"]), flush=True)
    print("trace (last 8):", info["trace"][-8:], flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cell": H.CELL, "limit": limit, "hint": sorted(hint), "hint_routed": routed_h, "lns_curve_end": curve[-1],
                   "cpsat": {"status": info["status"], "routed": ev["routed"], "valid": ev["valid"], "bound": info["bound"], "wall": info["wall"],
                             "build": info["build"], "trace": info["trace"], "sol": sorted(sol)}}, f, sort_keys=True)
        f.write("\n")
    print("BK' = %d   BK' - B2@100 = %+.2f   BK' - B2@500 = %+.2f   bound - B2@500 = %+.2f" % (bk, bk - B2_AT_100, bk - B2_AT_500, info["bound"] - B2_AT_500))
    print("G-B (BK' - B2@100 >= 6.0): %s" % ("pass" if bk - B2_AT_100 >= 6.0 else "fail"))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] != ["run"]:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[2:]))
