"""M-3g section 12 probe (post hoc, no tests): B2 from a cheaper start solution.
The short-budget frontier (section 12) leaves a hole under ~35 s wall at 1000 runs because mk takes 32-34 s; queue greedy takes 9 s and gives 330.
This runs the frozen B2 (rl/data/m3d config) from the `queue` solution of an m0b short-budget result file, seeds 1 2 3, CPU seconds T after the start,
and prints the mean routed count at several T beside the same cell's mk-started curve (build/m3f-es/head1000.json, build/m3e-es/b2.json).
  python scripts/m3h_probe_start.py <root> <cell> <m0b result json> <method> [--T 60] [--seeds 1 2 3]"""
import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m3e_pot as P
import assign_lns as L
import as1

CHECK = (1, 2, 5, 10, 20, 40, 60)


def run(root, cell, sol_json, method, seed, T):
    key = (root, cell)
    if key not in P._CACHE:
        inst, _, _ = as1.load_cell(os.path.join(P.REPO, root) if not os.path.isabs(root) else root, cell)
        prep = L.prepare(inst)
        with open(sol_json, encoding="utf-8") as f:
            start = json.load(f)["methods"][method]["sol"]
        P._CACHE.clear()
        P._CACHE[key] = (inst, prep, list(start))
    r = P.run_one(root, cell, None, 4.0, seed, T)
    return r


def main(a):
    if len(a) < 4:
        sys.exit(__doc__)
    root, cell, sol_json, method = a[:4]
    rest = a[4:]
    T = P.opt(rest, "--T", 60.0, float)
    seeds = [1, 2, 3]
    if "--seeds" in rest:
        seeds = [int(x) for x in rest[rest.index("--seeds") + 1:]]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=len(seeds)) as ex:
        runs = list(ex.map(run, [root] * len(seeds), [cell] * len(seeds), [sol_json] * len(seeds), [method] * len(seeds), seeds, [T] * len(seeds)))
    print("%s %s start %s: %d runs, %.0f s wall" % (cell, method, runs[0]["start"], len(runs), time.perf_counter() - t0))
    print("  mean routed at T:", {t: round(st.mean(P.routed_at(r["curve"], t) or r["start"] for r in runs), 2) for t in CHECK})
    print("  per seed @T:", {t: [P.routed_at(r["curve"], t) or r["start"] for r in runs] for t in CHECK})
    print("  iterations:", [r["iters"] for r in runs])
    out = os.path.join(P.REPO, "build", "m3h-es")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "start-%s-%s.json" % (cell, method)), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cell": cell, "method": method, "T": T, "runs": runs}, f, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
