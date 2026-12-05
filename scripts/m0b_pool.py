"""M-0b: a ship's candidate pool in shards, merged (docs/orders/m0b-scale-order.md).
  python scripts/m0b_pool.py <ship> <tag> [--k 4] [--lanes 2] [--window 1500] [--shards 8] [--parallel 8]
        [--grade-waste | --no-grade-waste] [--layers 0] [--pipe-lanes 0] [--jobs i,j,...]
  python scripts/m0b_pool.py compare <pool-a> <pool-b>
CandidatePool solves every run pair alone and in the pair's own order, so the pool is the concatenation of what
each pair gives. The runs are dealt into --shards groups by index (run i to shard i % shards), one kernel call each,
--parallel of them at a time; the shard files pool.<tag>.s<k>.json are merged by run index into pool.<tag>.json with the
candidate ids renumbered in the merged order (the order a single call writes). `compare` says whether two pool files
hold the same candidates (same runs, segments, scores, fill, in the same order; the timing keys and the cost block are
left out), which is how a sharded pool is shown equal to the unsharded one.
--layers N and --pipe-lanes N (N-1, docs/orders/n1-slots-order.md) ask the kernel for every cable lane N layers up and down
and every pipe route N height lanes up and down as well; 0, the default, puts no key in the payload, so the pool is the
pool these options did not exist for.
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>/) and never overwrites: the kernel refuses an existing shard file and
this script an existing merged one. Prints one JSON line: wall, the sum of the shards' walls, the largest peak, the cost
block (numbers summed, cells_max the largest), candidates, runs with a candidate, failure codes."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ship_run  # noqa: E402

TIMING = ("t_solve", "t_verify")


def merge(shards, n_run):
    """Merge shard pool dicts (the run -> shard map is run % len(shards)) into one pool dict."""
    root = {k: v for k, v in shards[0].items() if k not in ("pairs", "cands", "cost")}
    for s in shards[1:]:
        for k, v in s.items():
            if k not in ("pairs", "cands", "cost") and v != root.get(k):
                sys.exit("shards disagree on %r" % k)
    n = len(shards)
    pairs = []
    for i in range(n_run):
        e = shards[i % n]["pairs"][i]
        if e.get("early") == "skipped":
            sys.exit("run %d is skipped in the shard that owns it" % i)
        pairs.append(e)
    cands = []
    for s in shards:
        cands.extend(s["cands"])
    cands.sort(key=lambda c: c["pair"])    # stable: the order inside a run is the shard's
    for k, c in enumerate(cands):
        c["id"] = k
    cost = {}
    for s in shards:
        for k, v in s["cost"].items():
            cost[k] = max(cost.get(k, 0), v) if k == "cells_max" else cost.get(k, 0) + v
    root["cost"] = cost
    root["pairs"] = pairs
    root["cands"] = cands
    return root


def strip(pool):
    """The part of a pool that two runs of the same kernel agree on: no timings, no cost block."""
    out = {k: v for k, v in pool.items() if k != "cost"}
    out["cands"] = [{k: v for k, v in c.items() if k not in TIMING} for c in pool["cands"]]
    out["pairs"] = pool["pairs"]
    return out


def cmd_compare(a, b):
    pa, pb = (json.load(open(p, encoding="utf-8")) for p in (a, b))
    sa, sb = strip(pa), strip(pb)
    same = sa == sb
    diff = []
    if not same:
        for k in sa:
            if sa[k] != sb.get(k):
                diff.append(k)
        if len(pa["cands"]) == len(pb["cands"]):
            diff.append("cands differ at %d of %d" % (sum(1 for x, y in zip(sa["cands"], sb["cands"]) if x != y), len(sa["cands"])))
    print(json.dumps({"same": same, "cands": [len(pa["cands"]), len(pb["cands"])], "differ": diff}))
    return 0 if same else 1


def main():
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "compare":
        return cmd_compare(a[1], a[2])
    if len(a) < 2:
        sys.exit(__doc__)
    ship, tag = a[0], a[1]
    rest = a[2:]
    k = ship_run.opt(rest, "--k", 4)
    lanes = ship_run.opt(rest, "--lanes", 2)
    window = ship_run.opt(rest, "--window", 1500.0, float)
    shards = ship_run.opt(rest, "--shards", 8)
    parallel = ship_run.opt(rest, "--parallel", shards)
    layers = ship_run.opt(rest, "--layers", 0)
    pipe_lanes = ship_run.opt(rest, "--pipe-lanes", 0)
    grade = True
    if "--no-grade-waste" in rest:
        grade = False
        rest.remove("--no-grade-waste")
    if "--grade-waste" in rest:
        rest.remove("--grade-waste")
    if rest:
        sys.exit(__doc__)
    d = os.path.join(ship_run.SHIP, ship)
    final = os.path.join(d, "pool.%s.json" % tag)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    n_run = len(ship_run.load_sidecar(ship))
    shards = max(1, min(shards, n_run))
    t0 = time.perf_counter()

    def one(s):
        out = os.path.join(d, "pool.%s.s%d.json" % (tag, s))
        payload = {"path": ship_run.fwd(os.path.join(d, ship + ".obrussa")), "out": ship_run.fwd(out), "k": k, "lanes": lanes,
                   "pairs": [i for i in range(n_run) if i % shards == s]}
        if window > 0:
            payload["via_window_mm"] = window
        if grade:
            payload["grade_waste"] = True
        if layers > 0:
            payload["layers"] = layers
        if pipe_lanes > 0:
            payload["pipe_lanes"] = pipe_lanes
        _ans, wall, peak = ship_run.kernel_retry("CandidatePool", payload)
        return s, out, wall, peak

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        res = list(ex.map(one, range(shards)))
    wall = time.perf_counter() - t0
    pools = [json.load(open(r[1], encoding="utf-8")) for r in sorted(res)]
    merged = merge(pools, n_run)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump(merged, f, separators=(",", ":"))
        f.write("\n")
    fails = Counter()
    for pr in merged["pairs"]:
        for code, n in pr.get("fail", {}).items():
            fails[code] += n
    have = {c["pair"] for c in merged["cands"]}
    print(json.dumps({"ship": ship, "tag": tag, "runs": n_run, "shards": shards, "wall_s": round(wall, 1),
                      "sum_wall_s": round(sum(r[2] for r in res), 1), "max_peak_mb": round(max(r[3] for r in res)),
                      "cands": len(merged["cands"]), "runs_with_cand": len(have), "fail": dict(sorted(fails.items())),
                      "cost": {a: (round(b, 3) if isinstance(b, float) else b) for a, b in sorted(merged["cost"].items())}},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
