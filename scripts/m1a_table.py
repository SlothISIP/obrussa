"""The tiered pair table of a ship pool and its conflict density (docs/orders/m1a-family-order.md).
  python scripts/m1a_table.py <ship> <pool-tag> <out-tag>
One PairwiseCandidates call with every tier (`all`) and the redundancy groups of the ship, written next to the pool as
pairs.<out-tag>-t.json (the kernel never overwrites). Prints one JSON line: the rows, the rows that fail, the density (fail rows over
rows), the failures per check name, and the runs and candidates the pool has. The check name of a failing row is a reference value
(S-1a stop S6), so the counts per name are reported and never gated; the pass or fail of a row is the verdict.
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>/)."""
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
sys.path.insert(0, os.path.join(REPO, "rl"))
import ship_run  # noqa: E402
from assign_surrogate import load_pairs, load_pool  # noqa: E402


def main():
    a = sys.argv[1:]
    if len(a) != 3:
        sys.exit(__doc__)
    ship, pool_tag, out_tag = a
    d = os.path.join(ship_run.SHIP, ship)
    scene = os.path.join(d, ship + ".obrussa")
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    pool = load_pool(pool_f)
    g_of_pair = ship_run.pair_groups(ship)
    groups = {str(c["id"]): g_of_pair[c["pair"]] for c in pool["cands"] if c["pair"] in g_of_pair}
    out = os.path.join(d, "pairs.%s-t.json" % out_tag)
    t0 = time.perf_counter()
    ans, wall, peak = ship_run.kernel("PairwiseCandidates", {"path": ship_run.fwd(scene), "pool": ship_run.fwd(pool_f),
                                                             "out": ship_run.fwd(out), "all": True, "groups": groups})
    table, head = load_pairs(out)
    fails = [r for r in table.values() if not r[0]]
    by_check = Counter(r[2] for r in fails)
    runs = {c["pair"] for c in pool["cands"]}
    print(json.dumps({"ship": ship, "runs": len(runs), "cands": len(pool["cands"]), "rows": len(table), "fail": len(fails),
                      "density": round(len(fails) / max(1, len(table)), 4), "by_check": dict(sorted(by_check.items())),
                      "wall_s": round(time.perf_counter() - t0, 1), "peak_mb": round(peak), "n_timeout": ans["extra"]["n_timeout"],
                      "tiers": [ans["extra"]["n_t%d" % t] for t in range(5)]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
