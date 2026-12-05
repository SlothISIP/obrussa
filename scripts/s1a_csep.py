"""N12 of docs/orders/s1a-ship-order.md: the pair table of a ship pool with redundancy groups, layered arm against exact arm.
  python scripts/s1a_csep.py <ship> <pool-tag> <out-tag> [--make-pool]
Over build/ship/<ship>/pool.<pool-tag>.json (with --make-pool the pool is made first: k 2, lanes 0, window 1500), every ordered pair
of candidates of different run pairs goes through PairwiseCandidates twice, with the group map of ship_run.py groups:
  pairs.<out-tag>-t.json   the layered table (cheap tiers first, the checker only for the rest)
  pairs.<out-tag>-x.json   the exact table (`exact`: every pair through verify_run_pair)
The two tables must say the same thing on every row: the same pass flag and the same first failing check. Prints the row, failure
and tier counts, the failures by check, how many C-SEP rows there are and whether each one is a pair inside one group.
Never overwrites: the kernel answers EXISTS."""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bench", "ship"))
import ship_run  # noqa: E402


def main():
    a = sys.argv[1:]
    make_pool = "--make-pool" in a
    a = [x for x in a if x != "--make-pool"]
    if len(a) != 3:
        sys.exit(__doc__)
    ship, pool_tag, tag = a
    d = os.path.join(ship_run.SHIP, ship)
    scene = os.path.join(d, ship + ".obrussa")
    pool = os.path.join(d, "pool.%s.json" % pool_tag)
    if make_pool:
        rc = ship_run.cmd_pool(ship, pool_tag, ["--k", "2", "--lanes", "0", "--window", "1500"])
        if rc:
            sys.exit(rc)
    with open(pool, encoding="utf-8") as f:
        pf = json.load(f)
    g = ship_run.pair_groups(ship)
    groups = {str(c["id"]): g[c["pair"]] for c in pf["cands"] if c["pair"] in g}
    pair_of = {c["id"]: c["pair"] for c in pf["cands"]}
    tables = {}
    for arm, suffix in (("layered", "t"), ("exact", "x")):
        out = os.path.join(d, "pairs.%s-%s.json" % (tag, suffix))
        payload = {"path": ship_run.fwd(scene), "pool": ship_run.fwd(pool), "out": ship_run.fwd(out), "all": True,
                   "groups": groups}
        if arm == "exact":
            payload["exact"] = True
        ans, wall, peak = ship_run.kernel("PairwiseCandidates", payload)
        with open(out, encoding="utf-8") as f:
            tables[arm] = json.load(f)
        t = tables[arm]
        print("%s arm: %d rows, %d fail, tiers %s, timeouts %d, wall %.1f s, peak %.0f MB" % (
            arm, len(t["rows"]), t["n_fail"], "/".join(str(t["n_t%d" % i]) for i in range(5)), t["n_timeout"], wall, peak))
    lay, exa = tables["layered"]["rows"], tables["exact"]["rows"]
    bad = 0
    if len(lay) != len(exa):
        print("ROW COUNT DIFFERS %d vs %d" % (len(lay), len(exa)))
        bad += 1
    pass_diff, check_diff, shown = 0, 0, 0
    for x, y in zip(lay, exa):
        if x[0] != y[0] or x[1] != y[1]:
            bad += 1
            print("ROW ORDER DIFFERS", x[:2], y[:2])
            break
        if x[2] != y[2]:
            pass_diff += 1
        elif x[4] != y[4]:
            check_diff += 1
        if (x[2] != y[2] or x[4] != y[4]) and shown < 10:
            shown += 1
            print("  differs", x[:5], "vs", y[:5])
    by_check = Counter(r[4] for r in lay if not r[2])
    sep = [r for r in lay if r[4] == "C-SEP"]
    in_group = sum(1 for r in sep if g.get(pair_of[r[0]]) is not None and g.get(pair_of[r[0]]) == g.get(pair_of[r[1]]))
    print("layered failures by check", dict(sorted(by_check.items())))
    print("exact   failures by check", dict(sorted(Counter(r[4] for r in exa if not r[2]).items())))
    print("C-SEP rows %d, of them inside one group %d" % (len(sep), in_group))
    print("pass-flag differences %d, first-check differences %d" % (pass_diff, check_diff))
    return 1 if (bad or pass_diff or check_diff) else 0


if __name__ == "__main__":
    sys.exit(main())
