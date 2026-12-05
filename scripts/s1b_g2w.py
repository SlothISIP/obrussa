"""G2w of docs/orders/s1b-w1-order.md: the pair table of a ship pool with its redundancy groups, and the kernel's AssignCheck
against the surrogate (rl/assign_surrogate.py) on assignments over a slice of the ship.
  python scripts/s1b_g2w.py <ship> <pool-tag> <out-tag> [--n N] [--seed S] [--loads 0,4,8] [--zone Z] [--exact] [--csep-max M]
        [--long-assign L] [--reuse] [--assign-tag T]
  python scripts/s1b_g2w.py <ship> <pool-tag> <out-tag> --control [--csep-max M]
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>) and never overwrites: the kernel answers EXISTS. Steps, one after the other:
  1. PairwiseCandidates --all, tiered, with the group map of ship_run.py groups -> pairs.<out-tag>-t.json. With --exact also
     the exact arm (every pair through verify_run_pair) -> pairs.<out-tag>-x.json; the pass flag of every row must be equal.
     The first failing check of a row is a reference value, not a gate (the S-1a S6 decision): it is counted and shown.
  2. The slice: the runs of one zone whose load index is in --loads (PW, PX, SG, WA, FO of that load) and every waste run of
     the zone. It holds every system and, with loads 0 4 8, three redundancy groups. The long runs between the first zone and
     the last are not in it (one costs about 3 s to verify, and the assignment check is quadratic in the runs): they are
     checked alone by s1b_singles.py and in --long-assign assignments of all four of them in random order.
  3. N assignments over the slice, four kinds in turn (full or subset of the slice's runs, random or greedy on the surrogate),
     and up to --csep-max assignments built from the C-SEP rows of the whole table (the failing candidate after the one it
     fails against, in both orders). Every item carries the group of its run (`g`), so the kernel judges C-SEP.
  --reuse reads the tables the first call wrote (pairs.<out-tag>-t.json, and -x if it is there) instead of asking the kernel
     again, and --assign-tag names the assignment files (a prototype that changes the slice and keeps the tables).
  4. AssignCheck (ingest in order, then every accepted run verified again against the whole document); the surrogate's verdict
     must equal the kernel's item by item and run by run. The check name is not compared.
  --control: the red demonstration of step 3's group labels. It reads the tiered table the first call wrote and sends the C-SEP
     assignments to the kernel WITHOUT the group of their items. The kernel then has no group to apply C-SEP to and accepts what
     the table rejects, so the comparison must DISAGREE (exit 0 when it does, 1 when it does not: a G2w that cannot disagree
     would be no guard). Writes assigns.<out-tag>-ctl.json and assign.<out-tag>-ctl.jsonl.
Exit 1 on a flag disagreement."""
import json
import os
import random
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
sys.path.insert(0, os.path.join(REPO, "rl"))
import p1c_prove as base  # noqa: E402
import ship_run  # noqa: E402
from assign_surrogate import Surrogate, load_pairs, load_pool  # noqa: E402

KINDS = ["full-random", "full-greedy", "subset-random", "subset-greedy"]
SYS_OF_TAG = {"PW": "power", "PX": "power", "SG": "signal", "WA": "potable", "FO": "fuel", "WW": "waste", "LK": "signal",
              "LS": "signal", "LP": "power", "LW": "potable", "LF": "fuel"}
LONG = ("LS", "LP", "LW", "LF")                     # the long runs between the first zone and the last


def tag_parts(tag):
    """PW_Z0L04 -> ("PW", 0, 4); LK_Z1 -> ("LK", 1, None); LS_Z0_Z2 -> ("LS", 0, None)."""
    m = re.match(r"([A-Z]+)_Z(\d+)(?:_Z\d+)?(?:L(\d+))?$", tag)
    return (m.group(1), int(m.group(2)), None if m.group(3) is None else int(m.group(3))) if m else (tag, None, None)


def main():
    a = sys.argv[1:]
    n = base.opt(a, "--n", 200)
    seed = base.opt(a, "--seed", 1)
    zone = base.opt(a, "--zone", 0)
    loads = base.opt(a, "--loads", [0, 4, 8], lambda s: [int(x) for x in s.split(",")])
    csep_max = base.opt(a, "--csep-max", 40)
    n_long = base.opt(a, "--long-assign", 4)
    assign_tag = base.opt(a, "--assign-tag", None, str)
    exact = "--exact" in a
    control = "--control" in a
    reuse = "--reuse" in a
    a = [x for x in a if x not in ("--exact", "--control", "--reuse")]
    if len(a) != 3:
        sys.exit(__doc__)
    ship, pool_tag, tag = a
    atag = assign_tag or tag
    d = os.path.join(ship_run.SHIP, ship)
    fwd = base.fwd
    scene = os.path.join(d, ship + ".obrussa")
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    pool = load_pool(pool_f)
    sidecar = ship_run.load_sidecar(ship)
    g_of_pair = ship_run.pair_groups(ship)
    groups = {str(c["id"]): g_of_pair[c["pair"]] for c in pool["cands"] if c["pair"] in g_of_pair}
    pair_of = {c["id"]: c["pair"] for c in pool["cands"]}
    bad = 0

    tables = {}
    if control:
        table, _ = load_pairs(os.path.join(d, "pairs.%s-t.json" % tag))
        sep = sorted(k for k, v in table.items() if not v[0] and v[2] == "C-SEP")[:csep_max]
        sur = Surrogate(pool, table)
        assigns = [[{"c": c, "g": ""} for c in order] for j, i in sep for order in ((i, j), (j, i))]
        af = os.path.join(d, "assigns.%s-ctl.json" % atag)
        with open(af, "w", encoding="utf-8") as f:
            json.dump(assigns, f)
        out = os.path.join(d, "assign.%s-ctl.jsonl" % atag)
        ship_run.kernel("AssignCheck", {"path": fwd(scene), "pool": fwd(pool_f), "out": fwd(out), "assigns_file": fwd(af)})
        with open(out, encoding="utf-8") as f:
            real = [json.loads(line) for line in f if line.strip()]
        print("control: %d C-SEP assignments sent without their groups" % len(assigns))
        dis = base.compare(assigns, real, sur)
        print("CONTROL %s: %d disagreements" % ("RED, as it must be" if dis else "GREEN, the comparison cannot see C-SEP", dis))
        return 0 if dis else 1
    for arm, suffix in (("tiered", "t"), ("exact", "x")):
        if arm == "exact" and not exact:
            continue
        out = os.path.join(d, "pairs.%s-%s.json" % (tag, suffix))
        if reuse:
            if not os.path.exists(out):
                continue
            tables[arm], head = load_pairs(out)
            by_check = Counter(r[2] for r in tables[arm].values() if not r[0])
            print("pairs %-6s: %d rows (read back), failures by check %s" % (arm, len(tables[arm]), dict(sorted(by_check.items()))))
            continue
        payload = {"path": fwd(scene), "pool": fwd(pool_f), "out": fwd(out), "all": True, "groups": groups}
        if arm == "exact":
            payload["exact"] = True
        t0 = time.perf_counter()
        ans, wall, peak = ship_run.kernel("PairwiseCandidates", payload)
        tables[arm], head = load_pairs(out)
        by_check = Counter(r[2] for r in tables[arm].values() if not r[0])
        print("pairs %-6s: %d rows in %.1f s (peak %.0f MB), fail %d, tiers %s, timeouts %d, failures by check %s"
              % (arm, len(tables[arm]), time.perf_counter() - t0, peak, ans["extra"]["n_fail"],
                 "/".join(str(ans["extra"]["n_t%d" % t]) for t in range(5)), ans["extra"]["n_timeout"],
                 dict(sorted(by_check.items()))))
    table = tables["tiered"]
    if "exact" in tables:
        flag = [k for k in table if table[k][0] != tables["exact"][k][0]]
        name = [k for k in table if table[k][0] == tables["exact"][k][0] and not table[k][0]
                and table[k][2] != tables["exact"][k][2]]
        print("tiered vs exact: pass flags differ on %d rows; the first failing check differs on %d (reference only)"
              % (len(flag), len(name)))
        if len(table) != len(tables["exact"]) or flag:
            bad += 1
    sep = [k for k, v in table.items() if not v[0] and v[2] == "C-SEP"]
    print("C-SEP rows %d, of them inside one group %d" % (
        len(sep), sum(1 for j, i in sep if g_of_pair.get(pair_of[j]) is not None
                      and g_of_pair.get(pair_of[j]) == g_of_pair.get(pair_of[i]))))

    # the slice
    in_slice, long_runs = set(), set()
    for i, p in enumerate(sidecar):
        pre, z, ld = tag_parts(p["tag"])
        if pre in LONG:
            long_runs.add(i)
        if z != zone or pre == "LK" or pre in LONG:
            continue
        if pre == "WW" or ld in loads:
            in_slice.add(i)
    by_pair = {}
    for c in pool["cands"]:
        if c["pair"] in in_slice:
            by_pair.setdefault(c["pair"], []).append(c["id"])
    runs = sorted(by_pair)
    sys_count = Counter(SYS_OF_TAG[tag_parts(sidecar[r]["tag"])[0]] for r in runs)
    grp = sorted({g_of_pair[r] for r in runs if r in g_of_pair})
    print("slice: zone %d loads %s: %d runs %s, %d candidates, groups %s"
          % (zone, loads, len(runs), dict(sorted(sys_count.items())), sum(len(v) for v in by_pair.values()), grp))

    sur = Surrogate(pool, table)
    rnd = random.Random(seed)

    def item(c):
        return {"c": c, "g": g_of_pair.get(pair_of[c], "")}

    assigns, kinds = [], []
    for i in range(n):
        kind = KINDS[i % 4]
        chosen = list(runs)
        rnd.shuffle(chosen)
        if kind.startswith("subset"):
            chosen = chosen[:rnd.randint(1, len(runs))]
        acc, items = [], []
        for r in chosen:
            opts = list(by_pair[r])
            rnd.shuffle(opts)
            pick = opts[0]
            if kind.endswith("greedy"):
                for c in opts:
                    if sur.check(c, acc)[0]:
                        pick = c
                        break
            items.append(item(pick))
            if sur.check(pick, acc)[0]:
                acc.append(pick)
        assigns.append(items)
        kinds.append(kind)
    n_slice = len(assigns)
    by_long = {}
    for c in pool["cands"]:
        if c["pair"] in long_runs:
            by_long.setdefault(c["pair"], []).append(c["id"])
    for _ in range(n_long if by_long else 0):
        order = sorted(by_long)
        rnd.shuffle(order)
        assigns.append([item(rnd.choice(by_long[r])) for r in order])
        kinds.append("long")
    n_long_done = len(assigns) - n_slice
    for j, i in sorted(sep)[:csep_max]:
        for order in ((i, j), (j, i)):
            assigns.append([item(c) for c in order])
            kinds.append("csep")
    print("assignments: %d over the slice, %d of the long runs, %d from C-SEP rows"
          % (n_slice, n_long_done, len(assigns) - n_slice - n_long_done))
    af = os.path.join(d, "assigns.%s.json" % atag)
    with open(af, "w", encoding="utf-8") as f:
        json.dump(assigns, f)
    out = os.path.join(d, "assign.%s.jsonl" % atag)
    t0 = time.perf_counter()
    ans, wall, peak = ship_run.kernel("AssignCheck", {"path": fwd(scene), "pool": fwd(pool_f), "out": fwd(out),
                                                      "assigns_file": fwd(af)})
    print("AssignCheck: %d assignments in %.1f s (peak %.0f MB)" % (len(assigns), time.perf_counter() - t0, peak))
    with open(out, encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    if len(real) != len(assigns):
        sys.exit("assign.jsonl has %d rows, the plan %d" % (len(real), len(assigns)))
    print("slice assignments:")
    dis = base.compare(assigns[:n_slice], real[:n_slice], sur)
    if n_long_done:
        print("long-run assignments:")
        dis += base.compare(assigns[n_slice:n_slice + n_long_done], real[n_slice:n_slice + n_long_done], sur)
    if len(assigns) > n_slice + n_long_done:
        print("C-SEP assignments:")
        dis += base.compare(assigns[n_slice + n_long_done:], real[n_slice + n_long_done:], sur)
        c_rej = Counter(it["code"] for r in real[n_slice + n_long_done:] for it in r["items"] if not it["ok"])
        print("  the kernel's rejections there: %s" % dict(c_rej))
    all_rej = Counter(it["code"] for r in real for it in r["items"] if not it["ok"])
    per_sys = Counter()
    for r_, asg in zip(real, assigns):
        for it, x in zip(r_["items"], asg):
            per_sys[(SYS_OF_TAG[tag_parts(sidecar[pair_of[x["c"]]]["tag"])[0]], "accepted" if it["ok"] else "rejected")] += 1
    print("items by system: %s" % dict(sorted(per_sys.items())))
    print("kernel rejections by code: %s" % dict(sorted(all_rej.items())))
    ok = not bad and not dis
    print("RESULT %s" % ("OK" if ok else "DISAGREE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
