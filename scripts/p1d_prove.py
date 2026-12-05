"""P-1d proof: graded waste pipes in the pool, the pair table and the assignment check on the waste test scene pw1
(docs/orders/p1d-waste-order.md).
  python scripts/p1d_prove.py <name> [--n N] [--seed S] [--k K] [--ref DIR]
Works in build/p1d/<name>/ and never overwrites: the directory must not exist. Steps, one after the other:
  0. With --ref DIR (a P-1c proof directory holding pt1.obrussa and pool.json, k 8, one lane): CandidatePool of that same
     scene without the grading flag; the pool must equal DIR/pool.json in every key but the clocks. The flag is off by
     default, so the pool a pipe pair got before P-1d is the pool it gets now.
  1. BuildScene bench/er/pw1.scene.json -> pw1.obrussa.
  2. CandidatePool (k K, one lane) twice: pool.json with grade_waste on and pool.off.json without. Prints, per port pair,
     sequences, candidates and failure codes. The pairs that are not waste must have the same candidates in both pools,
     and every waste pair must have candidates with the flag on and none (only PN_WASTE) with it off.
  3. Every candidate of a waste pair, read back from the pool file: each leg falls (a vertical one goes down, a level
     one drops at least 2 % and at most tan 5 degrees), and its two ends are the two ports of the pair.
  4. PairwiseCandidates --all twice, tiered and exact (every pair through verify_run_pair); the verdicts must agree.
  5. N random assignments (four kinds in turn: full or subset of the port pairs, random or greedy on the surrogate),
     each through AssignCheck (ingest in order, then every accepted run verified again against the document);
     the surrogate's verdict (rl/assign_surrogate.py) must equal the kernel's item by item and run by run.
Exit 1 on any disagreement."""
import json
import math
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import p1c_prove as base  # noqa: E402
from assign_surrogate import Surrogate, load_pairs, load_pool  # noqa: E402

SCENE = os.path.join(REPO, "bench", "er", "pw1.scene.json")
TAN5 = math.tan(math.radians(5.0))
NEED = 0.02


def untimed(c):
    c = dict(c)
    c.pop("t_solve", None)
    c.pop("t_verify", None)
    return json.dumps(c, sort_keys=True)


def pool_text(path):
    """A pool file as text, without its clocks."""
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    for k in [k for k in p["cost"] if k.startswith("t_")]:
        del p["cost"][k]
    for c in p["cands"]:
        c.pop("t_solve", None)
        c.pop("t_verify", None)
    return json.dumps(p, sort_keys=True)


def falls(segs):
    """The legs of a waste route that do not fall: (index, why)."""
    bad = []
    for i, s in enumerate(segs):
        d = [s["b"][k] - s["a"][k] for k in range(3)]
        h = math.hypot(d[0], d[1])
        if h < 1e-6:
            if not d[2] < 0:
                bad.append((i, "vertical leg does not go down"))
        else:
            slope = -d[2] / h
            if slope < NEED:
                bad.append((i, "slope %.5f under %.2f" % (slope, NEED)))
            elif slope > TAN5:
                bad.append((i, "slope %.5f over tan 5" % slope))
    return bad


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    name, rest = a[0], a[1:]
    n = base.opt(rest, "--n", 200)
    seed = base.opt(rest, "--seed", 1)
    k = base.opt(rest, "--k", 5)
    ref = base.opt(rest, "--ref", None, str)
    if rest:
        sys.exit(__doc__)
    d = os.path.join(REPO, "build", "p1d", name)
    if os.path.exists(d):
        sys.exit("exists: %s. Keep it and pick another name." % d)
    os.makedirs(d)
    fwd = base.fwd
    bad = 0
    if ref:
        out = os.path.join(d, "pool.pt1.json")
        base.kernel("CandidatePool", {"path": fwd(os.path.join(ref, "pt1.obrussa")), "out": fwd(out), "k": 8, "lanes": 1})
        same_ref = pool_text(out) == pool_text(os.path.join(ref, "pool.json"))
        print("flag off: the pt1 pool equals %s/pool.json in every key but the clocks: %s" % (ref, same_ref))
        if not same_ref:
            bad += 1
    scene = os.path.join(d, "pw1.obrussa")
    base.kernel("BuildScene", {"scene": fwd(SCENE), "out": fwd(scene)})
    with open(scene + ".pairs.json", encoding="utf-8") as f:
        tags = [e["tag"] for e in json.load(f)["pairs"]]
    waste = [i for i, t in enumerate(tags) if t.startswith("WW")]

    pools = {}
    for arm, extra in (("graded", {"grade_waste": True}), ("off", {})):
        out = os.path.join(d, "pool.json" if arm == "graded" else "pool.off.json")
        t0 = time.perf_counter()
        ans = base.kernel("CandidatePool", dict({"path": fwd(scene), "out": fwd(out), "k": k, "lanes": 1}, **extra))
        pools[arm] = load_pool(out)
        print("pool %-6s: %d candidates in %.1f s, cost %s"
              % (arm, len(pools[arm]["cands"]), time.perf_counter() - t0,
                 {x: round(v, 3) for x, v in ans["extra"].items() if x.startswith(("n_", "t_"))}))
        for e in pools[arm]["pairs"]:
            print("  pair %d %-4s %-5s n_seq %s n_ok %s fail %s"
                  % (e["pair"], tags[e["pair"]], e.get("kind", "cable"), e.get("n_seq"), e.get("n_ok"),
                     e.get("fail", e.get("early"))))
    pool = pools["graded"]
    off = pools["off"]

    # 2. The flag touches the waste pairs and nothing else.
    same = [untimed(c) for c in pool["cands"] if c["pair"] not in waste] == \
        [untimed(c) for c in off["cands"] if c["pair"] not in waste]
    print("pairs that are not waste: candidates equal with and without the flag: %s" % same)
    if not same:
        bad += 1
    for i in waste:
        on_ok = pool["pairs"][i].get("n_ok", 0)
        off_ok = off["pairs"][i].get("n_ok", 0)
        off_fail = off["pairs"][i].get("fail", {})
        print("  %s: graded n_ok %s, flag off n_ok %s fail %s" % (tags[i], on_ok, off_ok, off_fail))
        if on_ok < 1 or off_ok != 0 or off_fail != {"PN_WASTE": 1}:
            bad += 1

    # 3. Every waste candidate falls.
    n_leg = n_nofall = 0
    for c in pool["cands"]:
        if c["pair"] not in waste:
            continue
        n_leg += len(c["segs"])
        for i, why in falls(c["segs"]):
            bad += 1
            n_nofall += 1
            print("  NO FALL: candidate %s leg %d: %s" % (c["id"], i, why))
    print("waste candidates: %d, legs %d, every leg falls: %s"
          % (sum(1 for c in pool["cands"] if c["pair"] in waste), n_leg, n_nofall == 0))

    # 4. The pair table, tiered and exact.
    tables = {}
    for arm, extra in (("tiered", {}), ("exact", {"exact": True})):
        out = os.path.join(d, "pairs.%s.json" % arm)
        t0 = time.perf_counter()
        a2 = base.kernel("PairwiseCandidates", dict({"path": fwd(scene), "pool": fwd(os.path.join(d, "pool.json")),
                                                     "out": fwd(out), "all": True}, **extra))
        tables[arm], head = load_pairs(out)
        tiers = {t: a2["extra"]["n_t%d" % t] for t in range(5)}
        print("pairs %-6s: %d rows in %.1f s, fail %d, tiers %s, timeouts %d"
              % (arm, len(tables[arm]), time.perf_counter() - t0, a2["extra"]["n_fail"], tiers, a2["extra"]["n_timeout"]))
    dis = [key for key in tables["tiered"] if tables["tiered"][key][0] != tables["exact"][key][0]]
    check_by = Counter(r[2] for r in tables["exact"].values() if not r[0])
    print("pair table: tiered vs exact disagree %d; exact fails by check %s" % (len(dis), dict(check_by)))

    # 5. The surrogate against the kernel's assignment check.
    sur = Surrogate(pool, tables["tiered"])
    assigns = base.plan(pool, sur, random.Random(seed), n)
    af = os.path.join(d, "assigns.json")
    with open(af, "w", encoding="utf-8") as f:
        json.dump(assigns, f)
    out = os.path.join(d, "assign.jsonl")
    t0 = time.perf_counter()
    base.kernel("AssignCheck", {"path": fwd(scene), "pool": fwd(os.path.join(d, "pool.json")), "out": fwd(out),
                                "assigns_file": fwd(af)})
    print("AssignCheck: %d assignments in %.1f s" % (len(assigns), time.perf_counter() - t0))
    with open(out, encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    if len(real) != len(assigns):
        sys.exit("assign.jsonl has %d rows, the plan %d" % (len(real), len(assigns)))
    dis_assign = base.compare(assigns, real, sur)
    ok = not bad and not dis and not dis_assign
    print("RESULT %s" % ("OK" if ok else "DISAGREE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
