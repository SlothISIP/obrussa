"""K-1 gate G2: the surrogate against the real ingest on random assignments (docs/orders/k1-pool-order.md).
  python scripts/k1_g2.py plan <pool> <pairs> <name> [--seed S] [--n N]
      Writes build/er/assigns.<name>.json, N assignments (default 200) drawn from pool.<pool>.json with the
      generator seeded by S (default 1), and prints how many of each kind. <pairs> is a full PairwiseCandidates
      table (--all): the greedy kinds read it.
  python scripts/k1_run.py assign <pool> <name> build/er/assigns.<name>.json
      The kernel's side: every assignment through ingest_solve, then every accepted run verified again against
      the whole document (build/er/assign.<name>.jsonl).
  python scripts/k1_g2.py compare <pool> <pairs> <name>
      The surrogate's verdicts (rl/assign_surrogate.py) against the kernel's, item by item and run by run.
      Prints the table, exits 1 on any disagreement.
An assignment is an ordered list of {"c": candidate}, at most one candidate per port pair. Four kinds, in turn:
full-random (every port pair, random order, random candidate), full-greedy (the same, but each takes a random
candidate the surrogate accepts when there is one), subset-random and subset-greedy (5 to 24 port pairs)."""
import json
import os
import random
import sys
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
from assign_surrogate import Surrogate, load_pairs, load_pool  # noqa: E402

ER = os.path.join(REPO, "build", "er")
KINDS = ["full-random", "full-greedy", "subset-random", "subset-greedy"]


def pool_path(name):
    return os.path.join(ER, "pool.%s.json" % name)


def pairs_path(name):
    return os.path.join(ER, "pairs.%s.json" % name)


def opt(rest, name, default):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = int(rest[i + 1])
    del rest[i:i + 2]
    return v


def load(pool, pairs):
    p = load_pool(pool_path(pool))
    table, head = load_pairs(pairs_path(pairs))
    return p, Surrogate(p, table), head


def plan(pool, pairs, name, seed, n):
    p, sur, _ = load(pool, pairs)
    by_pair = {}
    for c in p["cands"]:
        by_pair.setdefault(c["pair"], []).append(c["id"])
    runs = sorted(by_pair)
    rnd = random.Random(seed)
    out = []
    kinds = Counter()
    for i in range(n):
        kind = KINDS[i % 4]
        kinds[kind] += 1
        chosen = list(runs)
        rnd.shuffle(chosen)
        if kind.startswith("subset"):
            chosen = chosen[:rnd.randint(5, min(24, len(runs)))]
        acc = []
        items = []
        for r in chosen:
            opts = list(by_pair[r])
            rnd.shuffle(opts)
            pick = opts[0]
            if kind.endswith("greedy"):
                for c in opts:
                    if sur.check(c, acc)[0]:
                        pick = c
                        break
            items.append({"c": pick})
            if sur.check(pick, acc)[0]:
                acc.append(pick)
        out.append(items)
    path = os.path.join(ER, "assigns.%s.json" % name)
    if os.path.exists(path):
        sys.exit("exists: %s. Keep it and pick another name." % path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("wrote %s: %d assignments %s, %d items" % (path, len(out), dict(kinds), sum(len(a) for a in out)))


def compare(pool, pairs, name):
    p, sur, head = load(pool, pairs)
    with open(os.path.join(ER, "assigns.%s.json" % name), encoding="utf-8") as f:
        assigns = json.load(f)
    with open(os.path.join(ER, "assign.%s.jsonl" % name), encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    if len(real) != len(assigns):
        sys.exit("assign.%s.jsonl has %d rows, assigns has %d" % (name, len(real), len(assigns)))
    n_item = n_acc = n_rej = n_rc = n_rc_fail = 0
    dis_seq, dis_rc, dis_code = [], [], []
    rej_by = Counter()
    sur_rej_by = Counter()
    clean = 0
    fill_rej_assign = set()
    t_ingest = t_recheck = 0.0
    for i, (a, r) in enumerate(zip(assigns, real)):
        order = [x["c"] for x in a]
        rows, acc = sur.sequential(order)
        items = r["items"]
        if [x["c"] for x in items] != order:
            sys.exit("assignment %d: the kernel's items are not the plan's" % i)
        for (c, ok, why), it in zip(rows, items):
            n_item += 1
            n_acc += it["ok"]
            n_rej += not it["ok"]
            if not it["ok"]:
                rej_by[it["code"]] += 1
                if it["code"] == "C-FILL":
                    fill_rej_assign.add(i)
            if not ok:
                sur_rej_by[why] += 1
            if ok != it["ok"]:
                dis_seq.append((i, c, ok, it))
            elif not ok and why != it["code"]:
                dis_code.append((i, c, why, it["code"]))
        rc = sur.recheck(acc)
        real_rc = {x["c"]: x for x in r["recheck"]}
        if sorted(real_rc) != sorted(acc):
            dis_seq.append((i, "accepted set", sorted(acc), sorted(real_rc)))
            continue
        all_ok = True
        for c, (ok, why) in rc.items():
            n_rc += 1
            n_rc_fail += not ok
            all_ok &= ok
            if ok != real_rc[c]["ok"]:
                dis_rc.append((i, c, ok, real_rc[c]))
        clean += all_ok
        t_ingest += r["t_ingest"]
        t_recheck += r["t_recheck"]
    print("G2 %s: %d assignments, %d items" % (name, len(assigns), n_item))
    print("  sequential: real accept %d reject %d %s" % (n_acc, n_rej, dict(rej_by)))
    print("  sequential: surrogate reject %s" % dict(sur_rej_by))
    print("  recheck: %d runs, real-verified fail %d; assignments whose every accepted run rechecks ok: %d of %d"
          % (n_rc, n_rc_fail, clean, len(assigns)))
    print("  assignments with a C-FILL reject: %d" % len(fill_rej_assign))
    print("  first-failing-check differs (both reject, informational): %d" % len(dis_code))
    print("  closest C-FILL ratio to its limit + eps: %.3g" % sur.closest)
    print("  kernel clock: ingest %.1f s, recheck %.1f s" % (t_ingest, t_recheck))
    print("  DISAGREE sequential %d, recheck %d" % (len(dis_seq), len(dis_rc)))
    for x in dis_seq[:10]:
        print("   seq", x)
    for x in dis_rc[:10]:
        print("   recheck", x)
    return 1 if dis_seq or dis_rc else 0


def main():
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "plan":
        rest = a[4:]
        seed = opt(rest, "--seed", 1)
        n = opt(rest, "--n", 200)
        if rest:
            sys.exit(__doc__)
        return plan(a[1], a[2], a[3], seed, n)
    if len(a) == 4 and a[0] == "compare":
        return compare(a[1], a[2], a[3])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
