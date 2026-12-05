"""K-1 audit of the tiers: a seeded sample of a pair matrix's decided pairs through the exact tier
(docs/orders/k1-pool-order.md).
  python scripts/k1_audit.py <pool> <pairs> <name> [--n-deep N] [--n-far N] [--seed S]
<pairs> is a full matrix (PairwiseCandidates --all). N tier-3 rows and N tier-0..2 rows (default 3000 each, seed 1)
are drawn, run again with `exact` into build/er/pairs.<name>.json (the sample list is
build/er/audit.<name>.pairs.json), and every verdict is compared with the matrix's. Tier-4 rows are exact already.
Exits 1 on any disagreement in ok. The failing-check label is compared and printed, not gated."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import k1_run  # noqa: E402

ER = k1_run.ER


def opt(rest, name, default):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = int(rest[i + 1])
    del rest[i:i + 2]
    return v


def main():
    a = sys.argv[1:]
    if len(a) < 3:
        sys.exit(__doc__)
    pool, pairs, name, rest = a[0], a[1], a[2], a[3:]
    n_deep = opt(rest, "--n-deep", 3000)
    n_far = opt(rest, "--n-far", 3000)
    seed = opt(rest, "--seed", 1)
    if rest:
        sys.exit(__doc__)
    with open(os.path.join(ER, "pairs.%s.json" % pairs), encoding="utf-8") as f:
        table = json.load(f)
    rows = table["rows"]
    deep = [r for r in rows if r[3] == 3]
    far = [r for r in rows if r[3] < 3]
    rnd = random.Random(seed)
    pick = rnd.sample(deep, min(n_deep, len(deep))) + rnd.sample(far, min(n_far, len(far)))
    lst = os.path.join(ER, "audit.%s.pairs.json" % name)
    if os.path.exists(lst):
        sys.exit("exists: %s. Keep it and pick another name." % lst)
    with open(lst, "w", encoding="utf-8") as f:
        json.dump([[r[0], r[1]] for r in pick], f)
    code = k1_run.oneshot("PairwiseCandidates", {
        "path": k1_run.fwd(k1_run.SCENE), "pool": k1_run.fwd(os.path.join(ER, "pool.%s.json" % pool)),
        "out": k1_run.fwd(os.path.join(ER, "pairs.%s.json" % name)), "exact": True,
        "pairs_file": k1_run.fwd(lst)})
    if code != 0:
        sys.exit(code)
    with open(os.path.join(ER, "pairs.%s.json" % name), encoding="utf-8") as f:
        ex = json.load(f)
    want = {(r[0], r[1]): r for r in pick}
    n = {3: [0, 0, 0], 0: [0, 0, 0]}  # tier group -> rows, ok-disagree, label-disagree
    bad = []
    for r in ex["rows"]:
        m = want[(r[0], r[1])]
        g = 3 if m[3] == 3 else 0
        n[g][0] += 1
        if bool(r[2]) != bool(m[2]):
            n[g][1] += 1
            bad.append((m[:5], r[:5]))
        elif r[4] != m[4]:
            n[g][2] += 1
    print("audit %s (seed %d): deep %d rows, ok differs %d, check label differs %d; far %d rows, ok differs %d, "
          "check label differs %d; exact timeouts %d" % (name, seed, n[3][0], n[3][1], n[3][2], n[0][0], n[0][1],
                                                          n[0][2], ex["n_timeout"]))
    for b in bad[:10]:
        print("  DISAGREE", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
