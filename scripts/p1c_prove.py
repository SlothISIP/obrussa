"""P-1c proof: the pool, the pair table and the assignment check on the pipe test scene pt1 (docs/orders/p1c-pipe-pool-order.md).
  python scripts/p1c_prove.py <name> [--n N] [--seed S] [--k K] [--fill-max F]
Works in build/p1c/<name>/ and never overwrites: the directory must not exist. Steps, one after the other:
  1. BuildScene bench/er/pt1.scene.json -> pt1.obrussa.
  2. CandidatePool (k K, one lane) -> pool.json; prints, per port pair, sequences, candidates and failure codes.
  3. PairwiseCandidates --all twice, tiered and exact (every pair through verify_run_pair); the verdicts must agree.
  4. N random assignments (four kinds in turn: full or subset of the port pairs, random or greedy on the surrogate),
     each through AssignCheck (ingest in order, then every accepted run verified again against the document);
     the surrogate's verdict (rl/assign_surrogate.py) must equal the kernel's item by item and run by run.
--fill-max F: the pack's tray fill limit for the pool (a tighter one makes C-FILL bind; K-1 used -0.03).
Exit 1 on any disagreement."""
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
from assign_surrogate import Surrogate, load_pairs, load_pool  # noqa: E402

EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
SCENE = os.path.join(REPO, "bench", "er", "pt1.scene.json")
KINDS = ["full-random", "full-greedy", "subset-random", "subset-greedy"]


def fwd(p):
    return p.replace("\\", "/")


def kernel(cmd, payload):
    env = dict(os.environ)
    # Without the OCCT DLLs first on PATH the kernel dies with 0xC0000135 and prints nothing.
    env["PATH"] = os.path.join(REPO, ".deps", "occt", "Library", "bin") + os.pathsep + env.get("PATH", "")
    p = subprocess.run([EXE, "--oneshot", cmd, json.dumps(payload)], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    try:
        ans = json.loads(p.stdout)
    except ValueError:
        sys.exit("%s: no answer (exit %s) %s" % (cmd, p.returncode, p.stderr[:300]))
    if not ans.get("ok"):
        sys.exit("%s: %s %s" % (cmd, ans.get("code"), ans.get("error")))
    return ans


def opt(rest, name, default, cast=int):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def plan(pool, sur, rnd, n):
    by_pair = {}
    for c in pool["cands"]:
        by_pair.setdefault(c["pair"], []).append(c["id"])
    runs = sorted(by_pair)
    out = []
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
            items.append({"c": pick})
            if sur.check(pick, acc)[0]:
                acc.append(pick)
        out.append(items)
    return out


def compare(assigns, real, sur):
    n_item = n_acc = n_rc = n_rc_fail = 0
    dis_seq, dis_rc, dis_code = [], [], []
    rej_by, sur_rej_by, clean = Counter(), Counter(), 0
    for i, (a, r) in enumerate(zip(assigns, real)):
        order = [x["c"] for x in a]
        rows, acc = sur.sequential(order)
        items = r["items"]
        if [x["c"] for x in items] != order:
            sys.exit("assignment %d: the kernel's items are not the plan's" % i)
        for (c, ok, why), it in zip(rows, items):
            n_item += 1
            n_acc += it["ok"]
            if not it["ok"]:
                rej_by[it["code"]] += 1
            if not ok:
                sur_rej_by[why] += 1
            if ok != it["ok"]:
                dis_seq.append((i, c, ok, it))
            elif not ok and why != it["code"]:
                dis_code.append((i, c, why, it["code"]))
        real_rc = {x["c"]: x for x in r["recheck"]}
        if sorted(real_rc) != sorted(acc):
            dis_seq.append((i, "accepted set", sorted(acc), sorted(real_rc)))
            continue
        all_ok = True
        for c, (ok, why) in sur.recheck(acc).items():
            n_rc += 1
            n_rc_fail += not ok
            all_ok &= ok
            if ok != real_rc[c]["ok"]:
                dis_rc.append((i, c, ok, real_rc[c]))
        clean += all_ok
    print("  %d assignments, %d items: kernel accepts %d, rejects %s" % (len(assigns), n_item, n_acc, dict(rej_by)))
    print("  surrogate rejects %s" % dict(sur_rej_by))
    print("  recheck: %d runs, %d fail; assignments whose every accepted run rechecks ok: %d of %d"
          % (n_rc, n_rc_fail, clean, len(assigns)))
    print("  first failing check differs where both reject (informational): %d" % len(dis_code))
    print("  closest C-FILL ratio to its edge (limit + eps): %.3g" % sur.closest)
    print("  DISAGREE sequential %d, recheck %d" % (len(dis_seq), len(dis_rc)))
    for x in dis_seq[:10]:
        print("   seq", x)
    for x in dis_rc[:10]:
        print("   recheck", x)
    return len(dis_seq) + len(dis_rc)


def main():
    a = sys.argv[1:]
    if not a or a[0].startswith("-"):
        sys.exit(__doc__)
    name, rest = a[0], a[1:]
    n = opt(rest, "--n", 200)
    seed = opt(rest, "--seed", 1)
    k = opt(rest, "--k", 8)
    fill_max = opt(rest, "--fill-max", None, float)
    if rest:
        sys.exit(__doc__)
    d = os.path.join(REPO, "build", "p1c", name)
    if os.path.exists(d):
        sys.exit("exists: %s. Keep it and pick another name." % d)
    os.makedirs(d)
    scene, pool_f = os.path.join(d, "pt1.obrussa"), os.path.join(d, "pool.json")
    kernel("BuildScene", {"scene": fwd(SCENE), "out": fwd(scene)})
    with open(scene + ".pairs.json", encoding="utf-8") as f:
        tags = [e["tag"] for e in json.load(f)["pairs"]]
    payload = {"path": fwd(scene), "out": fwd(pool_f), "k": k, "lanes": 1}
    if fill_max is not None:
        payload["fill_max"] = fill_max
    t0 = time.perf_counter()
    ans = kernel("CandidatePool", payload)
    pool = load_pool(pool_f)
    print("pool: %d candidates in %.1f s, cost %s" % (len(pool["cands"]), time.perf_counter() - t0,
                                                    {x: round(v, 3) for x, v in ans["extra"].items()
                                                     if x.startswith(("n_", "t_"))}))
    for e in pool["pairs"]:
        print("  pair %d %-4s %-5s n_seq %s n_ok %s fail %s" % (e["pair"], tags[e["pair"]], e.get("kind", "cable"),
                                                              e.get("n_seq"), e.get("n_ok"), e.get("fail", e.get("early"))))
    tables = {}
    for arm, extra in (("tiered", {}), ("exact", {"exact": True})):
        out = os.path.join(d, "pairs.%s.json" % arm)
        t0 = time.perf_counter()
        a2 = kernel("PairwiseCandidates", dict({"path": fwd(scene), "pool": fwd(pool_f), "out": fwd(out), "all": True},
                                               **extra))
        tables[arm], head = load_pairs(out)
        tiers = {t: a2["extra"]["n_t%d" % t] for t in range(5)}
        print("pairs %-6s: %d rows in %.1f s, fail %d, tiers %s, timeouts %d"
              % (arm, len(tables[arm]), time.perf_counter() - t0, a2["extra"]["n_fail"], tiers, a2["extra"]["n_timeout"]))
    dis = [key for key in tables["tiered"] if tables["tiered"][key][0] != tables["exact"][key][0]]
    check_by = Counter(r[2] for r in tables["exact"].values() if not r[0])
    print("pair table: tiered vs exact disagree %d; exact fails by check %s" % (len(dis), dict(check_by)))
    sur = Surrogate(pool, tables["tiered"])
    assigns = plan(pool, sur, random.Random(seed), n)
    af = os.path.join(d, "assigns.json")
    with open(af, "w", encoding="utf-8") as f:
        json.dump(assigns, f)
    out = os.path.join(d, "assign.jsonl")
    t0 = time.perf_counter()
    kernel("AssignCheck", {"path": fwd(scene), "pool": fwd(pool_f), "out": fwd(out), "assigns_file": fwd(af)})
    print("AssignCheck: %d assignments in %.1f s" % (len(assigns), time.perf_counter() - t0))
    with open(out, encoding="utf-8") as f:
        real = [json.loads(line) for line in f if line.strip()]
    if len(real) != len(assigns):
        sys.exit("assign.jsonl has %d rows, the plan %d" % (len(real), len(assigns)))
    bad = compare(assigns, real, sur)
    print("RESULT %s" % ("OK" if not bad and not dis else "DISAGREE"))
    return 1 if bad or dis else 0


if __name__ == "__main__":
    sys.exit(main())
