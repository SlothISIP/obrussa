"""The M-1a summary of a root of family ships, read from the files in it (docs/orders/m1a-family-order.md).
  python scripts/m1a_collect.py <root> [--out summary.json]
For every ship directory <root>/<family>-n<cell>-s<seed>/: the generator's parameters (read from the scene file), the sha256 prefixes
of the scene and groups files, the boxes and runs, and, where the directory has them, the pool (candidates, runs with a candidate,
failure codes), the S-1 audit's lines (none for a clean ship), the single-candidate assignments (candidates signed alone) and the tiered pair table (rows, failing rows, density).
The family and the seed come from the ship's name (the scene file records neither a seed nor the default family, so that the
frozen ships of S-1a and S-1b stay as they were). Prints one line per ship; writes <root>/summary.json unless --out names another path; never overwrites."""
import hashlib
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
sys.path.insert(0, os.path.join(REPO, "tests"))
from assign_surrogate import load_pairs  # noqa: E402
import families  # noqa: E402
import test_ship_gen  # noqa: E402     the S-1 audit, which reads the scene and the groups files and not the generator's objects


def sha16(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def one(d, ship):
    with open(os.path.join(d, ship + ".scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    p = scene["params"]
    m = re.match(r"(f\d+)-n(\d+)-s(\d+)$", ship)
    if not m:
        sys.exit("%s: not <family>-n<cell>-s<seed>" % ship)
    row = {"ship": ship, "family": m.group(1), "cell": int(m.group(2)), "seed": int(m.group(3)), "zones": p["zones"],
           "loads": p["loads"], "waste": p.get("waste", 0), "long": bool(p.get("long")), "boxes": len(scene["boxes"]),
           "runs": len(scene["cables"]), "scene_sha": sha16(os.path.join(d, ship + ".scene.json")),
           "groups_sha": sha16(os.path.join(d, ship + ".groups.json"))}
    with open(os.path.join(d, ship + ".groups.json"), encoding="utf-8") as f:
        groups = json.load(f)["groups"]
    row["audit"] = test_ship_gen.audit(scene, groups, p["zones"], p["loads"], families.family(row["family"]))
    pool_f = os.path.join(d, "pool.p1.json")
    if os.path.exists(pool_f):
        with open(pool_f, encoding="utf-8") as f:
            pool = json.load(f)
        runs_with = {c["pair"] for c in pool["cands"]}
        fails = Counter()
        for pr in pool["pairs"]:
            for code, n in pr.get("fail", {}).items():
                fails[code] += n
        row["pool"] = {"cands": len(pool["cands"]), "runs_with_cand": len(runs_with), "fail": dict(sorted(fails.items())),
                       "cost": {k: pool.get("cost", {}).get(k) for k in ("n_dup", "n_ok", "n_try", "cells_max")}}
    single = os.path.join(d, "assign.s1.jsonl")
    if os.path.exists(single):
        with open(single, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        ok = sum(1 for r in rows if len(r["items"]) == 1 and r["items"][0]["ok"] and len(r["recheck"]) == 1 and r["recheck"][0]["ok"])
        row["single"] = {"assignments": len(rows), "signed_alone": ok}
    tab = os.path.join(d, "pairs.t1-t.json")
    if os.path.exists(tab):
        table, _ = load_pairs(tab)
        fails = [r for r in table.values() if not r[0]]
        row["table"] = {"rows": len(table), "fail": len(fails), "density": round(len(fails) / max(1, len(table)), 4)}
    return row


def main():
    a = sys.argv[1:]
    out = None
    if "--out" in a:
        i = a.index("--out")
        out = a[i + 1]
        del a[i:i + 2]
    if len(a) != 1:
        sys.exit(__doc__)
    root = a[0]
    rows = []
    for ship in sorted(os.listdir(root)):
        d = os.path.join(root, ship)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, ship + ".scene.json")):
            rows.append(one(d, ship))
    for r in rows:
        pool = r.get("pool")
        single = r.get("single")
        table = r.get("table")
        print("%-14s %s zones %2d loads %2d runs %4d boxes %5d  scene %s groups %s audit %d%s%s%s" % (
            r["ship"], r["family"], r["zones"], r["loads"], r["runs"], r["boxes"], r["scene_sha"], r["groups_sha"], len(r["audit"]),
            "  pool %d cands, %d/%d runs, fail %s" % (pool["cands"], pool["runs_with_cand"], r["runs"], pool["fail"]) if pool else "",
            "  signed alone %d/%d" % (single["signed_alone"], single["assignments"]) if single else "",
            "  table %d rows, %d fail, density %.4f" % (table["rows"], table["fail"], table["density"]) if table else ""))
    path = out or os.path.join(root, "summary.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"ships": rows}, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
