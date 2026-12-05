"""M-1b: the frozen data of the assignment agent (docs/orders/m1b-data-order.md).
  python rl/as1.py cells [split [runs]]          the cells of the plan, one per line: name family runs seed split
  python rl/as1.py record <root> <cell>          the manifest record of one cell directory (printed)
  python rl/as1.py manifest <root> <out> [--labels <labels.json>]
        the manifest of every cell of the plan under <root>: the sha256 of the files, the canonical pool digest, the counts,
        the sha256 of the kernel executable and of the rule pack. Never overwrites.
  python rl/as1.py check <root> <manifest>       hash the files again and compare (exit 1 on any difference)
  python rl/as1.py same <root-a> <root-b> <cell> two builds of one cell (the reproduction): the scene, the canonical pool digest and the table
        digest and counts have to be equal (exit 1 otherwise); the layer counts are reported.
  python rl/as1.py labels <root> <out>           the labels of the fit and val cells (m0b.a1.json of each) as one file. Never overwrites.
The plan is a function of bench/ship/families.json: the splits, the families, the seeds and the number of seeds a scale takes.
A cell is named <family>-n<runs>-s<seed>. The test cells are the held-out families on the sealed seeds; `refuse` keeps a loader
away from them until the one test of a split opens them (`allow=True`), the way rl/tn_poly.refuse does for the tray-net test."""
import hashlib
import json
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = os.path.join(REPO, "bench", "ship", "families.json")
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
PACK = os.path.join(REPO, "packs", "marine.dnv.v1.json")
TIMING = ("t_solve", "t_verify")          # the keys of a candidate two builds of one pool do not agree on
POOL_TAG, TABLE_TAG = "l2", "n1"          # the tags the ladder scripts write (m0b_ladder.sh)
LABEL = "a1"                              # scripts/m0b_run.py methods <cell> l2 n1 a1 writes m0b.a1.json: the labels of a fit or val cell

# split -> (family role, seed list of the registry, {runs: how many of the first seeds of the list})
PLAN = {
    "fit":  ("train",   "fit",     {25: 6, 100: 3}),
    "val":  ("train",   "val",     {25: 2, 100: 2}),
    "test": ("heldout", "heldout", {25: 6, 100: 4, 250: 2, 500: 1}),
}
SPLITS = ("fit", "val", "test")
_NAME = re.compile(r"^(f\d+)-n(\d+)-s(\d+)$")


def registry(path=None):
    with open(path or FAMILIES, encoding="utf-8") as f:
        return json.load(f)


def cells(reg=None):
    """The ordered cells of the plan: split, then runs ascending, then family, then seed."""
    reg = reg or registry()
    out = []
    for split in SPLITS:
        role, seeds_key, runs = PLAN[split]
        fams = sorted(n for n, f in reg["families"].items() if f["role"] == role)
        for n in sorted(runs):
            for fam in fams:
                for seed in reg["seeds"][seeds_key][:runs[n]]:
                    out.append({"name": "%s-n%d-s%d" % (fam, n, seed), "family": fam, "runs": n, "seed": seed, "split": split})
    return out


def parse(name):
    m = _NAME.match(name)
    if not m:
        raise ValueError("not a cell name: %r" % name)
    return m.group(1), int(m.group(2)), int(m.group(3))


def split_of(name, reg=None):
    """The split a cell of the plan is in, or None."""
    for c in cells(reg):
        if c["name"] == name:
            return c["split"]
    return None


def sealed(name, reg=None):
    """A cell is sealed when its family is a held-out one or its seed is a held-out one, in the plan or not."""
    reg = reg or registry()
    fam, _n, seed = parse(name)
    return reg["families"][fam]["role"] == "heldout" or seed in reg["seeds"]["heldout"]


def refuse(path, allow=False, reg=None):
    """Stop a loader at a sealed path: a directory or file named after a sealed cell, or a directory named `test`."""
    if allow:
        return
    reg = reg or registry()
    for part in str(path).replace("\\", "/").split("/"):
        p = part.split(".")[0] if _NAME.match(part.split(".")[0]) else part
        if p == "test" or (_NAME.match(p) and sealed(p, reg)):
            raise SystemExit("refusing sealed test path: " + str(path))


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def strip_pool(pool):
    """The part of a pool two builds of the same kernel agree on: no cost block, no timings (scripts/m0b_pool.strip)."""
    out = {k: v for k, v in pool.items() if k != "cost"}
    out["cands"] = [{k: v for k, v in c.items() if k not in TIMING} for c in pool["cands"]]
    out["pairs"] = pool["pairs"]
    return out


def pool_digest(pool):
    blob = json.dumps(strip_pool(pool), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def covered(d, name):
    """The files a cell's freeze covers: the scene as it was made, the .obrussa built from it, the pool and the tables."""
    keep = []
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if not os.path.isfile(p):
            continue
        if n in (name + ".scene.json", name + ".groups.json", name + ".obrussa", name + ".obrussa.pairs.json", "m0b.%s.json" % LABEL) or \
                n.startswith(("pool.", "pairs.", "near.", "table.", "audit.")):
            keep.append(n)
    return keep


def record(root, name):
    """What one cell directory is made of and what came out of it."""
    d = os.path.join(root, name)
    fam, runs, seed = parse(name)
    with open(os.path.join(d, name + ".scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    pool_f = os.path.join(d, "pool.%s.json" % POOL_TAG)
    tab_f = os.path.join(d, "table.%s.json" % TABLE_TAG)
    with open(pool_f, encoding="utf-8") as f:
        pool = json.load(f)
    with open(tab_f, encoding="utf-8") as f:
        tab = json.load(f)
    fails = {}
    for pr in pool["pairs"]:
        for code, n in pr.get("fail", {}).items():
            fails[code] = fails.get(code, 0) + n
    files = {n: {"sha256": sha_file(os.path.join(d, n)), "bytes": os.path.getsize(os.path.join(d, n))} for n in covered(d, name)}
    rec = {"name": name, "family": fam, "runs_target": runs, "seed": seed, "params": scene["params"],
           "n_run": len(pool["pairs"]), "n_box": len(scene["boxes"]), "n_port": len(scene["ports"]),
           "n_cand": len(pool["cands"]), "runs_with_cand": len({c["pair"] for c in pool["cands"]}),
           "fail": dict(sorted(fails.items())), "pool_digest": pool_digest(pool),
           "table": {"rows": tab["rows"], "fail_rows": len(tab["fail"]), "rows_digest": tab["rows_digest"],
                     "unordered_kept": tab.get("unordered_kept"), "tiers": tab["tiers"], "n_timeout": tab["n_timeout"],
                     "audit": tab["audit"]},
           "files": files}
    return rec


def labels_of(root, names):
    """The label file of each cell: every method's routed count, the best known assignment (BK) and what it is."""
    out = {}
    for name in names:
        with open(os.path.join(root, name, "m0b.%s.json" % LABEL), encoding="utf-8") as f:
            r = json.load(f)
        bk = r["bk"]
        ran = {m: v for m, v in sorted(r["methods"].items()) if "skipped" not in v}
        out[name] = {"runs": r["runs"], "cands": r["cands"], "conflicts": r["conflicts"], "fill_rows": r["fill_rows"],
                     "budget_s": r["budget_s"], "bk_time_s": r["bk_time_s"], "h_best": r["h_best"],
                     "b_star": r["b_star"], "headroom": r["headroom"],
                     "bk": {"routed": bk["routed"], "bound": bk["bound"], "proved_optimal": bk["proved_optimal"],
                            "method": bk["method"], "sol": sorted(r["methods"][bk["method"]]["sol"])},
                     "routed": {m: v["routed"] for m, v in ran.items()},
                     "valid": {m: v["valid"] for m, v in ran.items()},
                     "skipped": sorted(m for m in r["methods"] if m not in ran)}
    return out


def manifest(root, names, labels=None):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    recs = [record(root, n) for n in names]
    out = {"format": "obrussa-as1-manifest", "version": 1, "git_head": head, "exe_sha256": sha_file(EXE),
           "pack_sha256": sha_file(PACK), "families_sha256": sha_file(FAMILIES), "pool_tag": POOL_TAG, "table_tag": TABLE_TAG,
           "plan": {s: {str(n): k for n, k in PLAN[s][2].items()} for s in SPLITS}, "cells": recs}
    if labels:
        out["labels_sha256"] = sha_file(labels)
    return out


def check(root, man):
    """Hash every file of the manifest again: the names that differ, appear or are gone."""
    diff = []
    for rec in man["cells"]:
        d = os.path.join(root, rec["name"])
        have = {n: {"sha256": sha_file(os.path.join(d, n)), "bytes": os.path.getsize(os.path.join(d, n))} for n in covered(d, rec["name"])}
        diff += ["%s/%s" % (rec["name"], n) for n in sorted(set(have) ^ set(rec["files"]))]
        diff += ["%s/%s" % (rec["name"], n) for n in sorted(rec["files"]) if n in have and have[n] != rec["files"][n]]
    return diff


SAME_GATE = ("scene_sha256", "groups_sha256", "pairs_sha256", "pool_digest", "rows_digest", "n_cand", "runs_with_cand", "rows",
             "fail_rows", "fail")
SAME_INFO = ("tiers", "unordered_kept")


def same(root_a, root_b, name):
    """Two builds of one cell (other root, other shard layout): key -> equal, for the keys the reproduction gates (SAME_GATE) and the
    ones it only reports (SAME_INFO)."""
    ra, rb = record(root_a, name), record(root_b, name)

    def pick(r):
        f = r["files"]
        d = {"scene_sha256": f[name + ".scene.json"]["sha256"], "groups_sha256": f[name + ".groups.json"]["sha256"],
             "pairs_sha256": f[name + ".obrussa.pairs.json"]["sha256"], "pool_digest": r["pool_digest"], "n_cand": r["n_cand"],
             "runs_with_cand": r["runs_with_cand"], "fail": r["fail"], "rows_digest": r["table"]["rows_digest"],
             "rows": r["table"]["rows"], "fail_rows": r["table"]["fail_rows"], "tiers": r["table"]["tiers"],
             "unordered_kept": r["table"]["unordered_kept"]}
        return d
    pa, pb = pick(ra), pick(rb)
    return {k: pa[k] == pb[k] for k in SAME_GATE + SAME_INFO}


def load_cell(root, name, allow_test=False):
    """The sparse instance of a cell (rl/assign_sparse.load_near); a sealed cell only with allow_test."""
    refuse(os.path.join(root, name), allow_test)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import assign_sparse
    d = os.path.join(root, name)
    return assign_sparse.load_near(os.path.join(d, "pool.%s.json" % POOL_TAG), os.path.join(d, "table.%s.json" % TABLE_TAG))


def main():
    a = sys.argv[1:]
    if a[:1] == ["cells"] and len(a) <= 3:
        for c in cells():
            if len(a) > 1 and c["split"] != a[1]:
                continue
            if len(a) > 2 and c["runs"] != int(a[2]):
                continue
            print(c["name"], c["family"], c["runs"], c["seed"], c["split"])
        return 0
    if a[:1] == ["record"] and len(a) == 3:
        print(json.dumps(record(a[1], a[2]), indent=1, sort_keys=True))
        return 0
    if a[:1] == ["manifest"] and len(a) in (3, 5):
        labels = a[4] if len(a) == 5 and a[3] == "--labels" else None
        if len(a) == 5 and not labels:
            sys.exit(__doc__)
        if os.path.exists(a[2]):
            sys.exit("exists: " + a[2])
        out = manifest(a[1], [c["name"] for c in cells()], labels)
        with open(a[2], "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote %s: %d cells, exe %s, pack %s" % (a[2], len(out["cells"]), out["exe_sha256"][:16], out["pack_sha256"][:16]))
        return 0
    if a[:1] == ["labels"] and len(a) == 3:
        if os.path.exists(a[2]):
            sys.exit("exists: " + a[2])
        out = labels_of(a[1], [c["name"] for c in cells() if c["split"] in ("fit", "val")])
        with open(a[2], "w", encoding="utf-8", newline="\n") as f:
            json.dump({"format": "obrussa-as1-labels", "version": 1, "label": LABEL, "cells": out}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote %s: %d cells, %d proved optimal" % (a[2], len(out), sum(1 for v in out.values() if v["bk"]["proved_optimal"])))
        return 0
    if a[:1] == ["same"] and len(a) == 4:
        eq = same(a[1], a[2], a[3])
        for k, v in eq.items():
            print("%-15s %s%s" % (k, "same" if v else "DIFFERS", "" if k in SAME_GATE else "  (reported)"))
        return 0 if all(eq[k] for k in SAME_GATE) else 1
    if a[:1] == ["check"] and len(a) == 3:
        with open(a[2], encoding="utf-8") as f:
            man = json.load(f)
        diff = check(a[1], man)
        for n in diff:
            print("DIFFERS", n)
        print("manifest check: %d cells, %d differ" % (len(man["cells"]), len(diff)))
        return 1 if diff else 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
