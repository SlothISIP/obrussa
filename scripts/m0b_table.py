"""M-0b: the near pair table of a ship pool (docs/orders/m0b-scale-order.md).
  python scripts/m0b_table.py <ship> <pool-tag> <tab-tag> [--shards 8] [--parallel 8] [--audit N] [--seed S] [--dense]
         [--split-groups 1]
  python scripts/m0b_table.py compare <near-table> <dense-table>
The pairs the kernel has to be asked about are the near pairs (rl/assign_near.py: a segment-box gap under the pair's far,
the same redundancy group, or a waste-potable plan-view gap under the pack's reach). Both orders of each near pair go
to PairwiseCandidates as an explicit `pairs_file`, in --shards groups, --parallel of them at a time. A shard is a contiguous
block of the sorted rows (a row of two candidates of one redundancy group goes to a shard that owns the group, see `deal`;
--split-groups N spreads a group's rows over N shards that each own it), and
the kernel is handed a sub-pool of the candidates its rows name, not the whole pool (see `subpool`: its memory follows the pool it
loads, 2.1 GB for a 250-run pool, 0.4 GB for a 1/64 block of it). Every other pair of
candidates of different runs is a pass by the kernel's own far tiers and has no row. The failing rows of all the shards are merged
into build/ship/<ship>/table.<tab-tag>.json (the shard files pairs.<tab-tag>.s<k>.json stay).
--audit N asks the kernel, with no far tier (`exact`), about N omitted ordered pairs, drawn at random with --seed, half of
them from the omitted pairs that have a water run (the kernel never far-tiers those); every one has to pass.
--dense asks about every pair of candidates of different runs instead (small pools only: a 25-run pool is 40,000 rows); `compare`
says whether a near table and a dense table of the same pool have the same failing pairs (the first failing check's name
is counted apart: it is a reference value, not a gate).
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>/); never overwrites. Prints one JSON line."""
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import ship_run  # noqa: E402
import assign_near  # noqa: E402

MAX_ARG = 30000        # the Windows command line holds 32767 characters; the payload goes on it


def ship_inputs(d, ship, pool):
    """What near_pairs needs besides the pool: (sys_of_run, od_of_spec, pack dict, groups {cand id: group})."""
    with open(os.path.join(d, ship + ".scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    with open(os.path.join(REPO, "packs", scene["pack"] + ".json"), encoding="utf-8") as f:
        pack = json.load(f)
    specs = {s["name"]: s for s in scene["specs"]}
    side = ship_run.load_sidecar(ship)
    sys_of_run = {i: specs[scene["cables"][i]["spec"]]["sys"] for i in range(len(side))}
    od_of_spec = {pr["spec_id"]: specs[scene["cables"][i]["spec"]]["od_mm"] for i, pr in enumerate(side)}
    g_of_pair = ship_run.pair_groups(ship)
    groups = {c["id"]: g_of_pair[c["pair"]] for c in pool["cands"] if c["pair"] in g_of_pair}
    return sys_of_run, od_of_spec, pack, groups


def sha16_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def shard_groups(groups, rows, owned=None):
    """The `groups` payload of one shard: the candidates of its rows only, the group names shortened. `owned`: only the
    candidates of these groups are named (None: all of them)."""
    ids = {n for r in rows for n in r}
    names = {}
    out = {}
    for c in sorted(ids):
        g = groups.get(c)
        if g is not None and (owned is None or g in owned):
            out[str(c)] = names.setdefault(g, "g%d" % len(names))
    return out


def deal(ordered, groups, shards, split=1):
    """(rows per shard, owned groups per shard). The kernel reads `groups` for one thing: whether the two candidates of a row
    are in the same group (C-SEP). So a row of two candidates of one group goes to a shard that owns the group and that shard
    names the groups it owns; a candidate with no name is in no group as far as the kernel can tell, and a pair of different
    groups is not a same-group pair either way. The payload of a shard then holds its own groups' candidates, not every
    grouped candidate of the ship (which at 1000 runs would not fit on a Windows command line). The group of index i is owned
    by the shards (i * split + j) % shards, j < split, and its rows go to them in turn: with split 1 (the default) one shard
    holds all of a group's rows. Those rows are all near and all exact (the two runs of a redundancy group run side by
    side), so a union pool's group (2 runs of 84 candidates: 14,112 rows at 290 ms each, N-1) left one shard an hour of work
    while the others took a few minutes; split spreads it. Every other row goes to a contiguous block: the near pairs come
    sorted by their lower candidate, so a block names the candidates of a stretch of the ship and the sub-pool of its shard
    is a small part of the pool."""
    order = {g: i for i, g in enumerate(sorted(set(groups.values())))}
    rows = [[] for _ in range(shards)]
    owned = [set() for _ in range(shards)]
    for g, i in order.items():
        for j in range(split):
            owned[(i * split + j) % shards].add(g)
    free, nth = [], {}
    for n, q in ordered:
        g = groups.get(n)
        if g is not None and g == groups.get(q):
            j = nth.get(g, 0)
            nth[g] = j + 1
            rows[(order[g] * split + j % split) % shards].append((n, q))
        else:
            free.append((n, q))
    for k, r in enumerate(free):
        rows[k * shards // len(free)].append(r)
    return rows, owned


def subpool(pool, rows):
    """(sub-pool, ids, local rows). The kernel reads of a pool the `pairs` (a, b, spec, seed) and, of each candidate, its `pair` and
    `segs`, and it judges a row from the two candidates of the row alone. So a shard is handed a pool of the candidates its
    rows name (in the order of their global index, `ids`) and the rows in the numbers of that pool. The kernel keeps the
    whole pool file as a JSON tree and a sweep of every candidate it checks: its memory follows the pool it is handed."""
    ids = sorted({x for r in rows for x in r})
    loc = {c: i for i, c in enumerate(ids)}
    cands = pool["cands"]
    used = sorted({cands[c]["pair"] for c in ids})
    ploc = {p: i for i, p in enumerate(used)}
    sub = {"format": "obrussa-pool", "ver": 1, "tray_fill_max": pool["tray_fill_max"],
           "pairs": [{k: pool["pairs"][p][k] for k in ("a", "b", "spec", "seed")} for p in used],
           "cands": [{"pair": ploc[cands[c]["pair"]], "segs": cands[c]["segs"]} for c in ids]}
    return sub, ids, [(loc[n], loc[q]) for n, q in rows]


EMPTY_TABLE = {"format": "obrussa-pairs", "ver": 1, "n_fail": 0, "n_timeout": 0, "rows": [],
               **{"n_t%d" % t: 0 for t in range(5)}, **{"t_t%d" % t: 0.0 for t in range(5)}}


def ask_kernel(scene_f, pool, rows, groups, owned, rows_f, out_f, exact=False):
    """PairwiseCandidates on `rows` (global candidate ids) through a sub-pool: (table in the global ids, wall, peak MB).
    rows_f gets the rows, out_f the table; the sub-pool and the local-number files are deleted after."""
    if os.path.exists(out_f):
        sys.exit("exists: %s" % out_f)
    with open(rows_f, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, separators=(",", ":"))
    if not rows:
        tab = dict(EMPTY_TABLE)
        wall = peak = 0.0
    else:
        sub, ids, local = subpool(pool, rows)
        tmp = {"pool": out_f + ".pool", "rows": out_f + ".rows", "out": out_f + ".local"}
        with open(tmp["pool"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(sub, f, separators=(",", ":"))
        with open(tmp["rows"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(local, f, separators=(",", ":"))
        payload = {"path": scene_f, "pool": ship_run.fwd(tmp["pool"]), "out": ship_run.fwd(tmp["out"]),
                   "pairs_file": ship_run.fwd(tmp["rows"]),
                   "groups": shard_groups({i: groups[c] for i, c in enumerate(ids) if c in groups}, local, owned)}
        if exact:
            payload["exact"] = True
        if len(json.dumps(payload)) > MAX_ARG:
            sys.exit("the payload is %d characters; more shards" % len(json.dumps(payload)))
        _ans, wall, peak = ship_run.kernel_retry("PairwiseCandidates", payload)
        with open(tmp["out"], encoding="utf-8") as f:
            tab = json.load(f)
        tab["rows"] = [[ids[r[0]], ids[r[1]]] + r[2:] for r in tab["rows"]]
        for t in tmp.values():
            os.remove(t)
    with open(out_f, "w", encoding="utf-8", newline="\n") as f:
        json.dump(tab, f, separators=(",", ":"))
    return tab, wall, peak


def cmd_compare(near_f, dense_f):
    docs = []
    for pth in (near_f, dense_f):
        with open(pth, encoding="utf-8") as f:
            docs.append(json.load(f))
    near, dense = docs
    if near["pool_sha"] != dense["pool_sha"]:
        sys.exit("the two tables are of different pools")
    fa = {(n, q): why for n, q, why in near["fail"]}
    fb = {(n, q): why for n, q, why in dense["fail"]}
    only_near = sorted(set(fa) - set(fb))
    only_dense = sorted(set(fb) - set(fa))
    why_diff = sum(1 for k in set(fa) & set(fb) if fa[k] != fb[k])
    same = not only_near and not only_dense
    print(json.dumps({"same_fail_rows": same, "near_fail": len(fa), "dense_fail": len(fb), "only_near": only_near[:10],
                      "only_dense": only_dense[:10], "first_check_differs": why_diff, "near_rows": near["rows"],
                      "dense_rows": dense["rows"]}, sort_keys=True))
    return 0 if same else 1


def main():
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "compare":
        return cmd_compare(a[1], a[2])
    if len(a) < 3:
        sys.exit(__doc__)
    ship, pool_tag, tab_tag = a[:3]
    rest = a[3:]
    shards = ship_run.opt(rest, "--shards", 8)
    parallel = ship_run.opt(rest, "--parallel", shards)
    audit_n = ship_run.opt(rest, "--audit", 0)
    seed = ship_run.opt(rest, "--seed", 20260925)
    split = ship_run.opt(rest, "--split-groups", 1)
    if split < 1:
        sys.exit(__doc__)
    dense = "--dense" in rest
    if dense:
        rest.remove("--dense")
    if rest:
        sys.exit(__doc__)
    d = os.path.join(ship_run.SHIP, ship)
    final = os.path.join(d, "table.%s.json" % tab_tag)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    with open(pool_f, encoding="utf-8") as f:
        pool = json.load(f)
    sys_of_run, od_of_spec, pack, groups = ship_inputs(d, ship, pool)
    t0 = time.perf_counter()
    if dense:
        run_of = [c["pair"] for c in pool["cands"]]
        n_c = len(run_of)
        kept = np.array([[i, j] for i in range(n_c) for j in range(i + 1, n_c) if run_of[i] != run_of[j]], np.int64).reshape(-1, 2)
        nstat = {"dense": True, "cands": n_c, "of": int(kept.shape[0])}
    else:
        kept, nstat = assign_near.near_pairs(pool, od_of_spec, sys_of_run, pack["segregation_mm"], pack["eps_mm"], groups)
    t_near = time.perf_counter() - t0
    ordered = []
    for lo, hi in kept.tolist():
        ordered.append((lo, hi))
        ordered.append((hi, lo))
    n_rows = len(ordered)
    shards = max(1, min(shards, max(1, n_rows)))
    scene_f = ship_run.fwd(os.path.join(d, ship + ".obrussa"))
    shard_rows, shard_owned = deal(ordered, groups, shards, split)

    def one(s):
        rows = shard_rows[s]
        tab, wall, peak = ask_kernel(scene_f, pool, rows, groups, shard_owned[s], os.path.join(d, "near.%s.s%d.json" % (tab_tag, s)),
                                     os.path.join(d, "pairs.%s.s%d.json" % (tab_tag, s)))
        return s, tab, wall, peak

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        res = list(ex.map(one, range(shards)))
    wall = time.perf_counter() - t1
    fails, tiers, t_tier, n_timeout, n_rows_got, digest = [], [0] * 5, [0.0] * 5, 0, 0, hashlib.sha256()
    all_rows = []
    for _s, tab, _w, _p in res:
        for t in range(5):
            tiers[t] += tab["n_t%d" % t]
            t_tier[t] += tab["t_t%d" % t]
        n_timeout += tab["n_timeout"]
        for n, q, ok, _tier, why, _dt in tab["rows"]:
            n_rows_got += 1
            all_rows.append((n, q, ok))
            if not ok:
                fails.append([n, q, why])
    all_rows.sort()
    for n, q, ok in all_rows:
        digest.update(b"%d,%d,%d;" % (n, q, ok))
    fails.sort()
    if n_rows_got != n_rows:
        sys.exit("asked %d rows, got %d" % (n_rows, n_rows_got))
    audit = None
    if audit_n and not dense:
        audit = run_audit(d, ship, pool_f, pool, groups, scene_f, kept, audit_n, seed, sys_of_run, tab_tag)
    doc = {"format": "obrussa-pairs-near", "ver": 1, "ship": ship, "pool": pool_tag, "pool_sha": sha16_file(pool_f),
           "n_cand": len(pool["cands"]), "near": nstat, "unordered_kept": int(kept.shape[0]), "rows": n_rows, "dense": dense,
           "rows_digest": digest.hexdigest()[:16], "fail": fails, "tiers": tiers,
           "t_tier": [round(x, 3) for x in t_tier], "n_timeout": n_timeout, "audit": audit}
    if split > 1:
        doc["split_groups"] = split
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, separators=(",", ":"))
        f.write("\n")
    line = {"ship": ship, "tag": tab_tag, "cands": len(pool["cands"]), "cross_run_pairs": nstat["of"],
            "kept_pairs": int(kept.shape[0]), "rows": n_rows, "fail_rows": len(fails),
            "density": round(len(fails) / max(1, n_rows), 4), "tiers": tiers,
            "near_wall_s": round(t_near, 1), "kernel_wall_s": round(wall, 1),
            "sum_kernel_wall_s": round(sum(r[2] for r in res), 1), "max_peak_mb": round(max(r[3] for r in res)),
            "n_timeout": n_timeout, "audit": audit}
    if split > 1:
        line["split_groups"] = split
    print(json.dumps(line, sort_keys=True))
    return 0


def run_audit(d, ship, pool_f, pool, groups, scene_f, kept, n, seed, sys_of_run, tab_tag):
    """The kernel, with no far tier, on n omitted ordered pairs. Half from the omitted pairs with a water run."""
    keptset = {(int(x), int(y)) for x, y in kept.tolist()}
    cands = pool["cands"]
    run_of = [c["pair"] for c in cands]
    water = {"water_waste", "water_potable"}
    is_w = [sys_of_run[r] in water for r in run_of]
    rnd = random.Random(seed)
    want, seen = [], set()
    n_c = len(cands)
    tries = 0
    while len(want) < n and tries < 400 * n:
        tries += 1
        i, j = rnd.randrange(n_c), rnd.randrange(n_c)
        if run_of[i] == run_of[j]:
            continue
        lo, hi = min(i, j), max(i, j)
        if (lo, hi) in keptset or (i, j) in seen:
            continue
        if len(want) % 2 == 0 and not (is_w[i] or is_w[j]):
            continue                                   # every other draw has a water run
        seen.add((i, j))
        want.append((i, j))
    t0 = time.perf_counter()
    tab, _wall, _peak = ask_kernel(scene_f, pool, want, groups, None, os.path.join(d, "audit.%s.pairs.json" % tab_tag),
                                   os.path.join(d, "audit.%s.table.json" % tab_tag), exact=True)
    bad = [[r[0], r[1], r[4]] for r in tab["rows"] if not r[2]]
    return {"asked": len(want), "water": sum(1 for i, j in want if is_w[i] or is_w[j]), "fail": bad[:20], "n_fail": len(bad),
            "n_timeout": tab["n_timeout"], "wall_s": round(time.perf_counter() - t0, 1)}


if __name__ == "__main__":
    sys.exit(main())
