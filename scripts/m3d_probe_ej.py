"""Probe: at the end state of B2 (500 iterations) do structured small moves still find gains?
  python scripts/m3d_probe_ej.py <root> <cell> <seed> <out.json>
Moves: for each unrouted run u and each candidate c of u, free {u} + the runs of the picks that conflict with c (|blockers| <= BMAX),
solve exactly (fast_subsolve), accept at once if the routed count rises. A second pass adds, to the freed set, the unrouted runs that
become coverable (closure). Spent cells only."""
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m3b_run as B  # noqa: E402
import m3d_run as R  # noqa: E402

root, cell, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
assert (root, cell) in R.SPENT and cell not in R.JUDGING
cfg, _ = R.load_frozen()
inst, pool, tab = as1.load_cell(root, cell)
prep = L.prepare(inst)

t0 = time.perf_counter()
sol, info = L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                    max_iters=500)
t_b2 = time.perf_counter() - t0
cur = list(sol)
print("%s seed %d: B2 500 its -> %d routed (%d runs) in %.1f s" % (cell, seed, len(cur), len(inst.runs), t_b2), flush=True)

BMAX = 6


def sweep(cur, closure, bmax, tag):
    stats = {"tag": tag, "tried": 0, "hits": 0, "gain": 0, "sec": 0.0, "by_b": {}, "sizes": []}
    t = time.perf_counter()
    pick_run = {c: inst.run_of[c] for c in cur}
    routed = set(pick_run.values())
    unrouted = [r for r in inst.runs if r not in routed]
    it = 0
    for u in unrouted:
        if u in set(inst.run_of[c] for c in cur):
            continue                       # routed by an earlier accepted move
        cs = set(cur)
        pick_run = {c: inst.run_of[c] for c in cur}
        for c in inst.by_run[u]:
            bl = {pick_run[b] for b in inst.conf[c] & cs}
            nb = len(bl)
            if nb > bmax:
                continue
            free = {u} | bl
            if closure:
                routed_now = set(pick_run.values())
                for u2 in inst.runs:
                    if u2 in routed_now or u2 in free:
                        continue
                    for c2 in inst.by_run[u2]:
                        b2 = {pick_run[b] for b in inst.conf[c2] & cs}
                        if b2 <= free:
                            free.add(u2)
                            break
            ts = time.perf_counter()
            new, name, ncand, det, cut = L2.fast_subsolve(inst, prep, cur, free, B.SUB_DET, B.SUB_WALL, seed * 7919 + it)
            it += 1
            stats["tried"] += 1
            stats["sizes"].append(len(free))
            d = stats["by_b"].setdefault(nb, [0, 0])
            d[0] += 1
            if new is not None and not cut and len(new) > len(cur):
                stats["hits"] += 1
                stats["gain"] += len(new) - len(cur)
                d[1] += 1
                cur = list(new)
                cs = set(cur)
                pick_run = {c2: inst.run_of[c2] for c2 in cur}
                break                      # u is routed now (or others changed): next unrouted run
    stats["sec"] = round(time.perf_counter() - t, 2)
    stats["sizes"] = [min(stats["sizes"] or [0]), sum(stats["sizes"]) / max(1, len(stats["sizes"])), max(stats["sizes"] or [0])]
    stats["by_b"] = {str(k): v for k, v in sorted(stats["by_b"].items())}
    return cur, stats


res = {"cell": cell, "seed": seed, "b2_routed": len(cur), "b2_sec": round(t_b2, 1), "n_runs": len(inst.runs)}
cur1, s1 = sweep(list(cur), False, BMAX, "V1 blockers<=%d" % BMAX)
print(json.dumps(s1), flush=True)
res["V1"] = s1
res["V1_routed"] = len(cur1)
cur2, s2 = sweep(list(cur1), True, BMAX, "V2 closure after V1")
print(json.dumps(s2), flush=True)
res["V2"] = s2
res["V2_routed"] = len(cur2)
with open(out, "w", encoding="utf-8") as f:
    json.dump(res, f, sort_keys=True)
print("done: B2 %d -> V1 %d -> V2 %d" % (len(cur), len(cur1), len(cur2)), flush=True)
