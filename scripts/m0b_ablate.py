"""The mutation table of M-0b (docs/orders/m0b-scale-order.md): what tests/test_m0b.py guards.
  python scripts/m0b_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in rl/assign_near.py, rl/assign_sparse.py, rl/assign_scale.py or scripts/m0b_pool.py. For each:
copy rl/*.py and scripts/*.py to a temporary directory, change the copy, run tests/test_m0b.py against the copy
(M0B_RL, M0B_SCRIPTS) and print which tests went red. The tree is never touched. A mutant no test catches stays green and is
listed as such; the order says which ones are documented."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 120
NEAR, SPARSE, SCALE, POOL = "rl/assign_near.py", "rl/assign_sparse.py", "rl/assign_scale.py", "scripts/m0b_pool.py"
TABLE, GATE = "scripts/m0b_table.py", "scripts/m0b_gate.py"

# name: (file, old text, new text, what it does)
MUT = {
    "N1": (NEAR, "            m = rad + sag + PAD_MM\n", "            m = rad + PAD_MM\n", "a segment box ignores the arc's bulge"),
    "N2": (NEAR, "            m = rad + sag + PAD_MM\n", "            m = sag + PAD_MM\n", "a segment box ignores the cable's radius"),
    "N3": (NEAR, "def near_pairs(pool, od_of_spec, sys_of_run, clearance, eps, group_of_cand=None, far_mm=1.0):",
           "def near_pairs(pool, od_of_spec, sys_of_run, clearance, eps, group_of_cand=None, far_mm=0.0):",
           "the far has no kernel margin (1 mm)"),
    "N4": (NEAR, "clearance.get(a, {}).get(b, 0.0) + eps + far_mm", "clearance.get(a, {}).get(b, 0.0) + far_mm",
           "the far has no eps"),
    "N5": (NEAR, "    far_tab[sidx[a], sidx[b]] = clearance.get(a, {}).get(b, 0.0) + eps + far_mm",
           "    far_tab[sidx[a], sidx[b]] = clearance.get(a, {}).get(a, 0.0) + eps + far_mm",
           "the far reads the first system's own row"),
    "N6": (NEAR, "    lo = np.floor((mn[:, :dims] - 0.5 * margin) / CELL_MM).astype(np.int64)\n    hi = np.floor((mx[:, :dims] + 0.5 * margin) / CELL_MM).astype(np.int64)",
           "    lo = np.floor(mn[:, :dims] / CELL_MM).astype(np.int64)\n    hi = np.floor(mx[:, :dims] / CELL_MM).astype(np.int64)",
           "a box is registered only in the cells it overlaps (no margin): a near pair across a cell edge is missed"),
    "N7": (NEAR, "    if group_of_cand:\n", "    if False:\n", "redundancy groups add no pair"),
    "N8": (NEAR, "    if \"water_waste\" in sidx and \"water_potable\" in sidx:\n", "    if False:\n", "no plan-view rule for waste over potable"),
    "N9": (NEAR, "far_plan, 2, pw, subset=sub", "far_plan, 3, pw, subset=sub", "the plan-view gap is a 3D gap"),
    "N10": (NEAR, "            diff = run_of_cand[ci] != run_of_cand[cj]\n", "            diff = np.ones(ci.shape, bool)\n",
            "candidates of one run are paired"),
    "N11": (NEAR, "                    if run_of_cand[ids[x]] != run_of_cand[ids[y]]:\n                        gk.append(ids[x] * (1 << 32) + ids[y])",
            "                    gk.append(ids[x] * (1 << 32) + ids[y])", "a group pair of one run is kept"),
    "N12": (NEAR, "        keys.append(_flag(mn, mx, cd, run_of_cand, far_plan, 2, pw, subset=sub, stats=stats))\n        stats[\"plan\"] = int(keys[-1].size)",
            "        pass", "no plan pair is added (only the statistics line is gone as well)"),
    "S1": (SPARSE, "                self.conf[q].add(n)\n", "", "a failing row conflicts one way only"),
    "S2": (SPARSE, "    return {k: v[2] for k, v in table.items() if not v[0]}", "    return {k: v[2] for k, v in table.items() if v[0]}",
           "the passing rows are the ones kept"),
    "S3": (SPARSE, "        return self.fill_ok(j, others)\n", "        return True, \"\"\n", "check never looks at C-FILL"),
    "S4": (SPARSE, "                worst = sj[\"area\"] + (total - m.get(self.run_of[j], 0.0))",
           "                worst = sj[\"area\"] + total", "a candidate's own run counts against its tray"),
    "S5": (SPARSE, "    if h.hexdigest()[:16] != tab[\"pool_sha\"]:", "    if False:", "a table of another pool loads"),
    "S6": (SPARSE, "        if fj and not fj.keys().isdisjoint(accepted):", "        if fj and fj.keys().isdisjoint(accepted):",
           "accepts reads the failing rows backwards"),
    "S7": (SPARSE, "        for ds, mem in sur.cands[i][\"fill\"][\"mem\"].items():", "        for ds, mem in []:", "no tray holds anything"),
    "A1": (SCALE, "    if not inst.conf[c].isdisjoint(acc_set):\n        return False\n", "", "first fit ignores the conflict graph"),
    "A2": (SCALE, "def _fill_active(inst):\n    return bool(inst.fill_rows)", "def _fill_active(inst):\n    return False",
           "first fit never asks C-FILL"),
    "A3": (SCALE, "                deg[y] -= 1\n                heapq.heappush(heap, (deg[y] + jitter[y], score[y], y))",
           "                heapq.heappush(heap, (deg[y] + jitter[y], score[y], y))", "min-kill never lowers a count"),
    "A4": (SCALE, "    heap = [(deg[c] + jitter[c], score[c], c) for c in inst.ids]", "    heap = [(deg[c] + jitter[c], -score[c], c) for c in inst.ids]",
           "min-kill breaks ties on the highest S"),
    "A5": (SCALE, "            r = min(live, key=lambda q: (open_of[q], q))", "            r = max(live, key=lambda q: (open_of[q], -q))",
           "mrv takes the run with the most open candidates"),
    "A6": (SCALE, "                    w = sum(1.0 / max(1, open_of[inst.run_of[z]]) for z in inst.conf[y] if z in alive)",
           "                    w = sum(1.0 for z in inst.conf[y] if z in alive)", "mkw weights every kill 1"),
    "A7": (SCALE, "        sol, info = min_kill(inst, \"mk\", noise=noise, rnd=rnd)", "        sol, info = min_kill(inst, \"mk\", noise=0.0, rnd=rnd)",
           "restarts have no noise"),
    "A8": (SCALE, "        for y in conf[c]:\n            tight[y] += 1\n        for y in by_run[run_of[c]]:\n            if y != c:\n                tight[y] += 1",
           "        for y in conf[c]:\n            tight[y] += 1", "a chosen candidate does not make its siblings tight"),
    "A9": (SCALE, "                if tight[y] == 1:\n                    one.append(y)", "                if tight[y] <= 1:\n                    one.append(y)",
           "a 2-improvement also takes free candidates as 1-tight"),
    "A10": (SCALE, "    if len(out) < len(start):", "    if False:", "the swap search may end below its start"),
    "A11": (SCALE, "        for y in conf[cur]:\n                cnt[y] -= 1", "        for y in []:\n                cnt[y] -= 1",
            "pathfinder never lowers a count"),
    "A12": (SCALE, "                cost = (inst.score[c] / s0) * (1.0 + hist[c]) * (1.0 + pf * cnt[c])",
            "                cost = (inst.score[c] / s0) * (1.0 + pf * cnt[c])", "pathfinder keeps no history"),
    "A13": (SCALE, "                m.AddBoolOr([x[a].Not(), x[b].Not()])", "                pass", "cp-sat has no conflict clause"),
    "A14": (SCALE, "        if closed:\n            m.Add(x[j] == 0)\n            continue", "        if closed:\n            continue", "cp-sat lets a closed tray row pass"),
    "A15": (SCALE, "        m.AddAtMostOne([x[c] for c in inst.by_run[r]])", "        pass", "cp-sat may route a run twice"),
    "A16": (SCALE, "    s.parameters.max_time_in_seconds = max(0.5, time_limit - t_build)", "    s.parameters.max_time_in_seconds = 0.001",
            "cp-sat gets no time"),
    "P1": (POOL, "    cands.sort(key=lambda c: c[\"pair\"])    # stable: the order inside a run is the shard's\n", "", "the merged candidates stay in shard order"),
    "P2": (POOL, "        c[\"id\"] = k\n", "        pass\n", "the merged candidates keep their shard ids"),
    "P3": (POOL, "max(cost.get(k, 0), v) if k == \"cells_max\" else", "cost.get(k, 0) + v if k == \"cells_max\" else", "cells_max is summed"),
    "P4": (POOL, "            if k not in (\"pairs\", \"cands\", \"cost\") and v != root.get(k):\n                sys.exit(\"shards disagree on %r\" % k)",
           "            pass", "shards that disagree on the header are merged"),
    "P5": (POOL, "    out[\"cands\"] = [{k: v for k, v in c.items() if k not in TIMING} for c in pool[\"cands\"]]",
           "    out[\"cands\"] = [dict(c) for c in pool[\"cands\"]]", "strip keeps the timings"),
    "T1": (TABLE, "            out[str(c)] = names.setdefault(g, \"g%d\" % len(names))", "            out[str(c)] = names.setdefault(g, \"g0\")",
           "every group of a shard gets the same short name"),
    "T2": (TABLE, "    ids = {n for r in rows for n in r}\n", "    ids = {n for r in rows for n in r[:1]}\n", "a shard names the groups of the first candidate of each row only"),
    "T5": (TABLE, "            rows[order[g] % shards].append((n, q))", "            rows[k % shards].append((n, q))",
           "a same-group row is dealt round-robin, away from the shard that names its group"),
    "T6": (TABLE, "        owned[i % shards].add(g)", "        owned[0].add(g)", "one shard owns every group, the others name none"),
    "T7": (TABLE, "        if g is not None and (owned is None or g in owned):", "        if g is not None:", "a shard names every group of its candidates"),
    "T3": (TABLE, "    only_dense = sorted(set(fb) - set(fa))\n", "    only_dense = []\n", "compare ignores the failing pairs only the dense table has"),
    "T4": (TABLE, "    if near[\"pool_sha\"] != dense[\"pool_sha\"]:", "    if False:", "compare takes two tables of different pools"),
    "T8": (TABLE, "        rows[k * shards // len(free)].append(r)", "        rows[k % shards].append(r)", "the free rows are dealt round-robin, not in blocks"),
    "T9": (TABLE, "[{\"pair\": ploc[cands[c][\"pair\"]], \"segs\"", "[{\"pair\": cands[c][\"pair\"], \"segs\"", "a sub-pool candidate keeps its global pair number"),
    "T10": (TABLE, "    return sub, ids, [(loc[n], loc[q]) for n, q in rows]", "    return sub, ids, [(n, q) for n, q in rows]", "the rows are not renumbered for the sub-pool"),
    "T11": (TABLE, "        tab[\"rows\"] = [[ids[r[0]], ids[r[1]]] + r[2:] for r in tab[\"rows\"]]", "        tab[\"rows\"] = [r for r in tab[\"rows\"]]", "the table keeps the sub-pool's numbers"),
    "T12": (TABLE, "shard_groups({i: groups[c] for i, c in enumerate(ids) if c in groups}, local, owned)", "shard_groups(groups, local, owned)", "the groups are named by global numbers for a sub-pool"),
    "T13": (TABLE, "    if not rows:\n        tab = dict(EMPTY_TABLE)", "    if False:\n        tab = dict(EMPTY_TABLE)", "a shard with no rows is sent to the kernel"),
    "T14": (TABLE, "    if os.path.exists(out_f):\n        sys.exit", "    if False:\n        sys.exit", "an existing table is overwritten"),
    "T15": (TABLE, "        for t in tmp.values():\n            os.remove(t)", "        for t in tmp.values():\n            pass", "the sub-pool files stay"),
    "T16": (TABLE, "        if exact:\n            payload[\"exact\"] = True", "        if False:\n            payload[\"exact\"] = True", "the audit has a far tier"),
    "T17": (TABLE, "for k in (\"a\", \"b\", \"spec\", \"seed\")} for p in used]", "for k in (\"a\", \"b\", \"spec\")} for p in used]", "a sub-pool pair loses its seed"),
    "G1": (GATE, "    return means[int(0.05 * draws)]", "    return means[int(0.5 * draws)]", "the bound is the median"),
    "G2": (GATE, "    return bool(lb > 0 and mean >= need), mean, lb, need", "    return bool(lb >= 0 and mean >= need), mean, lb, need", "a bound of 0 passes"),
    "G3": (GATE, "    need = max(1.0, 0.01 * (sum(runs) / n))", "    need = 1.0", "no one-percent requirement"),
    "G4": (GATE, "    need = max(1.0, 0.01 * (sum(runs) / n))", "    need = 0.01 * (sum(runs) / n)", "no one-run requirement"),
    "G5": (GATE, "\"headroom_h\": r[\"bk\"][\"routed\"] - r[\"h_best\"]", "\"headroom_h\": r[\"b_star\"][\"routed\"] - r[\"h_best\"]", "the gap to H is measured from B*"),
    "G6": (GATE, "    rnd = random.Random(seed)\n    n = len(values)", "    rnd = random.Random(seed + 1)\n    n = len(values)", "another bootstrap seed"),
    "G7": (GATE, "        if not os.path.isfile(p):\n            continue\n", "", "a directory with no report is read"),
    "P6": (POOL, "        e = shards[i % n][\"pairs\"][i]\n", "        e = shards[(i + 1) % n][\"pairs\"][i]\n", "a run is read from the wrong shard"),
}


def copy_tree(src, dst):
    os.makedirs(dst)
    for n in os.listdir(src):
        if n.endswith(".py"):
            shutil.copy2(os.path.join(src, n), os.path.join(dst, n))


def run_tests(rl, scripts):
    env = dict(os.environ, M0B_RL=rl, M0B_SCRIPTS=scripts, PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", "test_m0b.py")], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, cwd=REPO, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return ["<hang>"], ""            # the suite takes about a second; a mutant that loops forever is caught
    out = r.stdout + r.stderr
    red = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
    if r.returncode != 0 and not red:
        return None, out[-600:]
    return red, ""


def main():
    names = sys.argv[1:] or list(MUT)
    green, bad = [], []
    base_rl = os.path.join(REPO, "rl")
    base_sc = os.path.join(REPO, "scripts")
    red0, err = run_tests(base_rl, base_sc)
    if red0 != []:
        sys.exit("the unmutated tests are not green: %s %s" % (red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl, sc = os.path.join(tmp, "rl"), os.path.join(tmp, "scripts")
            copy_tree(base_rl, rl)
            copy_tree(base_sc, sc)
            path = os.path.join(tmp, rel.replace("/", os.sep))
            with open(path, encoding="utf-8", newline="") as f:
                src = f.read()
            if "\r\n" in src:
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            if src.count(old) != 1:
                print("%-4s ANCHOR %d times: not run" % (n, src.count(old)), flush=True)
                bad.append(n)
                continue
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(src.replace(old, new))
            red, err = run_tests(rl, sc)
        if red is None:
            print("%-4s did not run: %s" % (n, err), flush=True)
            bad.append(n)
        elif not red:
            print("%-4s GREEN  %s" % (n, why), flush=True)
            green.append(n)
        else:
            print("%-4s red %-2d %s -- %s" % (n, len(red), why, ", ".join(sorted(set(red))[:4])), flush=True)
    print("mutants %d, red %d, green %s, not run %s" % (len(names), len(names) - len(green) - len(bad), green or "none", bad or "none"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
