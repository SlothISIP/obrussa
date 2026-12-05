"""The mutation table of M-3a (docs/orders/m3a-lns-order.md): what tests/test_assign_lns.py guards.
  python scripts/m3_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in rl/assign_lns.py or scripts/m3_run.py. For each: copy rl/*.py, scripts/*.py, bench/ship/ (*.py, *.json)
and packs/ to a temporary directory, change the copy, run tests/test_assign_lns.py against the copy (M3_RL, M3_SCRIPTS) and print which
tests went red. The tree is never touched. A mutant no test catches stays green and is listed as such; the order says which ones are
documented."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 120
LNS, RUN = "rl/assign_lns.py", "scripts/m3_run.py"

# name: (file, old text, new text, what it does)
MUT = {
    "L1": (LNS, "            if j in fset:\n                touched.add((j, ri))", "            if False:\n                touched.add((j, ri))",
           "the C-FILL rows of the fixed picks that a freed candidate loads are left out (the pilot's bug)"),
    "L2": (LNS, "            fl = sum(a for i, a in terms.items() if i in fset)\n            fr = [(i, a) for i, a in sorted(terms.items()) if i in x]\n            if own + fl + sum",
           "            fl = 0\n            fr = [(i, a) for i, a in sorted(terms.items()) if i in x]\n            if own + fl + sum",
           "a freed candidate's row ignores the load of the fixed picks"),
    "L3": (LNS, "if inst.conf[c].isdisjoint(fset)]", "if True]", "freed candidates that conflict with a fixed pick stay in the model"),
    "L4": (LNS, "            if a < b:\n                m.AddBoolOr([x[a].Not(), x[b].Not()])", "            if a > b and False:\n                m.AddBoolOr([x[a].Not(), x[b].Not()])",
           "no conflict clause between freed candidates"),
    "L5": (LNS, "        if len(v) > 1:\n            m.AddAtMostOne(v)", "        if False:\n            m.AddAtMostOne(v)", "a freed run may take several candidates"),
    "L6": (LNS, "            if closed:\n                m.Add(x[j] == 0)\n                continue\n            fl = sum", "            if False:\n                m.Add(x[j] == 0)\n                continue\n            fl = sum",
           "a freed candidate on a closed tray is allowed"),
    "L7": (LNS, "    m.Maximize(sum(x.values()))", "    m.Minimize(sum(x.values()))", "the sub-problem is minimised"),
    "L8": (LNS, "        if g < 0:\n            n_neg += 1\n            continue", "        if g < 0:\n            n_neg += 1", "a losing move is taken"),
    "L9": (LNS, "        m.AddHint(x[c], 1 if c in hs else 0)", "        pass", "the current picks are not given as a hint"),
    "L10": (LNS, "    sol = inst.legalize(cur)\n    info =", "    sol = cur\n    info =", "the final solution skips the recheck"),
    "L11": (LNS, "seed * 1000003 + work[\"iters\"])", "seed)", "every sub-solve gets the same solver seed"),
    "L12": (LNS, "        return set(rng.sample(runs, k))\n    pick_run", "        return set(rng.sample(runs, max(1, k - 1)))\n    pick_run", "rand frees one run fewer"),
    "L13": (LNS, "sorted(cnt.items(), key=lambda t: (-t[1], t[0]))", "sorted(cnt.items(), key=lambda t: (t[1], t[0]))", "blk takes the least blocking picks first"),
    "L14": (LNS, "if it % MIX_PERIOD == MIX_PERIOD - 1 else", "if it % MIX_PERIOD == 0 else", "mix puts its blk iteration first in the period"),
    "L15": (LNS, "        if cut:\n            cut_iters.append(work[\"iters\"] - 1)   # the wall clock stopped it: the result is not a function of the inputs\n            continue\n",
            "        if cut:\n            cut_iters.append(work[\"iters\"] - 1)\n", "a result the wall clock stopped is taken"),
    "L16": (LNS, "        if work[\"iters\"] in skip:\n            work[\"iters\"] += 1\n            cut_iters.append(work[\"iters\"] - 1)\n            continue\n",
            "", "the replay solves the iterations it was told to skip"),
    "L17": (LNS, "    for _ in range(4 * k):\n        if len(free) >= k:\n            break\n        u2 =", "    while len(free) < k:\n        u2 =",
            "blk loops until it has k runs (and never ends when the blockers run out)"),
    "L18": (LNS, "    if len(free) < k:                      # too few unrouted runs and blockers to reach k: fill up at random\n        rest = [r for r in runs if r not in free]\n        free |= set(rng.sample(rest, k - len(free)))\n",
            "", "blk may return fewer than k runs"),
    "L19": (LNS, "    while len(cur) < n_all:", "    while True:", "the search goes on after every run is routed"),
    "L20": (LNS, "        left = budget_s - (time.perf_counter() - t0)\n        if left <= 0 or (max_iters is not None and work[\"iters\"] >= max_iters):",
            "        left = budget_s - (time.perf_counter() - t0)\n        if left <= 0:", "max_iters is ignored"),
    "L21": (LNS, "    cut = st != cp_model.OPTIMAL and s.WallTime() >= wall_limit - 0.05", "    cut = False", "a sub-solve is never flagged as stopped by the clock"),
    "L22": (LNS, "    s.parameters.max_deterministic_time = det_limit\n", "", "no deterministic-time limit on a sub-solve"),
    "L23": (LNS, "    if mode not in MODES:\n        raise ValueError(\"mode %r\" % (mode,))\n", "", "an unknown mode is not refused"),
    "L24": (LNS, "        start, _ = S.min_kill(inst, \"mk\")\n    cur = list(inst.legalize(list(start)))", "        start, _ = S.min_kill(inst, \"mk\")\n    cur = list(start)",
            "the start is not rechecked"),
    "R1": (RUN, "    table = sorted(((sum(v) / len(v), len(v), mode, k) for (mode, k), v in by.items()), key=lambda t: (-t[0], t[3], RANK[t[2]]))",
           "    table = sorted(((sum(v) / len(v), len(v), mode, k) for (mode, k), v in by.items()), key=lambda t: (-t[0], -t[3], RANK[t[2]]))", "a tie goes to the larger k"),
    "R2": (RUN, "    table = sorted(((sum(v) / len(v), len(v), mode, k) for (mode, k), v in by.items()), key=lambda t: (-t[0], t[3], RANK[t[2]]))",
           "    table = sorted(((max(v), len(v), mode, k) for (mode, k), v in by.items()), key=lambda t: (-t[0], t[3], RANK[t[2]]))", "the pick uses the best run, not the mean"),
    "R3": (RUN, "        if r[\"valid\"] and not r[\"over_budget\"]:\n            by.setdefault", "        if r[\"valid\"]:\n            by.setdefault", "the pick counts runs over their budget"),
    "R4": (RUN, "        if r[\"valid\"] and not r[\"over_budget\"]:\n            by.setdefault", "        if not r[\"over_budget\"]:\n            by.setdefault", "the pick counts invalid runs"),
    "R5": (RUN, "    return bool(rec) and rec[\"valid\"] and not rec[\"over_budget\"]", "    return bool(rec) and rec[\"valid\"]", "an LNS run over its budget is a baseline"),
    "R6": (RUN, "    return bool(rec) and rec[\"valid\"] and not rec[\"over_budget\"]", "    return bool(rec) and not rec[\"over_budget\"]", "an invalid LNS run is a baseline"),
    "R7": (RUN, "    bp = max(b_star, lns0 if lns0 is not None else -1)", "    bp = b_star", "B*' leaves the LNS run out"),
    "R8": (RUN, "    bp = max(b_star, lns0 if lns0 is not None else -1)", "    bp = lns0 if lns0 is not None else b_star", "B*' is the LNS run even when B* is higher"),
    "R9": (RUN, "    if long_ and long_[\"valid\"]:", "    if long_:", "an invalid long run enters the best known assignment"),
    "R10": (RUN, "    if long_ and long_[\"valid\"]:\n        cands[\"lns_long\"] = long_[\"routed\"]\n", "", "the long run does not enter the best known assignment"),
    "R11": (RUN, "    if bk2 and bk2[\"valid\"]:", "    if bk2:", "an invalid hinted CP-SAT enters the best known assignment"),
    "R12": (RUN, "            ok, mean, lb, need = m0b_gate.verdict([r[\"headroom_p\"] for r in rows], runs)", "            ok, mean, lb, need = m0b_gate.verdict([r[\"headroom\"] for r in rows], runs)",
            "the gate judges the headroom without the LNS"),
    "R13": (RUN, "            as1.refuse(os.path.join(root, d))\n", "", "the gate reads a sealed cell"),
    "R14": (RUN, "    inst, pool, tab = as1.load_cell(root, cell)\n    n = cell_runs(inst)\n    b = per_run * n\n    print(\"%s: %d runs, %d candidates, budget",
           "    inst, pool, tab = as1.load_cell(root, cell, True)\n    n = cell_runs(inst)\n    b = per_run * n\n    print(\"%s: %d runs, %d candidates, budget", "read opens a sealed cell"),
    "R15": (RUN, "            inst, pool, tab = as1.load_cell(root, cell)\n            n = cell_runs(inst)", "            inst, pool, tab = as1.load_cell(root, cell, True)\n            n = cell_runs(inst)",
            "tune opens a sealed cell"),
    "R16": (RUN, "    if os.path.exists(path):\n        sys.exit(\"exists: %s\" % path)\n    os.makedirs", "    os.makedirs", "write_new overwrites"),
    "R17": (RUN, "    cells = [x.rsplit(\":\", 1) for x in rest]", "    cells = [x.split(\":\", 1) for x in rest]", "a Windows drive letter splits the cell argument"),
    "R19": (RUN, "    row[\"ok\"] = bool(n_run - with_cand <= 0.05 * n_run and (want is None or n_run == want)", "    row[\"ok\"] = bool((want is None or n_run == want)",
            "a cell with most runs unserved passes the cell check"),
    "R26": (RUN, "setdefault(str(as1.parse(d)[1]), [])", "setdefault(str(lab[\"runs\"]), [])", "the gate groups cells by their run count, so one scale becomes one verdict per cell"),
    "R24": (RUN, "n_run - with_cand <= 0.05 * n_run", "n_run - with_cand <= 0.5 * n_run", "the cell check allows half of the runs without a candidate"),
    "R25": (RUN, "n_run - with_cand <= 0.05 * n_run", "with_cand == n_run", "the cell check wants every run served (f3-n500 has two without)"),
    "R20": (RUN, "(want is None or n_run == want) and tab[\"n_timeout\"] == 0", "(want is None or n_run == want) and True", "a table timeout passes the cell check"),
    "R21": (RUN, "and audit[\"n_fail\"] == 0", "and True", "an audit failure passes the cell check"),
    "R22": (RUN, "(want is None or n_run == want)", "(True)", "a cell with the wrong number of runs passes the check"),
    "R23": (RUN, "audit[\"asked\"] >= 200)", "audit[\"asked\"] >= 0)", "a short audit passes the cell check"),
    "R18": (RUN, "\"headroom_p_mean\": bkp - max(b_star, sum(reps) / len(reps) if reps else -1),", "\"headroom_p_mean\": bkp - max(b_star, max(reps) if reps else -1),",
            "the repeat sensitivity takes the best repeat"),
}


def copy_tree(src, dst, exts=(".py",)):
    os.makedirs(dst)
    for n in os.listdir(src):
        if n.endswith(exts):
            shutil.copy2(os.path.join(src, n), os.path.join(dst, n))


def run_tests(rl, scripts):
    env = dict(os.environ, M3_RL=rl, M3_SCRIPTS=scripts, PYTHONDONTWRITEBYTECODE="1")
    env.pop("M0B_RL", None)
    env.pop("M0B_SCRIPTS", None)
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", "test_assign_lns.py")], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, cwd=REPO, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return ["<hang>"], ""
    out = r.stdout + r.stderr
    red = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
    if r.returncode != 0 and not red:
        return None, out[-600:]
    return red, ""


def main():
    names = sys.argv[1:] or list(MUT)
    green, bad = [], []
    base_rl, base_sc = os.path.join(REPO, "rl"), os.path.join(REPO, "scripts")
    red0, err = run_tests(base_rl, base_sc)
    if red0 != []:
        sys.exit("the unmutated tests are not green: %s %s" % (red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl, sc = os.path.join(tmp, "rl"), os.path.join(tmp, "scripts")
            copy_tree(base_rl, rl)
            copy_tree(base_sc, sc)
            os.makedirs(os.path.join(tmp, "bench"))
            copy_tree(os.path.join(REPO, "bench", "ship"), os.path.join(tmp, "bench", "ship"), (".py", ".json"))
            shutil.copytree(os.path.join(REPO, "packs"), os.path.join(tmp, "packs"))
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
