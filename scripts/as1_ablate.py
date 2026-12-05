"""The mutation table of M-1b (docs/orders/m1b-data-order.md): what tests/test_as1.py guards.
  python scripts/as1_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in rl/as1.py, scripts/as1_collect.py, scripts/ship_run.py, bench/ship/ship_gen.py or bench/ship/families.py. For each:
copy rl/*.py, scripts/*.py, bench/ship/ (*.py, *.json) and packs/ to a temporary directory, change the copy, run tests/test_as1.py against
the copy (AS1_RL, AS1_SCRIPTS, AS1_BENCH) and print which tests went red. The tree is never touched. A mutant no test catches
stays green and is listed as such; the order says which ones are documented."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 180
AS1, RUN, GEN, FAM = "rl/as1.py", "scripts/ship_run.py", "bench/ship/ship_gen.py", "bench/ship/families.py"
COL = "scripts/as1_collect.py"

# name: (file, old text, new text, what it does)
MUT = {
    "A1": (AS1, '"fit":  ("train",   "fit",     {25: 6, 100: 3}),', '"fit":  ("train",   "fit",     {25: 5, 100: 3}),', "a fit scale takes one seed fewer"),
    "A2": (AS1, '"test": ("heldout", "heldout", {25: 6, 100: 4, 250: 2, 500: 1}),', '"test": ("heldout", "heldout", {25: 6, 100: 4, 250: 2, 500: 2}),',
           "the 500-run test takes a second seed"),
    "A3": (AS1, '"val":  ("train",   "val",     {25: 2, 100: 2}),', '"val":  ("train",   "dev",     {25: 2, 100: 2}),', "the validation cells use the dev seeds"),
    "A4": (AS1, '"fit":  ("train",   "fit",', '"fit":  ("heldout", "fit",', "the fit cells use the held-out families"),
    "A5": (AS1, '    return reg["families"][fam]["role"] == "heldout" or seed in reg["seeds"]["heldout"]',
           '    return seed in reg["seeds"]["heldout"]', "a held-out family on a dev seed is not sealed"),
    "A6": (AS1, '    return reg["families"][fam]["role"] == "heldout" or seed in reg["seeds"]["heldout"]',
           '    return reg["families"][fam]["role"] == "heldout"', "a train family on a sealed seed is not sealed"),
    "A7": (AS1, "    if allow:\n        return\n    reg = reg or registry()", "    if not allow:\n        return\n    reg = reg or registry()",
           "refuse lets everything pass unless it is told to allow"),
    "A8": (AS1, '        if p == "test" or (_NAME.match(p) and sealed(p, reg)):', "        if (_NAME.match(p) and sealed(p, reg)):",
           "a directory named test is not sealed"),
    "A9": (AS1, '        p = part.split(".")[0] if _NAME.match(part.split(".")[0]) else part', "        p = part",
           "a file named after a sealed cell (cell.scene.json) is not sealed"),
    "A10": (AS1, "    refuse(os.path.join(root, name), allow_test)\n", "    pass\n", "load_cell does not look at the seal"),
    "A11": (AS1, '    out = {k: v for k, v in pool.items() if k != "cost"}', "    out = dict(pool)", "the digest includes the cost block"),
    "A12": (AS1, 'TIMING = ("t_solve", "t_verify")', 'TIMING = ("t_solve",)', "the digest includes t_verify"),
    "A13": (AS1, 'json.dumps(strip_pool(pool), sort_keys=True, separators=(",", ":"))', 'json.dumps(strip_pool(pool), separators=(",", ":"))',
            "the digest depends on key order"),
    "A14": (AS1, '    out["pairs"] = pool["pairs"]', '    out["pairs"] = []', "the digest leaves the pairs (and their failure codes) out"),
    "A15": (AS1, 'n.startswith(("pool.", "pairs.", "near.", "table.", "audit.")):', 'n.startswith(("pool.", "pairs.", "near.", "audit.")):',
            "the table files are not covered"),
    "A17": (AS1, '"m0b.%s.json" % LABEL) or \\', '"m0b.m1.json") or \\', "the label file is not the one covered"),
    "A18": (AS1, '        diff += ["%s/%s" % (rec["name"], n) for n in sorted(set(have) ^ set(rec["files"]))]',
            '        diff += ["%s/%s" % (rec["name"], n) for n in sorted(set(rec["files"]) - set(have))]', "check misses a new file"),
    "A19": (AS1, "if n in have and have[n] != rec[\"files\"][n]]", "if n in have and have[n][\"bytes\"] != rec[\"files\"][n][\"bytes\"]]",
            "check compares sizes, not hashes"),
    "A20": (AS1, '"runs_with_cand": len({c["pair"] for c in pool["cands"]})', '"runs_with_cand": len(pool["pairs"])',
            "every run counts as having a candidate"),
    "A21": (AS1, "            fails[code] = fails.get(code, 0) + n", "            fails[code] = n", "the failure histogram keeps the last count"),
    "A22": (AS1, '"sol": sorted(r["methods"][bk["method"]]["sol"])}', '"sol": sorted(r["methods"][r["b_star"]["method"]]["sol"])}',
            "the best known assignment is read from B*'s method"),
    "A23": (AS1, "for seed in reg[\"seeds\"][seeds_key][:runs[n]]:", "for seed in reg[\"seeds\"][seeds_key][-runs[n]:]:", "a scale takes the last seeds"),
    "A24": (AS1, 'if f["role"] == role)', 'if f["role"] != role)', "a split takes the families of the other role"),
    "A25": (AS1, 'if "skipped" not in v}', 'if False}', "a skipped method is read as if it had run"),
    "A26": (AS1, '"skipped": sorted(m for m in r["methods"] if m not in ran)}', '"skipped": []}', "the skipped methods are not listed"),
    "R1": (AS1,'"pool_digest": r["pool_digest"], "n_cand": r["n_cand"],', '"pool_digest": 0, "n_cand": r["n_cand"],', "the reproduction ignores the pool digest"),
    "R2": (AS1, '"rows_digest": r["table"]["rows_digest"],', '"rows_digest": 0,', "the reproduction ignores the table digest"),
    "R3": (AS1, '"scene_sha256": f[name + ".scene.json"]["sha256"],', '"scene_sha256": 0,', "the reproduction ignores the scene"),
    "R4": (AS1, '    return {k: pa[k] == pb[k] for k in SAME_GATE + SAME_INFO}', '    return {k: True for k in SAME_GATE + SAME_INFO}', "everything is the same"),
    "C1": (COL, "        out[\"steps\"][a] = (t1 - t0) % 86400", "        out[\"steps\"][a] = (t1 - t0)", "a step that crosses midnight is negative"),
    "C2": (COL, "    out[\"done\"] = any(a == \"done\" for a, _ in marks)", "    out[\"done\"] = any(a == \"table\" for a, _ in marks)", "a cell is done when its table started"),
    "C3": (COL, "    out[\"failed\"] = any(a == \"FAILED\" for a, _ in marks)", "    out[\"failed\"] = False", "a failed cell is not noticed"),
    "C4": (COL, "            if ln.startswith(\"WARN\"):", "            if ln.startswith(\"WARNING\"):", "the generator's WARN lines are not counted"),
    "G1": (GEN, "        families.guard(a.seed, open_heldout=a.open_heldout)", "        families.guard(a.seed, open_heldout=True)",
           "ship_gen always opens the sealed seeds"),
    "G2": (RUN, "        families.guard(seed, open_heldout=open_heldout)", "        families.guard(seed, open_heldout=True)",
           "ship_run gen always opens the sealed seeds"),
    "G3": (RUN, '    if open_heldout:\n        rest.remove("--open-heldout")', '    if False:\n        rest.remove("--open-heldout")',
           "ship_run gen leaves the flag in its arguments"),
    "G4": (FAM, 'if seed in reg["seeds"]["heldout"] and not open_heldout:', 'if seed in reg["seeds"]["heldout"] and open_heldout:',
           "the guard refuses the opened seed and lets the sealed one through"),
    "G5": (GEN, 'ap.add_argument("--open-heldout", action="store_true"', 'ap.add_argument("--open-heldout", action="store_false"',
           "the flag is on unless it is given"),
}


def copy_tree(src, dst, exts=(".py",)):
    os.makedirs(dst)
    for n in os.listdir(src):
        if n.endswith(exts):
            shutil.copy2(os.path.join(src, n), os.path.join(dst, n))


def run_tests(rl, scripts, bench):
    env = dict(os.environ, AS1_RL=rl, AS1_SCRIPTS=scripts, AS1_BENCH=bench, PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", "test_as1.py")], capture_output=True, text=True,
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
    base_rl, base_sc, base_bn = (os.path.join(REPO, *p) for p in (("rl",), ("scripts",), ("bench", "ship")))
    red0, err = run_tests(base_rl, base_sc, base_bn)
    if red0 != []:
        sys.exit("the unmutated tests are not green: %s %s" % (red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl, sc, bn = os.path.join(tmp, "rl"), os.path.join(tmp, "scripts"), os.path.join(tmp, "bench", "ship")
            copy_tree(base_rl, rl)
            copy_tree(base_sc, sc)
            os.makedirs(os.path.join(tmp, "bench"))
            copy_tree(base_bn, bn, (".py", ".json"))
            shutil.copytree(os.path.join(REPO, "packs"), os.path.join(tmp, "packs"))     # the generator reads the rule pack from its REPO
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
            red, err = run_tests(rl, sc, bn)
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
