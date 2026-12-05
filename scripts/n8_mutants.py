"""The mutation table of N-8's code (docs/orders/n8-learn250-order.md, D0): scripts/n8_learn.py and n8_train.py against
tests/test_n8_learn.py (N8_MUT the mutated n8_learn copy or N8_TRAIN_MUT the mutated n8_train copy, N8_REPO the repository), and n1_arms ceil's --b-bk against tests/test_n1_arms.py's Ceil (N1_SCRIPTS the mutated copy's
folder). Each mutant is one textual change of one file, run with failfast; a mutant is caught when the run fails or does
not end within the timeout. Standard library.
  python scripts/n8_mutants.py [--jobs 4] [--only M01,M02] [--check]
--check counts each old text in its file and runs nothing. Prints one line per mutant and a JSON summary; exits 1 when a
mutant that is not marked equivalent survives or a text does not occur exactly once.
Not in the table: main (the command line; the ladder calls it), cmd_loco and cmd_old's read (n4_learn's steps behind
the swaps the table holds)."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TEST8 = os.path.join(REPO, "tests", "test_n8_learn.py")
TEST1 = os.path.join(REPO, "tests", "test_n1_arms.py")
TIMEOUT = 600
E, T, N = "n8_learn.py", "n8_train.py", "n1_arms.py"

M = [
    ("M01", E, 'FAM = ("f1", "f2", "f3", "f4", "f5")', 'FAM = ("f1", "f2", "f3", "f4")'),
    ("M02", E, '"%s-n250-s24" % f', '"%s-n250-s23" % f'),
    ("M03", E, 'TRAIN = tuple(L.DEV25) + DEV ', 'TRAIN = DEV + tuple(L.DEV25) '),
    ("M04", E, '"f4-n250-s9": 181,', '"f4-n250-s9": 180,'),
    ("M05", E, 'VERIFY_CELL = "f2-n250-s24"', 'VERIFY_CELL = "f1-n250-s24"'),
    ("M06", E, '"N3": os.path.join(N8_DEV, "n3")}', '"N3": os.path.join(N8_DEV, "n2")}'),
    ("M07", E, 'return {k: os.path.join(N8_BASE, k.lower()) for k in ("M0B", "N1", "N2", "N3")}',
     'return {k: os.path.join(N8_DEV, k.lower()) for k in ("M0B", "N1", "N2", "N3")}'),
    ("M08", E, 'bad = [k for k in want if norm(have[k]) != norm(want[k])]', 'bad = [k for k in want if k != "M0B" and norm(have[k]) != norm(want[k])]'),
    ("M09", E, '    if cell in L.DEV25:\n        return N4DEV\n', '    if cell in L.DEV25:\n        return N8\n'),
    ("M10", E, '    if cell in DEV:\n        return N8\n    sys.exit("%s is not a training cell" % cell)', '    return N8'),
    ("M11", E, 'return {"%s-n25-%s" % (f, s), "%s-n100-%s" % (f, s)}', 'return {"%s-n100-%s" % (f, s)}'),
    ("M12", E, '    out = kin(h) | {h}\n', '    out = {h}\n'),
    ("M13", E, '            a[0] += n\n            a[1] += f\n', '            a[0] = n\n            a[1] = f\n'),
    ("M14", E, '"q": {k: f / n for k, (n, f) in counts.items() if n}}', '"q": {k: n and f / n for k, (n, f) in counts.items()}, "x": 1}'),
    ("M15", E, '    with swapped(L, FROZEN=FROZEN):\n        why = L.frozen_ok()\n', '    why = L.frozen_ok()\n'),
    ("M16", E, '        if m.meta["cells"] != list(TRAIN):\n', '        if False:\n'),
    ("M17", E, '        if A.load(frozen_files()["kind"])["cells"] != list(TRAIN):\n', '        if False:\n'),
    ("M18", E, 'if m.meta["cells"] != fold_cells(cell) or A.load(kp)["cells"] != fold_cells(cell):',
     'if m.meta["cells"] != fold_cells(cell):'),
    ("M19", E, 'if m.meta["cells"] != fold_cells(cell) or A.load(kp)["cells"] != fold_cells(cell):',
     'if A.load(kp)["cells"] != fold_cells(cell):'),
    ("M20", E, '        why = frozen_ok()\n        if why:\n            sys.exit("the frozen model may not be used',
     '        why = []\n        if why:\n            sys.exit("the frozen model may not be used'),
    ("M21", E, '    with swapped(L, N4=N8, sources=sources):\n        yield', '    with swapped(L, N4=N8):\n        yield'),
    ("M22", E, '    with swapped(L, N4=N8, sources=sources):\n        yield', '    with swapped(L, sources=sources):\n        yield'),
    ("M23", E, '    if cell not in DEV:\n        sys.exit("pairs is for N-7\'s cells only: %s" % cell)\n', ''),
    ("M24", E, '    if model.meta["cells"] != list(TRAIN):\n        sys.exit("%s was not trained', '    if False:\n        sys.exit("%s was not trained'),
    ("M25", E, '    if model.meta["leaves"] != lo["grid"]:\n', '    if False:\n'),
    ("M26", E, 'if v["best10"] != DEV_BEST10[x]}', 'if False}'),
    ("M27", E, '    kt = kind_table(TRAIN)\n', '    kt = kind_table(DEV)\n'),
    ("M28", E, '"cells": list(TRAIN), "rows": model.meta["rows"]', '"cells": list(DEV), "rows": model.meta["rows"]'),
    ("M29", E, 'if sc1.get("cells") != list(FRESH) or sc3.get("cells") != list(FRESH):', 'if False:'),
    ("M30", E, 'if any(n4p["first"][k] != sc3["G-N4p"][k] for k in ("room", "frac", "lower", "pass")):', 'if False:'),
    ("M31", E, 'start = all(c.get("b_bk") and c.get("sol_b_is_bk") for c in ceils)', 'start = all(c.get("b_bk") for c in ceils)'),
    ("M32", E, 'start = all(c.get("b_bk") and c.get("sol_b_is_bk") for c in ceils)', 'start = all(c.get("sol_b_is_bk") for c in ceils)'),
    ("M33", E, '    if not sc1["G-N1"]["pass"]:\n        return ROWS[0], facts\n', ''),
    ("M34", E, '    if not (n4p["pass"] and geo["pass"]):\n', '    if not n4p["pass"]:\n'),
    ("M35", E, '    if not (n4p["pass"] and geo["pass"]):\n', '    if not geo["pass"]:\n'),
    ("M36", E, 'why = ([] if row is None else ["stage A\'s row is %s" % row]) + frozen_ok()', 'why = frozen_ok()'),
    ("M37", E, 'why = ([] if row is None else ["stage A\'s row is %s" % row]) + frozen_ok()', 'why = [] if row is None else ["x"]'),
    ("M38", E, '    if not g["pass"]:\n        return ROWS[4]\n', ''),
    ("M39", E, 'return ROWS[2] if g["attribution"]["positive"] else ROWS[3]', 'return ROWS[2]'),
    ("M40", E, '        g = L.gate(FRESH)\n    print(json.dumps({"row"', '        g = L.gate(DEV)\n    print(json.dumps({"row"'),
    ("M41", E, '    H.need_pinned()\n    with swapped(L, N4=N8_OLD, FRESH=FRESH):', '    with swapped(L, N4=N8_OLD, FRESH=FRESH):'),
    ("M42", E, 'with swapped(L, N4=N8_OLD, FRESH=FRESH):', 'with swapped(L, N4=N8, FRESH=FRESH):'),
    ("M43", E, '    if cell not in FRESH:\n        sys.exit("N-4\'s frozen model is read on the fresh cells only")\n', ''),
    ("M44", E, '    if cell != VERIFY_CELL:\n        sys.exit("the kernel check is of %s" % VERIFY_CELL)\n', ''),
    ("M48", E, '        return L.cmd_repeat(cell)\n', '        return L.cmd_make(cell)\n'),
    ("M49", E, 'return cmd_make(a[1]) if a[0] == "make" else cmd_repeat(a[1])', 'return cmd_make(a[1])'),
    ("M45", T, '    bad = [x for x in cells if x not in E.TRAIN]\n', '    bad = []\n'),
    ("M46", T, '    cells = [x for x in E.TRAIN if x in cells]\n', ''),
    ("M47", T, 'Xs, ys = zip(*(E.load_pairs(x) for x in cells))', 'Xs, ys = zip(*(E.L.load_pairs(x, E.N8) for x in cells))'),
    ("N01", N, '            best[name] = sol if len(sol) > len(hint0) else hint0', '            best[name] = sol if len(sol) >= len(hint0) else hint0'),
    ("N02", N, '        if b_bk and name == "B":', '        if b_bk and name == "ALL":'),
    ("N03", N, '    if b_bk and hint0 is None:\n        sys.exit', '    if False:\n        sys.exit'),
    ("N04", N, '        out["sol_b_is_bk"] = sorted(best["B"]) == sorted(hint0)', '        out["sol_b_is_bk"] = len(best["B"]) == len(hint0)'),
    ("N05", N, '    if b_bk:\n        out["b_bk"] = True\n', '    if True:\n        out["b_bk"] = True\n'),
]
EQUIV = {"N04"}    # with --b-bk B's best is BK itself or longer than BK: as long as BK means BK


def run_one(item, srcs):
    name, fn, old, new = item
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, fn)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(srcs[fn].replace(old, new, 1))
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONIOENCODING="utf-8")
        if fn == N:
            env["N1_SCRIPTS"] = d
            cmd = [sys.executable, TEST1, "--failfast", "Ceil"]
        else:
            env["N8_MUT" if fn == E else "N8_TRAIN_MUT"] = p
            env["N8_REPO"] = REPO
            cmd = [sys.executable, TEST8, "--failfast"]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, timeout=TIMEOUT, text=True)
        except subprocess.TimeoutExpired:
            return name, "red(timeout)"
        return name, "red" if r.returncode else "green"


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 4
    only = set(a[a.index("--only") + 1].split(",")) if "--only" in a else None
    srcs = {}
    for fn in (E, T, N):
        with open(os.path.join(HERE, fn), encoding="utf-8", newline="") as f:
            srcs[fn] = f.read()
    bad = [(n, fn, srcs[fn].count(old)) for n, fn, old, _ in M if srcs[fn].count(old) != 1]
    if bad:
        print(json.dumps({"bad_texts": bad}))
        return 1
    if "--check" in a:
        print(json.dumps({"mutants": len(M), "texts_ok": True}))
        return 0
    todo = [m for m in M if only is None or m[0] in only]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda m: run_one(m, srcs), todo))
    for n, r in res:
        print(n, r, "(equivalent)" if n in EQUIV else "")
    green = [n for n, r in res if r == "green" and n not in EQUIV]
    print(json.dumps({"mutants": len(res), "red": sum(r != "green" for _, r in res), "green_not_equivalent": green,
                      "equivalent": sorted(EQUIV)}))
    return 1 if green else 0


if __name__ == "__main__":
    sys.exit(main())
