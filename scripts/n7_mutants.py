"""The mutation table of scripts/n7_room.py (docs/orders/n7-room250-order.md, D0): each mutant is one textual change of the
file; a temporary copy is mutated and tests/test_n7_room.py runs against it (N7_MUT the copy, N7_REPO the repository, so
n4_learn and N-1's to N-3's tools come from the repository's scripts/) with failfast. A mutant is caught when the run
fails or does not end within the timeout. Standard library.
  python scripts/n7_mutants.py [--jobs 4] [--only M01,M02] [--check]
--check counts each old text in the file and runs nothing. Prints one line per mutant and a JSON summary; exits 1 when a
mutant that is not marked equivalent survives or a text does not occur exactly once.
Not in the table: main (the command line; the ladder calls it)."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "n7_room.py")
TEST = os.path.join(REPO, "tests", "test_n7_room.py")
TIMEOUT = 300

M = [
    ("M01", '("f1", "f2", "f3", "f4", "f5"))', '("f1", "f2", "f3", "f4"))'),
    ("M02", '"%s-n250-s9" % f', '"%s-n100-s9" % f'),
    ("M03", 'PROTO_CELL = "f2-n250-s9"', 'PROTO_CELL = "f1-n250-s9"'),
    ("M04", '    if cell not in CELLS:\n        sys.exit("%s is not a cell of this round" % cell)\n', '    pass\n'),
    ("M05", '    L.FRESH = CELLS\n', '    pass\n'),
    ("M06", '    finally:\n        L.FRESH = was\n', '    finally:\n        pass\n'),
    ("M07", 'if k not in A.NOT_COMPARED}', 'if k != "id"}'),
    ("M08", '("pool", "n_cand", "rows", "rows_digest", "fail", "tiers", "n_timeout")', '("pool", "n_cand", "rows", "fail", "tiers", "n_timeout")'),
    ("M09", 'return {a: (v["routed"], v["status"]) for a, v in c["arms"].items()}', 'return {a: v["routed"] for a, v in c["arms"].items()}'),
    ("M10", 'at[b] = [(y["routed"], y["status"]) for y in x] if isinstance(x, list) else (x["routed"], x["status"])', 'at[b] = (x[0]["routed"], x[0]["status"]) if isinstance(x, list) else (x["routed"], x["status"])'),
    ("M11", '"b_star": t["b_star"], "new": t["new"], "rules": rules}', '"new": t["new"], "rules": rules}'),
    ("M12", '{g: v["digest"] for g, v in m[key].items()}', '{g: v["made"] for g, v in m[key].items()}'),
    ("M13", 'return {g: {b: (x["routed"], x["status"]) for b, x in v["at"].items()} for g, v in r[key].items()}', 'return {g: {b: x["routed"] for b, x in v["at"].items()} for g, v in r[key].items()}'),
    ("M14", 'os.path.join(PROTO + tag, cell, name)', 'os.path.join(PROTO, cell, name)'),
    ("M15", '("table", *p1("table.%s.json" % TABLE_TAG), canon_table),', '("table", *p1("table.%s.json" % t), canon_table),'),
    ("M16", '    if cell != PROTO_CELL:\n        sys.exit("the prototype is %s" % PROTO_CELL)\n', ''),
    ("M17", '            absent.append(name)\n            continue\n', '            differ.append(name)\n            continue\n'),
    ("M18", '            sys.exit("no prototype file: %s" % pro)\n', '            continue\n'),
    ("M19", 'return 1 if differ or not same else 0', 'return 1 if differ else 0'),
    ("M20", 'return 1 if differ or not same else 0', 'return 1 if not same else 0'),
    ("M21", '    ours(cell)\n    H.need_pinned()\n    with fresh():\n        return L.cmd_make(cell)\n', '    ours(cell)\n    with fresh():\n        return L.cmd_make(cell)\n'),
    ("M22", '    ours(cell)\n    H.need_pinned()\n    with fresh():\n        return L.cmd_read(cell, tl, workers, seed)\n', '    ours(cell)\n    with fresh():\n        return L.cmd_read(cell, tl, workers, seed)\n'),
    ("M23", '    H.need_pinned()\n    out = {', '    out = {'),
    ("M24", '{"report_only": True, ', '{'),
    ("M25", 's >= N3.G_N4_MIN and lo > 0', 's > N3.G_N4_MIN and lo > 0'),
    ("M26", 's >= N3.G_N4_MIN and lo > 0', 's >= N3.G_N4_MIN'),
    ("M27", 'found = [r["all"] - max(L.got(r, g, b)[0] for g in L.TEN) for r in rows]', 'found = [max(0, r["l3z"] - max(L.got(r, g, b)[0] for g in L.TEN)) for r in rows]'),
    ("M28", 'opt_ = [r["all"] - max(L.optimistic(r, g, b) for g in L.TEN) for r in rows]', 'opt_ = [r["all"] - max(L.got(r, g, b)[0] for g in L.TEN) for r in rows]'),
    ("M29", 'L.got(r, g, b)[1] != "OPTIMAL" for r in rows', 'L.got(r, g, b)[1] == "OPTIMAL" for r in rows'),
    ("M30", '"pass": first["pass"] and (second is None or second["pass"])}', '"pass": first["pass"]}'),
    ("M31", '    if not g_n1:\n        return ROWS[0]\n', ''),
    ("M32", '    if not g_n4_pass:\n        return ROWS[1]\n', ''),
    ("M33", '    if not g_n4p_pass:\n        return ROWS[2]\n', ''),
    ("M34", 'for k in ("room", "frac", "lower", "pass"))', 'for k in ("frac", "lower", "pass"))'),
    ("M35", 'if sc3.get("cells") != list(CELLS) or sc2.get("cells") != list(CELLS) or sc1.get("cells") != list(CELLS):', 'if False:'),
    ("M36", '    if not sc3["G-geo"]["pass"]:\n', '    if False:\n'),
    ("M37", 'if not same_first(sc3["G-N4"], n4) or not same_first(sc3["G-N4p"], n4p):', 'if not same_first(sc3["G-N4p"], n4p):'),
    ("M38", 'if not same_first(sc3["G-N4"], n4) or not same_first(sc3["G-N4p"], n4p):', 'if not same_first(sc3["G-N4"], n4):'),
    ("M39", 'row_of(sc1["G-N1"]["pass"], n4["pass"], n4p["pass"])', 'row_of(sc1["G-N1"]["pass"], n4["first"]["pass"], n4p["pass"])'),
    ("M40", 'row_of(sc1["G-N1"]["pass"], n4["pass"], n4p["pass"])', 'row_of(sc1["G-N2"]["pass"], n4["pass"], n4p["pass"])'),
]
EQUIV = set()


def run_one(item, src):
    name, old, new = item
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "n7_room.py")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(src.replace(old, new, 1))
        env = dict(os.environ, N7_MUT=p, N7_REPO=REPO, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONIOENCODING="utf-8")
        try:
            r = subprocess.run([sys.executable, TEST, "--failfast"], env=env, capture_output=True, timeout=TIMEOUT, text=True)
        except subprocess.TimeoutExpired:
            return name, "red(timeout)"
        return name, "red" if r.returncode else "green"


def main():
    a = sys.argv[1:]
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 4
    only = set(a[a.index("--only") + 1].split(",")) if "--only" in a else None
    with open(SRC, encoding="utf-8", newline="") as f:
        src = f.read()
    bad = [(n, src.count(old)) for n, old, _ in M if src.count(old) != 1]
    if bad:
        print(json.dumps({"bad_texts": bad}))
        return 1
    if "--check" in a:
        print(json.dumps({"mutants": len(M), "texts_ok": True}))
        return 0
    todo = [m for m in M if only is None or m[0] in only]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda m: run_one(m, src), todo))
    for n, r in res:
        print(n, r, "(equivalent)" if n in EQUIV else "")
    green = [n for n, r in res if r == "green" and n not in EQUIV]
    print(json.dumps({"mutants": len(res), "red": sum(r != "green" for _, r in res), "green_not_equivalent": green,
                      "equivalent": sorted(EQUIV)}))
    return 1 if green else 0


if __name__ == "__main__":
    sys.exit(main())
