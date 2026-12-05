"""The mutation table of scripts/n5_heldout.py (docs/orders/n5-heldout-order.md, D0'): each mutant is one textual change of
the file; the file is copied to a temporary folder and mutated, and tests/test_n5_heldout.py runs against the copy
(N5_SCRIPTS, N5_REPO the repository; n4_learn and N-1's to N-3's tools from the repository's scripts/) with failfast. A
mutant is caught when the run fails or does not end within the timeout. One thread for numpy, OpenBLAS and MKL (the toys'
CP-SAT has two workers). Standard library.
  python scripts/n5_mutants.py [--jobs 1] [--only H001,H002] [--check]
--check counts each old text in the file and runs nothing. Prints one line per mutant and a JSON summary; exits 1 when a
mutant that is not marked equivalent survives or a text does not occur exactly once.
Not in the table: main (the command line; the ladder's calls are pinned by the tests)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FILES = {"H": "n5_heldout.py"}
TEST = os.path.join(REPO, "tests", "test_n5_heldout.py")
TIMEOUT = 900          # the whole file takes about 12 s

PINS = '(f["model_id"], f["model_sha256"], f["kind_sha256"]) != (MODEL_ID, MODEL_SHA256, KIND_SHA256)'
TAGS = '(m.get("format"), m.get("pool_tag"), m.get("table_tag")) != ("obrussa-as1-manifest", A.BASE_POOL, A.BASE_TABLE)'
ENTRY = '(e["family"], e["seed"], e["runs_target"]) != (f, int(s[1:]), 100)'
NAMES = 'any(os.path.basename(n) != n or n in (".", "..") for n in e["files"])'
PRE = ('    for name, v in files:                     # every source file before any copy\n'
       '        p = os.path.join(src, name)\n'
       '        if not os.path.isfile(p) or os.path.getsize(p) != v["bytes"] or L.sha256(p) != v["sha256"]:\n'
       '            sys.exit("%s is not the manifest\'s" % p)\n')
ROOM = 'max(L.got(r, g, "2b*")[0] for g in L.TEN)'
P4R = 'sc.get("G-N4p", {}).get(k) for k in ("room", "frac", "lower", "pass"))'
GEOR = 'if not (geo["pass"] and sc.get("G-geo", {}).get("pass")):'
MK = "    held(cell)\n    need_pinned()\n    with fresh(HELDOUT):\n        return L.cmd_make(cell)\n"
RP = "    held(cell)\n    need_pinned()\n    with fresh(HELDOUT):\n        return L.cmd_repeat(cell)\n"
RD = "    held(cell)\n    need_pinned()\n    with fresh(HELDOUT):\n        return L.cmd_read(cell, tl, workers, seed)\n"
MBF = '(mk["model"]["id"], mk["model"]["sha256"], mk["kind"]["sha256"]) != (MODEL_ID, MODEL_SHA256, KIND_SHA256)'
ROW1 = 'return "transfer" if g["attribution"]["positive"] else "limited"'
ROW2 = 'return "no-transfer" if g["room"] >= g["room_min"] else "no-room"'
GATED = 'if g.get("cells") != list(HELDOUT) or "row" not in g:'
UNDER = "return os.path.splitdrive(p)[0] == os.path.splitdrive(b)[0] and os.path.commonpath([p, b]) == b"
SMK = 'for k in ("order", "digest", "made", "outside"))'
SRD = 'for k in ("budget", "routed", "status"))'
P4P = 'all(p4["first"][k] == sc["G-N4p"][k] for k in ("room", "frac", "lower", "pass"))'
GEOP = 'and all(geo[k] == sc["G-geo"][k] for k in ("fail_rows", "wrong", "unknown_fail"))}'
OUT_R = '    out_p = os.path.join(L.N4, "repro.%s.json" % cell)\n'
OUT_P = '    out_p = os.path.join(L.N4, cell, "n5.pairs.%s.json" % L.PTAG)\n'

# (id, what it breaks, file, old text, new text, equivalent?)
MUTANTS = [
    # the cells, the pins and the paths
    ("H001", "the families' order", "H", 'FAM = ("f6", "f7", "f8")', 'FAM = ("f6", "f8", "f7")', False),
    ("H002", "seed 104 for 103", "H", "SEEDS = (100, 101, 102, 103)", "SEEDS = (100, 101, 102, 104)", False),
    ("H003", "the cells family-major", "H", "for s in SEEDS for f in FAM)", "for f in FAM for s in SEEDS)", False),
    ("H004", "N-4's fresh cells are its dev 100-run cells", "H", "N4_FRESH = L.FRESH", "N4_FRESH = L.DEV100", False),
    ("H005", "the copies come from as2", "H", 'os.path.join(REPO, "build", "as1")', 'os.path.join(REPO, "build", "as2")',
     False),
    ("H006", "another manifest", "H", '"rl", "data", "as1", "manifest.json")', '"rl", "data", "as2", "manifest.json")',
     False),
    ("H007", "the pack marine.v1", "H", '"packs", "marine.dnv.v1.json")', '"packs", "marine.v1.json")', False),
    ("H008", "another family registry", "H", '"ship", "families.json")', '"ship", "families.v0.json")', False),
    ("H009", "another model id", "H", 'MODEL_ID = "pq-d246dac3f9fb9b33"', 'MODEL_ID = "pq-d246dac3f9fb9b34"', False),
    ("H010", "another model sha256", "H", 'e35953a5a729"', 'e35953a5a728"', False),
    ("H011", "another kind sha256", "H", '9657aa23a4141a6"', '9657aa23a4141a7"', False),
    ("H012", "room_min is three times the need", "H", "ROOM_K = 2 ", "ROOM_K = 3 ", False),
    ("H013", "the metrics' order", "H", 'METRICS = ("model", "kind", "prior")', 'METRICS = ("kind", "model", "prior")', False),
    # fresh, n4_roots, held, pinned
    ("H014", "fresh does not give FRESH back", "H", "        L.FRESH = was\n", "        pass\n", False),
    ("H015", "fresh keeps N-4's cells too", "H", "    L.FRESH = tuple(cells)\n", "    L.FRESH = tuple(cells) + was\n", False),
    ("H016", "n4_roots gives N-3's root N-2's", "H", '("m0b", "n1", "n2", "n3"))\n    try:', '("m0b", "n1", "n2", "n2"))\n    try:',
     False),
    ("H017", "n4_roots does not give the roots back", "H", "        A.M0B, A.N1, G.N2, N3.N3 = was\n", "        pass\n", False),
    ("H018", "N-4's fresh cells pass as held-out", "H", "    if cell not in HELDOUT:\n", "    if cell not in HELDOUT + N4_FRESH:\n",
     False),
    ("H019", "pinned reads freeze.json after n4_learn refused", "H", "    why = L.frozen_ok()\n    if why:\n        return why\n",
     "    why = L.frozen_ok()\n", False),
    ("H020", "the pins leave out the kind table", "H", PINS, '(f["model_id"], f["model_sha256"]) != (MODEL_ID, MODEL_SHA256)',
     False),
    ("H021", "the pins leave out the model's sha256", "H", PINS, '(f["model_id"], f["kind_sha256"]) != (MODEL_ID, KIND_SHA256)',
     False),
    ("H022", "the pins leave out the model id", "H", PINS,
     '(f["model_sha256"], f["kind_sha256"]) != (MODEL_SHA256, KIND_SHA256)', False),
    ("H023", "need_pinned lets anything through", "H", "    why = pinned()\n    if why:\n", "    why = pinned()\n    if False:\n",
     False),
    # the copy
    ("H024", "the manifest need not be committed", "H", "    if not L.committed([MANIFEST]):\n", "    if False:\n", False),
    ("H025", "any manifest format", "H", TAGS, '(m.get("pool_tag"), m.get("table_tag")) != (A.BASE_POOL, A.BASE_TABLE)', False),
    ("H026", "any pool tag", "H", TAGS, '(m.get("format"), m.get("table_tag")) != ("obrussa-as1-manifest", A.BASE_TABLE)', False),
    ("H027", "any table tag", "H", TAGS, '(m.get("format"), m.get("pool_tag")) != ("obrussa-as1-manifest", A.BASE_POOL)', False),
    ("H028", "any pack", "H", '    if L.sha256(PACK) != m["pack_sha256"]:\n', "    if False:\n", False),
    ("H029", "any family registry", "H", '    if L.sha256(FAMILIES) != m["families_sha256"]:\n', "    if False:\n", False),
    ("H030", "the first of two entries", "H", "    if len(es) != 1:\n", "    if not es:\n", False),
    ("H031", "any run count", "H", ENTRY, '(e["family"], e["seed"]) != (f, int(s[1:]))', False),
    ("H032", "any seed", "H", ENTRY, '(e["family"], e["runs_target"]) != (f, 100)', False),
    ("H033", "any family", "H", ENTRY, '(e["seed"], e["runs_target"]) != (int(s[1:]), 100)', False),
    ("H034", "an entry without files", "H", '    if not e["files"] or any(', "    if any(", False),
    ("H035", "a name with a folder", "H", NAMES, 'any(n in (".", "..") for n in e["files"])', False),
    ("H036", "the names . and ..", "H", NAMES, 'any(os.path.basename(n) != n for n in e["files"])', False),
    ("H037", "a copy over an existing one", "H", '    if os.path.exists(dst):\n        sys.exit("exists: %s" % dst)\n', "",
     False),
    ("H038", "an empty write-ahead log is refused", "H", "os.path.getsize(wal) > 0", "os.path.getsize(wal) >= 0", False),
    ("H039", "a write-ahead log with pages is copied past", "H",
     "    if os.path.exists(wal) and os.path.getsize(wal) > 0:\n", "    if False:\n", False),
    ("H040", "the sources' size is not checked (a size that differs is a sha256 that differs)", "H",
     'os.path.getsize(p) != v["bytes"] or ', "", True),
    ("H041", "the sources' sha256 is not checked", "H", ' or L.sha256(p) != v["sha256"]:\n', ":\n", False),
    ("H042", "a missing source is not checked", "H", "        if not os.path.isfile(p) or ", "        if ", False),
    ("H043", "the sources are not checked before the copy", "H", PRE, "", False),
    ("H044", "the copies are not checked", "H",
     'bad = [name for name, v in files if L.sha256(os.path.join(dst, name)) != v["sha256"]]', "bad = []", False),
    ("H045", "left names nothing", "H", '"left": sorted(set(os.listdir(src)) - set(e["files"])),', '"left": [],', False),
    ("H046", "files counts one less", "H", '"files": len(files),', '"files": len(files) - 1,', False),
    # stage A's numbers and ready
    ("H047", "the room at 4b*", "H", ROOM, 'max(L.got(r, g, "4b*")[0] for g in L.TEN)', False),
    ("H048", "the room over three generators", "H", ROOM, 'max(L.got(r, g, "2b*")[0] for g in L.TEN[:3])', False),
    ("H049", "the room of L3Z", "H", 'r["all"] - max(L.got', 'r["l3z"] - max(L.got', False),
    ("H050", "the need rounds an exact count up", "H", "for x in cells) - 1e-9))", "for x in cells) + 1e-9))", False),
    ("H051", "the need of ALL*", "H", 'L.cell_row(x, arms=False)["runs"] for x in cells)',
     'L.cell_row(x, arms=False)["all"] for x in cells)', False),
    ("H052", "ready takes any cells", "H", '    if sc.get("cells") != cells:\n', "    if False:\n", False),
    ("H053", "ready does not compare G-N4p's room", "H", P4R, 'sc.get("G-N4p", {}).get(k) for k in ("frac", "lower", "pass"))',
     False),
    ("H054", "ready does not compare G-N4p's frac", "H", P4R, 'sc.get("G-N4p", {}).get(k) for k in ("room", "lower", "pass"))',
     False),
    ("H055", "ready does not compare G-N4p's lower bound", "H", P4R,
     'sc.get("G-N4p", {}).get(k) for k in ("room", "frac", "pass"))', False),
    ("H056", "ready does not compare G-N4p's pass", "H", P4R,
     'sc.get("G-N4p", {}).get(k) for k in ("room", "frac", "lower"))', False),
    ("H057", "ready does not recount the room", "H", '    if room != sc.get("G-N4", {}).get("room"):\n', "    if False:\n",
     False),
    ("H058", "G-geo of gate.n3.json alone", "H", GEOR, 'if not sc.get("G-geo", {}).get("pass"):', False),
    ("H059", "G-geo of the files alone", "H", GEOR, 'if not geo["pass"]:', False),
    ("H060", "ready does not pin", "H", "    why += pinned()\n", "", False),
    ("H061", "ready says 0 whatever", "H", "    return 0 if not why else 1\n", "    return 0\n", False),
    ("H062", "room_min is the need", "H", '"room_min": ROOM_K * need,', '"room_min": need,', False),
    ("H063", "room_enough is above room_min", "H", '"room_enough": room >= ROOM_K * need}', '"room_enough": room > ROOM_K * need}',
     False),
    # make, repeat, read
    ("H064", "make of any cell", "H", MK, MK.replace("    held(cell)\n", ""), False),
    ("H065", "make without the pins", "H", MK, MK.replace("    need_pinned()\n", ""), False),
    ("H066", "make with N-4's fresh cells", "H", MK, MK.replace("fresh(HELDOUT)", "fresh(N4_FRESH)"), False),
    ("H067", "repeat of any cell", "H", RP, RP.replace("    held(cell)\n", ""), False),
    ("H068", "repeat without the pins", "H", RP, RP.replace("    need_pinned()\n", ""), False),
    ("H069", "repeat with N-4's fresh cells", "H", RP, RP.replace("fresh(HELDOUT)", "fresh(N4_FRESH)"), False),
    ("H070", "read of any cell", "H", RD, RD.replace("    held(cell)\n", ""), False),
    ("H071", "read without the pins", "H", RD, RD.replace("    need_pinned()\n", ""), False),
    ("H072", "read with N-4's fresh cells", "H", RD, RD.replace("fresh(HELDOUT)", "fresh(N4_FRESH)"), False),
    # the gate
    ("H073", "made_by_frozen leaves out the kind table", "H", MBF,
     '(mk["model"]["id"], mk["model"]["sha256"]) != (MODEL_ID, MODEL_SHA256)', False),
    ("H074", "made_by_frozen leaves out the model's sha256", "H", MBF,
     '(mk["model"]["id"], mk["kind"]["sha256"]) != (MODEL_ID, KIND_SHA256)', False),
    ("H075", "made_by_frozen leaves out the model id", "H", MBF,
     '(mk["model"]["sha256"], mk["kind"]["sha256"]) != (MODEL_SHA256, KIND_SHA256)', False),
    ("H076", "made_by_frozen finds nothing", "H", "            bad.append(x)\n", "            pass\n", False),
    ("H077", "the gate takes any make", "H", '    if bad:\n        sys.exit("not made by', '    if False:\n        sys.exit("not made by',
     False),
    ("H078", "the rows transfer and limited swapped", "H", ROW1, 'return "limited" if g["attribution"]["positive"] else "transfer"',
     False),
    ("H079", "no-transfer needs more than room_min", "H", ROW2, ROW2.replace(">=", ">"), False),
    ("H080", "a failed gate is no-room", "H", ROW2, 'return "no-room"', False),
    ("H081", "the row of the first gate alone", "H", '    if g["pass"]:\n', '    if g["G"]["pass"]:\n', False),
    ("H082", "the room of the eleven", "H", 'g["room"] = g["split"]["room 10"]', 'g["room"] = g["split"]["room 11"]', False),
    ("H083", "the gate's room_min is the need", "H", 'g["room_min"] = ROOM_K * g["G"]["need"]', 'g["room_min"] = g["G"]["need"]',
     False),
    ("H084", "the gate names no model", "H", "    g[\"model\"] = MODEL_ID\n", "", False),
    ("H085", "the gate without the pins", "H", "    need_pinned()\n    cells = list(HELDOUT)\n", "    cells = list(HELDOUT)\n", False),
    # gated, vcell, verify
    ("H086", "a gate of other cells", "H", GATED, 'if "row" not in g:', False),
    ("H087", "a gate without a row", "H", GATED, 'if g.get("cells") != list(HELDOUT):', False),
    ("H088", "the cell of the least d", "H", "    top = max(d.values())\n", "    top = min(d.values())\n", False),
    ("H089", "the last cell on a tie", "H", "next(x for x in HELDOUT if d[x] == top)", "next(x for x in reversed(HELDOUT) if d[x] == top)",
     False),
    ("H090", "verify without the pins", "H", "    cell = vcell(gated(gate_p))\n    need_pinned()\n", "    cell = vcell(gated(gate_p))\n",
     False),
    ("H091", "verify with N-4's fresh cells", "H", "    with fresh(HELDOUT):\n        return L.cmd_verify(cell)\n",
     "    with fresh(N4_FRESH):\n        return L.cmd_verify(cell)\n", False),
    # under, regate, same_make, same_read
    ("H092", "under minds the case", "H", "    p, b = (os.path.normcase(os.path.abspath(x)) for x in (path, base))\n",
     "    p, b = (os.path.abspath(x) for x in (path, base))\n", False),
    ("H093", "under asks commonpath about two drives", "H", UNDER, "return os.path.commonpath([p, b]) == b", False),
    ("H094", "under is a prefix", "H", UNDER, "return p.startswith(b)", False),
    ("H095", "regate reads N-4's files from n3", "H", '    L.N4 = os.path.join(base, "n4")\n', '    L.N4 = os.path.join(base, "n3")\n',
     False),
    ("H096", "regate does not give N4 back", "H", "    finally:\n        L.N4 = was\n", "    finally:\n        pass\n", False),
    ("H097", "regate's cells are n4_learn's FRESH", "H", "            cells = list(N4_FRESH)\n", "            cells = list(L.FRESH)\n",
     False),
    ("H098", "same_make leaves out the order", "H", SMK, 'for k in ("digest", "made", "outside"))', False),
    ("H099", "same_make leaves out the digest", "H", SMK, 'for k in ("order", "made", "outside"))', False),
    ("H100", "same_make leaves out made", "H", SMK, 'for k in ("order", "digest", "outside"))', False),
    ("H101", "same_make leaves out outside", "H", SMK, 'for k in ("order", "digest", "made"))', False),
    ("H102", "same_make leaves out the inputs", "H", '"inputs": new["inputs"] == old["inputs"]', '"inputs": True', False),
    ("H103", "same_make leaves out the model", "H", '"model": new["model"] == old["model"]', '"model": True', False),
    ("H104", "same_make leaves out the kind table", "H", '"kind": new["kind"] == old["kind"]', '"kind": True', False),
    ("H105", "same_make leaves out b*", "H", '(new["L"], new["b_star"]) == (old["L"], old["b_star"])', 'new["L"] == old["L"]', False),
    ("H106", "same_read without the budgets' set", "H", "sorted(nb) == sorted(ob) and all(", "all(", False),
    ("H107", "same_read leaves out the budget", "H", SRD, 'for k in ("routed", "status"))', False),
    ("H108", "same_read leaves out routed", "H", SRD, 'for k in ("budget", "status"))', False),
    ("H109", "same_read leaves out the status", "H", SRD, 'for k in ("budget", "routed"))', False),
    ("H110", "same_read leaves out the cost", "H", 'out[a]["cost"] = new["arms"][a]["cost"] == old["arms"][a]["cost"]',
     'out[a]["cost"] = True', False),
    # the reproduction
    ("H111", "repro of any cell", "H", "    if cell not in N4_FRESH:\n", "    if False:\n", False),
    ("H112", "repro over an existing one", "H", OUT_R + '    if os.path.exists(out_p):\n        sys.exit("exists: %s" % out_p)\n',
     OUT_R, False),
    ("H113", "repro writes anywhere", "H", "    if under(L.N4, base):\n", "    if False:\n", False),
    ("H114", "repro without the pins", "H", "base: %s\" % L.N4)\n    need_pinned()\n", "base: %s\" % L.N4)\n", False),
    ("H115", "the gate is not recounted", "H", '"gate": json.loads(json.dumps(g)) == g4', '"gate": True', False),
    ("H116", "the cells are not compared", "H", '"cells": sc["cells"] == list(N4_FRESH)', '"cells": True', False),
    ("H117", "the room is not compared", "H", '"room": room == sc["G-N4"]["room"]', '"room": True', False),
    ("H118", "G-N4p's room is not compared", "H", P4P, 'all(p4["first"][k] == sc["G-N4p"][k] for k in ("frac", "lower", "pass"))',
     False),
    ("H119", "G-N4p's frac is not compared", "H", P4P, 'all(p4["first"][k] == sc["G-N4p"][k] for k in ("room", "lower", "pass"))',
     False),
    ("H120", "G-N4p's lower bound is not compared", "H", P4P,
     'all(p4["first"][k] == sc["G-N4p"][k] for k in ("room", "frac", "pass"))', False),
    ("H121", "G-N4p's pass is not compared", "H", P4P,
     'all(p4["first"][k] == sc["G-N4p"][k] for k in ("room", "frac", "lower"))', False),
    ("H122", "G-geo's pass is not compared", "H", '"G-geo": geo["pass"] == sc["G-geo"]["pass"]\n', '"G-geo": True\n', False),
    ("H123", "G-geo's fail rows are not compared", "H", GEOP,
     'and all(geo[k] == sc["G-geo"][k] for k in ("wrong", "unknown_fail"))}', False),
    ("H124", "G-geo's wrong rows are not compared", "H", GEOP,
     'and all(geo[k] == sc["G-geo"][k] for k in ("fail_rows", "unknown_fail"))}', False),
    ("H125", "G-geo's unknown fail rows are not compared", "H", GEOP,
     'and all(geo[k] == sc["G-geo"][k] for k in ("fail_rows", "wrong"))}', False),
    ("H126", "the make and read under the ladder's roots", "H", "    with n4_roots(base), fresh(N4_FRESH):\n",
     "    with fresh(N4_FRESH):\n", False),
    ("H127", "the make and read with n4_learn's FRESH", "H", "    with n4_roots(base), fresh(N4_FRESH):\n",
     "    with n4_roots(base):\n", False),
    ("H128", "the read with another seed", "H", '"read": L.cmd_read(cell, tl, workers, seed)}',
     '"read": L.cmd_read(cell, tl, workers, seed + 1)}', False),
    ("H129", "the new files against themselves", "H", 'for d in (L.N4, os.path.join(base, "n4"))]', "for d in (L.N4, L.N4)]",
     False),
    ("H130", "ok without the recount", "H", "    ok = (all(recount.values()) and not any(rc.values())",
     "    ok = (not any(rc.values())", False),
    ("H131", "ok without the return codes", "H", " and not any(rc.values()) and all(", " and all(", False),
    ("H132", "ok without the arms of the make", "H", ' and all(sm["arms"].values())\n', "\n", False),
    ("H133", "ok without the rest of the make", "H", '          and all(v for k, v in sm.items() if k != "arms")',
     "          and True", False),
    ("H134", "ok without the readings", "H", " and all(all(v.values()) for v in sr.values())\n", "\n", False),
    ("H135", "ok without legalized", "H", '          and rd["legalized"] == 0 and ', "          and ", False),
    ("H136", "ok without above_all", "H", ' and rd["above_all"] == one["read"][1]["above_all"])', ")", False),
    ("H137", "repro says 0 whatever", "H", "    return 0 if ok else 1\n", "    return 0\n", False),
    # pairs and pairsum
    ("H138", "pairs of any cell", "H", "    held(cell)\n    gated(gate_p)\n", "    gated(gate_p)\n", False),
    ("H139", "pairs before the gate", "H", "    held(cell)\n    gated(gate_p)\n", "    held(cell)\n", False),
    ("H140", "pairs over an existing file (write_new refuses it with the same words, after the features)", "H",
     OUT_P + '    if os.path.exists(out_p):\n        sys.exit("exists: %s" % out_p)\n', OUT_P, True),
    ("H141", "pairs without the pins", "H", "    need_pinned()\n    t0 = time.perf_counter()\n", "    t0 = time.perf_counter()\n",
     False),
    ("H142", "pairs with N-4's fresh cells", "H", "    with fresh(HELDOUT):\n        mp, kp = L.sources(cell)\n",
     "    with fresh(N4_FRESH):\n        mp, kp = L.sources(cell)\n", False),
    ("H143", "pairs of a model trained on the cell", "H", "    L.model_cells_ok(cell, model, kind)\n", "", False),
    ("H144", "the kind table's q is the prior", "H", '"kind": L.q_rows(F.X, kind["q"])', '"kind": L.q_rows(F.X, L.prior_table())',
     False),
    ("H145", "the prior is the kind table", "H", '"prior": L.q_rows(F.X, L.prior_table())', '"prior": L.q_rows(F.X, kind["q"])',
     False),
    ("H146", "U counts the fails", "H", '"U": len(y), "fails": int(y.sum()),', '"U": int(y.sum()), "fails": int(y.sum()),', False),
    ("H147", "pairsum before the gate", "H", "    gated(gate_p)\n    rows = {", "    rows = {", False),
    ("H148", "pairsum of any model", "H", '    if any(r["model"] != MODEL_ID for r in rows.values()):\n', "    if False:\n", False),
    ("H149", "a mean over None", "H", "return None if any(v is None for v in vals) else round(sum(vals) / len(vals), 6)",
     "return round(sum(v or 0 for v in vals) / len(vals), 6)", False),
    ("H150", "below_kind counts the equal", "H", '["logloss"] < rows[x]["metrics"]["kind"]["logloss"]',
     '["logloss"] <= rows[x]["metrics"]["kind"]["logloss"]', False),
    ("H151", "the AUC means the log loss", "H", '"auc": {k: mean(HELDOUT, k, "auc") for k in METRICS},',
     '"auc": {k: mean(HELDOUT, k) for k in METRICS},', False),
    ("H152", "by_family by the first family", "H", 'if x.startswith(f + "-")] for f in FAM}',
     'if x.startswith(FAM[0] + "-")] for f in FAM}', False),
    ("H153", "the table without the Brier score", "H", 'for m in ("logloss", "brier", "auc")}', 'for m in ("logloss", "auc")}',
     False),
    ("H154", "U is the cells'", "H", '"U": sum(rows[x]["U"] for x in HELDOUT)', '"U": len(HELDOUT)', False),
    ("H155", "the fails' sum", "H", '"fails": sum(rows[x]["fails"] for x in HELDOUT)}', '"fails": 0}', False),
]


def run(m, src):
    mid, what, fk, old, new, equiv = m
    n = src[fk].count(old)
    if n != 1:
        return mid, what, equiv, "bad (%d matches)" % n, "", 0.0
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for k, name in FILES.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(src[k].replace(old, new) if k == fk else src[k])
        env = dict(os.environ, N5_SCRIPTS=tmp, N5_REPO=REPO, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        env.pop("N5_AS1", None)
        try:
            r = subprocess.run([sys.executable, TEST, "-f"], env=env, capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return mid, what, equiv, "red", "timeout %d s" % TIMEOUT, time.perf_counter() - t0
        tail = (r.stderr or "").strip().splitlines()
        last = tail[-1] if tail else ""
        return mid, what, equiv, "red" if r.returncode else "green", last, time.perf_counter() - t0


def main():
    a = sys.argv[1:]
    jobs, only = 1, None
    if "--jobs" in a:
        jobs = int(a[a.index("--jobs") + 1])
    if "--only" in a:
        only = set(a[a.index("--only") + 1].split(","))
    src = {}
    for k, name in FILES.items():
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            src[k] = f.read()
    ids = [m[0] for m in MUTANTS]
    if len(set(ids)) != len(ids):
        sys.exit("two mutants of one id")
    ms = [m for m in MUTANTS if only is None or m[0] in only]
    if "--check" in a:
        bad = [(m[0], src[m[2]].count(m[3])) for m in ms if src[m[2]].count(m[3]) != 1 or m[3] == m[4]]
        print(json.dumps({"mutants": len(ms), "equivalent": sum(m[5] for m in ms), "bad": bad}, sort_keys=True))
        return 1 if bad else 0
    if shutil.which("git") is None:
        sys.exit("the tests need git")
    with ThreadPoolExecutor(jobs) as ex:
        rows = []
        for row in ex.map(lambda m: run(m, src), ms):
            mid, what, equiv, verdict, last, wall = row
            print("%s %-5s %6.1f s  %s%s  [%s]" % (mid, verdict, wall, what, " (equivalent)" if equiv else "", last),
                  flush=True)
            rows.append(row)
    bad = [mid for mid, _, equiv, v, _, _ in rows if v != "red" and not equiv]
    out = {"mutants": len(rows), "red": sum(v == "red" for _, _, _, v, _, _ in rows),
           "equivalent": [mid for mid, _, e, _, _, _ in rows if e],
           "green": [mid for mid, _, _, v, _, _ in rows if v == "green"],
           "bad": [mid for mid, _, _, v, _, _ in rows if v.startswith("bad")], "survived": bad,
           "wall_s": round(sum(w for _, _, _, _, _, w in rows), 1)}
    print(json.dumps(out, sort_keys=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
