"""N-7: the non-learned room of the making at 250 runs, and a report-only read of the frozen pair-verdict model there
(docs/orders/n7-room250-order.md). Every tool of N-1 to N-4 is unchanged; this file names the five cells, compares the
official outputs with the prototype's, decides the row and reads the frozen arms.
  python scripts/n7_room.py repro <cell>                 the official outputs of the cell against the prototype's
  python scripts/n7_room.py make <cell>                  n4_learn's make of a cell of this round (the frozen model, pinned)
  python scripts/n7_room.py read <cell> [--tl 600] [--workers 8] [--seed 1]
  python scripts/n7_room.py oml                          n4_learn's gate over the five cells, report only
  python scripts/n7_room.py row <gate.n1> <gate.n2> <gate.n3>   the decision row
repro  compares what both sides have (the pool's candidates without ids and clocks; the table's digest and counts; the
       ceilings, the rules, the generators' digests, the readings' routed and status). Exit 1 on a difference or when the
       official side has nothing to compare.
row    the order's table, first match from the top; G-geo must hold. G-N4 and G-N4p are recounted from the cells' files and
       must be the N-3 gate's; a reading that is not OPTIMAL at 2 b* makes a second gate on min(bound, ALL*), and a gate
       passes only when both do. Prints one JSON line.
Roots as n4_learn reads them ($M0B_ROOT, $N1_ROOT, $N2_ROOT, $N3_ROOT, $N4_ROOT); $N7_PROTO the prototype's root (N-1's
tools) and $N7_PROTO-n2, -n3, -n4 N-2's to N-4's. Never overwrites."""
import contextlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("N7_REPO") or os.path.dirname(HERE)     # N7_REPO: the mutation table's copies live outside it
sys.path.insert(0, os.path.join(REPO, "scripts"))
import n5_heldout as H  # noqa: E402   the frozen model's pins
import n4_learn as L  # noqa: E402
import n3_geo as N3  # noqa: E402
import n2_gen as G  # noqa: E402
import n1_arms as A  # noqa: E402

CELLS = tuple("%s-n250-s9" % f for f in ("f1", "f2", "f3", "f4", "f5"))
PROTO_CELL = "f2-n250-s9"
PROTO = os.environ.get("N7_PROTO") or os.path.join(REPO, "build", "n7-proto")
RUN_TAG = L.PTAG
TABLE_TAG = "v1"
ROWS = ("no-ceiling", "closed", "room-other", "room-P")


def ours(cell):
    if cell not in CELLS:
        sys.exit("%s is not a cell of this round" % cell)


@contextlib.contextmanager
def fresh():
    """n4_learn's FRESH is this round's cells while the block runs."""
    was = L.FRESH
    L.FRESH = CELLS
    try:
        yield
    finally:
        L.FRESH = was


# -- the prototype -----------------------------------------------------------------------------------------------------
def canon_pool(p):
    return [{k: v for k, v in c.items() if k not in A.NOT_COMPARED} for c in p["cands"]]


def canon_table(t):
    return {k: t[k] for k in ("pool", "n_cand", "rows", "rows_digest", "fail", "tiers", "n_timeout")}


def canon_ceil(c):
    return {a: (v["routed"], v["status"]) for a, v in c["arms"].items()}


def canon_tgen(t):
    rules = {}
    for g, v in t["rules"].items():
        at = {}
        for b, x in v["at"].items():
            at[b] = [(y["routed"], y["status"]) for y in x] if isinstance(x, list) else (x["routed"], x["status"])
        rules[g] = at
    return {"B": t["B"], "all_known": t["all_known"], "b_star": t["b_star"], "new": t["new"], "rules": rules}


def canon_make(key):
    def f(m):
        return {"L": m["L"], "b_star": m["b_star"], "digest": {g: v["digest"] for g, v in m[key].items()}}
    return f


def canon_read(key):
    def f(r):
        return {g: {b: (x["routed"], x["status"]) for b, x in v["at"].items()} for g, v in r[key].items()}
    return f


def compare_list(cell):
    """(label, official file, prototype's file, canonical form) of what the two sides compare."""
    t = RUN_TAG

    def p1(name):
        return os.path.join(A.N1, cell, name), os.path.join(PROTO, cell, name)

    def px(root, tag, name):
        return os.path.join(root, cell, name), os.path.join(PROTO + tag, cell, name)
    return [
        ("pool", *p1("pool.%s.json" % t), canon_pool),
        ("table", *p1("table.%s.json" % TABLE_TAG), canon_table),
        ("ceil", *p1("n1.ceil.%s.json" % t), canon_ceil),
        ("tgen", *p1("n1.tgen.%s.json" % t), canon_tgen),
        ("n2make", *px(G.N2, "-n2", "n2.make.%s.json" % t), canon_make("gens")),
        ("n2read", *px(G.N2, "-n2", "n2.read.%s.json" % t), canon_read("gens")),
        ("n3make", *px(N3.N3, "-n3", "n3.make.%s.json" % t), canon_make("gens")),
        ("n3read", *px(N3.N3, "-n3", "n3.read.%s.json" % t), canon_read("gens")),
        ("n4make", *px(L.N4, "-n4", "n4.make.%s.json" % t), canon_make("arms")),
        ("n4read", *px(L.N4, "-n4", "n4.read.%s.json" % t), canon_read("arms")),
    ]


def cmd_repro(cell):
    ours(cell)
    if cell != PROTO_CELL:
        sys.exit("the prototype is %s" % PROTO_CELL)
    same, differ, absent = [], [], []
    for name, off, pro, canon in compare_list(cell):
        if not os.path.exists(off):
            absent.append(name)
            continue
        if not os.path.exists(pro):
            sys.exit("no prototype file: %s" % pro)
        (same if canon(A.load(off)) == canon(A.load(pro)) else differ).append(name)
    print(json.dumps({"cell": cell, "same": same, "differ": differ, "absent": absent}, sort_keys=True))
    return 1 if differ or not same else 0


# -- the frozen arms (report only) -------------------------------------------------------------------------------------
def cmd_make(cell):
    ours(cell)
    H.need_pinned()
    with fresh():
        return L.cmd_make(cell)


def cmd_read(cell, tl, workers, seed):
    ours(cell)
    H.need_pinned()
    with fresh():
        return L.cmd_read(cell, tl, workers, seed)


def cmd_oml():
    H.need_pinned()
    out = {"report_only": True, "gate": L.gate(CELLS)}
    print(json.dumps(out, sort_keys=True))
    return 0


# -- the row -----------------------------------------------------------------------------------------------------------
def one(xs, runs):
    s, lo = sum(xs) / sum(runs), A.lower(xs, runs)
    return {"room": sum(xs), "frac": round(s, 4), "lower": round(lo, 4), "pass": s >= N3.G_N4_MIN and lo > 0}


def g_n4(cells):
    """G-N4 recounted from the cells' files: the room at 2 b* left by the best of the ten, on the second gate when a reading
    is not proved (as n4_learn.g_n4p does for G-N4p)."""
    rows = [L.cell_row(x, arms=False) for x in cells]
    runs = [r["runs"] for r in rows]
    b = "2b*"
    found = [r["all"] - max(L.got(r, g, b)[0] for g in L.TEN) for r in rows]
    opt_ = [r["all"] - max(L.optimistic(r, g, b) for g in L.TEN) for r in rows]
    unproved = sum(L.got(r, g, b)[1] != "OPTIMAL" for r in rows for g in L.TEN)
    first = one(found, runs)
    second = one(opt_, runs) if unproved else None
    return {"first": first, "second": second, "unproved@2b*": unproved,
            "pass": first["pass"] and (second is None or second["pass"])}


def row_of(g_n1, g_n4_pass, g_n4p_pass):
    """The order's decision table, first match from the top."""
    if not g_n1:
        return ROWS[0]
    if not g_n4_pass:
        return ROWS[1]
    if not g_n4p_pass:
        return ROWS[2]
    return ROWS[3]


def same_first(gate, mine):
    return all(mine["first"][k] == gate[k] for k in ("room", "frac", "lower", "pass"))


def cmd_row(n1_p, n2_p, n3_p):
    sc1, sc2, sc3 = (A.load(p)["scales"]["250"] for p in (n1_p, n2_p, n3_p))
    if sc3.get("cells") != list(CELLS) or sc2.get("cells") != list(CELLS) or sc1.get("cells") != list(CELLS):
        sys.exit("the gates are not of this round's cells")
    if not sc3["G-geo"]["pass"]:
        print(json.dumps({"row": None, "stop": "G-geo", "G-geo": sc3["G-geo"]}, sort_keys=True))
        return 1
    n4, n4p = g_n4(CELLS), L.g_n4p(CELLS)
    if not same_first(sc3["G-N4"], n4) or not same_first(sc3["G-N4p"], n4p):
        sys.exit("G-N4 or G-N4p recounted is not the N-3 gate's")
    row = row_of(sc1["G-N1"]["pass"], n4["pass"], n4p["pass"])
    print(json.dumps({"row": row, "G-N1": sc1["G-N1"], "G-N2": sc1["G-N2"], "G-N3": sc2["G-N3"], "G-N3z": sc2["G-N3z"],
                      "G-N4": n4, "G-N4p": n4p, "G-N4z": sc3["G-N4z"], "G-geo": sc3["G-geo"], "cells": list(CELLS)},
                     sort_keys=True))
    return 0


def opt(rest, name, default, kind):
    return kind(rest[rest.index(name) + 1]) if name in rest else default


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "repro":
        return cmd_repro(a[1])
    if len(a) == 2 and a[0] == "make":
        return cmd_make(a[1])
    if len(a) >= 2 and a[0] == "read":
        return cmd_read(a[1], opt(a, "--tl", 600.0, float), opt(a, "--workers", 8, int), opt(a, "--seed", 1, int))
    if a == ["oml"]:
        return cmd_oml()
    if len(a) == 4 and a[0] == "row":
        return cmd_row(a[1], a[2], a[3])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
