"""N-5: N-4's frozen generator read once on the twelve held-out 100-run cells (docs/orders/n5-heldout-order.md).

The cells are the sealed test cells of M-1b's split at 100 runs (rl/data/as1/manifest.json): the held-out families f6, f7
and f8 x the sealed seeds 100-103. M-1b built them (scene, pool l2, near table n1) and nothing has read them since: no
M-0b method, no label, no step of N-1 to N-4. This round copies each one byte for byte from build/as1 (read only: the
files are checked against the manifest before and after the copy, nothing is written there) into $M0B_ROOT. Then N-1's
union pool is built on it, N-1's, N-2's and N-3's measurements run and N-4's three arms are made and read with N-4's
frozen model (rl/data/n4, pq-d246dac3f9fb9b33). Every tool of N-1 to N-4 is unchanged. n4_learn reads the frozen files for
the cells of its FRESH (N-4's ten fresh cells); while a command of this file runs, FRESH is the twelve held-out cells.
This file adds the reproduction, the copy, the readiness check, the gate's decision row and the pair model's diagnostic.

  python scripts/n5_heldout.py repro <cell> <n4 base> <n4 logs> [--tl 600] [--workers 8] [--seed 1]
  python scripts/n5_heldout.py copy <cell>
  python scripts/n5_heldout.py ready <gate.n3.json>
  python scripts/n5_heldout.py make <cell>
  python scripts/n5_heldout.py repeat <cell>
  python scripts/n5_heldout.py read <cell> [--tl 60] [--workers 8] [--seed 1]
  python scripts/n5_heldout.py gate
  python scripts/n5_heldout.py verify <gate.n5.json>
  python scripts/n5_heldout.py pairs <cell> <gate.n5.json>
  python scripts/n5_heldout.py pairsum <gate.n5.json>

repro   before any held-out file is opened (order §3.1), on N-4's files (<n4 base>/{m0b,n1,n2,n3,n4} in place of the roots,
        <n4 logs>/gate.n3.json and gate.n4.json): N-4's gate recounted by this driver is gate.n4.json; the room, G-N4p
        and G-geo recounted are gate.n3.json's; <cell>'s make and read again into $N4_ROOT (not under <n4 base>) are N-4's
        (orders, digests, made, outside, inputs, the model, the readings' budget, routed, status and cost)
        -> $N4_ROOT/repro.<cell>.json; 0 only when all of it holds
copy    -> $M0B_ROOT/<cell>/: the files the manifest lists for the cell, every one checked (size, sha256) before any is
        copied and every copy after; the manifest committed and as in the tree, the pack and the family registry the
        manifest's; a write-ahead log with pages is refused; files the manifest does not list are left (named in "left")
ready   0 only when stage B may make: gate.n3.json of the twelve cells, its G-N4p and its room recounted from the files,
        G-geo passing in the files and in gate.n3.json, the frozen files usable (n4_learn.frozen_ok) and the ones pinned
        here. G-N4p is reported and not required (order §3.3)
make, repeat, read  n4_learn's on a held-out cell (the frozen model and kind table, pinned)
gate    G-N6 over the twelve cells (n4_learn.gate: d = OM-L@2b* - best10@2b*, the second gate, the attribution), the room
        R = sum(ALL* - best10@2b*), room_min = ROOM_K x the gate's need, the decision row (transfer, limited, no-transfer,
        no-room) and the model; every make must be the pinned model's
verify  n4_learn's kernel check on the cell of the most d (the first in HELDOUT order on a tie), whatever the row
pairs   after the gate (a diagnostic, order §3.8): the frozen model's, the kind table's and N-2's prior's log loss, Brier
        and AUC over the cell's whole U against the union table -> $N4_ROOT/<cell>/n5.pairs.u1.json
pairsum the twelve cells' pairs: the means, the cells where the model is below the kind table, by family
Roots as n4_learn reads them ($M0B_ROOT, $N1_ROOT, $N2_ROOT, $N3_ROOT, $N4_ROOT); $N5_AS1 the source of the copies
(default build/as1); $N5_REPO the repository (default the parent of this file's folder; scripts/n5_mutants.py runs copies
from elsewhere). Never overwrites. Prints one JSON line (repro: n4_learn's make and read lines before its own)."""
import contextlib
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("N5_REPO") or os.path.dirname(HERE)     # N5_REPO: the mutation table's copies live outside it
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)
import n4_learn as L  # noqa: E402

A, G, N3 = L.A, L.G, L.N3
FAM = ("f6", "f7", "f8")
SEEDS = (100, 101, 102, 103)
HELDOUT = tuple("%s-n100-s%d" % (f, s) for s in SEEDS for f in FAM)
N4_FRESH = L.FRESH
AS1 = os.environ.get("N5_AS1") or os.path.join(REPO, "build", "as1")
MANIFEST = os.path.join(REPO, "rl", "data", "as1", "manifest.json")
PACK = os.path.join(REPO, "packs", "marine.dnv.v1.json")
FAMILIES = os.path.join(REPO, "bench", "ship", "families.json")
MODEL_ID = "pq-d246dac3f9fb9b33"
MODEL_SHA256 = "71e00bc3176e698ae17e80721890023d13079d2e905e8b8af0c9e35953a5a729"
KIND_SHA256 = "e1eb02113e01c4ca138c0577e8b219e2c5284ef45b497639b9657aa23a4141a6"
ROOM_K = 2             # a failed G-N6 is no-transfer when R >= ROOM_K x the gate's need, else no-room
METRICS = ("model", "kind", "prior")


@contextlib.contextmanager
def fresh(cells):
    """n4_learn's FRESH (the cells that read the frozen files) is cells while the block runs."""
    was = L.FRESH
    L.FRESH = tuple(cells)
    try:
        yield
    finally:
        L.FRESH = was


@contextlib.contextmanager
def n4_roots(base):
    """N-4's roots base/{m0b, n1, n2, n3} in place of $M0B_ROOT, $N1_ROOT, $N2_ROOT and $N3_ROOT while the block runs."""
    was = A.M0B, A.N1, G.N2, N3.N3
    A.M0B, A.N1, G.N2, N3.N3 = (os.path.join(base, x) for x in ("m0b", "n1", "n2", "n3"))
    try:
        yield
    finally:
        A.M0B, A.N1, G.N2, N3.N3 = was


def held(cell):
    if cell not in HELDOUT:
        sys.exit("%s is not a held-out 100-run cell of this round" % cell)


def pinned():
    """Why the frozen files may not be read here (an empty list when they may): n4_learn's reasons, then the pins."""
    why = L.frozen_ok()
    if why:
        return why
    f = A.load(L.frozen_files()["freeze"])
    if (f["model_id"], f["model_sha256"], f["kind_sha256"]) != (MODEL_ID, MODEL_SHA256, KIND_SHA256):
        why.append("the frozen model is not %s" % MODEL_ID)
    return why


def need_pinned():
    why = pinned()
    if why:
        sys.exit("the frozen model may not be used: %s" % "; ".join(why))


# -- the copy ----------------------------------------------------------------------------------------------------------
def manifest():
    if not L.committed([MANIFEST]):
        sys.exit("%s is not committed as in the tree" % L.rel(MANIFEST))
    m = A.load(MANIFEST)
    if (m.get("format"), m.get("pool_tag"), m.get("table_tag")) != ("obrussa-as1-manifest", A.BASE_POOL, A.BASE_TABLE):
        sys.exit("%s is not M-1b's manifest of pools %s and tables %s" % (L.rel(MANIFEST), A.BASE_POOL, A.BASE_TABLE))
    if L.sha256(PACK) != m["pack_sha256"]:
        sys.exit("%s is not the pack the held-out cells were built with" % L.rel(PACK))
    if L.sha256(FAMILIES) != m["families_sha256"]:
        sys.exit("%s is not the family registry the held-out cells were built with" % L.rel(FAMILIES))
    return m


def entry(m, cell):
    es = [e for e in m["cells"] if e["name"] == cell]
    if len(es) != 1:
        sys.exit("%s is in the manifest %d times" % (cell, len(es)))
    e = es[0]
    f, _, s = cell.split("-")
    if (e["family"], e["seed"], e["runs_target"]) != (f, int(s[1:]), 100):
        sys.exit("the manifest's %s is not of family %s, seed %s and 100 runs" % (cell, f, s[1:]))
    if not e["files"] or any(os.path.basename(n) != n or n in (".", "..") for n in e["files"]):
        sys.exit("the manifest's files of %s are not names in its folder" % cell)
    return e


def cmd_copy(cell):
    held(cell)
    e = entry(manifest(), cell)
    src, dst = os.path.join(AS1, cell), os.path.join(A.M0B, cell)
    if os.path.exists(dst):
        sys.exit("exists: %s" % dst)
    wal = os.path.join(src, "%s.obrussa-wal" % cell)
    if os.path.exists(wal) and os.path.getsize(wal) > 0:
        sys.exit("pages left in the write-ahead log, a copy of the document alone would lose them: %s" % wal)
    files = sorted(e["files"].items())
    for name, v in files:                     # every source file before any copy
        p = os.path.join(src, name)
        if not os.path.isfile(p) or os.path.getsize(p) != v["bytes"] or L.sha256(p) != v["sha256"]:
            sys.exit("%s is not the manifest's" % p)
    os.makedirs(dst)
    for name, _ in files:
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    bad = [name for name, v in files if L.sha256(os.path.join(dst, name)) != v["sha256"]]
    if bad:
        sys.exit("the copy of %s is not the manifest's: %s" % (cell, ", ".join(bad)))
    print(json.dumps({"cell": cell, "from": L.rel(src), "to": L.rel(dst), "files": len(files),
                      "bytes": sum(v["bytes"] for _, v in files), "left": sorted(set(os.listdir(src)) - set(e["files"])),
                      "pool_digest": e["pool_digest"], "n_run": e["n_run"], "n_cand": e["n_cand"]}, sort_keys=True))
    return 0


# -- stage A's numbers and the entry to stage B ------------------------------------------------------------------------
def room_of(cells):
    """N-3's G-N4 room: the sum over the cells of ALL* - best10@2b*, from the cells' files."""
    return sum(r["all"] - max(L.got(r, g, "2b*")[0] for g in L.TEN) for r in (L.cell_row(x, arms=False) for x in cells))


def need_of(cells):
    """n4_learn.gate_of's need: the runs a gate at G_MIN asks of the cells."""
    return int(math.ceil(L.G_MIN * sum(L.cell_row(x, arms=False)["runs"] for x in cells) - 1e-9))


def cmd_ready(gate_p):
    why = []
    cells = list(HELDOUT)
    sc = A.load(gate_p)["scales"].get("100", {})
    if sc.get("cells") != cells:
        why.append("gate.n3.json is not of the held-out cells")
    p4 = L.g_n4p(cells)
    if any(p4["first"][k] != sc.get("G-N4p", {}).get(k) for k in ("room", "frac", "lower", "pass")):
        why.append("G-N4p recounted is not gate.n3.json's")
    room = room_of(cells)
    if room != sc.get("G-N4", {}).get("room"):
        why.append("the room recounted is not gate.n3.json's")
    geo = L.g_geo(cells)
    if not (geo["pass"] and sc.get("G-geo", {}).get("pass")):
        why.append("G-geo fails")
    why += pinned()
    need = need_of(cells)
    print(json.dumps({"ready": not why, "why": why, "G-N4p": p4, "G-geo": geo, "room": room, "need": need,
                      "room_min": ROOM_K * need, "room_enough": room >= ROOM_K * need}, sort_keys=True))
    return 0 if not why else 1


# -- the arms ----------------------------------------------------------------------------------------------------------
def cmd_make(cell):
    held(cell)
    need_pinned()
    with fresh(HELDOUT):
        return L.cmd_make(cell)


def cmd_repeat(cell):
    held(cell)
    need_pinned()
    with fresh(HELDOUT):
        return L.cmd_repeat(cell)


def cmd_read(cell, tl, workers, seed):
    held(cell)
    need_pinned()
    with fresh(HELDOUT):
        return L.cmd_read(cell, tl, workers, seed)


# -- the gate ----------------------------------------------------------------------------------------------------------
def made_by_frozen(cells):
    """The cells whose make did not read the pinned model and kind table."""
    bad = []
    for x in cells:
        mk = A.load(os.path.join(L.N4, x, "n4.make.%s.json" % L.PTAG))
        if (mk["model"]["id"], mk["model"]["sha256"], mk["kind"]["sha256"]) != (MODEL_ID, MODEL_SHA256, KIND_SHA256):
            bad.append(x)
    return bad


def row_of(g):
    """The decision row (order §3.6) of a gate with its room and room_min."""
    if g["pass"]:
        return "transfer" if g["attribution"]["positive"] else "limited"
    return "no-transfer" if g["room"] >= g["room_min"] else "no-room"


def cmd_gate():
    need_pinned()
    cells = list(HELDOUT)
    bad = made_by_frozen(cells)
    if bad:
        sys.exit("not made by %s: %s" % (MODEL_ID, ", ".join(bad)))
    g = L.gate(cells)
    g["room"] = g["split"]["room 10"]
    g["room_min"] = ROOM_K * g["G"]["need"]
    g["row"] = row_of(g)
    g["model"] = MODEL_ID
    print(json.dumps(g, sort_keys=True))
    return 0


def gated(gate_p):
    g = A.load(gate_p)
    if g.get("cells") != list(HELDOUT) or "row" not in g:
        sys.exit("%s is not this round's gate of the held-out cells" % gate_p)
    return g


def vcell(g):
    """The cell of the kernel check: the most d, the first in HELDOUT order on a tie."""
    d = {x: g["cell"][x]["d"] for x in HELDOUT}
    top = max(d.values())
    return next(x for x in HELDOUT if d[x] == top)


def cmd_verify(gate_p):
    cell = vcell(gated(gate_p))
    need_pinned()
    with fresh(HELDOUT):
        return L.cmd_verify(cell)


# -- the reproduction --------------------------------------------------------------------------------------------------
def under(path, base):
    """path is base or inside it (a path on another drive never is); case and slashes as Windows reads them."""
    p, b = (os.path.normcase(os.path.abspath(x)) for x in (path, base))
    return os.path.splitdrive(p)[0] == os.path.splitdrive(b)[0] and os.path.commonpath([p, b]) == b


def regate(base):
    """N-4's gate, room, G-N4p and G-geo of its ten fresh cells recounted from N-4's files under base."""
    was = L.N4
    L.N4 = os.path.join(base, "n4")
    try:
        with n4_roots(base):
            cells = list(N4_FRESH)
            return L.gate(cells), room_of(cells), L.g_n4p(cells), L.g_geo(cells)
    finally:
        L.N4 = was


def same_make(new, old):
    return {"arms": {a: all(new["arms"][a][k] == old["arms"][a][k] for k in ("order", "digest", "made", "outside"))
                     for a in L.ARMS},
            "inputs": new["inputs"] == old["inputs"], "model": new["model"] == old["model"],
            "kind": new["kind"] == old["kind"], "L": (new["L"], new["b_star"]) == (old["L"], old["b_star"])}


def same_read(new, old):
    out = {}
    for a in L.ARMS:
        nb, ob = new["arms"][a]["at"], old["arms"][a]["at"]
        out[a] = {b: sorted(nb) == sorted(ob) and all(nb[b][k] == ob[b][k] for k in ("budget", "routed", "status"))
                  for b in ob}
        out[a]["cost"] = new["arms"][a]["cost"] == old["arms"][a]["cost"]
    return out


def cmd_repro(cell, base, logs, tl, workers, seed):
    if cell not in N4_FRESH:
        sys.exit("%s is not one of N-4's fresh cells" % cell)
    out_p = os.path.join(L.N4, "repro.%s.json" % cell)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    if under(L.N4, base):
        sys.exit("the reproduction may not write under N-4's base: %s" % L.N4)
    need_pinned()
    g, room, p4, geo = regate(base)
    g4 = A.load(os.path.join(logs, "gate.n4.json"))
    sc = A.load(os.path.join(logs, "gate.n3.json"))["scales"]["100"]
    recount = {"gate": json.loads(json.dumps(g)) == g4, "cells": sc["cells"] == list(N4_FRESH),
               "room": room == sc["G-N4"]["room"],
               "G-N4p": all(p4["first"][k] == sc["G-N4p"][k] for k in ("room", "frac", "lower", "pass")),
               "G-geo": geo["pass"] == sc["G-geo"]["pass"]
               and all(geo[k] == sc["G-geo"][k] for k in ("fail_rows", "wrong", "unknown_fail"))}
    with n4_roots(base), fresh(N4_FRESH):
        rc = {"make": L.cmd_make(cell), "read": L.cmd_read(cell, tl, workers, seed)}
    one = {k: [A.load(os.path.join(d, cell, "n4.%s.%s.json" % (k, L.PTAG))) for d in (L.N4, os.path.join(base, "n4"))]
           for k in ("make", "read")}
    sm, sr = same_make(*one["make"]), same_read(*one["read"])
    rd = one["read"][0]
    ok = (all(recount.values()) and not any(rc.values()) and all(sm["arms"].values())
          and all(v for k, v in sm.items() if k != "arms") and all(all(v.values()) for v in sr.values())
          and rd["legalized"] == 0 and rd["above_all"] == one["read"][1]["above_all"])
    out = {"cell": cell, "base": L.rel(base), "logs": L.rel(logs), "recount": recount, "rc": rc, "same_make": sm,
           "same_read": sr, "legalized": rd["legalized"], "above_all": rd["above_all"], "model": MODEL_ID,
           "G": g["G"], "attribution": g["attribution"], "room": room, "G-N4p": p4["first"], "ok": ok,
           "tl": tl, "workers": workers, "seed": seed}
    os.makedirs(L.N4, exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if ok else 1


# -- the diagnostic of the pair model (after the gate) ----------------------------------------------------------------
def cmd_pairs(cell, gate_p):
    held(cell)
    gated(gate_p)
    out_p = os.path.join(L.N4, cell, "n5.pairs.%s.json" % L.PTAG)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    need_pinned()
    t0 = time.perf_counter()
    with fresh(HELDOUT):
        mp, kp = L.sources(cell)
    model, kind = L.Model(mp), A.load(kp)
    L.model_cells_ok(cell, model, kind)
    c = G.Cell(cell, outputs=False)
    meta = N3.Meta(c)
    F = L.Feat(c, meta)
    y = L.labels(c, F)
    q = {"model": model.proba(F.X), "kind": L.q_rows(F.X, kind["q"]), "prior": L.q_rows(F.X, L.prior_table())}
    out = {"cell": cell, "inputs": L.inputs(c, meta, {"model": mp, "kind": kp}), "U": len(y), "fails": int(y.sum()),
           "metrics": {k: L.metrics(v, y) for k, v in q.items()}, "kinds": L.kind_counts(F.X, y), "model": model.id,
           "kind_sha256": L.sha256(kp), "feat_s": F.wall_s, "wall_s": round(time.perf_counter() - t0, 1)}
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("inputs", "kinds")}, sort_keys=True))
    return 0


def cmd_pairsum(gate_p):
    gated(gate_p)
    rows = {x: A.load(os.path.join(L.N4, x, "n5.pairs.%s.json" % L.PTAG)) for x in HELDOUT}
    if any(r["model"] != MODEL_ID for r in rows.values()):
        sys.exit("a cell's pairs were not read with %s" % MODEL_ID)

    def mean(xs, k, f="logloss"):
        vals = [rows[x]["metrics"][k][f] for x in xs]
        return None if any(v is None for v in vals) else round(sum(vals) / len(vals), 6)    # AUC: None without both labels
    fam = {f: [x for x in HELDOUT if x.startswith(f + "-")] for f in FAM}
    out = {"cells": list(HELDOUT), "model": MODEL_ID,
           "mean": {k: mean(HELDOUT, k) for k in METRICS},
           "auc": {k: mean(HELDOUT, k, "auc") for k in METRICS},
           "below_kind": sum(rows[x]["metrics"]["model"]["logloss"] < rows[x]["metrics"]["kind"]["logloss"]
                             for x in HELDOUT),
           "by_family": {f: {"logloss": {k: mean(xs, k) for k in METRICS}, "auc": {k: mean(xs, k, "auc") for k in METRICS}}
                         for f, xs in fam.items()},
           "table": {x: {k: {m: rows[x]["metrics"][k][m] for m in ("logloss", "brier", "auc")} for k in METRICS}
                     for x in HELDOUT},
           "U": sum(rows[x]["U"] for x in HELDOUT), "fails": sum(rows[x]["fails"] for x in HELDOUT)}
    print(json.dumps(out, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    one = {"copy": cmd_copy, "ready": cmd_ready, "make": cmd_make, "repeat": cmd_repeat, "verify": cmd_verify,
           "pairsum": cmd_pairsum}
    if cmd in one and len(rest) == 1:
        return one[cmd](rest[0])
    if cmd == "gate" and not rest:
        return cmd_gate()
    if cmd == "pairs" and len(rest) == 2:
        return cmd_pairs(*rest)
    if cmd in ("read", "repro") and rest:
        n = 1 if cmd == "read" else 3
        pos, rest = rest[:n], rest[n:]
        tl = A.opt(rest, "--tl", 60.0 if cmd == "read" else 600.0, float)
        workers = A.opt(rest, "--workers", 8, int)
        seed = A.opt(rest, "--seed", 1, int)
        if len(pos) != n or rest:
            sys.exit(__doc__)
        return cmd_read(pos[0], tl, workers, seed) if cmd == "read" else cmd_repro(*pos, tl, workers, seed)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
