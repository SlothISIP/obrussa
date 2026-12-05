"""N-8: the pair-verdict model learned again with 250-run data, gated offline on N-7's five open 250-run cells, frozen, then
read once on five fresh 250-run cells after their non-learned room passes (docs/orders/n8-learn250-order.md). Every tool of
N-1 to N-4 is unchanged except n1_arms ceil's new --b-bk (the fresh cells' generators start at the frozen BK); this file
names the cells, the folds and the frozen files, and runs n4_learn's steps on them.
  python scripts/n8_learn.py pairs <dev cell>        n4_learn's pairs on one of N-7's cells -> $N8_ROOT/<cell>/n4.pairs.*
  python scripts/n8_learn.py loco                    the fold models' held-out log loss on the five, the grid -> loco.json
  python scripts/n8_learn.py make <cell>             n4_learn's three arms (a dev cell: its fold's model; a fresh one: frozen)
  python scripts/n8_learn.py repeat <cell>           n4_learn's repeat: make again without writing, the same digests?
  python scripts/n8_learn.py read <cell> [--tl 600] [--workers 8] [--seed 1]
  python scripts/n8_learn.py goff                    G-off on the five dev cells and the freeze: rl/data/n8/*.json
  python scripts/n8_learn.py ready <gate.n1> <gate.n3>   0 only when the fresh cells may be read (stage A's row, the freeze)
  python scripts/n8_learn.py gate                    G-N8 on the fresh cells and the row -> one JSON line
  python scripts/n8_learn.py old make|read <cell>    N-4's frozen model on a fresh cell, report only ($N8_OLD)
  python scripts/n8_learn.py oldgate                 its gate, report only
  python scripts/n8_learn.py verify <cell>           n4_learn's kernel check of OM-L's 2 b* solution and best10's
The folds: a dev cell h is held out with the cells of its family and seed at 25 and 100 runs (their scenes may share); a
fold trains on N-4's 25 dev cells ($N8_N4DEV, read only) and N-7's other four. The final model trains on all thirty.
Roots: the dev cells are read in $N8_DEV (default build/n7: n1, n2, n3) and $M0B_ROOT build/m0b, the fresh ones in
$N8_BASE (default build/n8: m0b, n1, n2, n3); the tool refuses a cell whose $N1_ROOT, $N2_ROOT, $N3_ROOT, $M0B_ROOT are not
its own. Outputs in $N8_ROOT (default build/n8/n8), N-4's frozen arm in $N8_OLD (default build/n8/n4old). Never overwrites."""
import contextlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("N8_REPO") or os.path.dirname(HERE)     # N8_REPO: the mutation table's copies live outside it
sys.path.insert(0, os.path.join(REPO, "scripts"))
import n5_heldout as H  # noqa: E402   N-4's frozen model's pins
import n4_learn as L  # noqa: E402
import n3_geo as N3  # noqa: E402
import n2_gen as G  # noqa: E402
import n1_arms as A  # noqa: E402

FAM = ("f1", "f2", "f3", "f4", "f5")
DEV = tuple("%s-n250-s9" % f for f in FAM)
FRESH = tuple("%s-n250-s24" % f for f in FAM)
TRAIN = tuple(L.DEV25) + DEV                       # the final model's cells, in this order
# best10 at 2 b* on N-7's cells (docs/orders/n7-room250-order.md §10.4), the check of goff's roots
DEV_BEST10 = {"f1-n250-s9": 181, "f2-n250-s9": 197, "f3-n250-s9": 192, "f4-n250-s9": 181, "f5-n250-s9": 173}
VERIFY_CELL = "f2-n250-s24"
ROWS = ("no-ceiling", "no-room", "claim", "limited", "no-claim")
N8_DEV = os.environ.get("N8_DEV") or os.path.join(REPO, "build", "n7")
N8_BASE = os.environ.get("N8_BASE") or os.path.join(REPO, "build", "n8")
N8 = os.environ.get("N8_ROOT") or os.path.join(N8_BASE, "n8")
N8_OLD = os.environ.get("N8_OLD") or os.path.join(N8_BASE, "n4old")
N4DEV = os.environ.get("N8_N4DEV") or os.path.join(REPO, "build", "n4-dev")
M0B_DEV = os.environ.get("N8_M0B_DEV") or os.path.join(REPO, "build", "m0b")
FROZEN = os.path.join(REPO, "rl", "data", "n8")


def norm(p):
    return os.path.normcase(os.path.abspath(p))


def roots_of(cell):
    """{"M0B", "N1", "N2", "N3"} a cell of this round is read in."""
    if cell in DEV:
        return {"M0B": M0B_DEV, "N1": os.path.join(N8_DEV, "n1"), "N2": os.path.join(N8_DEV, "n2"),
                "N3": os.path.join(N8_DEV, "n3")}
    if cell in FRESH:
        return {k: os.path.join(N8_BASE, k.lower()) for k in ("M0B", "N1", "N2", "N3")}
    sys.exit("%s is not a cell of this round" % cell)


def need_roots(cells):
    """The tools' roots (from the environment) are the cells' own."""
    have = {"M0B": A.M0B, "N1": A.N1, "N2": G.N2, "N3": N3.N3}
    for cell in cells:
        want = roots_of(cell)
        bad = [k for k in want if norm(have[k]) != norm(want[k])]
        if bad:
            sys.exit("%s is read in %s, the tools' roots are %s" % (cell, {k: want[k] for k in bad},
                                                                    {k: have[k] for k in bad}))


def pairs_root(cell):
    """Where a training cell's sample is: N-4's dev cells in $N8_N4DEV, N-7's in $N8_ROOT."""
    if cell in L.DEV25:
        return N4DEV
    if cell in DEV:
        return N8
    sys.exit("%s is not a training cell" % cell)


def kin(cell):
    """The cells of a 250-run cell's family and seed at 25 and 100 runs (their scenes may share with it)."""
    f, _, s = cell.split("-")
    return {"%s-n25-%s" % (f, s), "%s-n100-%s" % (f, s)}


def fold_cells(h):
    """The training cells of the fold that holds out the dev cell h: TRAIN less h and its kin."""
    if h not in DEV:
        sys.exit("not a dev cell of this round: %s" % h)
    out = kin(h) | {h}
    return [x for x in TRAIN if x not in out]


def kind_table(cells):
    """n4_learn's kind table over cells whose samples live in two roots."""
    tot = {}
    for cell in cells:
        pj = A.load(os.path.join(pairs_root(cell), cell, "n4.pairs.json"))
        for k, (n, f) in pj["kinds"].items():
            a = tot.setdefault(k, [0, 0])
            a[0] += n
            a[1] += f
    counts = {k: v for k, v in sorted(tot.items())}
    return {"cells": list(cells), "counts": counts, "q": {k: f / n for k, (n, f) in counts.items() if n}}


@contextlib.contextmanager
def swapped(mod, **kv):
    was = {k: getattr(mod, k) for k in kv}
    for k, v in kv.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(mod, k, v)


def frozen_files():
    return {k: os.path.join(FROZEN, k + ".json") for k in ("model", "kind", "freeze", "goff")}


def frozen_ok():
    """n4_learn's frozen_ok on rl/data/n8, and the frozen model is the one trained on TRAIN."""
    with swapped(L, FROZEN=FROZEN):
        why = L.frozen_ok()
    if not why:
        m = L.Model(frozen_files()["model"])
        if m.meta["cells"] != list(TRAIN):
            why.append("the frozen model was not trained on the thirty cells")
        if A.load(frozen_files()["kind"])["cells"] != list(TRAIN):
            why.append("the frozen kind table is not of the thirty cells")
    return why


def sources(cell):
    """(model file, kind file) an arm of cell reads: a dev cell its fold's (the grid loco.json chose), a fresh cell the
    frozen ones (only when frozen_ok)."""
    if cell in DEV:
        grid = A.load(os.path.join(N8, "loco.json"))["grid"]
        mp, kp = (os.path.join(N8, "loco", "%s.l%d.json" % (cell, grid)), os.path.join(N8, "loco", "%s.kind.json" % cell))
        m = L.Model(mp)
        if m.meta["cells"] != fold_cells(cell) or A.load(kp)["cells"] != fold_cells(cell):
            sys.exit("%s or %s is not of the fold of %s" % (mp, kp, cell))
        return mp, kp
    if cell in FRESH:
        why = frozen_ok()
        if why:
            sys.exit("the frozen model may not be used: %s" % "; ".join(why))
        return frozen_files()["model"], frozen_files()["kind"]
    sys.exit("%s is not a cell of this round" % cell)


@contextlib.contextmanager
def ours():
    """n4_learn reads this round's sources and writes in $N8_ROOT while the block runs."""
    with swapped(L, N4=N8, sources=sources):
        yield


# -- the dev stage -------------------------------------------------------------------------------------------------
def cmd_pairs(cell):
    if cell not in DEV:
        sys.exit("pairs is for N-7's cells only: %s" % cell)
    need_roots([cell])
    with swapped(L, N4=N8, DEV25=(cell,)):
        return L.cmd_pairs(cell)


def load_pairs(cell):
    return L.load_pairs(cell, pairs_root(cell))


def cmd_loco():
    out_p = os.path.join(N8, "loco.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    prior = L.prior_table()
    table, models = {}, {}
    for h in DEV:
        X, y = load_pairs(h)
        cells = fold_cells(h)
        kp = os.path.join(N8, "loco", "%s.kind.json" % h)
        kt = kind_table(cells)
        if os.path.exists(kp):
            if A.load(kp) != json.loads(json.dumps(kt)):
                sys.exit("%s is not the fold's kind table" % kp)
        else:
            os.makedirs(os.path.dirname(kp), exist_ok=True)
            A.write_new(kp, kt)
        row = {"kind": L.metrics(L.q_rows(X, kt["q"]), y), "prior": L.metrics(L.q_rows(X, prior), y)}
        models[h] = {}
        for g in L.GRID:
            m = L.Model(os.path.join(N8, "loco", "%s.l%d.json" % (h, g)))
            if m.meta["cells"] != cells or m.meta["leaves"] != g:
                sys.exit("%s was not trained on the fold of %s with %d leaves" % (m.path, h, g))
            row["l%d" % g] = L.metrics(m.proba(X), y)
            models[h]["l%d" % g] = {"id": m.id, "sha256": m.sha256, "trees": len(m.trees)}
        table[h] = row
    keys = ["l%d" % g for g in L.GRID] + ["kind", "prior"]
    mean = {k: sum(table[h][k]["logloss"] for h in DEV) / len(DEV) for k in keys}
    grid = 63 if mean["l63"] < mean["l15"] else 15          # a tie is 15 (N-4's rule)
    out = {"cells": list(DEV), "table": table, "mean": mean, "grid": grid, "models": models,
           "below_kind": sum(table[h]["l%d" % grid]["logloss"] < table[h]["kind"]["logloss"] for h in DEV)}
    A.write_new(out_p, out)
    print(json.dumps({k: out[k] for k in ("mean", "grid", "below_kind")}, sort_keys=True))
    return 0


def cmd_make(cell):
    need_roots([cell])
    with ours():
        return L.cmd_make(cell)


def cmd_repeat(cell):
    need_roots([cell])
    with ours():
        return L.cmd_repeat(cell)


def cmd_read(cell, tl, workers, seed):
    need_roots([cell])
    with ours():
        return L.cmd_read(cell, tl, workers, seed)


def cmd_goff():
    fz = frozen_files()
    for p in fz.values():
        if os.path.exists(p):
            sys.exit("exists: %s" % p)
    need_roots(DEV)
    final = os.path.join(N8, "final", "model.json")
    model = L.Model(final)
    if model.meta["cells"] != list(TRAIN):
        sys.exit("%s was not trained on the thirty cells" % final)
    lo = A.load(os.path.join(N8, "loco.json"))
    if model.meta["leaves"] != lo["grid"]:
        sys.exit("%s is not of the grid loco chose" % final)
    with ours():
        out = L.gate(DEV)
    off = {x: v["best10"] for x, v in out["cell"].items() if v["best10"] != DEV_BEST10[x]}
    if off:
        sys.exit("best10 of the dev cells is not N-7's: %s" % off)
    out["model_ids"] = {x: A.load(os.path.join(N8, x, "n4.make.%s.json" % L.PTAG))["model"]["id"] for x in DEV}
    kt = kind_table(TRAIN)
    os.makedirs(FROZEN, exist_ok=True)
    A.write_new(fz["goff"], out)
    shutil.copyfile(final, fz["model"])
    A.write_new(fz["kind"], kt)
    pj = {x: A.load(os.path.join(pairs_root(x), x, "n4.pairs.json")) for x in TRAIN}
    A.write_new(fz["freeze"], {
        "model_sha256": L.sha256(fz["model"]), "model_id": model.id, "kind_sha256": L.sha256(fz["kind"]),
        "grid": lo["grid"], "loco_mean": lo["mean"], "loco_below_kind": lo["below_kind"], "loco_table": lo["table"],
        "cells": list(TRAIN), "rows": model.meta["rows"], "fails": model.meta["fails"], "trees": len(model.trees),
        "params": model.meta["params"],
        "sample": {x: {"U": v["U"], "sampled": v["sampled"], "seed": v["seed"]} for x, v in pj.items()},
        "sklearn": model.meta["sklearn"], "numpy": model.meta["numpy"], "threads": model.meta["threads"],
        "goff_pass": out["pass"]})
    print(json.dumps({"pass": out["pass"], "G": out["G"], "G2": out["G2"], "attribution": out["attribution"],
                      "vs_OM-G": out["vs_OM-G"], "model": model.id}, sort_keys=True))
    return 0


# -- stage A's row and the fresh reading ---------------------------------------------------------------------------
def g_n4(cells):
    """G-N4 recounted from the cells' files (n7_room's)."""
    rows = [L.cell_row(x, arms=False) for x in cells]
    runs = [r["runs"] for r in rows]
    b = "2b*"
    found = [r["all"] - max(L.got(r, g, b)[0] for g in L.TEN) for r in rows]
    opt_ = [r["all"] - max(L.optimistic(r, g, b) for g in L.TEN) for r in rows]
    unproved = sum(L.got(r, g, b)[1] != "OPTIMAL" for r in rows for g in L.TEN)

    def one(xs):
        s, lo = sum(xs) / sum(runs), A.lower(xs, runs)
        return {"room": sum(xs), "frac": round(s, 4), "lower": round(lo, 4), "pass": s >= N3.G_N4_MIN and lo > 0}
    first = one(found)
    second = one(opt_) if unproved else None
    return {"first": first, "second": second, "unproved@2b*": unproved,
            "pass": first["pass"] and (second is None or second["pass"])}


def stage_a(n1_p, n3_p):
    """(row or None when stage A lets the learned arm be read, the facts): G-N1 from gate.n1, G-N4p and G-geo recounted
    and as gate.n3 says."""
    need_roots(FRESH)
    sc1, sc3 = (A.load(p)["scales"]["250"] for p in (n1_p, n3_p))
    if sc1.get("cells") != list(FRESH) or sc3.get("cells") != list(FRESH):
        sys.exit("the gates are not of the fresh cells")
    n4p, geo = L.g_n4p(FRESH), L.g_geo(FRESH)
    if any(n4p["first"][k] != sc3["G-N4p"][k] for k in ("room", "frac", "lower", "pass")):
        sys.exit("G-N4p recounted is not gate.n3's")
    if geo["pass"] != sc3["G-geo"]["pass"]:
        sys.exit("G-geo recounted is not gate.n3's")
    ceils = [A.load(os.path.join(A.N1, x, "n1.ceil.%s.json" % L.PTAG)) for x in FRESH]
    start = all(c.get("b_bk") and c.get("sol_b_is_bk") for c in ceils)
    facts = {"G-N1": sc1["G-N1"], "G-N4": g_n4(FRESH), "G-N4p": n4p, "G-geo": geo, "start_is_bk": start}
    if not start:
        sys.exit("a fresh cell's generators do not start at its BK (n1_arms ceil --b-bk)")
    if not sc1["G-N1"]["pass"]:
        return ROWS[0], facts
    if not (n4p["pass"] and geo["pass"]):
        return ROWS[1], facts
    return None, facts


def cmd_ready(n1_p, n3_p):
    row, facts = stage_a(n1_p, n3_p)
    why = ([] if row is None else ["stage A's row is %s" % row]) + frozen_ok()
    print(json.dumps({"ready": not why, "why": why, "row": row, **facts}, sort_keys=True))
    return 0 if not why else 1


def row_of(g):
    """Stage B's rows, first match from the top."""
    if not g["pass"]:
        return ROWS[4]
    return ROWS[2] if g["attribution"]["positive"] else ROWS[3]


def cmd_gate():
    need_roots(FRESH)
    with ours():
        g = L.gate(FRESH)
    print(json.dumps({"row": row_of(g), "gate": g}, sort_keys=True))
    return 0


# -- N-4's frozen model on the fresh cells (report only) -----------------------------------------------------------
@contextlib.contextmanager
def old():
    H.need_pinned()
    with swapped(L, N4=N8_OLD, FRESH=FRESH):
        yield


def cmd_old(step, cell, rest):
    need_roots([cell])
    if cell not in FRESH:
        sys.exit("N-4's frozen model is read on the fresh cells only")
    with old():
        if step == "make":
            return L.cmd_make(cell)
        return L.cmd_read(cell, opt(rest, "--tl", 600.0, float), opt(rest, "--workers", 8, int), opt(rest, "--seed", 1, int))


def cmd_oldgate():
    need_roots(FRESH)
    with old():
        g = L.gate(FRESH)
    print(json.dumps({"report_only": True, "gate": g}, sort_keys=True))
    return 0


def cmd_verify(cell):
    if cell != VERIFY_CELL:
        sys.exit("the kernel check is of %s" % VERIFY_CELL)
    need_roots([cell])
    with ours():
        return L.cmd_verify(cell)


def opt(rest, name, default, kind):
    return kind(rest[rest.index(name) + 1]) if name in rest else default


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "pairs":
        return cmd_pairs(a[1])
    if a == ["loco"]:
        return cmd_loco()
    if len(a) == 2 and a[0] in ("make", "repeat"):
        return cmd_make(a[1]) if a[0] == "make" else cmd_repeat(a[1])
    if len(a) >= 2 and a[0] == "read":
        return cmd_read(a[1], opt(a, "--tl", 600.0, float), opt(a, "--workers", 8, int), opt(a, "--seed", 1, int))
    if a == ["goff"]:
        return cmd_goff()
    if len(a) == 3 and a[0] == "ready":
        return cmd_ready(a[1], a[2])
    if a == ["gate"]:
        return cmd_gate()
    if len(a) >= 3 and a[0] == "old" and a[1] in ("make", "read"):
        return cmd_old(a[1], a[2], a[3:])
    if a == ["oldgate"]:
        return cmd_oldgate()
    if len(a) == 2 and a[0] == "verify":
        return cmd_verify(a[1])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
