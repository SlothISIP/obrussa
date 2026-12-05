"""Reads of the M-2 agent (docs/orders/m2-agent-order.md): the files `rl/as_run.py eval` writes, compared with each other and summarised.
numpy only; nothing here computes a solution.

  python scripts/as2_reads.py same A.json B.json
  python scripts/as2_reads.py stats FILE.json [FILE.json ...] [--out OUT.json]

`same` is the determinism check of docs/rl-order.md 14.5: two evaluations of the same weights on the same cells must agree on every
cell's solution, its routed count, its validity and the work counters; the wall seconds are not compared.

`stats` groups the cells of the files by scale (25, 100, 250, 500) and reports, per scale: the means of the agent and of the labels' baselines,
the gap to the best known assignment in percent (G3a, registered limit 5 %), the paired differences to the min-kill greedy (`mk`), to the
swap search with restarts (`hrest`) and to B* (the best baseline within the budget) with the one-sided 95 % bootstrap lower bound of
scripts/m0b_gate.py (10,000 resamples of the cells, seed 20260925), and the gap closure (agent - B*) / (BK - B*) where BK > B* on average (G3b).
A baseline a cell's label lacks (a method over budget at 500 runs) leaves that comparison out for the scale."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from m0b_gate import bootstrap_lower  # noqa: E402

G3A_LIMIT_PCT = 5.0
CLOSURE_MIN = 0.5
SCALES = (25, 100, 250, 500)


def scale_of(runs):
    return 25 if runs < 60 else 100 if runs < 150 else 250 if runs < 380 else 500


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def same(a, b):
    """The differences between two evaluation files, as a list of strings (empty = the same)."""
    out = []
    for k in ("model", "sims", "k"):
        if a.get(k) != b.get(k):
            out.append("%s: %r != %r" % (k, a.get(k), b.get(k)))
    ca, cb = {c["cell"]: c for c in a["cells"]}, {c["cell"]: c for c in b["cells"]}
    for name in sorted(set(ca) ^ set(cb)):
        out.append("%s: only in one file" % name)
    for name in sorted(set(ca) & set(cb)):
        for k in ("runs", "routed", "valid", "sol", "work", "budget_s", "label"):
            if ca[name].get(k) != cb[name].get(k):
                out.append("%s: %s differs" % (name, k))
    return out


def paired(rows, ref):
    """Per-cell agent - baseline for the baseline `ref` ("mk", "hrest" or "b_star"), or None when a cell's label lacks it."""
    d = []
    for r in rows:
        base = r["label"]["b_star"] if ref == "b_star" else r["label"]["routed"].get(ref)
        if base is None:
            return None
        d.append(r["routed"] - base)
    return d


def compare(d):
    return {"mean": float(np.mean(d)), "lower": float(bootstrap_lower([float(x) for x in d])),
            "wins": int(sum(x > 0 for x in d)), "ties": int(sum(x == 0 for x in d)), "losses": int(sum(x < 0 for x in d))}


def stats(files):
    cells = [c for f in files for c in f["cells"]]
    out = {}
    for sc in SCALES:
        rows = [c for c in cells if scale_of(c["runs"]) == sc]
        if not rows:
            continue
        agent = float(np.mean([r["routed"] for r in rows]))
        bk = float(np.mean([r["label"]["bk"] for r in rows]))
        bstar = float(np.mean([r["label"]["b_star"] for r in rows]))
        s = {"n": len(rows), "agent": agent, "bk": bk, "b_star": bstar, "invalid": int(sum(not r["valid"] for r in rows)),
             "wall_mean": float(np.mean([r["wall_s"] for r in rows])), "wall_max": float(max(r["wall_s"] for r in rows)),
             "budget": float(np.mean([r["budget_s"] for r in rows])), "gap_bk_pct": 100.0 * (bk - agent) / bk}
        for m in ("mk", "hrest", "swap"):
            vals = [r["label"]["routed"].get(m) for r in rows]
            s[m] = float(np.mean(vals)) if all(v is not None for v in vals) else None
        for ref in ("mk", "hrest", "b_star"):
            d = paired(rows, ref)
            s["vs_" + ref] = compare(d) if d is not None else None
        room = bk - bstar
        s["closure"] = (agent - bstar) / room if room > 0 else None
        s["g3a"] = bool(s["gap_bk_pct"] <= G3A_LIMIT_PCT)
        s["beats_mk"] = bool(s["vs_mk"] and s["vs_mk"]["lower"] > 0)
        s["beats_hrest"] = bool(s["vs_hrest"] and s["vs_hrest"]["lower"] > 0)
        s["g3b"] = bool(s["closure"] is not None and s["closure"] >= CLOSURE_MIN and s["vs_b_star"] and s["vs_b_star"]["lower"] > 0)
        out[str(sc)] = s
    return out


def fmt(s):
    def c(x):
        return "-" if x is None else "%+.2f [%+.2f] %d/%d/%d" % (x["mean"], x["lower"], x["wins"], x["ties"], x["losses"])

    return ("n %d agent %.2f mk %s hrest %s swap %s B* %.2f BK %.2f gap %.2f%% (G3a %s)\n    vs mk %s | vs hrest %s | vs B* %s | closure %s (G3b %s)\n"
            "    wall mean %.2fs max %.2fs budget %.1fs invalid %d") % (
        s["n"], s["agent"], "-" if s["mk"] is None else "%.2f" % s["mk"], "-" if s["hrest"] is None else "%.2f" % s["hrest"],
        "-" if s["swap"] is None else "%.2f" % s["swap"], s["b_star"], s["bk"], s["gap_bk_pct"], "yes" if s["g3a"] else "no",
        c(s["vs_mk"]), c(s["vs_hrest"]), c(s["vs_b_star"]), "-" if s["closure"] is None else "%.2f" % s["closure"], "yes" if s["g3b"] else "no",
        s["wall_mean"], s["wall_max"], s["budget"], s["invalid"])


def main(argv):
    if len(argv) >= 3 and argv[0] == "same":
        diff = same(jload(argv[1]), jload(argv[2]))
        for line in diff[:40]:
            print("DIFF", line)
        print("same: %d differences" % len(diff))
        return 0 if not diff else 1
    if len(argv) >= 2 and argv[0] == "stats":
        rest = argv[1:]
        out = None
        if "--out" in rest:
            i = rest.index("--out")
            out, rest = rest[i + 1], rest[:i] + rest[i + 2:]
        res = stats([jload(p) for p in rest])
        for sc, s in res.items():
            print("scale %s: %s" % (sc, fmt(s)))
        if out:
            with open(out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1, sort_keys=True)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
