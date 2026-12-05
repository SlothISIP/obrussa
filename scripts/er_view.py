"""The id-free view of a BuildScene scene's bench report or TrayNetEnum rows, one fact per line.

A rebuilt scene gets new ULIDs, so reports of two builds never diff as bytes. This prints what does
not depend on ids: every report section except the id-bearing lists, and each pair by its cable tag
from the BuildScene sidecar. Two runs of the same frozen scene then compare as text.
  python scripts/er_view.py bench <report.json> <scene.obrussa.pairs.json> [--expect <view.txt>]
  python scripts/er_view.py tn <rows.jsonl> <scene.obrussa.pairs.json> [--expect <view.txt>]
With --expect it prints SAME, or DIFF and the differing lines (- expected, + got), and exits 1 on DIFF."""
import difflib
import json
import sys


def cj(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class Tags(dict):
    def __missing__(self, ab):  # a report or rows from another build of the scene: its ids are not in this sidecar
        sys.exit("pair %s %s is not in the sidecar. The report and the sidecar come from different builds." % ab)


def tags_of(side):
    return Tags({(p["a"], p["b"]): p.get("tag", "p%d" % i) for i, p in enumerate(side["pairs"])})


def bench(path, tag):
    r = json.load(open(path, encoding="utf-8"))
    out = []
    for k in sorted(r):
        if k != "solver":
            out.append("%s %s" % (k, cj(r[k])))
    sv = r["solver"]
    for k in sorted(sv):
        v = sv[k]
        if k in ("pair_outcome", "time_cut_at"):
            continue
        if isinstance(v, list):  # id-bearing rows: only how many
            out.append("solver.%s n=%d" % (k, len(v)))
        else:
            out.append("solver.%s %s" % (k, cj(v)))
    # "<scene> <a> <b> <rest>": the pair by its tag, then the rest of the row.
    for e in sv.get("time_cut_at", []):
        f = e.split()
        out.append("time_cut %s %s" % (tag[(f[1], f[2])], " ".join(f[3:])))
    for e in sv.get("pair_outcome", []):
        f = e.split()
        out.append("pair %s %s" % (tag[(f[1], f[2])], " ".join(f[3:])))
    return out


def tn(path, tag):
    out = []
    n_row = n_seq = n_ok = n_pair_ok = 0
    echo = set()
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        t = tag[(r["a"], r["b"])]
        echo.add("family=%s split=%s hops=%s" % (cj(r.get("family")), cj(r.get("split")), cj(r.get("hops"))))
        n_row += 1
        if "early" in r:
            out.append("row %s early=%s" % (t, r["early"]))
        else:
            out.append("row %s n_seq=%d n_ok=%d first_ok=%d pops=%d pushed=%d cut_fit=%d dup=%d cap=%s "
                       "n_island=%d n_edge=%d graph_fp=%s cell=%s" % (
                           t, r["n_seq"], r["n_ok"], r["first_ok"], r["pops"], r["pushed"], r["cut_fit"],
                           r["dup"], cj(r["cap"]), r["n_island"], r["n_edge"], r["graph_fp"], cj(r["cell"])))
        for q in r.get("seqs", []):
            s = "  seq %s %d %s corners=%d len=%.3f" % (t, q["i"], q["out"], q["corners"], q["len"])
            if "h" in q:
                s += " B=%d L=%.3f h=%s" % (q["B"], q["L"], q["h"])
            out.append(s)
        if "base" in r:
            fb = r["base"].get("tn_fallback")  # only a run with the ER-2 fallback on has it
            ln = r["base"].get("tn_fallback_lane")  # and only one with the ER-3 lanes on has this
            out.append("  base %s %s%s%s" % (t, r["base"].get("out"), "" if fb is None else " tn_fallback=%s" % fb,
                                            "" if ln is None else " lane=%+d" % ln))
        n_seq += len(r.get("seqs", []))
        n_ok += r.get("n_ok", 0)
        n_pair_ok += r.get("n_ok", 0) > 0
    out += ["echo " + e for e in sorted(echo)]
    out.append("total rows=%d seq=%d ok=%d pairs_ok=%d" % (n_row, n_seq, n_ok, n_pair_ok))
    return out


def main():
    a = sys.argv[1:]
    expect = None
    if len(a) == 5 and a[3] == "--expect":
        expect = a[4]
        a = a[:3]
    if len(a) != 3 or a[0] not in ("bench", "tn"):
        sys.exit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    tag = tags_of(json.load(open(a[2], encoding="utf-8")))
    got = (bench if a[0] == "bench" else tn)(a[1], tag)
    if expect is None:
        print("\n".join(got))
        return 0
    want = open(expect, encoding="utf-8").read().splitlines()  # universal newlines: a CRLF checkout reads the same
    if got == want:
        print("SAME (%d lines)" % len(got))
        return 0
    print("DIFF")
    for d in difflib.unified_diff(want, got, "expected", "got", n=0, lineterm=""):
        if not d.startswith(("---", "+++", "@@")):
            print(d)
    return 1


if __name__ == "__main__":
    sys.exit(main())
