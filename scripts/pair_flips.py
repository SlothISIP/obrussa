"""List the pairs whose bench outcome changed between two reports.

usage: python scripts/pair_flips.py OLD NEW

Both reports must carry solver.pair_outcome: one string per pair, "<scene> <a> <b> <outcome>",
where outcome is "solved", "illegal:<code>" or "fail:<code>[:<error>]". Pairs are matched by
"<scene> <a> <b>". Prints one line per flipped pair, then a histogram of "<old> -> <new>", then
"flips N".
exit 0 = no flips, 1 = flips, 2 = a report lacks the key or the two pair sets differ.
"""
import json
import sys


def outcomes(path):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f).get("solver", {}).get("pair_outcome")
    if not isinstance(rows, list):
        return None, f"{path}: no solver.pair_outcome"
    out = {}
    for row in rows:
        parts = row.split(" ", 3)
        if len(parts) != 4:
            return None, f"{path}: bad row {row!r}"
        key = " ".join(parts[:3])
        if key in out:
            return None, f"{path}: duplicate pair {key}"
        out[key] = parts[3]
    return out, ""


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    old, err = outcomes(argv[1])
    if old is None:
        print("BAD " + err)
        return 2
    new, err = outcomes(argv[2])
    if new is None:
        print("BAD " + err)
        return 2
    if set(old) != set(new):
        only_old, only_new = sorted(set(old) - set(new)), sorted(set(new) - set(old))
        print(f"BAD pair sets differ: {len(only_old)} only in OLD, {len(only_new)} only in NEW")
        for k in only_old[:20]:
            print("  - " + k)
        for k in only_new[:20]:
            print("  + " + k)
        return 2
    flips = [(k, old[k], new[k]) for k in sorted(old) if old[k] != new[k]]
    for k, a, b in flips:
        print(f"{k}: {a} -> {b}")
    hist = {}
    for _, a, b in flips:
        hist[f"{a} -> {b}"] = hist.get(f"{a} -> {b}", 0) + 1
    for k in sorted(hist):
        print(f"{k}: {hist[k]}")
    print(f"flips {len(flips)} (of {len(old)} pairs)")
    return 1 if flips else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
