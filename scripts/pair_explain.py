"""Explain every pair whose bench outcome or committed path changed between two reports.

usage: python scripts/pair_explain.py OLD NEW [--free KEY]... [--free-new KEY]...

Both reports must carry solver.pair_outcome ("<scene> <a> <b> <outcome>") and solver.pair_hash
("<scene> <a> <b> <segs hash or ->"), one row per pair in bench order. OLD may also carry
solver.v_shadow_at, the rows the shadow run of the change listed ("<scene> <a> <b> ..."; rows that
start with "base " are baseline rows and are skipped). Reports after V-2 have none.

A pair is free when the shadow listed it, when a row of an extra OLD key given with --free names it
(a dotted path such as solver.clip_construct_at; a row is a string that starts with "<scene> <a> <b>",
or an object whose "at" is such a string, as in solver.clip_island), when a row of a NEW key given
with --free-new names it (a key the change itself adds, such as solver.exit_knees_at), or when an
earlier pair of the same scene changed outcome or hash: a committed run is an obstacle for every pair
after it in its scene. Every other pair must keep both its outcome and its hash.

Prints each changed pair with its reason ("shadow", the --free key, or "after <pair>"), each unexplained pair, the
shadow rows whose pair did not change, then "changed N explained N unexplained N".
exit 0 = every change is explained, 1 = some change is not, 2 = bad input.
"""
import json
import sys


def ordered(report, path, name):
    rows = report.get("solver", {}).get(name)
    if not isinstance(rows, list):
        return None, f"{path}: no solver.{name}"
    out = []
    seen = set()
    for row in rows:
        parts = row.split(" ", 3)
        if len(parts) != 4:
            return None, f"{path}: bad {name} row {row!r}"
        key = " ".join(parts[:3])
        if key in seen:
            return None, f"{path}: duplicate pair {key} in {name}"
        seen.add(key)
        out.append((key, parts[3]))
    return out, ""


def load(path):
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    outcome, err = ordered(report, path, "pair_outcome")
    if outcome is None:
        return None, err
    hashes, err = ordered(report, path, "pair_hash")
    if hashes is None:
        return None, err
    if [k for k, _ in outcome] != [k for k, _ in hashes]:
        return None, f"{path}: pair_outcome and pair_hash list different pairs or orders"
    return (report, outcome, dict(hashes)), ""


def rows_at(report, dotted):
    node = report
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node if isinstance(node, list) else None


def free_rows(report, path, dotted, known, free, label):
    rows = rows_at(report, dotted)
    if rows is None:
        return f"BAD {path}: no list at {dotted}"
    for row in rows:
        if isinstance(row, dict):
            row = row.get("at")
        parts = row.split(" ") if isinstance(row, str) else []
        if len(parts) < 3 or " ".join(parts[:3]) not in known:
            return f"BAD {path}: {dotted} row does not name a pair: {row!r}"
        free.setdefault(" ".join(parts[:3]), label)
    return ""


def main(argv):
    extra, extra_new, args = [], [], []
    rest = argv[1:]
    while rest:
        if rest[0] in ("--free", "--free-new"):
            if len(rest) < 2:
                print(__doc__)
                return 2
            (extra if rest[0] == "--free" else extra_new).append(rest[1])
            rest = rest[2:]
            continue
        args.append(rest[0])
        rest = rest[1:]
    if len(args) != 2:
        print(__doc__)
        return 2
    argv = [argv[0]] + args
    old, err = load(argv[1])
    if old is None:
        print("BAD " + err)
        return 2
    new, err = load(argv[2])
    if new is None:
        print("BAD " + err)
        return 2
    old_report, old_out, old_hash = old
    new_report, new_out, new_hash = new
    if [k for k, _ in old_out] != [k for k, _ in new_out]:
        print("BAD the two reports list different pairs or orders")
        return 2
    shadow_rows = old_report.get("solver", {}).get("v_shadow_at", [])
    if not isinstance(shadow_rows, list):
        print(f"BAD {argv[1]}: solver.v_shadow_at is not a list")
        return 2
    shadow = set()
    for row in shadow_rows:
        if row.startswith("base "):
            continue
        parts = row.split(" ")
        if len(parts) < 3:
            print(f"BAD {argv[1]}: bad v_shadow_at row {row!r}")
            return 2
        shadow.add(" ".join(parts[:3]))
    known = {k for k, _ in old_out}
    stray = sorted(shadow - known)
    if stray:
        print(f"BAD v_shadow_at names {len(stray)} pairs that are not in pair_outcome: {stray[:5]}")
        return 2
    free = {}
    for dotted in extra:
        err = free_rows(old_report, argv[1], dotted, known, free, dotted)
        if err:
            print(err)
            return 2
    for dotted in extra_new:
        err = free_rows(new_report, argv[2], dotted, known, free, "new " + dotted)
        if err:
            print(err)
            return 2

    new_by_key = dict(new_out)
    first_change = {}
    explained, unexplained, quiet = [], [], []
    for key, outcome in old_out:
        scene = key.split(" ", 1)[0]
        changed = outcome != new_by_key[key] or old_hash[key] != new_hash[key]
        if not changed:
            if key in shadow:
                quiet.append(key)
            continue
        what = f"{key}: {outcome} -> {new_by_key[key]}"
        if old_hash[key] != new_hash[key]:
            what += f" (hash {old_hash[key]} -> {new_hash[key]})"
        if key in shadow:
            explained.append(f"{what} [shadow]")
        elif key in free:
            explained.append(f"{what} [{free[key]}]")
        elif scene in first_change:
            explained.append(f"{what} [after {first_change[scene]}]")
        else:
            unexplained.append(what)
        first_change.setdefault(scene, key)

    for line in explained:
        print(line)
    for line in unexplained:
        print("UNEXPLAINED " + line)
    for key in quiet:
        print(f"shadow listed, unchanged: {key}")
    print(f"changed {len(explained) + len(unexplained)} explained {len(explained)} "
          f"unexplained {len(unexplained)}")
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
