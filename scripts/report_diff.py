"""Compare two bench reports key by key, ignoring keys a round is allowed to add, drop or move.

usage: python scripts/report_diff.py OLD NEW [--new K ...] [--gone K ...] [--ignore K ...]

K is a dotted path into nested objects, e.g. solver.clip_s3 or solver.clip_gap.cable.n.
  --new K     must exist in NEW and must not exist in OLD. Removed from NEW.
  --gone K    must exist in OLD and must not exist in NEW. Removed from OLD.
  --ignore K  must exist in both. Removed from both (a key the round is allowed to change).
Everything else must be equal as parsed JSON (numbers compare exactly).
exit 0 = SAME, 1 = differ, 2 = a named key breaks its rule.
"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pop_path(obj, path):
    parts = path.split(".")
    for p in parts[:-1]:
        if not isinstance(obj, dict) or p not in obj:
            return False
        obj = obj[p]
    if not isinstance(obj, dict) or parts[-1] not in obj:
        return False
    del obj[parts[-1]]
    return True


def has_path(obj, path):
    for p in path.split("."):
        if not isinstance(obj, dict) or p not in obj:
            return False
        obj = obj[p]
    return True


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a:
                out.append(f"+ {p} (only in NEW)")
            elif k not in b:
                out.append(f"- {p} (only in OLD)")
            else:
                walk(a[k], b[k], p, out)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"~ {path} list length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
        for i in range(len(b), len(a)):
            out.append(f"- {path}[{i}]: {json.dumps(a[i], ensure_ascii=False)[:120]} (only in OLD)")
        for i in range(len(a), len(b)):
            out.append(f"+ {path}[{i}]: {json.dumps(b[i], ensure_ascii=False)[:120]} (only in NEW)")
        return
    if a != b or type(a) is not type(b):
        out.append(f"~ {path}: {json.dumps(a, ensure_ascii=False)[:120]} -> {json.dumps(b, ensure_ascii=False)[:120]}")


def named(argv, flag):
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag and i + 1 < len(argv)]


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    old, new = load(argv[1]), load(argv[2])
    keys_new, keys_gone, keys_ign = named(argv, "--new"), named(argv, "--gone"), named(argv, "--ignore")
    for k in keys_new:
        if has_path(old, k):
            print(f"BAD --new {k}: already in OLD")
            return 2
        if not pop_path(new, k):
            print(f"BAD --new {k}: missing from NEW")
            return 2
    for k in keys_gone:
        if has_path(new, k):
            print(f"BAD --gone {k}: still in NEW")
            return 2
        if not pop_path(old, k):
            print(f"BAD --gone {k}: missing from OLD")
            return 2
    for k in keys_ign:
        if not has_path(old, k) or not has_path(new, k):
            print(f"BAD --ignore {k}: missing from {'OLD' if not has_path(old, k) else 'NEW'}")
            return 2
        pop_path(old, k)
        pop_path(new, k)
    what = f"{len(keys_new)} new, {len(keys_gone)} gone, {len(keys_ign)} ignored keys"
    out = []
    walk(old, new, "", out)
    if not out:
        print(f"SAME (ignoring {what})")
        return 0
    print(f"DIFFER at {len(out)} paths (ignoring {what}):")
    for line in out[:200]:
        print("  " + line)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
