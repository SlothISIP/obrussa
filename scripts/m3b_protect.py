"""M-3b D10: a fingerprint of the protected paths (file count, newest modification time, a hash over relative path, size and mtime).

  python scripts/m3b_protect.py snap <out.json>          write the fingerprint (refuses an existing file)
  python scripts/m3b_protect.py diff <a.json> <b.json>   exit 0 when the two fingerprints are equal, else print the differing paths
  python scripts/m3b_protect.py since <when>              the files newer than <when> (YYYY-MM-DD[THH:MM]) in the protected paths; exit 1 when any

The list is the one of docs/orders/m3b-ladder-order.md D10. Nothing here writes into a protected path."""
import glob
import hashlib
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = ["build/er", "build/bench*", "build/ship/s1a-*", "build/w1", "build/m1a", "build/m0b", "build/as1", "build/as2", "build/rl",
            "build/m3", "build/m3-*", "rl/data/m3a", "build/traynet*"]


def protected_paths():
    out = []
    for p in PATTERNS:
        out += sorted(glob.glob(os.path.join(REPO, p)))
    return out


def walk(root):
    if os.path.isfile(root):
        yield root
        return
    for d, _, files in os.walk(root):
        for f in files:
            yield os.path.join(d, f)


def snap():
    res = {}
    for root in protected_paths():
        h = hashlib.sha256()
        n, newest, size = 0, 0.0, 0
        for p in sorted(walk(root)):
            st = os.stat(p)
            rel = os.path.relpath(p, REPO).replace("\\", "/")
            h.update(("%s\0%d\0%d\n" % (rel, st.st_size, int(st.st_mtime))).encode())
            n += 1
            size += st.st_size
            newest = max(newest, st.st_mtime)
        res[os.path.relpath(root, REPO).replace("\\", "/")] = {"files": n, "bytes": size, "newest": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(newest)) if n else None,
                                                                "digest": h.hexdigest()}
    return res


def newer_than(when):
    t = time.mktime(time.strptime(when, "%Y-%m-%dT%H:%M" if "T" in when else "%Y-%m-%d"))
    bad = []
    for root in protected_paths():
        for p in walk(root):
            if os.stat(p).st_mtime > t:
                bad.append(os.path.relpath(p, REPO).replace("\\", "/"))
    return bad


def main(a):
    if len(a) == 2 and a[0] == "snap":
        if os.path.exists(a[1]):
            sys.exit("exists: %s" % a[1])
        res = snap()
        with open(a[1], "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, sort_keys=True)
        print("%d paths, %d files, newest %s" % (len(res), sum(v["files"] for v in res.values()), max(v["newest"] or "" for v in res.values())))
        return 0
    if len(a) == 3 and a[0] == "diff":
        x, y = (json.load(open(p, encoding="utf-8")) for p in a[1:])
        diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        for k in diff:
            print("differs:", k, x.get(k), y.get(k))
        print("%d of %d paths differ" % (len(diff), len(set(x) | set(y))))
        return 1 if diff else 0
    if len(a) == 2 and a[0] == "since":
        bad = newer_than(a[1])
        for p in bad[:20]:
            print("newer:", p)
        print("%d protected files newer than %s" % (len(bad), a[1]))
        return 1 if bad else 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
