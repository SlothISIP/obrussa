"""The manifest of a frozen ship (docs/orders/s1b-w1-order.md): what is in the directory and what it was made from.
  python scripts/s1b_manifest.py <ship-dir> <ship> [--check]
Writes <ship-dir>/manifest.json: the generator's parameters (read from the scene file), the sha256 and size of every file the
freeze covers (scene, .obrussa and its pairs sidecar, groups, every pool.*.json, pairs.*.json, assigns.*.json and assign.*.jsonl),
the sha256 of the kernel executable and of the rule pack, and the git HEAD. The scene as a .obrussa holds ULIDs made when it was
built, so the pool and the tables are bound to that very file: it is built once and never again.
Never overwrites: without --check an existing manifest.json is an error. With --check the files are hashed again and compared
with the manifest; exit 1 on any difference (a file changed, or one is missing or new)."""
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
PACK = os.path.join(REPO, "packs", "marine.dnv.v1.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def covered(d, ship):
    names = []
    for n in sorted(os.listdir(d)):
        p = os.path.join(d, n)
        if not os.path.isfile(p) or n == "manifest.json" or n.endswith(("-shm", "-wal")):
            continue
        if n in (ship + ".scene.json", ship + ".groups.json", ship + ".obrussa", ship + ".obrussa.pairs.json") or \
                n.startswith(("pool.", "pairs.", "assigns.", "assign.")):
            names.append(n)
    return names


def main():
    a = sys.argv[1:]
    check = "--check" in a
    a = [x for x in a if x != "--check"]
    if len(a) != 2:
        sys.exit(__doc__)
    d, ship = a
    man = os.path.join(d, "manifest.json")
    files = {n: {"sha256": sha(os.path.join(d, n)), "bytes": os.path.getsize(os.path.join(d, n))} for n in covered(d, ship)}
    if check:
        with open(man, encoding="utf-8") as f:
            old = json.load(f)["files"]
        diff = sorted(set(old) ^ set(files)) + sorted(n for n in old if n in files and old[n] != files[n])
        for n in diff:
            print("DIFFERS", n)
        print("manifest check: %d files, %d differ" % (len(files), len(diff)))
        return 1 if diff else 0
    if os.path.exists(man):
        sys.exit("exists: %s" % man)
    with open(os.path.join(d, ship + ".scene.json"), encoding="utf-8") as f:
        scene = json.load(f)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    out = {"format": "obrussa-ship-manifest", "version": 1, "ship": ship, "params": scene["params"], "pack": scene["pack"],
           "pack_sha256": sha(PACK), "exe_sha256": sha(EXE), "git_head": head, "n_box": len(scene["boxes"]),
           "n_port": len(scene["ports"]), "n_pair": len(scene["cables"]), "files": files}
    with open(man, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote %s: %d files, exe %s, pack %s" % (man, len(files), out["exe_sha256"][:16], out["pack_sha256"][:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
