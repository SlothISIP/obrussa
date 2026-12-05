"""N4 of docs/orders/s1a-ship-order.md: a pool with the window off is what it was before S-1a.
  python scripts/s1a_flagoff.py er1 <tag>    k 2, lanes 1, pairs 0,1,2 over build/er/er1.obrussa -> build/er/pool.<tag>.json,
                                             compared with build/er/pool.p1c-ref.json (a pool of the P-1c binary)
  python scripts/s1a_flagoff.py pt1 <tag>    k 8, lanes 1 over a copy of the P-1c reference scene -> build/s1a/<tag>/pool.json,
                                             compared with build/p1c/scene-check/pool.json
Every key that starts with t_ (the clocks) and the paths are left out of the comparison. A scene built again from its JSON gets
other ULIDs, so pt1 starts from the reference's own scene file. Never overwrites: the kernel answers EXISTS."""
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")


def fwd(p):
    return p.replace("\\", "/")


def kernel(cmd, payload):
    env = dict(os.environ)  # without the OCCT DLLs first on PATH the kernel dies with 0xC0000135
    env["PATH"] = os.path.join(REPO, ".deps", "occt", "Library", "bin") + os.pathsep + env["PATH"]
    p = subprocess.run([EXE, "--oneshot", cmd, json.dumps(payload)], env=env, capture_output=True, text=True, encoding="utf-8")
    ans = json.loads(p.stdout.strip().splitlines()[-1])
    assert ans["ok"], ans
    return ans


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not k.startswith("t_") and k not in ("path", "out", "wall_s")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def diff(a, b, path=""):
    if type(a) != type(b):
        return [path + ": type"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append("%s/%s: only in %s" % (path, k, "new" if k in b else "ref"))
            else:
                out += diff(a[k], b[k], path + "/" + k)
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [path + ": len %d vs %d" % (len(a), len(b))]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, "%s[%d]" % (path, i))
        return out[:20]
    return [] if a == b else [path + ": %r vs %r" % (a, b)]


def main():
    which, tag = sys.argv[1], sys.argv[2]
    if which == "er1":
        pool = os.path.join(REPO, "build", "er", "pool.%s.json" % tag)
        if not os.path.exists(pool):
            subprocess.run([sys.executable, os.path.join(REPO, "scripts", "k1_run.py"), "pool", tag, "--k", "2", "--lanes", "1",
                            "--pairs", "0,1,2"], check=True, stdout=subprocess.DEVNULL)
        ref = os.path.join(REPO, "build", "er", "pool.p1c-ref.json")
    elif which == "pt1":
        out = os.path.join(REPO, "build", "s1a", tag)
        os.makedirs(out, exist_ok=True)
        ref_dir = os.path.join(REPO, "build", "p1c", "scene-check")
        scene = os.path.join(out, "pt1.obrussa")
        if not os.path.exists(scene):  # the scene, its pairs file and its journal files, as the reference had them
            for name in os.listdir(ref_dir):
                if name.startswith("pt1.obrussa"):
                    shutil.copyfile(os.path.join(ref_dir, name), os.path.join(out, name))
        pool = os.path.join(out, "pool.json")
        if not os.path.exists(pool):
            kernel("CandidatePool", {"path": fwd(scene), "out": fwd(pool), "k": 8, "lanes": 1})
        ref = os.path.join(ref_dir, "pool.json")
    else:
        sys.exit(__doc__)
    d = diff(strip(load(ref)), strip(load(pool)))
    print(which, tag, "differences:", len(d))
    for x in d[:15]:
        print("  ", x)
    sys.exit(1 if d else 0)


if __name__ == "__main__":
    main()
