"""K-1 kernel commands with no shell quoting (docs/orders/k1-pool-order.md). The JSON payload is built here.
  python scripts/k1_run.py pool <name> [--k N] [--lanes N] [--fill-max F] [--pairs i,j,...]
                                        CandidatePool over build/er/er1.obrussa -> build/er/pool.<name>.json
  python scripts/k1_run.py pairs <pool> <name> [--exact] (--all | --pairs-file F)
                                        PairwiseCandidates over pool.<pool>.json -> build/er/pairs.<name>.json
                                        --all: every ordered pair of candidates of different port pairs.
                                        --exact: no far tiers, every pair through verify_run_pair.
                                        --pairs-file: a file with a JSON list [[new, other], ...] (the kernel reads it).
  python scripts/k1_run.py assign <pool> <name> <assigns-file>
                                        AssignCheck: <assigns-file> is a JSON list of assignments, each a list of
                                        {"c": candidate, "g": group?}. -> build/er/assign.<name>.jsonl
Never overwrites: the kernel answers EXISTS. Prints the kernel's one-line JSON answer and exits with its code."""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
ER = os.path.join(REPO, "build", "er")
SCENE = os.path.join(ER, "er1.obrussa")


def fwd(p):
    return p.replace("\\", "/")


def oneshot(cmd, payload):
    env = dict(os.environ)
    # Without the OCCT DLLs first on PATH the kernel dies with 0xC0000135 and prints nothing.
    env["PATH"] = os.path.join(REPO, ".deps", "occt", "Library", "bin") + os.pathsep + env.get("PATH", "")
    p = subprocess.run([EXE, "--oneshot", cmd, json.dumps(payload)], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    sys.stdout.write(p.stdout)
    sys.stderr.write(p.stderr)
    return p.returncode


def opt(rest, name, default, cast=int):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = rest[i + 1]
    del rest[i:i + 2]
    return cast(v)


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "pool":
        name, rest = a[1], a[2:]
        k = opt(rest, "--k", 4)
        lanes = opt(rest, "--lanes", 2)
        fill_max = opt(rest, "--fill-max", None, float)
        pairs = opt(rest, "--pairs", None, lambda s: [int(x) for x in s.split(",")])
        if rest:
            sys.exit(__doc__)
        payload = {"path": fwd(SCENE), "out": fwd(os.path.join(ER, "pool.%s.json" % name)), "k": k, "lanes": lanes}
        if pairs is not None:
            payload["pairs"] = pairs
        if fill_max is not None:
            payload["fill_max"] = fill_max
        return oneshot("CandidatePool", payload)
    if len(a) >= 3 and a[0] == "pairs":
        pool, name, rest = a[1], a[2], a[3:]
        payload = {"path": fwd(SCENE), "pool": fwd(os.path.join(ER, "pool.%s.json" % pool)),
                   "out": fwd(os.path.join(ER, "pairs.%s.json" % name))}
        if "--exact" in rest:
            rest.remove("--exact")
            payload["exact"] = True
        if rest == ["--all"]:
            payload["all"] = True
        elif len(rest) == 2 and rest[0] == "--pairs-file":
            payload["pairs_file"] = fwd(os.path.abspath(rest[1]))
        else:
            sys.exit(__doc__)
        return oneshot("PairwiseCandidates", payload)
    if len(a) == 4 and a[0] == "assign":
        pool, name, src = a[1], a[2], a[3]
        payload = {"path": fwd(SCENE), "pool": fwd(os.path.join(ER, "pool.%s.json" % pool)),
                   "out": fwd(os.path.join(ER, "assign.%s.jsonl" % name)),
                   "assigns_file": fwd(os.path.abspath(src))}
        return oneshot("AssignCheck", payload)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
