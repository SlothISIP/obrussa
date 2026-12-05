"""Run the ER kernel commands with no shell quoting: the JSON payload is built here and passed as one argument.
  python scripts/er_run.py build        BuildScene bench/er/er1.scene.json -> build/er/er1.obrussa (+ .pairs.json)
  python scripts/er_run.py tn <name> [--open-tail] [--fallback [--lanes N]] [--k N]
                                        TrayNetEnum over build/er -> build/er/tn.<name>.jsonl. k 32, no base, HEAD's
                                        pruning by default. --open-tail: the ER-2 pruning (docs/orders/er-tn-fallback-order.md).
                                        --fallback: also base, the plain RecommendRun with the ER-2 tray-net fallback.
                                        --lanes N (with --fallback): the ER-3 lanes, N slots either side (docs/orders/er-lanes-order.md).
Neither overwrites. BuildScene refuses an existing scene (EXISTS), and tn refuses an existing output file.
Prints the kernel's one-line JSON answer and exits with its code."""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
ER = os.path.join(REPO, "build", "er")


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


def main():
    a = sys.argv[1:]
    if a == ["build"]:
        return oneshot("BuildScene", {"scene": fwd(os.path.join(REPO, "bench", "er", "er1.scene.json")),
                                      "out": fwd(os.path.join(ER, "er1.obrussa"))})
    if len(a) >= 2 and a[0] == "tn":
        name, rest = a[1], a[2:]
        k = 32
        if "--k" in rest:
            i = rest.index("--k")
            if i + 1 >= len(rest) or not rest[i + 1].isdigit():
                sys.exit(__doc__)
            k = int(rest[i + 1])
            del rest[i:i + 2]
        lanes = 0
        if "--lanes" in rest:
            i = rest.index("--lanes")
            if i + 1 >= len(rest) or not rest[i + 1].isdigit() or "--fallback" not in rest:
                sys.exit(__doc__)
            lanes = int(rest[i + 1])
            del rest[i:i + 2]
        if any(x not in ("--open-tail", "--fallback") for x in rest):
            sys.exit(__doc__)
        out = os.path.join(ER, "tn.%s.jsonl" % name)
        if os.path.exists(out):
            sys.exit("exists: %s. Keep it and pick another name." % out)
        payload = {"dir": fwd(ER), "out": fwd(out), "k": k, "base": "--fallback" in rest}
        if "--open-tail" in rest:
            payload["open_tail"] = True
        if "--fallback" in rest:
            payload["tn_fallback"] = True
        if lanes:
            payload["lanes"] = lanes
        return oneshot("TrayNetEnum", payload)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
