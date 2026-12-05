"""Z-D demo (docs/demo-plan.md row 13, docs/demo-table.md): realize one assignment of an m0b cell as a .obrussa the UI opens.
The assignment is the `sol` list of one method in the cell's result file (m0b.<tag>.json): candidate indices of the pool. A kernel server
(obrussa-kernel --port-file, one process, lines of JSON over TCP) loads the cell's scene, takes every candidate through IngestCandidate in
the order AssignCheck used ((run, candidate)), so the kernel's verifier signs or refuses each one against the runs already in the
document, and saves the document with SaveObrussa. No path is invented here: the segments are the pool's, the verdicts the kernel's.
--recheck runs VerifyReport on every accepted run afterwards (the whole-document recheck of AssignCheck; ~10 s a run).
Prints the tally (accepted / refused with their codes, run statuses, length and bends) and writes <out>.json beside the .obrussa.
  python scripts/z_demo_realize.py <root> <cell> <tag> <method> <out.obrussa> [--pool l2] [--recheck]
  python scripts/z_demo_realize.py --check <saved.obrussa>
        a fresh kernel loads the saved file and runs VerifyReport on every run (writes <saved.obrussa>.check.json)
  e.g.  python scripts/z_demo_realize.py build/m0b f1-n100-s10 m1 swap build/demo/f1-n100-s10.swap.obrussa"""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


class Kernel:
    """A kernel server on an ephemeral port: call(cmd, payload) -> the answer dict, one line each way."""

    def __init__(self, port_file, pack=None):
        env = dict(os.environ)
        env["PATH"] = os.path.join(REPO, ".deps", "occt", "Library", "bin") + os.pathsep + env.get("PATH", "")
        exe = os.environ.get("OBRUSSA_KERNEL_EXE") or os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
        if os.path.exists(port_file):
            os.remove(port_file)
        cmd = [exe, "--port", "0", "--port-file", port_file] + (["--pack", pack] if pack else [])
        self.p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            if os.path.exists(port_file) and open(port_file).read().strip():
                break
            if self.p.poll() is not None:
                sys.exit("the kernel exited (%s) before it listened" % self.p.returncode)
            time.sleep(0.1)
        else:
            sys.exit("the kernel never wrote its port")
        self.sock = socket.create_connection(("127.0.0.1", int(open(port_file).read().strip())))
        self.rd = self.sock.makefile("rb")

    def call(self, cmd, payload):
        self.sock.sendall((json.dumps({"cmd": cmd, "payload": payload}) + "\n").encode("utf-8"))
        line = self.rd.readline()
        if not line:
            sys.exit("%s: the kernel closed the connection" % cmd)
        return json.loads(line)

    def quit(self):
        try:
            self.sock.sendall(b'{"cmd":"Quit"}\n')
            self.rd.readline()
        except OSError:
            pass
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()


def fwd(p):
    return os.path.abspath(p).replace(chr(92), "/")


def pack_file(obrussa):
    """The rule pack the document names. A server started on another pack marks every run it loads stale (load_obrussa compares the pack
    hashes before it has loaded the document's own pack), so the server starts on this one."""
    con = sqlite3.connect("file:%s?mode=ro" % fwd(obrussa), uri=True)
    try:
        pid = con.execute("select v from meta where k='pack_id'").fetchone()[0]
    finally:
        con.close()
    return os.path.join(REPO, "packs", pid + ".json")


def check_saved(path):
    """A fresh kernel loads the saved .obrussa and verifies every run against the whole document (VerifyReport), the way the UI's file
    open would find it: the status of each run as saved, then the verifier's verdict. Writes <path>.check.json."""
    t0 = time.perf_counter()
    k = Kernel(os.path.abspath(path) + ".port", pack_file(path))
    try:
        ans = k.call("LoadObrussa", {"path": fwd(path)})
        if not ans["ok"]:
            sys.exit("LoadObrussa: %s %s" % (ans["code"], ans["error"]))
        runs = k.call("ListRuns", {})["extra"]["runs"]
        failed = []
        for n, r in enumerate(sorted(runs, key=lambda x: x["id"])):
            v = k.call("VerifyReport", {"run_id": r["id"]})
            if not (v["ok"] and v["extra"]["ok"]):
                failed.append({"run": r["id"], "checks": [x["id"] for x in v["extra"].get("checks", []) if not x["pass"]]})
            if n % 10 == 9 or n == len(runs) - 1:
                print("  verified %d/%d  failed %d  %.0f s" % (n + 1, len(runs), len(failed), time.perf_counter() - t0), flush=True)
    finally:
        k.quit()
        if os.path.exists(os.path.abspath(path) + ".port"):
            os.remove(os.path.abspath(path) + ".port")
    res = {"obrussa": os.path.basename(path), "runs": len(runs), "run_status": dict(Counter(r["status"] for r in runs)),
           "failed": failed, "wall_s": round(time.perf_counter() - t0, 1)}
    with open(path + ".check.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(res, sort_keys=True))
    return 0 if not failed else 1


def main(a):
    rest = list(a)
    if rest[:1] == ["--check"] and len(rest) == 2:
        return check_saved(rest[1])
    pool_tag = "l2"
    if "--pool" in rest:
        i = rest.index("--pool")
        pool_tag = rest[i + 1]
        del rest[i:i + 2]
    recheck = "--recheck" in rest
    if recheck:
        rest.remove("--recheck")
    if len(rest) != 5:
        sys.exit(__doc__)
    root, cell, tag, method, out = rest
    os.environ["SHIP_ROOT"] = os.path.abspath(root)
    sys.path.insert(0, HERE)
    import ship_run                                         # SHIP_ROOT is read at import
    d = os.path.join(ship_run.SHIP, cell)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(os.path.join(d, "m0b.%s.json" % tag), encoding="utf-8") as f:
        res = json.load(f)
    with open(os.path.join(d, "pool.%s.json" % pool_tag), encoding="utf-8") as f:
        pool = json.load(f)
    sol = res["methods"][method]["sol"]
    cands, pairs = pool["cands"], pool["pairs"]
    g_of_pair = ship_run.pair_groups(cell)
    order = sorted(sol, key=lambda c: (cands[c]["pair"], c))
    k = Kernel(os.path.abspath(out) + ".port", pack_file(os.path.join(d, cell + ".obrussa")))
    t0 = time.perf_counter()
    try:
        ans = k.call("LoadObrussa", {"path": fwd(os.path.join(d, cell + ".obrussa"))})
        if not ans["ok"]:
            sys.exit("LoadObrussa: %s %s" % (ans["code"], ans["error"]))
        print("loaded %s: %s" % (cell, json.dumps(ans["extra"], sort_keys=True)), flush=True)
        ids, refused = {}, []
        for n, c in enumerate(order):
            cd, pr = cands[c], pairs[cands[c]["pair"]]
            r = k.call("IngestCandidate", {"a": pr["a"], "b": pr["b"], "spec": pr["spec"], "seed": pr["seed"], "segs": cd["segs"],
                                           "group": g_of_pair.get(cd["pair"], "")})
            if r["ok"]:
                ids[c] = r["id"]
            else:
                refused.append({"c": c, "code": r["code"], "error": r["error"]})
            if n % 10 == 9 or n == len(order) - 1:
                print("  ingested %d/%d  accepted %d  refused %d  %.0f s" % (n + 1, len(order), len(ids), len(refused),
                                                                         time.perf_counter() - t0), flush=True)
        failed = []
        if recheck:
            for n, (c, rid) in enumerate(sorted(ids.items())):
                v = k.call("VerifyReport", {"run_id": rid})
                if not (v["ok"] and v["extra"]["ok"]):
                    failed.append({"c": c, "run": rid, "checks": [x["id"] for x in v["extra"].get("checks", []) if not x["pass"]]})
                if n % 10 == 9 or n == len(ids) - 1:
                    print("  rechecked %d/%d  failed %d  %.0f s" % (n + 1, len(ids), len(failed), time.perf_counter() - t0), flush=True)
        runs = k.call("ListRuns", {})["extra"]["runs"]
        sv = k.call("SaveObrussa", {"path": fwd(out)})
        if not sv["ok"]:
            sys.exit("SaveObrussa: %s %s" % (sv["code"], sv["error"]))
    finally:
        k.quit()
        if os.path.exists(os.path.abspath(out) + ".port"):
            os.remove(os.path.abspath(out) + ".port")
    summary = {"cell": cell, "tag": tag, "method": method, "pool_sha": res["pool_sha"], "assigned": len(order), "accepted": len(ids),
               "refused": refused, "recheck": recheck, "recheck_failed": failed,
               "run_status": dict(Counter(r["status"] for r in runs)), "runs_in_document": len(runs), "runs_in_cell": res["runs"],
               "length_mm": round(sum(r["length_mm"] for r in runs), 1), "bends": sum(r["bends"] for r in runs),
               "by_sys": dict(Counter(r["sys"] for r in runs)), "wall_s": round(time.perf_counter() - t0, 1), "obrussa": os.path.basename(out)}
    with open(out + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({x: y for x, y in summary.items() if x not in ("refused", "recheck_failed")}, sort_keys=True))
    if refused or failed:
        print("REFUSED", refused[:5], "FAILED", failed[:5])
    return 0 if not refused and not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
