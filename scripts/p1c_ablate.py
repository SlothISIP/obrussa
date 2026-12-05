"""The mutation table of P-1c (docs/orders/p1c-pipe-pool-order.md §2.5): what the [p1c] tests guard.
  python scripts/p1c_ablate.py [name ...]      (no names: every mutant)
Each mutant is one text change in Session::candidate_pool (kernel/src/session.cpp). For each: write the changed source,
rebuild with build\\_test_kernel.bat, run [p1c], print which of the four cases went red. The source is written back
byte for byte at the end (also on an error or Ctrl-C), and the build is repeated, so the tree ends as it began.
Run it on a clean tree at the commit being measured: it refuses a tree whose session.cpp differs from HEAD's."""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "kernel", "src", "session.cpp")
BAT = os.path.join(REPO, "build", "_test_kernel.bat")
CASES = ["pool", "twice", "pairs", "assign"]  # the order of the four [p1c] cases in tests/test_traynet.cpp

# name: (old text, new text, what it does). Newlines are LF here; the file's own line ends are applied below.
MUT = {
    "W1": ("if (SP.solver == SolverKind::pipe) {", "if (false && SP.solver == SolverKind::pipe) {",
           "the pipe branch never runs: a pipe goes down the cable branch"),
    "W2": ('if (!doc.ports.count(a) || !doc.ports.count(b) || !doc.specs.count(spec)) {\n      pj.o["early"] = Json::str("NOT_CABLE");',
           'if (!doc.ports.count(a) || !doc.ports.count(b) || !doc.specs.count(spec) ||\n        doc.specs.at(spec).solver != SolverKind::cable) {\n      pj.o["early"] = Json::str("NOT_CABLE");',
           "the old gate is back: a pipe pair leaves the pool as NOT_CABLE"),
    "W3": ("pn_routes(doc, pack, PA, PB, SP, k)", "pn_routes(doc, pack, PA, PB, SP, 1)", "the pool asks the planner for one route"),
    "W4": ("take(sr, i, 0, plan / static_cast<double>(routes.size()));", "take(sr, 0, 0, plan / static_cast<double>(routes.size()));",
           "every route says it is route 0"),
    "W5": ('pj.o["kind"] = Json::str("pipe");', "", "the pair row does not say it is a pipe"),
    "W6": ("const CmdOut v = verify_candidate(a, b, spec, seed, sr);\n      const double tv = secs(t0);\n      t_verify += tv;\n      if (!v.ok) {",
           "CmdOut v;\n      const double tv = secs(t0);\n      t_verify += tv;\n      if (!v.ok) {",
           "no candidate is verified alone"),
    "W7": ("if (!seen.insert(segs_key(sr.segs)).second) {", "if (false && !seen.insert(segs_key(sr.segs)).second) {",
           "a run found twice is kept twice"),
    "W8": ("if (n_pipe > 0) {  // a pool", "if (true) {  // a pool", "a pool of cables only gets the pipe keys too"),
    "W9": ('++fail[sr.code.empty() ? "NO_PATH" : sr.code];\n          continue;\n        }\n        ++n_seq;',
           '++fail["NO_PATH"];\n          continue;\n        }\n        ++n_seq;', "the planner's miss code is lost"),
    "W10": ("for (size_t i = 0; i < routes.size(); ++i) {\n        const SolveResult& sr = routes[i].sr;",
            "for (size_t i = routes.size(); i-- > 0;) {\n        const SolveResult& sr = routes[i].sr;", "the worst route first"),
    "W11": ("pn_routes(doc, pack, PA, PB, SP, k)", "pn_routes(doc, pack, PB, PA, SP, k)", "the routes run from port b to port a"),
    "W12": ("        ++n_seq;\n        take(sr, i, 0,", "        take(sr, i, 0,", "a pipe pair's n_seq is not counted"),
    "W13": ('if (!sr.ok) {\n          ++fail[sr.code.empty() ? "NO_PATH" : sr.code];\n          continue;\n        }\n        ++n_seq;',
            "if (!sr.ok) {\n          continue;\n        }\n        ++n_seq;", "a planner miss leaves no trace"),
    "W14": ("t_plan += plan;", "", "the planner's clock is not kept (no test reads it)"),
    "W15": ("take(sr, i, 0, plan", "take(sr, i, 1, plan", "a pipe candidate says it is in a lane slot"),
}


def build_and_run():
    env = dict(os.environ)
    r = subprocess.run(["cmd", "/c", BAT, "-r", "xml", "[p1c]"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    out = r.stdout
    if "<Catch2TestRun" not in out:
        return None, (r.stdout + r.stderr)[-800:]
    names = re.findall(r'<TestCase name="([^"]*)"', out)
    ok = re.findall(r'<OverallResult success="(true|false)"', out)
    # a TestCase element holds nested sections whose own OverallResult comes first; the case's is the last before </TestCase>
    red = []
    for i, blk in enumerate(re.findall(r'<TestCase .*?</TestCase>', out, re.S)):
        res = re.findall(r'<OverallResult success="(true|false)"', blk)
        if res and res[-1] == "false":
            red.append(CASES[i] if i < len(CASES) else str(i))
    return red, ""


def main():
    names = sys.argv[1:] or list(MUT)
    with open(SRC, "rb") as f:
        orig = f.read().decode("utf-8")
    head = subprocess.run(["git", "show", "HEAD:kernel/src/session.cpp"], cwd=REPO, capture_output=True).stdout.decode("utf-8")
    crlf = "\r\n" in orig
    if orig.replace("\r\n", "\n") != head.replace("\r\n", "\n"):
        sys.exit("kernel/src/session.cpp differs from HEAD: run this on a clean tree at the commit to measure")
    try:
        for n in names:
            old, new, why = MUT[n]
            if crlf:
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            if orig.count(old) != 1:
                print("%-4s ANCHOR %d times: not run" % (n, orig.count(old)), flush=True)
                continue
            with open(SRC, "wb") as f:  # writing now sets the time, so ninja rebuilds
                f.write(orig.replace(old, new).encode("utf-8"))
            red, err = build_and_run()
            if red is None:
                print("%-4s BUILD OR RUN FAILED %s" % (n, err), flush=True)
                continue
            print("%-4s %-6s %-22s %s" % (n, "RED" if red else "GREEN", ",".join(red) or "-", why), flush=True)
    finally:
        with open(SRC, "wb") as f:
            f.write(orig.encode("utf-8"))
        red, err = build_and_run()
        print("restored; the original source builds and [p1c] is %s" % ("RED " + ",".join(red) if red else "green" if red is not None else "NOT RUN " + err))


if __name__ == "__main__":
    main()
