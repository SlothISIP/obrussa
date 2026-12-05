"""The mutation table of P-1d (docs/orders/p1d-waste-order.md §2.5): what the [pnwaste] and [p1d] tests guard.
  python scripts/p1d_ablate.py [name ...]      (no names: every mutant)
Each mutant is one text change in kernel/src/pipenet.cpp. For each: write the changed source, rebuild with
build\\_test_kernel.bat, run [pnwaste] and [p1d], print which test cases went red. The source is written back byte for
byte at the end (also on an error or Ctrl-C), and the build is repeated, so the tree ends as it began.
Run it on a clean tree at the commit being measured: it refuses a tree whose pipenet.cpp differs from HEAD's, unless
--dirty is given (a prototype run before the commit; the tree is still put back as it was)."""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "kernel", "src", "pipenet.cpp")
BAT = os.path.join(REPO, "build", "_test_kernel.bat")

# name: (old text, new text, what it does). Newlines are LF here; the file's own line ends are applied below.
MUT = {
    "G1": ("pn_grade_z(legs, band, want, need + kGradeSlopeLo, ortho_tan - kGradeSlopeHi, &zs, &bad)",
           "pn_grade_z(legs, band, want, 0.0, ortho_tan - kGradeSlopeHi, &zs, &bad)",
           "no fall is asked of a level leg"),
    "G2": ("auto dmax = [&](size_t i) { return legs[i].run > 0 ? slope_hi * legs[i].run : kBig; };",
           "auto dmax = [&](size_t i) { return kBig; };", "a leg may fall as steeply as it likes"),
    "G3": ("        if (grade && e.up) continue;\n", "", "the graph keeps its legs that climb"),
    "G4": ("        if (!leg_free(pts[i], pts[i + 1])) {\n          *soft = true;",
           "        if (false && !leg_free(pts[i], pts[i + 1])) {\n          *soft = true;",
           "a graded leg is not looked at again for equipment"),
    "G5": ("constexpr double kGradeZMargin = 20.0;", "constexpr double kGradeZMargin = 0.0;",
           "a height may sit on the face of its rack"),
    "G6": ("const double lo = rk.c.z - rk.hz + kGradeZMargin, hi = rk.c.z + rk.hz - kGradeZMargin;",
           "const double lo = -kBig, hi = kBig;", "the rack does not bound the heights"),
    "G7": ("const double tilt_f = grade ? std::sqrt(1.0 + ortho_tan * ortho_tan) : 1.0;", "const double tilt_f = 1.0;",
           "a graded leg is no longer than its plan run"),
    "G8": ('if (grade && ha == 4) return fail("PN_WASTE_SLOPE", "the stub of port A climbs");', "",
           "port A's stub may leave upward"),
    "G9": ('if (grade && opposite(hb) == 4) return fail("PN_WASTE_SLOPE", "the stub of port B climbs into the port");', "",
           "port B's stub may be entered from below"),
    "G10": ("&first_soft) && !first_soft) {", "&first_soft)) {", "a route that cannot be graded ends the search"),
    "G11": ("if (!search(b2, &r2, &u2, &sig2, &c2, &d2, &soft2) && !soft2) continue;\n      if (soft2) ++n_soft;\n      cands.push_back",
            "if (!search(b2, &r2, &u2, &sig2, &c2, &d2, &soft2)) continue;\n      if (soft2) ++n_soft;\n      cands.push_back",
            "a route that cannot be graded is not expanded"),
    "G12": ("int n_soft = first_soft ? 1 : 0;", "int n_soft = 0;", "the first miss is not counted"),
    "G13": ("  if (outv.empty()) {  // only a graded search", "  if (false) {  // only a graded search",
            "an empty list is handed back as it is"),
    "G14": ("legs[i].min_len = (i == 0 || i + 2 == nv) ? Ls : min_leg;", "legs[i].min_len = 0.0;",
            "a vertical leg may be as short as it likes"),
    "G15": ("const double need = spec.slope_min > 0 ? spec.slope_min : 0.02;", "const double need = 0.02;",
            "the spec's own fall is not read"),
    "G16": ("      if (h == 4) {  // the graph has no such leg; a route that climbs is not graded\n            *soft = true;",
            "      if (false) {  // the graph has no such leg; a route that climbs is not graded\n            *soft = true;",
            "the safety net for a climbing leg is gone (unreachable behind the graph's pruning)"),
    "G17": ("const double hi = std::min(F[i].hi, (*z)[i + 1] + dmax(i));", "const double hi = F[i].hi;",
            "the back pass forgets the steepest fall"),
    "G18": ("    const double lo = std::max(F[i].lo, (*z)[i + 1] + dmin(i));", "    const double lo = F[i].lo;",
            "the back pass forgets the least fall"),
}


def build_and_run():
    env = dict(os.environ)
    r = subprocess.run(["cmd", "/c", BAT, "-r", "xml", "[pnwaste],[p1d]"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    out = r.stdout
    if "<Catch2TestRun" not in out:
        return None, (r.stdout + r.stderr)[-800:]
    red = []
    # a TestCase element holds nested sections whose own OverallResult comes first; the case's is the last before </TestCase>
    for blk in re.findall(r'<TestCase .*?</TestCase>', out, re.S):
        res = re.findall(r'<OverallResult success="(true|false)"', blk)
        if res and res[-1] == "false":
            name = re.search(r'<TestCase name="([^"]*)"', blk).group(1)
            red.append(name[:48])
    return red, ""


def main():
    args = sys.argv[1:]
    dirty = "--dirty" in args
    names = [a for a in args if a != "--dirty"] or list(MUT)
    with open(SRC, "rb") as f:
        orig = f.read().decode("utf-8")
    head = subprocess.run(["git", "show", "HEAD:kernel/src/pipenet.cpp"], cwd=REPO, capture_output=True).stdout.decode("utf-8")
    crlf = "\r\n" in orig
    if not dirty and orig.replace("\r\n", "\n") != head.replace("\r\n", "\n"):
        sys.exit("kernel/src/pipenet.cpp differs from HEAD: run this on a clean tree at the commit to measure")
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
            print("%-4s %-6s %d red %s | %s" % (n, "RED" if red else "GREEN", len(red), "; ".join(red), why), flush=True)
    finally:
        with open(SRC, "wb") as f:
            f.write(orig.encode("utf-8"))
        red, err = build_and_run()
        print("restored; the original source builds and the tests are %s"
              % ("RED " + "; ".join(red) if red else "green" if red is not None else "NOT RUN " + err))


if __name__ == "__main__":
    main()
