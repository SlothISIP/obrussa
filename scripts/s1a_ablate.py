"""The mutation table of S-1a (docs/orders/s1a-ship-order.md): what the [occwin] tests guard.
  python scripts/s1a_ablate.py [--dirty] [name ...]      (no names: every mutant; --dirty is a prototype run before the commit)
Each mutant is one text change in kernel/src (occupancy.cpp, solver.cpp, session.cpp or clip_bound.cpp). For each: write the changed
source, rebuild with build\\_test_kernel.bat, run [occwin] and [wrapdefer], print which cases went red. Every source is
written back byte for byte at the end (also on an error or Ctrl-C), and the build is repeated, so the tree ends as it began.
Run it on a clean tree at the commit being measured: it refuses a tree whose touched files differ from HEAD's."""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAT = os.path.join(REPO, "build", "_test_kernel.bat")
CASES = [("same-grid", "a window that is the whole grid"), ("edge", "paints the solids that cross"),
         ("min-cell", "never goes below the cell"), ("straight", "gives the whole-grid solve's path"),
         ("bubble-frees", "frees the cells round a port"), ("bubble-keeps", "port bubble leaves blocked"),
         ("detour", "line of sight cannot join"), ("long-leg", "window of a long leg"),
         ("pool", "CandidatePool with a window"), ("equip", "equipment index answers"),
         ("defer", "end bound of a target list")]  # a case is named by a piece of its title
OCC, SOL, SES = "kernel/src/occupancy.cpp", "kernel/src/solver.cpp", "kernel/src/session.cpp"
CLP = "kernel/src/clip_bound.cpp"

# name: (file, old text, new text, what it does). Newlines are LF here; the file's own line ends are applied below.
MUT = {
    "V1": (OCC, "  if (!window)\n    for (auto& kv : d.instances)\n      if (is_prefer_corridor(d, kv.second)) world.expand(instance_aabb(d, kv.second));",
           "  for (auto& kv : d.instances)\n    if (is_prefer_corridor(d, kv.second)) world.expand(instance_aabb(d, kv.second));",
           "a window widens over every prefer corridor, as the window-less grid does"),
    "V2": (OCC, "for (bool grew = !window; grew;) {", "for (bool grew = true; grew;) {",
           "a window grows over the connected obstacles"),
    "V3": (SOL, "      const Occupancy g = leg_grid(la, lb, margin_mm);", "      const Occupancy g = leg_grid(la, lb, thin);",
           "a searched leg gets the thin grid, not the margin"),
    "V4": (SOL, "    if (!los(leg_grid(la, lb, thin), la, lb)) {", "    if (true) {",
           "every leg is searched, line of sight is never asked"),
    "V5": (SOL, "  const double thin = 2.0 * pack.cell_mm_max;", "  const double thin = 1e6;",
           "the line-of-sight grid is the size of the world"),
    "V6": (OCC, "      if (!aabb_hits(grid, it.box, inf)) continue;\n      paint_inst(*it.inst, inf, 0);",
           "      if (!aabb_hits(grid, it.box, -1e9)) continue;\n      paint_inst(*it.inst, inf, 0);",
           "a window paints none of the solids"),
    "V7": (OCC, "      if (!it.corr || !it.corr->prefer) continue;\n      if (!aabb_hits(grid, it.box, 0.0)) continue;",
           "      continue;\n      if (!aabb_hits(grid, it.box, 0.0)) continue;",
           "a window paints no prefer cost"),
    "V8": (OCC, "  if (window && window->min_cell > cell) cell = window->min_cell;\n", "",
           "the cell floor is not applied"),
    "V9": (OCC, "  if (window && window->min_cell > cell) cell = window->min_cell;", "  if (window && window->min_cell > 0) cell = window->min_cell;",
           "the cell floor replaces the cell instead of raising it"),
    "V10": (SOL, "    if (!b.valid() || segment_aabb_dist(p, p, b) >= r + keep + 1e-6) continue;",
            "    if (!b.valid() || segment_aabb_dist(p, p, b) >= r - keep) continue;",
            "the port bubble ignores solids that could still block a cell"),
    "V11": (SES, "  if (via_window > 0) {  // only a windowed pool counts its grids", "  if (true) {  // only a windowed pool counts its grids",
            "a pool without a window reports window counts too"),
    "V12": (SOL, "    carve_port_bubble(&g, d, pA, Ls, spec.od_mm);\n    carve_port_bubble(&g, d, pB, Ls, spec.od_mm);\n    ++W.n_win;",
            "    ++W.n_win;", "a leg grid carves no port bubble"),
    "V13": (SES, "                                     ? solve_via_waypoints_windowed(doc, pack, occ_ix, SP, PA, PB, pts, via_window,\n                                                                    lanes > 0, nullptr, &ws)",
            "                                     ? solve_via_waypoints_windowed(doc, pack, occ_ix, SP, PA, PB, pts, 40.0,\n                                                                    lanes > 0, nullptr, &ws)",
            "the pool's window margin is 40 mm, not the payload's"),
    "V14": (SES, "    occ_ix.min_cell = via_cell > 0 ? via_cell : pack.cell_mm_max;", "    occ_ix.min_cell = 0;",
            "the pool's windows use the spec's own cell"),
    "V15": (SOL, "  const double reach = r + 1e-6;", "  const double reach = 0.5 * r;",
            "the equipment index looks only half as far as the test does"),
    "V16": (SOL, "  std::sort(out->begin(), out->end());\n}", "}",
            "the equipment index hands back its candidates in tree order, not in the document's order"),
    "V17": (SOL, "    if (is_prefer_corridor(d, kv.second)) continue;\n    Aabb box = instance_aabb(d, kv.second);\n    if (!box.valid()) continue;\n    ix.items.push_back({&kv.second, box});",
            "    Aabb box = instance_aabb(d, kv.second);\n    if (!box.valid()) continue;\n    ix.items.push_back({&kv.second, box});",
            "the equipment index holds the prefer corridors too"),
    "V18": (SOL, "    box.expand(b);\n    centres.expand((b.mn + b.mx) * 0.5);", "    if (i == lo) box.expand(b);\n    centres.expand((b.mn + b.mx) * 0.5);",
            "a tree node's box covers only its first solid"),
    "V19": (CLP, "  if (!(best.lb <= budget)) {", "  if (false) {",
            "the wrap of a target that waited is never asked, even when no target is within the budget"),
    "V20": (CLP, "    best = EndBound();\n    for (int i = 0; i < static_cast<int>(targets.size()); ++i) {\n      EndBound& one",
            "    for (int i = 0; i < static_cast<int>(targets.size()); ++i) {\n      EndBound& one",
            "the nearest target is not looked for again once the waiting wraps are asked"),
    "V21": (CLP, "      if (one.lb > budget) waits[static_cast<size_t>(i)] = 1;", "      if (one.lb < budget) waits[static_cast<size_t>(i)] = 1;",
            "the targets within the budget are the ones that wait"),
    "V22": (CLP, "        if (each) (*each)[base_each + static_cast<size_t>(i)] = one.lb;\n", "",
            "a waiting target's entry of `each` keeps its bound before the wrap (past the budget either way)"),
}


def build_and_run():
    r = subprocess.run(["cmd", "/c", BAT, "-r", "xml", "[occwin],[wrapdefer]"], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = r.stdout
    if "<Catch2TestRun" not in out:
        return None, (r.stdout + r.stderr)[-800:]
    red = []
    for blk in re.findall(r'<TestCase .*?</TestCase>', out, re.S):
        res = re.findall(r'<OverallResult success="(true|false)"', blk)
        if res and res[-1] == "false":
            name = re.match(r'<TestCase name="([^"]*)"', blk).group(1)
            red.append(next((tag for tag, frag in CASES if frag in name), name))
    return red, ""


def main():
    args = sys.argv[1:]
    dirty = "--dirty" in args  # a prototype run before the commit: the tree is not at HEAD, and the table is not official
    names = [a for a in args if a != "--dirty"] or list(MUT)
    files = sorted({MUT[n][0] for n in names})
    orig = {}
    for rel in files:
        with open(os.path.join(REPO, rel), "rb") as f:
            orig[rel] = f.read().decode("utf-8")
        head = subprocess.run(["git", "show", "HEAD:" + rel], cwd=REPO, capture_output=True).stdout.decode("utf-8")
        if not dirty and orig[rel].replace("\r\n", "\n") != head.replace("\r\n", "\n"):
            sys.exit("%s differs from HEAD: run this on a clean tree at the commit to measure" % rel)
    try:
        for n in names:
            rel, old, new, why = MUT[n]
            src = orig[rel]
            if "\r\n" in src:
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            if src.count(old) != 1:
                print("%-4s ANCHOR %d times: not run" % (n, src.count(old)), flush=True)
                continue
            with open(os.path.join(REPO, rel), "wb") as f:  # writing now sets the time, so ninja rebuilds
                f.write(src.replace(old, new).encode("utf-8"))
            red, err = build_and_run()
            with open(os.path.join(REPO, rel), "wb") as f:
                f.write(src.encode("utf-8"))
            if red is None:
                print("%-4s BUILD OR RUN FAILED %s" % (n, err), flush=True)
                continue
            print("%-4s %-6s %-26s %s" % (n, "RED" if red else "GREEN", ",".join(red) or "-", why), flush=True)
    finally:
        for rel, src in orig.items():
            with open(os.path.join(REPO, rel), "wb") as f:
                f.write(src.encode("utf-8"))
        red, err = build_and_run()
        print("restored; the original sources build and [occwin],[wrapdefer] is %s" % (
            "RED " + ",".join(red) if red else "green" if red is not None else "NOT RUN " + err))


if __name__ == "__main__":
    main()
