"""The mutation table of scripts/n3_geo.py (docs/orders/n3-geo-order.md): each mutant is one textual change; the test file
tests/test_n3_geo.py runs against the mutated copy (N3_SCRIPTS) and a mutant is caught when it fails. Standard library.
  python scripts/n3_mutants.py [--jobs 6] [--only G01,G02]
Prints one line per mutant and a JSON summary; exits 1 when a mutant that is not marked equivalent survives."""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "n3_geo.py")
TEST = os.path.join(REPO, "tests", "test_n3_geo.py")

BOX = "m = r + PAD_MM + (0.0 if g is None else g[3] * (1.0 - math.cos(0.5 * g[4])))"
GAP = "    d = seg_dist(p1, q1, p2, q2) - s1[:, None] - s2[None, :] - x.r - e.r"
FAIL = "    if ((dz > eps + M_MM) & (plan <= reach + eps - M_MM)).any():"
DZ = "        dz = self.layer[c] * (self.od[self.run_of[c]] + self.gap_mm)"
PASS = '        if g >= thr + M_MM and w == "none":'
RET = "    return q_prior(k, c, e) if v is None else v"
NEAR = "        near = ((gap < hi) | wat) & (run != c.run_of[x])"
GATE = '"pass": s >= G_N4_MIN and lo > 0}'

# (id, what it breaks, old text, new text, equivalent?)
MUTANTS = [
    # the kernel's geometry
    ("G01", "a segment shorter than sqrt(kEpsGeom) is a segment", "    pa, pe = a <= EPS_GEOM, e <= EPS_GEOM",
     "    pa, pe = a <= 0.0, e <= 0.0", False),
    ("G02", "the segment distance divides by a zero denominator (the outer where gives 0 there, errstate is quiet)",
     "np.where(den != 0, den, 1.0)", "den", True),
    ("G03", "the segment distance lets t past 1", "        lo, hi = t < 0, t > 1", "        lo, hi = t < 0, t > 2", False),
    ("G04", "t < 0 clamps s with the wrong sign", "s = np.where(lo, np.clip(-c / sa, 0.0, 1.0), np.where(hi,",
     "s = np.where(lo, np.clip(c / sa, 0.0, 1.0), np.where(hi,", False),
    ("G05", "a segment against a point clamps with the wrong sign",
     "        s = np.where(pa, 0.0, np.where(pe, np.clip(-c / sa, 0.0, 1.0), s))",
     "        s = np.where(pa, 0.0, np.where(pe, np.clip(c / sa, 0.0, 1.0), s))", False),
    ("G06", "a point against a segment clamps with the wrong sign", "np.where(pe, 0.0, np.clip(f / se, 0.0, 1.0))",
     "np.where(pe, 0.0, np.clip(-f / se, 0.0, 1.0))", False),
    ("G07", "an arc of two radii is an arc", " or abs(lu - lw) > 1e-6 * max(1.0, lu):", ":", False),
    ("G08", "an arc's angle by asin (wrong past 90 degrees)", "math.atan2(lc, u[0] * w[0] + u[1] * w[1] + u[2] * w[2])",
     "math.asin(min(1.0, lc / (lu * lw)))", False),
    ("G09", "an arc's pieces bound twice the sagitta", "half = math.acos(min(1.0, max(-1.0, 1.0 - SAG_MM / rho)))",
     "half = math.acos(min(1.0, max(-1.0, 1.0 - 2 * SAG_MM / rho)))", False),
    ("G10", "an arc's piece count rounds down", "k = max(1, int(math.ceil(th / (2.0 * half))))",
     "k = max(1, int(th / (2.0 * half)))", False),
    ("G11", "an arc's pieces carry no sagitta", "    return pts[:-1], pts[1:], SAG_MM", "    return pts[:-1], pts[1:], 0.0",
     False),
    ("G12", "the rotation drops its (1 - cos) n (n . u) term (n is perpendicular to u)",
     " + ((1.0 - co) * float(n_ @ u_))[:, None] * n_", "", True),
    ("G13", "a segment box forgets an arc's sagitta", BOX, "m = r + PAD_MM", False),
    ("G14", "a segment box forgets the radius", BOX, "m = PAD_MM + (0.0 if g is None else g[3] * (1.0 - math.cos(0.5 * g[4])))",
     False),
    ("G15", "a segment's z is its first end's", "            z.append(0.5 * (a[2] + b[2]))", "            z.append(a[2])", False),
    ("G16", "min_gap takes a cap of 0 or less",
     '    if not hi > 0:\n        raise ValueError("min_gap needs hi > 0: %r" % hi)\n', "", False),
    ("G17", "min_gap skips no path by its box (speed only)",
     "    if float(box_gap(x.blo, x.bhi, e.blo, e.bhi)) >= hi:\n        return hi\n", "", True),
    ("G18", "min_gap skips the segments whose boxes are within 5 mm of the cap", "    ii, jj = np.nonzero(bg < hi)",
     "    ii, jj = np.nonzero(bg < hi - 5.0)", False),
    ("G19", "the capsule gap forgets the pieces' sagitta", GAP, "    d = seg_dist(p1, q1, p2, q2) - x.r - e.r", False),
    ("G20", "the capsule gap forgets a radius", GAP, "    d = seg_dist(p1, q1, p2, q2) - s1[:, None] - s2[None, :] - x.r",
     False),
    ("G21", "min_gap is not capped", "    return min(hi, float(d.min()))", "    return float(d.min())", False),
    # the waste-over-potable rule
    ("W01", "the waste rule reads the second path as the waste one either way", "(e.z[None, :] - x.z[:, None])",
     "(x.z[:, None] - e.z[None, :])", False),
    ("W02", "the waste rule's band starts at eps + M", "    maybe = dz > eps - M_MM", "    maybe = dz > eps + M_MM", False),
    ("W03", "the plan gap is the gap in space",
     "    d = seg_dist(p1 * FLAT, q1 * FLAT, p2 * FLAT, q2 * FLAT) - s1[:, None] - s2[None, :] - x.r - e.r", GAP, False),
    ("W04", "a segment pair's plan gap is its largest piece gap", "np.minimum.at(plan,", "np.maximum.at(plan,", False),
    ("W05", "the waste rule fails on either condition", FAIL,
     "    if ((dz > eps + M_MM) | (plan <= reach + eps - M_MM)).any():", False),
    ("W06", "the waste rule fails inside the band of its reach", FAIL,
     "    if ((dz > eps + M_MM) & (plan <= reach + eps + M_MM)).any():", False),
    ("W07", "the waste rule's edge ends M inside its reach",
     '    return "edge" if (maybe & (plan <= reach + eps + M_MM)).any() else "none"',
     '    return "edge" if (maybe & (plan <= reach + eps - M_MM)).any() else "none"', False),
    ("W08", "the waste rule fails inside the band of the heights", "(dz > eps + M_MM) & (plan", "(dz > eps) & (plan", False),
    # the cell's rules and the verdict
    ("R01", "Meta takes a scene of fewer runs", '        if not len(side) == len(pairs) == len(scene["cables"]):',
     "        if False:", False),
    ("R02", "Meta takes a sidecar of another tag", '            if (sd["tag"] != cb["tag"] or sd["spec_id"]',
     '            if (sd["spec_id"]', False),
    ("R03", "Meta takes a sidecar of another spec", 'sd["spec_id"] != pr["spec"] or (sd["a"]', '(sd["a"]', False),
    ("R04", "Meta takes other ports", ' or (sd["a"], sd["b"]) != (pr["a"], pr["b"])', "", False),
    ("R05", "Meta takes another od", '                    or abs(sp["od_mm"] - pspec[pr["spec"]]["od"]) > 1e-9\n', "",
     False),
    ("R06", "Meta takes a cable for a pipe", '                    or (pr.get("kind") == "pipe") != (sp["solver"] == "pipe")):',
     "                    ):", False),
    ("R07", "Meta takes a pack whose clearance depends on the order",
     "                if self.clearance(a, b) != self.clearance(b, a):", "                if False:", False),
    ("R08", "Meta knows no redundancy group", '            self.group.append(tag_group.get(cb["tag"]))',
     "            self.group.append(None)", False),
    ("R09", "Meta's lane gap is 10 mm whatever the pool's", '        self.gap_mm = float(cell.union["pipe_lane_gap_mm"])',
     "        self.gap_mm = 10.0", False),
    ("R10", "a pair the pack does not name has a clearance", "float(self.seg.get(a, {}).get(b, 0))",
     "float(self.seg.get(a, {}).get(b, 50))", False),
    ("R11", "a P path moves its first vertex", '            if i > 0:\n                t["a"][2] += dz',
     '            if i >= 0:\n                t["a"][2] += dz', False),
    ("R12", "a P path moves its last vertex", "            if i < n - 1:", "            if i < n:", False),
    ("R13", "a P path moves the other way", DZ, "        dz = -self.layer[c] * (self.od[self.run_of[c]] + self.gap_mm)",
     False),
    ("R14", "a P path moves by the gap only", DZ, "        dz = self.layer[c] * self.gap_mm", False),
    ("R15", "moving a path moves the parent's", '            t["a"], t["b"] = list(s["a"]), list(s["b"])\n', "", False),
    ("R16", "a parent path with an arc is moved", '        if any(s["kind"] == "arc" for s in psegs):\n            return None\n',
     "", False),
    ("R17", "the verdict reads a pair of one redundancy group",
     "        if self.group[rc] is not None and self.group[rc] == self.group[re]:\n            return None\n", "", False),
    ("R18", "the threshold forgets eps", "thr = need - self.eps", "thr = need", False),
    ("R19", "the gap is capped at the threshold", "        g = min_gap(x, y, thr + M_MM)", "        g = min_gap(x, y, thr)",
     False),
    ("R20", "the verdict fails inside the band", '        if g < thr - M_MM or w == "fails":',
     '        if g < thr or w == "fails":', False),
    ("R21", "the verdict passes inside the band", PASS, '        if g >= thr and w == "none":', False),
    ("R22", "the verdict passes inside the band of the waste rule", PASS, '        if g >= thr + M_MM and w != "fails":', False),
    ("R23", "the verdict has no waste rule", 'if {s1, s2} == {WASTE, POTABLE} else "none"', 'if False else "none"', False),
    ("R24", "the verdict takes the potable pipe for the waste one", "waste_rule(x, y, s1 == WASTE, need, self.eps)",
     "waste_rule(x, y, s1 != WASTE, need, self.eps)", False),
    # what a generator knows
    ("K01", "the cache keeps a pair twice", "        key = (kc, ke) if kc <= ke else (ke, kc)", "        key = (kc, ke)", False),
    ("K02", "the verdict is judged in the asker's order (judge is symmetric up to rounding)",
     "self.meta.judge(c, x, e, y) if kc <= ke else self.meta.judge(e, y, c, x)", "self.meta.judge(c, x, e, y)", True),
    ("K03", "a path the asker does not know is not counted", '            self.asked["none"] += 1\n', "", False),
    ("K04", "an answer is not counted", "        self.asked[vname(v)] += 1\n", "", False),
    ("K05", "a path the asker does not know fails", '            self.asked["none"] += 1\n            return None',
     '            self.asked["none"] += 1\n            return 1.0', False),
    ("K06", "an unmade candidate's path can be read",
     '        if c not in self.made:\n            raise KeyError("the path of an unmade candidate: %d" % c)\n', "", False),
    ("K07", "every unmade child is predicted from its parent", "        elif self.K[c] == A.P and self.P[c] is not None:",
     "        elif self.P[c] is not None:", False),
    ("K08", "a made candidate is not known by its own path", '        if c in self.made:\n            key = ("m", c)',
     '        if False:\n            key = ("m", c)', False),
    ("K09", "an unmade P candidate's path is read from the pool",
     'segs = self.segs(c) if key[0] == "m" else self.meta.moved(c, self.segs(self.P[c]))',
     'segs = self.segs(c) if key[0] == "m" else self._cell.union["cands"][c]["segs"]', False),
    ("K10", "a path's radius is its od", "Shape(segs, 0.5 * self.meta.od[self.run_of[c]])",
     "Shape(segs, self.meta.od[self.run_of[c]])", False),
    ("K11", "the verdict switched off is read", '    v = k.geo.verdict(c, e) if getattr(k, "on", False) else None',
     "    v = k.geo.verdict(c, e)", False),
    ("K12", "the verdict is never read", RET, "    return q_prior(k, c, e)", False),
    ("K13", "an unknown verdict reads as fails", RET, "    return 1.0 if v is None else v", False),
    ("K14", "geometric does not put the prior back", "    finally:\n        G.q_of = old", "    finally:\n        pass", False),
    ("K15", "geometric swaps nothing", "    G.q_of = q_geo\n    try:", "    try:", False),
    ("K16", "the verdicts' names are swapped", '"fails" if v else "passes"', '"passes" if v else "fails"', False),
    ("K17", "run_gen counts no answers", '"asked": dict(sorted(k.geo.asked.items())),', '"asked": {},', False),
    # make, repeat, read, check
    ("C01", "a predicted path of another length is not off",
     "        if pred is None or len(pred) != len(segs):\n            n_off += 1\n",
     "        if pred is None or len(pred) != len(segs):\n", False),
    ("C02", "a path 0.5 mm off is not off", "        n_off += d > 1e-6", "        n_off += d > 1.0", False),
    ("C03", "moved_check forgets the largest difference", "        worst = max(worst, d)\n", "", False),
    ("C04", "the rules are not among the inputs", "    files.update(meta.files)\n", "", False),
    ("C05", "make stops at 4 b*", "    L = 8 * b", "    L = 4 * b", False),
    ("C06", "make checks the paths of the cables it made", 'out["gens"][g]["order"] if c.K[x] == A.P})',
     'out["gens"][g]["order"] if c.K[x] == A.Z})', False),
    ("C07", "read and repeat take inputs that changed", '    if mk["inputs"] != inputs(c, meta):', "    if False:", False),
    ("C08", "repeat calls every order the same", '"same": {g: got[g]["digest"] == mk["gens"][g]["digest"] for g in GENS},',
     '"same": {g: True for g in GENS},', False),
    ("C09", "repeat calls every order off N-2's",
     '"off_is_n2": {g: off[g]["digest"] == n2["gens"][BASE[g]]["digest"] for g in GENS},',
     '"off_is_n2": {g: True for g in GENS},', False),
    ("C10", "repeat takes N-2's make of another L", '    if n2["inputs"] != c.inputs() or n2["L"] != mk["L"]:',
     '    if n2["inputs"] != c.inputs():', False),
    ("C11", "repeat exits 0 whatever it finds",
     '    return 0 if all(out["same"].values()) and all(out["off_is_n2"].values()) else 1', "    return 0", False),
    ("C12", "repeat's orders with the verdict off are on", '    off = {g: run_gen(g, c, meta, mk["L"], on=False) for g in GENS}',
     '    off = {g: run_gen(g, c, meta, mk["L"]) for g in GENS}', False),
    ("C13", "read takes one candidate more than the budget", "            keep = c.base_ids + order[:b]",
     "            keep = c.base_ids + order[:b + 1]", False),
    ("C14", "a reading's uses count B", "Counter(c.K[x] for x in s if c.K[x]).items())}}", "Counter(c.K[x] for x in s).items())}}",
     False),
    ("C15", "a reading's costs are the first candidate's", '        gens[g] = {"at": at, "cost": G.costs(c, order, budgets, rows)}',
     '        gens[g] = {"at": at, "cost": G.costs(c, order[:1], budgets, rows)}', False),
    ("C16", "check reads a P candidate's path from the pool", "            pred = c.K[x] == A.P and c.P[x] is not None",
     "            pred = False", False),
    ("C17", "check puts a water pair beyond its clearance's box far", NEAR,
     "        near = (gap < hi) & (run != c.run_of[x])", False),
    ("C18", "check's near box is 2 M too tight",
     "hi_of = {(a, b): meta.clearance(a, b) - meta.eps + M_MM for a in sysn for b in sysn}",
     "hi_of = {(a, b): meta.clearance(a, b) - meta.eps - M_MM for a in sysn for b in sysn}", False),
    ("C19", "check judges candidates of one run", NEAR, "        near = ((gap < hi) | wat)", False),
    ("C20", "a far failing row is not wrong",
     '            conf[(NAME[c.K[e]], f, "passes")] += 1\n            if f:\n'
     "                wrong.append([x, e, NAME[c.K[e]], c.ufail.get((x, e)), 0.0])",
     '            conf[(NAME[c.K[e]], f, "passes")] += 1', False),
    ("C21", "a passing row judged failing is not wrong", "            if (f and v == 0.0) or (not f and v == 1.0):",
     "            if f and v == 0.0:", False),
    ("C22", "check counts the passing rows as the failing ones", "    fail_rows = sum(n for k, f, v, n in tab if f)",
     "    fail_rows = sum(n for k, f, v, n in tab if not f)", False),
    ("C23", "check's unknown failing rows count the passing ones",
     '"unknown_fail": sum(n for k, f, v, n in tab if f and v == "unknown"),',
     '"unknown_fail": sum(n for k, f, v, n in tab if v == "unknown"),', False),
    ("C24", "check's far pairs hold its own run", "        far = (~near) & (run != c.run_of[x])", "        far = ~near", False),
    # the gate
    ("T01", "the gate reads N-1's rules and N-2's generators only", "            best = [max(o, w) for o, w in zip(old, new)]",
     "            best = list(old)", False),
    ("T02", "the best before N-3 is N-1's rules'", "            old = [max(got(r, g, b) for g in A.RULES + G.GENS) for r in rows]",
     "            old = [max(got(r, g, b) for g in A.RULES) for r in rows]", False),
    ("T03", "the room under L3Z counts a cell above it as negative",
     "            room_z = [max(0, r[5] - x) for r, x in zip(rows, best)]",
     "            room_z = [(r[5] - x) for r, x in zip(rows, best)]", False),
    ("T04", "the room above L3Z is the whole room",
     '            room_p = [r[1]["all_known"] - max(x, r[5]) for r, x in zip(rows, best)]',
     '            room_p = [r[1]["all_known"] - x for r, x in zip(rows, best)]', False),
    ("T05", "the gates need more than 2 %", GATE, '"pass": s > G_N4_MIN and lo > 0}', False),
    ("T06", "the gates ignore their lower bound", GATE, '"pass": s >= G_N4_MIN}', False),
    ("T07", "the gates are read at 4 b*", '            if b == "2b*":', '            if b == "4b*":', False),
    ("T08", "the gate names the best of N-3's generators only",
     '                    sc["best_at_2b*"][r[0]] = [g for g in TEN if got(r, g, b) == x]',
     '                    sc["best_at_2b*"][r[0]] = [g for g in GENS if got(r, g, b) == x]', False),
    ("T09", "the P room before N-3 is the whole room before",
     '"room P before": sum(r[1]["all_known"] - max(o, r[5]) for r, o in zip(rows, old))}',
     '"room P before": sum(r[1]["all_known"] - o for r, o in zip(rows, old))}', False),
    ("T10", "G-geo needs fewer wrong verdicts than 0.1 %", "wr <= GEO_WRONG_MAX * fr", "wr < GEO_WRONG_MAX * fr", False),
    ("T11", "G-geo needs fewer unknown ones than 2 %", "uk <= GEO_UNKNOWN_MAX * fr", "uk < GEO_UNKNOWN_MAX * fr", False),
    ("T12", "G-geo ignores a path that is off", '\n                       and all(r[4]["moved"]["off"] == 0 for r in rows)}',
     "}", False),
    ("T13", "G-geo holds with no failing row", '"pass": fr > 0 and wr <=', '"pass": wr <=', False),
    ("T14", "G-geo allows 1 % wrong", "GEO_WRONG_MAX = 0.001", "GEO_WRONG_MAX = 0.01", False),
    ("T15", "G-geo allows 3 % unknown", "GEO_UNKNOWN_MAX = 0.02", "GEO_UNKNOWN_MAX = 0.03", False),
    ("T16", "the band is half a millimetre", "M_MM = 1.0", "M_MM = 0.5", False),
    ("T17", "the pieces' sagitta bound is 0.02 mm", "SAG_MM = 0.01", "SAG_MM = 0.02", False),
]


def run(m, src):
    mid, what, old, new, equiv = m
    n = src.count(old)
    if n != 1:
        return mid, what, equiv, "bad (%d matches)" % n, ""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "n3_geo.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src.replace(old, new))
        env = dict(os.environ, N3_SCRIPTS=tmp, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, TEST], env=env, capture_output=True, text=True, timeout=1800)
        tail = (r.stderr or "").strip().splitlines()
        last = tail[-1] if tail else ""
        return mid, what, equiv, "red" if r.returncode else "green", last


def main():
    a = sys.argv[1:]
    jobs, only = 6, None
    if "--jobs" in a:
        jobs = int(a[a.index("--jobs") + 1])
    if "--only" in a:
        only = set(a[a.index("--only") + 1].split(","))
    with open(SRC, encoding="utf-8") as f:
        src = f.read()
    ms = [m for m in MUTANTS if only is None or m[0] in only]
    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(lambda m: run(m, src), ms))
    bad = []
    for mid, what, equiv, verdict, last in rows:
        print("%s %-5s %s%s  [%s]" % (mid, verdict, what, " (equivalent)" if equiv else "", last), flush=True)
        if verdict != "red" and not equiv:
            bad.append(mid)
    out = {"mutants": len(rows), "red": sum(v == "red" for _, _, _, v, _ in rows),
           "green": [mid for mid, _, _, v, _ in rows if v == "green"],
           "bad": [mid for mid, _, _, v, _ in rows if v.startswith("bad")], "survived": bad}
    print(json.dumps(out, sort_keys=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
