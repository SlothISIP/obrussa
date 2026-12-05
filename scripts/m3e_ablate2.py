"""The mutation table of the second learning attempt of M-3e (docs/orders/m3e-potential-order.md section 5.5): what tests/test_m3e_pot2.py guards.
  python scripts/m3e_ablate2.py [name ...]        (no names: every mutant)
Same runner as scripts/m3e_ablate.py (scripts/m3c_ablate.py): one text change in one source file of a temporary copy, the test file that guards
that source run against the copy, the red test names printed. The copy also holds rl/data/m3e/feature-scale.json (the scale probe reads it).
A mutant no test catches stays green and is listed; the order says which ones are documented."""
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3c_ablate as A  # noqa: E402

POT, POT2, TR2 = "scripts/m3e_pot.py", "scripts/m3e_pot2.py", "scripts/m3e_train2.py"
TESTS = {POT: ["test_m3e_pot2.py"], POT2: ["test_m3e_pot2.py"], TR2: ["test_m3e_pot2.py"]}

# name: (file, old text, new text, what it does)
MUT = {
    # --- the three extra features
    "X1": (POT2, "f2 = sum(1.0 / n_live[inst.run_of[u]] ** 2 for u in inst.conf[c] & live)", "f2 = sum(1.0 / n_live[inst.run_of[u]] for u in inst.conf[c] & live)", "frag2 is frag"),
    "X2": (POT2, "f2 = sum(1.0 / n_live[inst.run_of[u]] ** 2 for u in", "f2 = sum(1.0 / (n_live[inst.run_of[u]] + 1) ** 2 for u in", "frag2 counts one live candidate more"),
    "X3": (POT2, "ex = inst.length[c] - best[inst.run_of[c]]", "ex = inst.length[c]", "exlen is the length"),
    "X4": (POT2, "best = {r: min(inst.length[x] for x in inst.by_run[r])", "best = {r: max(inst.length[x] for x in inst.by_run[r])", "exlen is measured from the longest candidate"),
    "X5": (POT2, "fb += terms[c] / cap", "fb += terms[c]", "fillb is not divided by the capacity"),
    "X6": (POT2, "                if j in live:\n", "                if True:\n", "fillb counts the outside candidates that are not live"),
    "X7": (POT2, "                    if not closed:\n", "                    if closed:\n", "fillb counts the closed rows"),
    "X8": (POT2, "                    _, terms, cap, closed = rows[j][ri]\n                    if not closed:\n                        fb += terms[c] / cap", "                    _, terms, cap, closed = rows[j][ri]\n                    if not closed:\n                        fb += terms[c] / cap\n                        break",
           "fillb counts one row per outside candidate"),
    "X9": (POT2, "if (0 in need or 2 in need) else (set(), {})", "if (0 in need) else (set(), {})", "fillb without frag2 sees no live candidates"),
    "X10": (POT2, "if (0 in need or 2 in need) else (set(), {})", "if True else (set(), {})", "the live set is always computed"),
    "X11": (POT2, "    best = {}\n    if 1 in need:", "    best = {}\n    if True:", "exlen is always computed"),
    "X12": (POT2, "        if 2 in need:\n            for (j, ri)", "        if True:\n            for (j, ri)", "fillb is always computed"),
    # --- the eight-weight sub-model
    "M1": (POT2, "if w[N_BASE + i] != 0)", "if w[N_BASE + i] > 0)", "a negative extra weight is not computed"),
    "M2": (POT2, "            if not need:\n                return", "            if False:\n                return", "the extras are computed although every extra weight is 0"),
    "M3": (POT2, "return {c: ft[c] + ex[c] for c in cand_}", "return {c: ex[c] + ft[c] for c in cand_}", "the extras come first"),
    "M4": (POT2, "        finally:\n            P.features = base", "        finally:\n            pass", "the feature hook of the library stays replaced"),
    "M5": (POT2, "if w is None or len(w) != len(NAMES):", "if w is None:", "five or nine weights are accepted"),
    "M6": (POT2, "return P.run_one(root, cell, w, scale, seed, T, make=make_sub)", "return P.run_one(root, cell, w, scale, seed, T)", "the run builds the five-feature sub-model"),
    "M7": (POT, "sub = None if w is None else (make or make_sub)(w, scale)", "sub = None if w is None else make_sub(w, scale)", "the library ignores the factory it is given"),
    "M8": (POT2, "need = tuple(i for i in range(len(EXTRA)) if w[N_BASE + i] != 0)\n    inner = P.make_sub(w, scale)", "need = tuple(i for i in range(len(EXTRA)) if w[N_BASE + i] != 0)\n    inner = P.make_sub(w[:N_BASE] + [0.0] * len(EXTRA), scale)",
           "the inner sub-model drops the extra weights"),
    # --- the scale probe
    "S1": (POT2, "rms = [math.sqrt(s / count) for s in sums]", "rms = [s / count for s in sums]", "the scale is a mean square"),
    "S2": (POT2, "return rms, [frag / r if r > 0 else 1.0 for r in rms]", "return rms, [r / frag if r > 0 else 1.0 for r in rms]", "rel is the inverse ratio"),
    "S3": (POT2, 'frag = rms[names.index("frag")]', 'frag = rms[names.index("live")]', "rel is relative to live"),
    "S4": (POT2, "        if n[0] in SCALE_CALLS:", "        if n[0] > 0:", "every call is summed"),
    "S5": (POT2, "        if n[0] >= max(SCALE_CALLS):", "        if n[0] > max(SCALE_CALLS):", "the probe runs one call too long"),
    "S6": (POT2, 'final = list(old["rel"]) + four[N_BASE:]', "final = four", "the first five entries are re-measured"),
    "S7": (POT2, 'four = [float("%.4g" % x) for x in rel]', 'four = [float("%.3g" % x) for x in rel]', "three significant digits"),
    "S8": (POT2, "        if (root, cell) not in spent:", "        if False:", "a cell that is not a design cell is probed"),
    "S9": (POT2, 'if os.path.exists(out):\n        sys.exit("exists: %s" % out)\n    import m3d_run as R', "import m3d_run as R", "an existing scale file is overwritten"),
    "S10": (POT2, "SCALE_CALLS = (5, 20, 50, 100)", "SCALE_CALLS = (5, 20, 50, 80)", "another set of calls"),
    "S11": (POT2, "                    acc[i] += v * v", "                    acc[i] += v", "the sum is not of squares"),
    "S12": (POT2, "            n[1] += len(cand)", "            n[1] += 1", "the candidate count is the number of calls"),
    "S13": (POT2, "            cand = [c for r in sorted(free) for c in inst_.by_run[r] if inst_.conf[c].isdisjoint(fset)]", "            cand = [c for r in sorted(free) for c in inst_.by_run[r]]",
            "the probe counts candidates the sub-solve never sees"),
    "S14": (POT2, "            fixed = [c for c in cur if inst_.run_of[c] not in free]", "            fixed = list(cur)", "the probe fixes the picks of the neighbourhood"),
    # --- the search
    "T1": (TR2, "T = 40.0\n", "T = 30.0\n", "30 CPU seconds"),
    "T2": (TR2, "SD = 0.35\n", "SD = 0.5\n", "a wider sample"),
    "T3": (TR2, "BOUND = 0.7\n", "BOUND = 1.0\n", "a wider box for the fitted step"),
    "T4": (TR2, "SIG = 1.0\n", "SIG = 0.5\n", "half a standard error moves a coordinate"),
    "T5": (TR2, "MIN_GAIN = 0.3\n", "MIN_GAIN = 0.2\n", "a smaller line"),
    "T6": (TR2, "N_SAMPLES = 40\n", "N_SAMPLES = 30\n", "30 points"),
    "T7": (TR2, "CONFIRM_SEEDS = (4, 5, 6)", "CONFIRM_SEEDS = (3, 4, 5)", "the confirmation reuses a training seed"),
    "T8": (TR2, "RNG_SEED = 20261027", "RNG_SEED = 20261028", "another sample"),
    "T9": (TR2, "z[i] = 1.0 if i == FRAG else max(-1.0, min(1.0, round(rnd.gauss(0.0, sd), 4)))", "z[i] = 1.0 if i == FRAG else round(rnd.gauss(0.0, sd), 4)", "the sample is not clipped"),
    "T10": (TR2, "if z not in pts and z != start_point():", "if z not in pts:", "the start can be a sample point"),
    "T11": (TR2, "if z not in pts and z != start_point():", "if z != start_point():", "a point can be drawn twice"),
    "T12": (TR2, "dof = max(1, len(y) - X.shape[1])", "dof = max(1, len(y) - X.shape[1] + 1)", "one degree of freedom too many"),
    "T13": (TR2, "+ [float(b)] for z, b in zip(zs, batch)])", "+ [0.0] for z, b in zip(zs, batch)])", "no batch column"),
    "T14": (TR2, '"batch": float(beta[-1])', '"batch": float(beta[0])', "the batch offset is the intercept"),
    "T15": (TR2, "s2 = float(res @ res) / dof", "s2 = float(res @ res) / len(y)", "the residual variance divides by n"),
    "T16": (TR2, "if abs(g) <= max(sig * se, MIN_SLOPE):", "if abs(g) < max(sig * se, MIN_SLOPE):", "exactly one standard error moves"),
    "T17": (TR2, "d = -g / (2.0 * h) if h < 0 else (bound if g > 0 else -bound)", "d = -g / (2.0 * h) if h < 0 else (-bound if g > 0 else bound)", "a convex coordinate goes to the wrong edge"),
    "T18": (TR2, "d = -g / (2.0 * h) if h < 0 else", "d = g / (2.0 * h) if h < 0 else", "the sign of the vertex"),
    "T19": (TR2, "z[i] = round(max(-bound, min(bound, d)), 4) + 0.0", "z[i] = round(d, 4) + 0.0", "the step is not clipped"),
    "T20": (TR2, "return tuple(round(a + 0.5 * (b - a), 4) + 0.0 for a, b in zip(z0, z))", "return tuple(round(a + 0.25 * (b - a), 4) + 0.0 for a, b in zip(z0, z))", "a quarter of the way"),
    "T21": (TR2, "    return tuple(list(z5) + [0.0] * (DIM - len(z5)))", "    return tuple(list(z5) + [1.0] * (DIM - len(z5)))", "the first search is widened with ones"),
    "T22": (TR2, "        if tuple(d[\"seeds\"]) == SEEDS:", "        if True:", "the first search's confirmation points are fit points"),
    "T23": (TR2, "        batch.append(1)\n", "        batch.append(0)\n", "the first search shares the intercept of the new batch"),
    "T24": (TR2, "key = (None if z is None else tuple(z), tuple(seeds))\n        if key not in ev:", "key = (None if z is None else tuple(z), ())\n        if key not in ev:", "the cache ignores the seeds"),
    "T25": (TR2, "go = bool(accepted and conf[\"final\"] - conf[\"start\"] >= MIN_GAIN)", "go = bool(accepted or conf[\"final\"] - conf[\"start\"] >= MIN_GAIN)", "an accepted step goes to the screen without the confirmation"),
    "T26": (TR2, "go = bool(accepted and conf[\"final\"] - conf[\"start\"] >= MIN_GAIN)", "go = bool(accepted and conf[\"final\"] - conf[\"B2\"] >= MIN_GAIN)", "the confirmation compares with B2, not with the start"),
    "T27": (TR2, "if j_best >= j0 + MIN_GAIN:", "if j_best >= j0:", "any step is accepted"),
    "T28": (TR2, "j_best, z_best = max(scored)", "j_best, z_best = min(scored)", "the worse fitted step is taken"),
    "T29": (TR2, "    if os.path.exists(WEIGHTS):\n        sys.exit(\"exists: %s\" % WEIGHTS)\n", "", "an existing weights file is overwritten"),
    "T30": (TR2, 'if list(fs["names"]) != list(P2.NAMES) or fs["rel"][FRAG] != 1.0:', "if False:", "any scale file is accepted"),
    "T31": (TR2, "return [x * r for x, r in zip(z, rel)]", "return [x / r for x, r in zip(z, rel)]", "the raw weights are z divided by rel"),
    "T32": (TR2, "v = [P.routed_at(r[\"curve\"], T) for r in runs if r[\"curve\"] and r[\"curve\"][-1][0] >= T]", "v = [P.routed_at(r[\"curve\"], T) for r in runs if r[\"curve\"]]",
            "a run that stopped before T counts"),
    "T33": (TR2, "jobs = [(root, cell, None if z is None else raw(z, rel), SCALE, seed, T) for (root, cell) in cells for seed in seeds]", "jobs = [(root, cell, None if z is None else raw(z, rel), SCALE, seed, T) for seed in seeds for (root, cell) in cells]",
            "seed by seed, cell by cell"),
    # T34 stays green by design: propose() already returns frag 1 and the others within [-0.7, 0.7] rounded to four places, so norm() is the identity on it
    "T34": (TR2, "zfull = T1.norm(propose(fit))", "zfull = propose(fit)", "the fitted step is not normalised"),
}


def build_tree(tmp):
    rl, sc = ORIG_BUILD(tmp)
    os.makedirs(os.path.join(tmp, "rl", "data", "m3e"), exist_ok=True)
    for name in ("feature-scale.json", "feature-scale2.json"):
        shutil.copy2(os.path.join(REPO, "rl", "data", "m3e", name), os.path.join(tmp, "rl", "data", "m3e", name))
    return rl, sc


ORIG_BUILD = A.build_tree

if __name__ == "__main__":
    A.MUT = MUT
    A.TESTS = TESTS
    A.build_tree = build_tree
    A.TIMEOUT_S = 1800
    sys.exit(A.main())
