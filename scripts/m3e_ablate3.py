"""The mutation table of the third learning attempt of M-3e (docs/orders/m3e-potential-order.md section 5.6): what tests/test_m3e_rank.py guards.
  python scripts/m3e_ablate3.py [name ...]        (no names: every mutant)
Same runner as scripts/m3e_ablate.py (scripts/m3c_ablate.py): one text change in one source file of a temporary copy, the test file that guards
that source run against the copy, the red test names printed. The copy also holds the scale files the trainers read.
A mutant no test catches stays green and is listed; the order says which ones are documented."""
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3c_ablate as A  # noqa: E402

RK = "scripts/m3e_rank.py"
TESTS = {RK: ["test_m3e_rank.py"]}

# name: (file, old text, new text, what it does)
MUT = {
    # --- the groups
    "G1": (RK, "        if len(non) < 2 or fin not in [c for c, _ in non]:", "        if len(non) < 1 or fin not in [c for c, _ in non]:", "a group with one other candidate counts"),
    "G2": (RK, "        if len(non) < 2 or fin not in [c for c, _ in non]:", "        if len(non) < 2:", "a run whose final pick is not among the candidates counts"),
    "G3": (RK, "        non = [(c, f) for c, f, ic in lst if not ic]", "        non = [(c, f) for c, f, ic in lst]", "the current pick is a candidate of its own group"),
    "G4": (RK, "[c for c, _ in non].index(fin)))", "0))", "the label is always the first candidate"),
    "G5": (RK, "groups.setdefault((snap, h, r), [])", "groups.setdefault((snap, r), [])", "the neighbourhoods of a state share a group"),
    "G6": (RK, "        fin = final.get(str(r))", "        fin = final.get(r)", "the final picks are looked up under the wrong key"),
    "G7": (RK, 'd["root"].replace("/", "_") + "/" + d["cell"])', 'd["cell"])', "cells of the same name in two roots are one cell"),
    "G8": (RK, '        if name.startswith("gen-") and name.endswith(".json"):\n            with', '        if name.endswith(".json"):\n            with', "any json file of the directory is a run"),
    # --- the model
    "M1": (RK, "    sd = np.where(sd < 1e-12, 1.0, sd)", "    sd = np.where(sd < 0, 1.0, sd)", "a feature that never varies divides by zero"),
    "M2": (RK, "        grad -= Z[y] - p @ Z", "        grad += Z[y] - p @ Z", "the gradient has the wrong sign"),
    "M3": (RK, "        tot -= np.log(p[y] + 1e-12)", "        tot += np.log(p[y] + 1e-12)", "the value rewards the wrong pick"),
    "M4": (RK, "grad / len(groups) + 2.0 * l2 * beta", "grad / len(groups)", "the penalty is not in the gradient"),
    "M5": (RK, "l2 * float(beta @ beta), grad", "float(beta @ beta), grad", "the penalty is not scaled"),
    "M6": (RK, "        p /= p.sum()\n        tot", "        tot", "the softmax is not normalised"),
    "M7": (RK, "int(np.argmax(((X - mu) / sd) @ beta)) == y", "int(np.argmin(((X - mu) / sd) @ beta)) == y", "the worst scored candidate is the pick"),
    "M8": (RK, "        tr = [g for g in groups if g[0] != cell]", "        tr = [g for g in groups]", "the held-out cell is in the fit"),
    "M9": (RK, "        te = [g for g in groups if g[0] == cell]", "        te = [g for g in groups if g[0] != cell]", "the test groups are those of the other cells"),
    "M10": (RK, "L2_PENALTY = 0.01", "L2_PENALTY = 0.1", "the registered penalty"),
    "M11": (RK, "def fit_logit(groups, l2=L2_PENALTY):", "def fit_logit(groups, l2=0.0):", "the fit has no default penalty"),
    # --- from a ranking to a potential
    "D1": (RK, '    z = [-b / s / r for b, s, r in zip(model["beta"], model["sd"], rel)]', '    z = [b / s / r for b, s, r in zip(model["beta"], model["sd"], rel)]', "a high score is a high potential"),
    "D2": (RK, '    z = [-b / s / r for b, s, r in zip(model["beta"], model["sd"], rel)]', '    z = [-b * s / r for b, s, r in zip(model["beta"], model["sd"], rel)]', "the weight per unit multiplies the standard deviation"),
    "D3": (RK, '    z = [-b / s / r for b, s, r in zip(model["beta"], model["sd"], rel)]', '    z = [-b / s * r for b, s, r in zip(model["beta"], model["sd"], rel)]', "the normalised unit multiplies where it should divide"),
    "D4": (RK, "    if not any(z):", "    if False:", "a model without a direction divides by zero downstream"),
    "D5": (RK, "[(1.0 - lam) * a + lam * b for a, b in zip(e, d)]", "[lam * a + (1.0 - lam) * b for a, b in zip(e, d)]", "lambda is the weight of frag"),
    "D6": (RK, "    e[T2.FRAG] = 1.0", "    e[0] = 1.0", "the first feature is the anchor of the mix"),
    "D7": (RK, "return {lam: T1.norm([(1.0 - lam) * a + lam * b for a, b in zip(e, d)]) for lam in lambdas}", "return {lam: tuple(round((1.0 - lam) * a + lam * b, 4) for a, b in zip(e, d)) for lam in lambdas}", "the mix is not normalised"),
    "D8": (RK, "LAMBDAS = (0.25, 0.5, 1.0)", "LAMBDAS = (0.25, 0.5, 0.75)", "the registered mixes"),
    # --- the run
    "R1": (RK, "    if os.path.exists(WEIGHTS):                                    # before hours of evaluations, not after them\n        sys.exit(\"exists: %s\" % WEIGHTS)\n", "", "an existing weights file is found after the evaluations"),
    "R2": (RK, '    if fit["names"] != list(P2.NAMES):', "    if False:", "a fit of other features is run"),
    "R3": (RK, "    accepted = best[\"J\"] >= j0 + T2.MIN_GAIN", "    accepted = best[\"J\"] >= j0", "any mix above the start is adopted"),
    "R4": (RK, "    best = max(cand, key=lambda c: c[\"J\"])", "    best = cand[0]", "the first mix is the best"),
    "R5": (RK, "    best = max(cand, key=lambda c: c[\"J\"])", "    best = min(cand, key=lambda c: c[\"J\"])", "the worst mix is the best"),
    "R6": (RK, 'go = bool(accepted and conf["final"] - conf["start"] >= T2.MIN_GAIN)', 'go = bool(accepted or conf["final"] - conf["start"] >= T2.MIN_GAIN)', "an adopted mix goes to the screen without the confirmation"),
    "R7": (RK, 'go = bool(accepted and conf["final"] - conf["start"] >= T2.MIN_GAIN)', 'go = bool(accepted and conf["final"] - conf["B2"] >= T2.MIN_GAIN)', "the confirmation compares with B2"),
    "R8": (RK, '"w": T2.raw(cur, rel)', '"w": list(cur)', "the raw weights are the normalised ones"),
    "R9": (RK, "        key = (None if z is None else tuple(z), tuple(seeds))\n        if key not in ev:", "        key = (None if z is None else tuple(z), ())\n        if key not in ev:", "the cache ignores the seeds"),
    "R10": (RK, '    for lam, z in mixes(fit["z_dir"]).items():', '    for lam, z in mixes(fit["z_dir"], (0.5,)).items():', "one mix only"),
    "R11": (RK, "    j0 = J(z0, tag=\"start\")\n    cand = []", "    cand = []", "the start is measured after the mixes (or not at all)"),
    "R12": (RK, "    if os.path.exists(out):\n        sys.exit(\"exists: %s\" % out)", "", "an existing fit file is overwritten"),
    "R13": (RK, 'T2.start_point()\n    j0', 'T2.sample_points()[0]\n    j0', "the start is a sampled point"),
    # --- the data
    "T1": (RK, "    if os.path.exists(path):\n        return path", "    if False:\n        return path", "a finished run is made again"),
    "T2": (RK, "    sub = P2.make_sub(list(B4_W), T2.SCALE)", "    sub = P2.make_sub([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], T2.SCALE)", "the trajectories are those of another potential"),
    "T3": (RK, "        if todo and cpu >= todo[0]:", "        if todo and cpu >= 1e9:", "no snapshot is taken"),
    "T4": (RK, "            snap = len(SNAPS) - len(todo) - 1", "            snap = 0", "the snapshots are not told apart"),
    "T5": (RK, "int(pick.get(inst.run_of[c]) == c)])", "0])", "the current picks are not marked"),
    "T6": (RK, "            for h in range(NHOOD):", "            for h in range(1):", "one neighbourhood per snapshot"),
    "T7": (RK, "    jobs = [(root, cell, seed, out) for (root, cell) in P.cells_of(\"design\") for seed in GEN_SEEDS]", "    jobs = [(root, cell, seed, out) for seed in GEN_SEEDS for (root, cell) in P.cells_of(\"design\")]", "seed by seed, cell by cell"),
    "T8": (RK, "GEN_SEEDS = (1, 2, 3)", "GEN_SEEDS = (1, 2)", "the registered seeds"),
    "T9": (RK, "GEN_T = 200.0", "GEN_T = 100.0", "the registered length"),
    "T10": (RK, "    final = {str(inst.run_of[c]): c for c in last[\"cur\"]}", "    final = {str(inst.run_of[c]): c for c in start}", "the final picks are the start"),
    "T11": (RK, "    os.replace(path + \".tmp\", path)\n", "", "the file stays a temporary one"),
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
