"""The mutation table of M-3e (docs/orders/m3e-potential-order.md): what tests/test_m3e_run.py guards.
  python scripts/m3e_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in one source file. For each: copy rl/*.py, scripts/*.py, bench/ship/ (*.py, *.json) and packs/ to a
temporary directory, change the copy, run the test file that guards that source against the copy (M3_RL and M3_SCRIPTS name the directories)
and print which tests went red. The tree is never touched. A mutant no test catches stays green and is listed as such; the order says which
ones are documented. The copy and the runner are those of scripts/m3c_ablate.py; one test run takes minutes on a busy machine, hence the timeout."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3c_ablate as A  # noqa: E402

POT, RUN = "scripts/m3e_pot.py", "scripts/m3e_run.py"
TESTS = {POT: ["test_m3e_run.py"], RUN: ["test_m3e_run.py"]}

# name: (file, old text, new text, what it does)
MUT = {
    # --- the potential sub-model
    "Q1": (POT, "big = 1 + sum(abs(v) for v in phi.values())", "big = 1", "the count weight does not dominate the potential"),
    "Q2": (POT, "m.Maximize(big * sum(x.values()) - sum(phi[c] * x[c] for c in cand if phi[c]))", "m.Maximize(big * sum(x.values()) + sum(phi[c] * x[c] for c in cand if phi[c]))",
           "the potential is maximised instead of minimised"),
    "Q3": (POT, "phi = {c: int(round(scale * sum(wi * fi for wi, fi in zip(w, ft[c])))) for c in cand}", "phi = {c: int(scale * sum(wi * fi for wi, fi in zip(w, ft[c]))) for c in cand}",
           "the potential is truncated, not rounded"),
    "Q4": (POT, "phi = {c: int(round(scale * sum(", "phi = {c: int(round(1.0 * sum(", "the scale is ignored"),
    "Q5": (POT, "if w is None:\n            m.Maximize(sum(x.values()))", "if False:\n            m.Maximize(sum(x.values()))", "the count-only objective is never used"),
    "Q6": (POT, "fixed = [c for c in cur if inst.run_of[c] not in free]\n        fset = set(fixed)\n        cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]\n        cs = set(cand)\n        m = cp_model.CpModel()",
           "fixed = list(cur)\n        fset = set(fixed)\n        cand = [c for r in sorted(free) for c in inst.by_run[r] if inst.conf[c].isdisjoint(fset)]\n        cs = set(cand)\n        m = cp_model.CpModel()",
           "the picks of the neighbourhood are fixed too"),
    # --- the features
    "F1": (POT, "out[c] = (len(cf_ & outside), len(lv),", "out[c] = (len(cf_ & live), len(lv),", "kill counts only the live runs"),
    "F2": (POT, "n_live[r] = n_live.get(r, 0) + 1", "n_live[r] = n_live.get(r, 0) + 2", "a run counts two live candidates per candidate"),
    "F3": (POT, "live = {u for u in outside if inst.conf[u].isdisjoint(fset)}", "live = {u for u in outside}", "every outside candidate is live"),
    "F4": (POT, "if r not in routed and r not in free:", "if r not in routed:", "the neighbourhood's own runs are outside"),
    "F5": (POT, "mine = {c for c in cur if inst.run_of[c] in free}", "mine = {c for c in cur if inst.run_of[c] not in free}", "churn looks at the fixed picks"),
    "F6": (POT, "sum(1.0 / n_live[inst.run_of[u]] for u in lv)", "sum(1.0 for u in lv)", "frag is live"),
    "F7": (POT, "len(cf_ & mine), len(cf_))", "len(cf_ & mine), len(cf_ & outside))", "deg counts the outside conflicts only"),
    "F8": (POT, "routed = {inst.run_of[c] for c in cur}\n    outside = set()", "routed = set()\n    outside = set()", "no run is routed"),
    "F9": (POT, "if cpu > T:\n            break", "if cpu >= T:\n            break", "an iteration that ends exactly at T is dropped"),
    # --- the arms of a run
    "R1": (RUN, 'sub = P.make_sub(arm_weights(name, cfg), cfg["scale"])', "sub = P.make_sub(arm_weights(name, cfg), 1.0)", "the scale is not the frozen one"),
    "R2": (RUN, 'return {"B4": cfg["b4_w"], "P": cfg["p_w"]}[name]', 'return {"B4": cfg["p_w"], "P": cfg["b4_w"]}[name]', "the weights of B4 and P are swapped"),
    "R3": (RUN, "left = budget - (time.perf_counter() - t0)", "left = budget", "the construction is not inside the budget"),
    "R4": (RUN, '"over_budget": bool(wall > B.OVER * budget)', '"over_budget": bool(wall >= B.OVER * budget)', "over budget at exactly 1.25"),
    "R5": (RUN, 'if name not in ("B4", "P"):', 'if name not in ("B4", "P", "B3"):', "another name runs"),
    "R6": (RUN, "    for seed in seeds:\n        for m in arms:\n            r = run_method(inst, m, cfg, seed, b)", "    for m in arms:\n        for seed in seeds:\n            r = run_method(inst, m, cfg, seed, b)",
           "arms first, seeds second"),
    "R7": (RUN, 'rp = run_method(inst, m, cfg, seeds[0], float("inf")', 'rp = run_method(inst, m, cfg, seeds[-1], float("inf")', "the replay uses another seed"),
    "R8": (RUN, 'return B.run_method(inst, "B2", cfg, seed, budget, None, max_iters=max_iters, skip=skip)', 'return B.run_method(inst, "B1", cfg, seed, budget, None, max_iters=max_iters, skip=skip)',
           "B2 is run as B1"),
    # --- the freeze
    "Z1": (RUN, '"equals B4" if [float(x) for x in w["w"]] == B4_WEIGHTS else None', "None", "P is read although it equals B4"),
    "Z1b": (RUN, '"--without-p" if without_p else', '"--without-p" if False else', "--without-p is ignored"),
    "Z1c": (RUN, 'why = "no weights" if w is None else', "why = None if w is None else", "P is read without weights"),
    # Z2 stays green by design: MR.write_new refuses the same existing config.json and a differing weights file is refused before it is copied
    "Z2": (RUN,'    if os.path.exists(path):\n        sys.exit("exists: %s" % path)\n    # P is read', "    # P is read", "a second freeze is accepted"),
    "Z3": (RUN, ' or w["scale"] != SCALE:', ":", "weights of another scale are accepted"),
    "Z4": (RUN, 'if B.sha256_file(wp) != c["weights_sha256"]:', "if False:", "a changed weights file is accepted"),
    "Z5": (RUN, "if check_git and not B.frozen_ok(config_path):", "if False:", "an uncommitted freeze is accepted"),
    "Z6": (RUN, 'if (c["k"], c["n_draw"]) != (b2["k"], b2["n_draw"]):', "if False:", "k and N may differ from B2"),
    "Z7": (RUN, 'if c["scale"] != SCALE or c["names"] != list(P.NAMES) or c["b4_w"] != B4_WEIGHTS:', "if False:", "another potential is accepted"),
    "Z8": (RUN, 'if [float(x) for x in json.load(f)["w"]] != c["p_w"]:', "if False:", "the weights file may hold other weights"),
    "Z9": (RUN, 'if c["p_w"] is None or c["p_w"] == c["b4_w"] or len(c["p_w"]) != len(P.NAMES):', "if False:", "P may equal B4 or have no weights"),
    "Z9b": (RUN, 'elif c["p_w"] is not None or c["weights_sha256"] is not None:', "elif False:", "weights for an unread P are accepted"),
    "Z10": (RUN, "        if not same:\n            with open(weights", "        if False:\n            with open(weights", "the weights are not copied next to the configuration"),
    "Z11": (RUN, '        if os.path.exists(dst) and not same:\n            sys.exit("exists: %s" % dst)\n', "", "another weights file is overwritten"),
    # --- the read
    "D1": (RUN, "if cell not in FRESH or os.path.normpath(root) != os.path.normpath(ROOT):", "if False:", "any cell is read"),
    "D2": (RUN, '    final = os.path.join(out, cell, "m3e.%s.json" % name)\n    if os.path.exists(final):\n        sys.exit("exists: %s" % final)\n',
           '    final = os.path.join(out, cell, "m3e.%s.json" % name)\n', "a second read of a cell is accepted"),
    "D3": (RUN, 'res["head"] = B.head_commit()', 'res["head"] = None', "the read does not record the commit"),
    "D4": (RUN, 'FRESH = tuple("f%d-n500-s%d" % (f, s) for s in (16, 17, 18, 19) for f in (1, 3, 5))', 'FRESH = tuple("f%d-n500-s%d" % (f, s) for s in (15, 16, 17, 18) for f in (1, 3, 5))',
           "the fresh cells are the seeds 15-18"),
    "D5": (RUN, "READ_SEEDS = B.READ_SEEDS", "READ_SEEDS = (1, 2)", "two seeds"),
    # --- the gates
    "G1": (RUN, 's = stat(diff("B4", "B2"))', 's = stat(diff("B2", "B4"))', "G3f is B2 - B4"),
    "G2": (RUN, 's = stat(diff("P", "B4"))', 's = stat(diff("P", "B2"))', "G3g is P - B2"),
    "G3": (RUN, "if lower > 0 and mean >= PASS_MEAN:", "if lower > 0 or mean >= PASS_MEAN:", "a pass needs only one of the two"),
    "G4": (RUN, "PASS_MEAN = 0.5 ", "PASS_MEAN = 1.0 ", "the mean must be a whole run"),
    "G5": (RUN, 'if lower > 0 or mean >= PASS_MEAN:\n        return "borderline"', 'if lower > 0 and mean >= PASS_MEAN:\n        return "borderline"', "a borderline needs both"),
    "G6": (RUN, '"weak_power": len(cells) < 10', '"weak_power": len(cells) <= 10', "ten cells are weak"),
    "G7": (RUN, "if not B.run_ok(r):", "if False:", "an unclean run is accepted"),
    "G8": (RUN, 'if not rd["replay"].get(m, {}).get("equal"):', "if False:", "a different replay is accepted"),
    "G9": (RUN, "for c in expected if c not in reads]", "for c in expected if c in reads]", "a missing cell is not named"),
    "G10": (RUN, "for c in cells if c not in expected]", "for c in cells if c in expected]", "a foreign cell is not named"),
    "G11": (RUN, 'if rd["config"] != first or rd["config"]["arms"] != list(arms):', "if False:", "other configurations are accepted"),
    "G12": (RUN, 'if (r["k"], r["n_draw"]) != (rd["config"]["k"], rd["config"]["n_draw"]):', "if False:", "another k or N is accepted"),
    "G13": (RUN, 's = stat(diff("P", "B2"))', 's = stat(diff("P", "B4"))', "G3h is P - B4"),
    "G13b": (RUN, '        s["verdict"] = classify(s["mean"], s["lower"])\n        out["p_minus_b2"] = s', '        out["p_minus_b2"] = s', "G3h has no verdict"),
    "G14": (RUN, "/ len(seeds) if len(runs(c, m)) == len(seeds) else nan", "/ (len(seeds) + 1) if len(runs(c, m)) == len(seeds) else nan", "the mean over the seeds is too small"),
    "G15": (RUN, "by_family.setdefault(m, {}).setdefault(as1.parse(c)[0], []).append(v)", "by_family.setdefault(m, {}).setdefault(as1.parse(c)[2], []).append(v)",
            "the report groups by seed"),
    "G16": (RUN, "            as1.refuse(os.path.join(root, d))\n", "", "a sealed cell is not refused"),
    "G17": (RUN, 'g["problems"] += R.freeze_before_reads(config, paths)', "pass", "the freeze is not checked against the reads"),
    "G18": (RUN, 'return 0 if g["ok"] else 1\n\n\n# ----', "return 0\n\n\n# ----", "a problem exits 0"),
    "G19": (RUN, '    if not g["ok"]:\n        return False\n    return any(', "    return any(", "the kernel check ignores the soundness of the reads"),
    "G20": (RUN, 'g[k]["verdict"] in ("pass", "borderline")', 'g[k]["verdict"] == "pass"', "a borderline is not checked"),
    "G21": (RUN, "if not verify_allowed(g):", "if False:", "the kernel check is not conditional"),
    "G22": (RUN, "if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):", "if False:", "another ship root is used"),
}

if __name__ == "__main__":
    A.MUT = MUT
    A.TESTS = TESTS
    A.M2F = A.TR = A.GR = A.RUN = A.EVF = None
    A.TIMEOUT_S = 1800
    sys.exit(A.main())
