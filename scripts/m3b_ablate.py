"""The mutation table of M-3b (docs/orders/m3b-ladder-order.md): what tests/test_assign_lns2.py, tests/test_ls_model.py and
tests/test_m3b_run.py guard.
  python scripts/m3b_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in one source file. For each: copy rl/*.py, scripts/*.py, bench/ship/ (*.py, *.json) and packs/ to a
temporary directory, change the copy, run the test file that guards that source against the copy (M3_RL and M3_SCRIPTS name the
directories) and print which tests went red. The tree is never touched. A mutant no test catches stays green and is listed as such;
the order says which ones are documented."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3_ablate  # noqa: E402

TIMEOUT_S = 240
L2, LS, LT, RUN = "rl/assign_lns2.py", "rl/ls_model.py", "rl/ls_train.py", "scripts/m3b_run.py"
TESTS = {L2: ["test_assign_lns2.py", "test_ls_model.py"], LS: ["test_ls_model.py", "test_ls_torch.py"], LT: ["test_ls_torch.py"],
         RUN: ["test_m3b_run.py"]}

# name: (file, old text, new text, what it does)
MUT = {
    # --- the faster sub-model
    "F1": (L2, "            if j in fset:\n                touched.add((j, ri))", "            if False:\n                touched.add((j, ri))",
           "the C-FILL rows of the fixed picks that a freed candidate loads are left out"),
    "F2": (L2, "            fl = sum([terms[i] for i in terms.keys() & fset])\n            fr = [(i, terms[i]) for i in sorted(terms.keys() & cs)]\n            if own + fl + sum",
           "            fl = 0\n            fr = [(i, terms[i]) for i in sorted(terms.keys() & cs)]\n            if own + fl + sum",
           "a freed candidate's row ignores the load of the fixed picks"),
    "F3": (L2, "if inst.conf[c].isdisjoint(fset)]", "if True]", "freed candidates that conflict with a fixed pick stay in the model"),
    "F4": (L2, "            if a < b:\n                m.AddBoolOr([x[a].Not(), x[b].Not()])", "            if a > b and False:\n                m.AddBoolOr([x[a].Not(), x[b].Not()])",
           "no conflict clause between freed candidates"),
    "F5": (L2, "        if len(v) > 1:\n            m.AddAtMostOne(v)", "        if False:\n            m.AddAtMostOne(v)", "a freed run may take several candidates"),
    "F6": (L2, "            if closed:\n                m.Add(x[j] == 0)\n                continue\n            fl = sum", "            if False:\n                m.Add(x[j] == 0)\n                continue\n            fl = sum",
           "a freed candidate on a closed tray is allowed"),
    "F7": (L2, "    m.Maximize(sum(x.values()))", "    m.Minimize(sum(x.values()))", "the sub-problem is minimised"),
    "F8": (L2, "        m.AddHint(x[c], 1 if c in hs else 0)", "        pass", "the current picks are not given as a hint"),
    "F9": (L2, "    cut = st != cp_model.OPTIMAL and s.WallTime() >= wall_limit - 0.05", "    cut = False", "a sub-solve is never flagged as stopped by the clock"),
    "F10": (L2, "    s.parameters.max_deterministic_time = det_limit\n", "", "no deterministic-time limit on a sub-solve"),
    "F11": (L2, "<= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])", "<= int(cap * 1000 + 1e-6))", "a freed candidate's row is enforced even when it is not chosen"),
    "F12": (L2, "<= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])", "<= int(cap * 2000)).OnlyEnforceIf(x[j])", "a freed candidate's row has twice the capacity"),
    "F13": (L2, "+ _units(own + fl) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])", "+ _units(own) <= int(cap * 1000 + 1e-6)).OnlyEnforceIf(x[j])",
            "a freed candidate's row leaves the fixed load out of the sum"),
    "F14": (L2, "<= int(cap * 1000 + 1e-6))\n    m.Maximize", "<= int(cap * 1000 + 1e-6) + 10 ** 9)\n    m.Maximize", "a fixed pick's row has no capacity limit"),
    "F15": (L2, "    s.parameters.num_workers = 1\n", "    s.parameters.num_workers = 4\n", "a sub-solve uses four workers"),
    "F16": (L2, "    return fixed + [c for c in cand if s.Value(x[c])], name, len(cand), s.deterministic_time, cut",
            "    return [c for c in cand if s.Value(x[c])], name, len(cand), s.deterministic_time, cut", "the fixed picks are dropped from the result"),
    # --- the coverage score
    "C1": (L2, "                    m |= bit[pick_run[b]]", "                    m = bit[pick_run[b]]", "only the last blocker counts"),
    "C2": (L2, "                    if not (m & nf):", "                    if not (m & fm):", "a candidate counts when none of its blockers is freed"),
    "C3": (L2, "            if u in routed:\n                continue\n            ms = []", "            ms = []", "routed runs get masks and score"),
    "C4": (L2, "                        cov += 1\n                        break", "                        cov += 1", "a run counts once per covered candidate"),
    "C5": (L2, "            fm |= bit[r]", "            fm |= 0", "the freed set is empty for the score"),
    "C6": (L2, "self.bit = {r: 1 << i for i, r in enumerate(inst.runs)}", "self.bit = {r: 1 << (i % 8) for i, r in enumerate(inst.runs)}", "runs share bits"),
    "C7": (L2, "        for u in inst.runs:\n            if u in routed:\n                continue", "        for u in inst.runs[:-1]:\n            if u in routed:\n                continue", "the last run has no mask"),
    # --- the loop
    "N1": (L2, "                if best is None or s > best:", "                if best is None or s >= best:", "a tie goes to the last draw"),
    "N2": (L2, "        if changed:\n            version += 1\n            if scorer is not None:", "        if changed:\n            version += 1\n            if False:", "the scorer is never rebuilt after a change"),
    "N3": (L2, "                if set(new) != set(cur):\n                    changed = True", "                if g > 0:\n                    changed = True",
           "the scorer is rebuilt only after a gain, not after a move of equal size (the prototype's staleness)"),
    "N4": (L2, "        if it in skip:\n            work[\"iters\"] += 1\n            cut_iters.append(it)\n            continue\n", "", "the replay solves the iterations it was told to skip"),
    "N5": (L2, "        elif new is not None:\n            g = len(new) - len(cur)", "        if new is not None:\n            g = len(new) - len(cur)", "a result the wall clock stopped is taken"),
    "N6": (L2, "            if g < 0:\n                n_neg += 1\n            else:\n", "            if g < 0:\n                n_neg += 1\n            if True:\n", "a losing move is taken"),
    "N7": (L2, "    sol = inst.legalize(cur)\n    info =", "    sol = cur\n    info =", "the final solution skips the recheck"),
    "N8": (L2, "    cur = list(inst.legalize(list(start)))\n    n_start", "    cur = list(start)\n    n_start", "the start is not rechecked"),
    "N9": (L2, "    if n_draw > 1 and scorer is None:\n        raise ValueError(\"n_draw %d needs a scorer\" % n_draw)\n", "", "several draws without a scorer are not refused"),
    "N10": (L2, "    if n_draw < 1:\n        raise ValueError(\"n_draw %r\" % (n_draw,))\n", "", "a zero draw count is not refused"),
    "N11": (L2, "            score_s += time.perf_counter() - ts", "            score_s += 0.0", "the scoring time is not counted"),
    "N12": (L2, "        if left <= 0 or (max_iters is not None and work[\"iters\"] >= max_iters):", "        if left <= 0:", "max_iters is ignored"),
    "N13": (L2, "    while len(cur) < n_all:", "    while True:", "the search goes on after every run is routed"),
    "N14": (L2, "seed * 1000003 + it)", "seed)", "every sub-solve gets the same solver seed"),
    "N15": (L2, "                f = L.neighbourhood(inst, cur, \"rand\", k, rng, it)", "                f = L.neighbourhood(inst, cur, \"rand\", k, random.Random(it), it)",
            "each draw of an iteration restarts the random stream"),
    "N16": (L2, "            free = L.neighbourhood(inst, cur, \"rand\", k, rng, it)", "            free = L.neighbourhood(inst, cur, \"rand\", max(1, k - 1), rng, it)",
            "one draw frees one run fewer than k"),
    "N17": (L2, "    if scorer is not None:\n        ts = time.perf_counter()\n        scorer.rebuild(cur)\n        rebuild_s += time.perf_counter() - ts\n        n_rebuild += 1\n    while",
            "    while", "the scorer is not built for the start"),
    "N18": (L2, "    if scorer == \"cover\":\n        scorer = Cover(inst)\n", "", "the name cover is not resolved"),
    "N19": (L2, "            score_sum += best\n            scored += 1\n", "", "the chosen score is not reported"),
    "N20": (L2, "work[\"iters\"] >= max_iters", "work[\"iters\"] > max_iters", "max_iters allows one more iteration"),
    "N21": (L2, "        if changed:\n            version += 1", "        if changed or (gain and False):\n            version += 2", "the state version counts two per change"),
    "N22": (L2, "            on_iter({\"it\": it, \"t\": time.perf_counter() - t0, \"free\": free, \"gain\": gain,", "            on_iter({\"it\": it, \"t\": time.perf_counter() - t0, \"free\": free, \"gain\": 0,", "the callback reports no gain"),
    # --- the learned scorer (numpy side)
    "M1": (LS, "h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF", "h = (h * 1099511628210) & 0xFFFFFFFFFFFFFFFF", "the FNV prime is wrong"),
    "M2": (LS, "return \"ls-%016x\" % fnv64(data)", "return \"ls-%016x\" % fnv64(data[1:])", "the model id skips the first byte"),
    "M3": (LS, "        x[:, 1] = 1.0 - routed", "        x[:, 1] = routed", "the unrouted flag is the routed flag"),
    "M4": (LS, "np.log1p(np.array([len(inst.by_run[r]) for r in self.runs]", "np.log(np.array([len(inst.by_run[r]) for r in self.runs]", "log of the candidate count instead of log(1 + n)"),
    "M5": (LS, "            x[i, 3] = m / 5.0", "            x[i, 3] = m / 4.0", "the fewest-blockers feature is scaled by 4"),
    "M6": (LS, "            x[i, 4] = sum(1 for v in nb if v <= 1) / len(nb)", "            x[i, 4] = sum(1 for v in nb if v <= 2) / len(nb)", "the share of candidates with at most one blocker counts two"),
    "M7": (LS, "        x[:, 5] = self.deg / 50.0", "        x[:, 5] = self.deg / 40.0", "the static degree is scaled by 40"),
    "M8": (LS, "        S.data[:] = 1.0                                          # a pair of runs once, however many candidate pairs conflict\n", "", "the static operator weights runs by their number of conflicting candidate pairs"),
    "M9": (LS, "        A_in = _row_normalise(W).tocsr()", "        A_in = W", "the block-in operator is not normalised"),
    "M10": (LS, "        A_out = _row_normalise(W.T.tocsr()).tocsr()", "        A_out = _row_normalise(W).tocsr()", "the block-out operator is the block-in operator"),
    "M11": (LS, "            w = 1.0 / len(bls)", "            w = 1.0", "a blocker's weight does not count the share of candidates"),
    "M12": (LS, "        if self.T == 2:\n            for yq in y1:", "        if self.T == 3:\n            for yq in y1:", "two layers add no second-hop blocks"),
    "M13": (LS, "            for yq in y1:\n                for A in ops:\n                    blocks.append(A @ yq)", "            for A in ops:\n                for yq in y1:\n                    blocks.append(A @ yq)", "the second-hop blocks are in another order"),
    "M14": (LS, "covn = np.array([self.cov.score(f) for f in frees], dtype=np.float64) / 10.0", "covn = np.array([self.cov.score(f) for f in frees], dtype=np.float64) / 5.0", "the coverage input is scaled by 5"),
    "M15": (LS, "        frac = sel @ self.unr\n", "        frac = sel @ (1.0 - self.unr)\n", "the share of unrouted runs is the share of routed ones"),
    "M16": (LS, "        zbar = sel @ self.Z\n", "        zbar = sel @ self.Z * 1.01\n", "the pooled embedding is scaled"),
    "M17": (LS, "        vals = np.repeat(1.0 / np.maximum(lens, 1), lens)", "        vals = np.ones(int(lens.sum()))", "the neighbourhood embedding is a sum, not a mean"),
    "M18": (LS, "        return _relu(_relu(X @ self.W1 + self.b1) @ self.W2 + self.b2)", "        return _relu(X @ self.W1 + self.b1) @ self.W2 + self.b2", "the node embedding has no last relu"),
    "M19": (LS, "        return (_relu(u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]", "        return ((u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]", "the head has no relu"),
    "M20": (LS, "np.asarray((W.sum(axis=0) > 0))", "np.asarray((W.sum(axis=1) > 0))", "the blocker flag marks the blocked runs"),
    "M21": (LS, "        X = self.Xagg[idx].astype(np.float32)", "        X = self.Xagg[idx].astype(np.float64)", "the trainer inputs are float64"),
    "M22": (LS, "            min2[i] = 1.0 if m <= 2 else 0.0", "            min2[i] = 1.0 if m <= 3 else 0.0", "the hand-made feature for at most two blockers counts three"),
    "M23": (LS, "        self.unr = x[:, 1]", "        self.unr = x[:, 0]", "the unrouted flag used for the share is the routed flag"),
    "M24": (LS, "self.blocker[idx].sum(1), unr], axis=1)", "unr, self.blocker[idx].sum(1)], axis=1)", "two hand-made features swap places"),
    # --- the trainer (torch side)
    "T1": (LT, "TAIL_S = 10.0", "TAIL_S = 0.0", "the tail AUC counts the first ten seconds"),
    "T2": (LT, "[..., :M.in_dim(T)]", "[..., :M.in_dim(2)]", "the one-layer model reads all 78 columns"),
    "T3": (LT, "LR, WD = 1e-3, 1e-4", "LR, WD = 0.0, 1e-4", "no learning rate"),
    "T4": (LT, "        return self.head2(torch.relu(self.head1(u)))[:, 0]", "        return self.head2(torch.relu(self.head1(u)))[:, 0] * 1.5", "the logit is scaled in torch only"),
    "T5": (LT, "        u = torch.cat([z.mean(1), covn[:, None], frac[:, None]], dim=1)", "        u = torch.cat([z.max(1).values, covn[:, None], frac[:, None]], dim=1)", "max pooling instead of the mean"),
    "T6": (LT, "        z = torch.relu(self.node2(torch.relu(self.node1(X))))", "        z = self.node2(torch.relu(self.node1(X)))", "torch's node embedding has no last relu"),
    "T7": (LT, "        return (((va[\"hand\"] - mu) / sd) * w).sum(1).cpu().numpy().astype(np.float64)", "        return -(((va[\"hand\"] - mu) / sd) * w).sum(1).cpu().numpy().astype(np.float64)", "the logistic reference is upside down"),
    "T8": (LT, "ranks[order[i:j + 1]] = r[i:j + 1].mean()", "ranks[order[i:j + 1]] = r[i:j + 1]", "ties get ordinal ranks"),
    "T9": (LT, "            tr = cat([dsT[o] for o in cells if o != c])", "            tr = cat([dsT[o] for o in cells])", "the held-out cell is in the training set"),
    "T10": (LT, "    pos, neg = float(y.sum()), float((1 - y).sum())", "    pos, neg = float(y.sum()), float(y.sum())", "no positive weight"),
    "T11": (LT, "            opt.zero_grad()\n            loss.backward()\n            opt.step()", "            loss.backward()\n            opt.step()", "gradients accumulate over batches"),
    "T12": (LT, "    mid = M.save_weights(a.out, weights_of(net), a.d, a.T)", "    mid = M.save_weights(a.out, weights_of(net), a.d, 1)", "the weight file is written with another layer count"),
    # --- the driver
    "R1": (RUN, 'OVER = 1.25', 'OVER = 2.0', 'a run is over budget only beyond two budgets'),
    "R2": (RUN, 'k, n = cfg["b0_k"], 1', 'k, n = cfg["k"], 1', "B0 takes B2's k"),
    "R3": (RUN, 'k, n, scorer = cfg["b0_k"], 1, None', 'k, n, scorer = cfg["k"], 1, None', "B1 takes B2's k"),
    "R4": (RUN, 'k, n, scorer = cfg["k"], cfg["n_draw"], L2.Cover(inst)', 'k, n, scorer = cfg["k"], 1, L2.Cover(inst)', 'B2 draws one neighbourhood'),
    "R5": (RUN, 'k, n, scorer = cfg["k"], cfg["n_draw"], LS.LsScorer(inst, model)', 'k, n, scorer = cfg["k"], cfg["n_draw"], L2.Cover(inst)', 'L scores with the coverage'),
    "R6": (RUN, 'left = budget - (time.perf_counter() - t0)', 'left = budget', "the scorer's construction is free"),
    "R7": (RUN, 'skip=first["info"]["cut_iters"])', 'skip=())', 'the replay does not skip the cut iterations'),
    "R8": (RUN, '        for m in METHODS:\n            r = run_method(inst, m, cfg, seed, b, model)', '        for m in METHODS[::-1]:\n            r = run_method(inst, m, cfg, seed, b, model)', 'the methods run in reverse order'),
    "R9": (RUN, 'if lower > 0 and mean >= PASS_MEAN:', 'if lower >= 0 and mean >= PASS_MEAN:', 'a lower bound of 0 passes'),
    "R10": (RUN, 'PASS_MEAN = 1.0', 'PASS_MEAN = 0.5', 'half a run passes'),
    "R11": (RUN, '"lower": m0b_gate.bootstrap_lower(values)', '"lower": min(values)', 'the lower bound is the smallest cell'),
    "R12": (RUN, 'main = stat(diff("L", "B2"))', 'main = stat(diff("B2", "L"))', 'the verdict is B2 - L'),
    "R13": (RUN, '("B2", "B1"), ("B2", "B0")', '("B1", "B2"), ("B2", "B0")', 'the ladder row B2 - B1 is B1 - B2'),
    "R14": (RUN, '"adopt_b2": ladder["B2-B1"]["lower"] > 0', '"adopt_b2": ladder["B2-B1"]["mean"] > 0', 'B2 is adopted on the mean'),
    "R15": (RUN, 'r["info"]["legalized"] == 0)', 'r["info"]["legalized"] >= 0)', 'a legalized run is clean'),
    "R16": (RUN, '["L"][i]["sol"] == reads', '["L"][i]["sol"] != reads', 'the same-solution count counts the others'),
    "R17": (RUN, 'by_seed.setdefault(as1.parse(c)[2], [])', 'by_seed.setdefault(as1.parse(c)[1], [])', 'the cells are split by their run count'),
    "R18": (RUN, '"weak_power": len(cells) < 10', '"weak_power": len(cells) < 3', 'six cells are not weak'),
    "R19": (RUN, 'key=lambda t: (-t[0], t[3], t[2]))', 'key=lambda t: (-t[0], t[2], t[3]))', 'ties go to the smaller k before the smaller N'),
    "R20": (RUN, 'if r["valid"] and not r["over_budget"]:', 'if not r["over_budget"]:', 'an invalid line counts in the selection'),
    "R21": (RUN, 'if r["valid"] and not r["over_budget"]:', 'if r["valid"]:', 'an over-budget line counts in the selection'),
    "R22": (RUN, 'keep = (~cut) & (y | (np.random.default_rng(rng_seed).random(n_it) < NEG_KEEP))', 'keep = (~cut) & (y & (np.random.default_rng(rng_seed).random(n_it) < NEG_KEEP))', 'the positives are subsampled like the negatives'),
    "R23": (RUN, 'keep = (~cut) & (y | (np.random.default_rng(rng_seed).random(n_it) < NEG_KEEP))', 'keep = (y | (np.random.default_rng(rng_seed).random(n_it) < NEG_KEEP))', 'a cut iteration is a row'),
    "R24": (RUN, 'rec["ver"].append(d["version"] - (1 if d["changed"] else 0))', 'rec["ver"].append(d["version"])', 'the version recorded is the one after the iteration'),
    "R25": (RUN, 'rec["t"].append(off + d["t"])', 'rec["t"].append(d["t"])', 'the clock leaves out the start'),
    "R26": (RUN, 'sol, info = L2.lns2(inst, budget - off, k, 1, None, seed, start=cur0', 'sol, info = L2.lns2(inst, budget, k, 1, None, seed, start=cur0', 'the start is not paid from the budget'),
    "R27": (RUN, 'tot["positives"] += meta["positives"]', 'tot["positives"] += meta["tail_positives"]', "the manifest's positives are the tail's"),
    "R28": (RUN, '    path = os.path.join(out, "manifest.json")\n    if os.path.exists(path):\n        sys.exit("exists: %s" % path)\n', '    path = os.path.join(out, "manifest.json")\n', 'the manifest is overwritten'),
    "R29": (RUN, 'if pos_tail < MIN_TAIL_POS:', 'if pos_tail <= MIN_TAIL_POS:', '300 tail positives stop'),
    "R30": (RUN, 'return st.returncode == 0 and st.stdout.strip() == "" and tr.returncode == 0', 'return st.returncode == 0 and tr.returncode == 0', 'an edited frozen directory is frozen'),
    "R31": (RUN, 'if sha256_file(wp) != c["weights_sha256"]:', 'if False:', "the weights' sha256 is not checked"),
    "R32": (RUN, 'if model.id != c["model_id"]:', 'if False:', "the weights' id is not checked"),
    "R33": (RUN, 'if b0["mode"] != "rand":', 'if False:', "B0's configuration is not checked"),
    "R34": (RUN, '    if os.path.exists(final):\n        sys.exit("exists: %s" % final)\n    cfg, model = load_frozen(config)', '    cfg, model = load_frozen(config)', 'a second read of a cell is allowed'),
    "R35": (RUN, 'if key in seen:', 'if False:', 'equal assignments are sent twice'),
    "R36": (RUN, 'order = sorted(sol, key=lambda c: (inst.run_of[c], c))', 'order = list(sol)', 'the items are in solution order'),
    "R37": (RUN, 'kernel_ok = [all(it["ok"] for it in r["items"]) and all(x["ok"] for x in r["recheck"]) for r in real]', 'kernel_ok = [all(it["ok"] for it in r["items"]) for r in real]', 'the recheck is not counted'),
    "R38": (RUN, 'if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):', 'if False:', 'the ship root is not checked'),
    "R39": (RUN, 'out.update(range(int(a), int(b) + 1))', 'out.update(range(int(a), int(b)))', 'a seed range leaves out its end'),
    "R40": (RUN, 'todo = [s for s in seeds if not os.path.exists(sample_path(out, cell, s))]', 'todo = list(seeds)', 'a log file that exists is redone'),
    "R41": (RUN, 'NEG_KEEP = 0.25', 'NEG_KEEP = 1.0', 'every negative is kept'),
    "R42": (RUN, 'TAIL_S = 10.0', 'TAIL_S = 5.0', 'the tail starts at five seconds'),
    "R43": (RUN, 'MIN_TAIL_POS = 300', 'MIN_TAIL_POS = 30', 'thirty tail positives are enough'),
    "R44": (RUN, 'LOG_K = 60', 'LOG_K = 40', 'the logs use k 40'),
    "R45": (RUN, 'SUB_DET = M3.SUB_DET', 'SUB_DET = 1.0', 'the sub-solve limit is 1 s'),
    "R46": (RUN, '"b0_k": b0["k"], "k": c["k"]', '"b0_k": c["k"], "k": c["k"]', 'B0 takes the frozen k'),
    "R47": (RUN, 'sc.rebuild(flat[off[v]:off[v + 1]].tolist())', 'sc.rebuild(flat[off[max(v - 1, 0)]:off[v]].tolist())', 'a row is built from the picks of the version before'),
    "R48": (RUN, 'picks.append(sorted(d["cur"]))', 'picks.append(sorted(cur0))', "every version's picks are the start"),
    "R49": (RUN, 'if not rd["replay"][m]["equal"]:', 'if False:', 'a replay that differs is no problem'),
    "R50": (RUN, '"ok": not bad,', '"ok": True,', 'the gate is always clean'),
    "R51": (RUN, '        meta["cell"] = cell\n', '', 'the log file does not name its cell'),
    "R52": (RUN, 'mean = [sum(x[e] for x in curves) / len(curves) for e in range(len(curves[0]))]', 'mean = [max(x[e] for x in curves) for e in range(len(curves[0]))]', 'the curve of a grid point is its best fold'),
    "R53": (RUN, 'key=lambda r: (-r["mean_auc"], r["d"], r["T"]))', 'key=lambda r: (-r["mean_auc"], -r["d"], r["T"]))', 'ties go to the larger d'),
    "R54": (RUN, 'key=lambda r: (-r["mean_auc"], r["d"], r["T"]))', 'key=lambda r: (-r["mean_auc"], r["T"], r["d"]))', 'ties go to the smaller T before the smaller d'),
    "R55": (RUN, '"epochs": best + 1,', '"epochs": best,', 'the epoch count is the index'),
    "R56": (RUN, 'curves = [g["tail"][c] for c in folds]', 'curves = [g["all"][c] for c in folds]', 'the pick reads the all-iteration AUC'),
    "R57": (RUN, 'key=lambda e: (mean[e], -e))', 'key=lambda e: (mean[e], e))', 'an equal epoch later wins'),
    "R58": (RUN, 'if any(v != v for x in curves for v in x):', 'if False:', 'a NaN fold is accepted'),
    "R59": (RUN, 'cv["reference"][name][c][0] for c in folds', 'cv["reference"][name][c][1] for c in folds', 'the references are the all-iteration AUC'),
    "R60": (RUN, 'and o[1] == w[1]:', 'and True:', 'the status names are not compared'),
    "R61": (RUN, '(o[0] is None or set(o[0]) == set(w[0]))', '(o[0] is None or len(o[0]) == len(w[0]))', 'only the sizes of the solution sets are compared'),
    "R62": (RUN, '(o[0] is None) == (w[0] is None) and', 'True and', 'infeasible against feasible is not a difference'),
    "R63": (RUN, 'res["mean_speedup"] >= 1.8', 'res["mean_speedup"] >= 1.0', 'the speed bar is 1.0'),
    "R64": (RUN, 'if ci < 2:', 'if ci < 1:', 'only the first cell runs the loops'),
    "R65": (RUN, 'res["loops_equal"] = all(r["loop"]["equal"] for r in res["cells"].values() if "loop" in r)', 'res["loops_equal"] = True', 'the loops are not compared'),
    "R66": (RUN, 'res["all_identical"] = all(r["different"] == 0 for r in res["cells"].values())', 'res["all_identical"] = True', 'the sub-solves are not compared'),
    "R67": (RUN, 't_old += t1 - t0', 't_old += t2 - t1', 'the old clock reads the new time'),
    "R68": (RUN, 'row["speedup"] = row["t_old"] / max(row["t_new"], 1e-9)', 'row["speedup"] = row["t_new"] / max(row["t_old"], 1e-9)', 'the speed is upside down'),
    "R69": (RUN, 'for seed in (101, 102, 103):', 'for seed in (101,):', 'one final state instead of three'),
}


def run_tests(rl, scripts, tests):
    """Red test names over the test files (a list); None and the tail of the output when a file did not run at all."""
    env = dict(os.environ, M3_RL=rl, M3_SCRIPTS=scripts, PYTHONDONTWRITEBYTECODE="1")
    env.pop("M0B_RL", None)
    env.pop("M0B_SCRIPTS", None)
    reds = []
    for test in tests:
        try:
            r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", test)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=env, cwd=REPO, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            reds.append("<hang>")
            continue
        out = r.stdout + r.stderr
        red = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
        if r.returncode != 0 and not red:
            return None, out[-600:]
        reds += red
    return reds, ""


def main():
    names = sys.argv[1:] or list(MUT)
    green, bad = [], []
    base_rl, base_sc = os.path.join(REPO, "rl"), os.path.join(REPO, "scripts")
    for tests in sorted({tuple(TESTS[MUT[n][0]]) for n in names}):
        tests = [t for t in tests if os.path.exists(os.path.join(REPO, "tests", t))]
        red0, err = run_tests(base_rl, base_sc, tests)
        if red0 != []:
            sys.exit("the unmutated tests %s are not green: %s %s" % (tests, red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl, sc = os.path.join(tmp, "rl"), os.path.join(tmp, "scripts")
            m3_ablate.copy_tree(base_rl, rl)
            m3_ablate.copy_tree(base_sc, sc)
            os.makedirs(os.path.join(tmp, "bench"))
            m3_ablate.copy_tree(os.path.join(REPO, "bench", "ship"), os.path.join(tmp, "bench", "ship"), (".py", ".json"))
            shutil.copytree(os.path.join(REPO, "packs"), os.path.join(tmp, "packs"))
            path = os.path.join(tmp, rel.replace("/", os.sep))
            with open(path, encoding="utf-8", newline="") as f:
                src = f.read()
            if "\r\n" in src:
                old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
            if src.count(old) != 1:
                print("%-4s ANCHOR %d times: not run" % (n, src.count(old)), flush=True)
                bad.append(n)
                continue
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(src.replace(old, new))
            red, err = run_tests(rl, sc, [t for t in TESTS[rel] if os.path.exists(os.path.join(REPO, "tests", t))])
        if red is None:
            print("%-4s did not run: %s" % (n, err), flush=True)
            bad.append(n)
        elif not red:
            print("%-4s GREEN  %s" % (n, why), flush=True)
            green.append(n)
        else:
            print("%-4s red %-2d %s -- %s" % (n, len(red), why, ", ".join(sorted(set(red))[:4])), flush=True)
    print("mutants %d, red %d, green %s, not run %s" % (len(names), len(names) - len(green) - len(bad), green or "none", bad or "none"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
