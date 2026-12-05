"""The mutation table of M-3c (docs/orders/m3c-learning-order.md): what tests/test_ls2_model.py, tests/test_ls2_torch.py, tests/test_m3c_groups.py
and tests/test_m3c_run.py guard.
  python scripts/m3c_ablate.py [name ...]        (no names: every mutant)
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

TIMEOUT_S = 400
M2F, TR, GR, RUN, EVF = "rl/ls2_model.py", "rl/ls2_train.py", "scripts/m3c_groups.py", "scripts/m3c_run.py", "rl/ls2_eval.py"
TESTS = {M2F: ["test_ls2_model.py", "test_ls2_torch.py"], TR: ["test_ls2_torch.py"], GR: ["test_m3c_groups.py"], RUN: ["test_m3c_run.py"], EVF: ["test_m3c_groups.py"]}

# name: (file, old text, new text, what it does)
MUT = {
    # --- the weight files
    "W1": (M2F, 'return "%s-%016x" % (prefix, M.fnv64(data))', 'return "%s-%016x" % (prefix, M.fnv64(data[1:]))', "the model id skips the first byte"),
    "W2": (M2F, 'return _write(path, canonical_l2(tensors, d, cp), "ls2")', 'return _write(path, canonical_l2(tensors, d, cp), "ls")', "an L2 file gets the id prefix of M-3b"),
    "W3": (M2F, '"head_in": d + 2 + N_PROF, "cp": cp}', '"head_in": d + 2 + N_PROF, "cp": 1}', "the profile switch is not part of the file"),
    "W4": (M2F, " or cp not in (0, 1)", "", "a profile switch of 2 is accepted"),
    "W5": (M2F, '"head1.weight": (HIDDEN, d + 2 + N_PROF)', '"head1.weight": (HIDDEN, d + 2)', "the head has the width of M-3b"),
    "W6": (M2F, 'if d.get("format") != fmt:', "if False:", "the file kind is not checked"),
    # --- H2
    "H1": (M2F, "/ self.std) @ self.w", "* self.std) @ self.w", "the features are multiplied by the standard deviation"),
    "H2": (M2F, "/ self.std) @ self.w", "/ self.std) @ np.abs(self.w)", "the weights are absolute values"),
    "H3": (M2F, "        self.mean = np.asarray(tensors[\"mean\"], dtype=np.float64)", "        self.mean = np.zeros(N_HAND)", "no centring"),
    # --- the cover profile
    "P1": (M2F, "out[1 + min(best, 3)] += 1", "out[1 + min(best, 2)] += 1", "the last class is p2"),
    "P2": (M2F, "if best is None or c < best:", "if best is None or c > best:", "the most blocking runs, not the fewest"),
    "P3": (M2F, "                if not (m & nf):\n                    c = m.bit_count()", "                if not (m & fm):\n                    c = m.bit_count()", "a candidate counts when none of its blockers is freed"),
    "P4": (M2F, "                out[0] += 1\n", "", "the coverage is not counted"),
    "P5": (M2F, "c = m.bit_count()", "c = 1", "every candidate has one blocker"),
    "P6": (M2F, "            if best is not None:\n                out[0] += 1", "            if True:\n                out[0] += 1", "an uncovered run counts"),
    "P7": (M2F, "            fm |= bit[r]", "            fm |= 0", "the freed set is empty for the profile"),
    # --- the hand features
    "F1": (M2F, "hand = np.stack([prof[:, 0], self.min1[idx].sum(1)", "hand = np.stack([prof[:, 1], self.min1[idx].sum(1)", "the coverage column is p0"),
    "F2": (M2F, "self.min2[idx].sum(1), self.blocker[idx].sum(1)", "self.min1[idx].sum(1), self.blocker[idx].sum(1)", "the at-most-two column is the at-most-one column"),
    "F3": (M2F, "self.blocker[idx].sum(1), self.unr[idx].sum(1),", "self.unr[idx].sum(1), self.unr[idx].sum(1),", "the blocker column is the unrouted column"),
    "F4": (M2F, "prof[:, 1], prof[:, 2], prof[:, 3], prof[:, 4]], axis=1)", "prof[:, 2], prof[:, 1], prof[:, 3], prof[:, 4]], axis=1)", "p0 and p1 swap places"),
    "F5": (M2F, "idx = np.array([[self.ri[r] for r in sorted(f)] for f in frees], dtype=np.int64)\n        prof", "idx = np.array([[self.ri[r] for r in sorted(f)[:-1]] + [0] for f in frees], dtype=np.int64)\n        prof", "the last run of a neighbourhood is run 0"),
    "F6": (M2F, "        assert all(len(f) == k for f in frees), \"one size\"\n", "", "neighbourhoods of different sizes are not refused"),
    # --- the group collection
    "G1": (GR, 't = d["it"] + 1', 't = d["it"]', "the state is the one before the iteration"),
    "G2": (GR, "rng = random.Random(seed * 7919 + t)", "rng = random.Random(seed * 7919)", "every state of a seed draws from the same stream"),
    "G3": (GR, "            if t not in sample:\n                return", "            if False:\n                return", "every iteration is a state"),
    "G4": (GR, "g = -1 if (cut or new is None) else len(new) - len(cur)", "g = 0 if (cut or new is None) else len(new) - len(cur)", "a stopped sub-solve is a zero gain"),
    "G5": (GR, 'rows["w"].append(sample[t])', 'rows["w"].append(1)', "every state weighs one"),
    "G6": (GR, "            sc.rebuild(cur)\n            idx, hand", "            idx, hand", "the state arrays are not rebuilt for the state"),
    "G7": (GR, 'rows["routed"].append(len(cur))', 'rows["routed"].append(len(cur) + 1)', "the routed count is one too many"),
    "G8": (GR, "SUB_DET = 2.0", "SUB_DET = 1.0", "the sub-solve limit is 1"),
    "G9": (GR, "SUB_WALL = 20.0", "SUB_WALL = 2.0", "the sub-solve wall limit is 2 s"),
    "G10": (GR, "frees = [L.neighbourhood(inst, cur, \"rand\", k, rng, t) for _ in range(group)]", "frees = [L.neighbourhood(inst, cur, \"rand\", k - 1, rng, t) for _ in range(group)]", "the draws free one run fewer"),
    "G11": (GR, "finals[seed] = sorted(sol)", "finals[seed] = sorted(sol)[:-1]", "the final solution of a trajectory is cut"),
    "G12": (GR, "sol, info = L2.lns2(inst, float(\"inf\"), k, n_draw, L2.Cover(inst), seed,", "sol, info = L2.lns2(inst, float(\"inf\"), k, 1, None, seed,", "the trajectory is B1, not B2"),
    # --- the offline evaluation
    "E1": (EVF, "return float(g[s == s.max()].mean())", "return float(g[s == s.max()][0])", "a tie takes the first, not the mean"),
    "E2": (EVF, "    g, s = gain[ok].astype(np.float64), np.asarray(score)[ok]\n    return float(g[s == s.max()].mean())", "    g, s = gain.astype(np.float64), np.asarray(score)\n    return float(g[s == s.max()].mean())", "the excluded are candidates"),
    "E3": (EVF, "return float(g[s == s.max()].mean())", "return float(g[s == s.min()].mean())", "the lowest score wins"),
    "E4": (EVF, "        if v is not None:\n            num +=", "        if True:\n            num +=", "a state without a value is counted"),
    "E5": (EVF, "num += float(x) * v", "num += v", "the weights are ignored"),
    "E6": (EVF, 'for name, sel in (("A", t <= A_END), ("B", t > A_END))', 'for name, sel in (("A", t < A_END), ("B", t >= A_END))', "iteration 100 is in band B"),
    "E7": (EVF, "    g, s = gain[ok], np.asarray(score)[ok]\n    return float((g[s == s.max()] > 0).mean())", "    g, s = gain[ok], np.asarray(score)[ok]\n    return float((g[s == s.max()] >= 0).mean())", "a zero gain is a hit"),
    "E8": (EVF, "return float(gain[ok].max()) if ok.any() else None", "return float(gain[ok].min()) if ok.any() else None", "the oracle is the worst draw"),
    "E9": (EVF, "return data[\"hand\"][:, :, 0].astype(np.float64)", "return data[\"hand\"][:, :, 1].astype(np.float64)", "the coverage score is the first min column"),
    "E10": (EVF, 'model.score_group(data["Xagg"][s], data["idx"][s]', 'model.score_group(data["Xagg"][0], data["idx"][s]', "every state is scored with the first state's node inputs"),
    "E11": (EVF, "A_STEP, A_END, B_STEP, B_END = 4, 100, 20, 400", "A_STEP, A_END, B_STEP, B_END = 5, 100, 20, 400", "band A is sampled every five iterations"),
    "E12": (EVF, "    return float(gain[ok].mean()) if ok.any() else None", "    return float(gain.mean()) if ok.any() else None", "the random reference includes the excluded"),
    # --- the L2 forward pass
    "S1": (M2F, "Z[idx].mean(axis=1)", "Z[idx].sum(axis=1)", "the neighbourhood embedding is a sum"),
    "S2": (M2F, "hand[:, 0] / 10.0, hand[:, 4] / k", "hand[:, 0] / 5.0, hand[:, 4] / k", "the coverage input is scaled by 5"),
    "S3": (M2F, "hand[:, 4] / k, hand[:, 5:9] / 10.0)", "hand[:, 4] / (k + 1), hand[:, 5:9] / 10.0)", "the unrouted share divides by k + 1"),
    "S4": (M2F, "hand[:, 5:9] / 10.0)", "hand[:, 5:9])", "the profile is not scaled"),
    "S5": (M2F, "prof * float(self.cp)], axis=1)", "prof], axis=1)", "the profile switch does nothing"),
    "S6": (M2F, "return (_relu(u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]", "return ((u @ self.H1 + self.c1) @ self.H2 + self.c2)[:, 0]", "the head has no relu"),
    "S7": (M2F, "return _relu(_relu(X @ self.W1 + self.b1) @ self.W2 + self.b2)", "return _relu(X @ self.W1 + self.b1) @ self.W2 + self.b2", "the node embedding has no last relu"),
    "S8": (M2F, "            self.Z = self.m2.embed(self.Xagg)\n", "            pass\n", "the embedding is not rebuilt after a change"),
    "S9": (M2F, "        self.cov = Cover2(inst)\n", "", "the scorer uses the plain coverage mask (no profile)"),
    "S10": (M2F, "        if model is not None and hmodel is not None:", "        if False:", "two models are not refused"),
    "S11": (M2F, 'raise ValueError("no model")', "return [0.0] * len(frees)", "a scorer without a model scores zero"),
    "S12": (M2F, "super().__init__(inst, None, T=1)", "super().__init__(inst, None, T=2)", "the state arrays are the two-layer ones"),
    # --- the trainer
    "T1": (TR, "LR, WD = 1e-3, 1e-4", "LR, WD = 1e-2, 1e-4", "the learning rate is ten times larger"),
    "T2": (TR, "LR, WD = 1e-3, 1e-4", "LR, WD = 1e-3, 0.0", "no weight decay"),
    "T3": (TR, "BATCH = 8", "BATCH = 4", "batches of four states"),
    "T4": (TR, "return (all_lse - pos_lse)[has].mean()", "return (all_lse - pos_lse).mean()", "a group without a positive is not skipped"),
    "T5": (TR, "all_lse = torch.logsumexp(lg.masked_fill(~valid, NEG), dim=1)", "all_lse = torch.logsumexp(lg, dim=1)", "the excluded neighbourhoods are in the softmax"),
    "T6": (TR, "valid, pos = gain >= 0, gain > 0", "valid, pos = gain >= 0, gain >= 0", "a zero gain is a positive"),
    "T7": (TR, "pos_lse = torch.logsumexp(lg.masked_fill(~pos, NEG), dim=1)", "pos_lse = lg.masked_fill(~pos, NEG).max(1).values", "the best positive, not the sum of the positives"),
    "T8": (TR, "(lg[valid], (gain[valid] > 0).to(lg.dtype), pos_weight=pw)", "(lg[valid], (gain[valid] > 0).to(lg.dtype))", "the pointwise loss has no positive weight"),
    "T9": (TR, "return torch.tensor((neg / max(pos, 1.0)) ** 0.5,", "return torch.tensor((neg / max(pos, 1.0)),", "the positive weight is the odds, not its root"),
    "T10": (TR, 'neg = sum(float(((c["gain"] == 0)).sum()) for _, c in cells)', 'neg = sum(float(((c["gain"] <= 0)).sum()) for _, c in cells)', "the excluded count as negatives"),
    "T11": (TR, "    valid = gain >= 0\n    return torch.nn.functional.binary_cross_entropy_with_logits", "    valid = gain > 0\n    return torch.nn.functional.binary_cross_entropy_with_logits", "the pointwise loss sees only the positives"),
    "T12": (TR, "    sel = (s == best) & valid\n", "    sel = (s == best)\n", "a state without a valid neighbourhood has a top one"),
    "T13": (TR, "return (gain * sel).sum(1) / n.clamp(min=1), n > 0", "return (gain * sel).sum(1) / 1.0, n > 0", "a tie adds the gains instead of averaging them"),
    "T14": (TR, "    w = c[\"w\"] * ok\n    return float((w * tg).sum() / w.sum())", "    w = c[\"w\"]\n    return float((w * tg).sum() / w.sum())", "a state without a value is counted"),
    "T15": (TR, "    s = scores.masked_fill(~valid, -float(\"inf\"))", "    s = scores", "an excluded neighbourhood can be ranked first"),
    "T16": (TR, '"cover": pg_of(cover, c)', '"cover": pg_of(c["hand"][..., 1], c)', "the coverage reference is the at-most-one column"),
    "T17": (TR, "    half = n // 2\n    return [j, j + half]", "    half = n // 2 + 1\n    return [j, j + half]", "the folds hold out the wrong cells"),
    "T18": (TR, "    if n % 2 or n < 4:", "    if n < 4:", "an odd number of cells is accepted"),
    "T19": (TR, "tr = [cells[i] for i in range(n) if i not in held]", "tr = [cells[i] for i in range(n)]", "the held-out cells are in the training set"),
    "T20": (TR, "                snaps.append(weights_of(net))", "                snaps[:] = [weights_of(net)]", "only the last epoch is kept"),
    "T21": (TR, "                    pg[cells[i][0]].append(pg_of(scores_of(net, cells[i][1]), cells[i][1]))", "                    pg[cells[i][0]].append(pg_of(scores_of(net, cells[0][1]), cells[0][1]))", "every held-out cell is read as the first cell"),
    "T22": (TR, "        if on_epoch is not None:\n            on_epoch(ep, net)", "        if on_epoch is not None and ep % 2 == 0:\n            on_epoch(ep, net)", "every second epoch is recorded"),
    "T23": (TR, "    if a.cmd != \"selftest\" and os.path.exists(a.out):", "    if False:", "an existing output is overwritten"),
    "T24": (TR, r"(?:([LB])(\d+)c([01])|(H))", r"(?:([LB])(\d+)c([012])|(H))", "a profile switch of 2 is a config"),
    "T25": (TR, "    net = train_net(cells, a.config, a.epochs, a.seed, dev)\n    w = weights_of(net)", "    net = train_net(cells[:-1], a.config, a.epochs, a.seed, dev)\n    w = weights_of(net)", "the final model leaves out the last cell"),
    "T26": (TR, 'return "point" if parse_config(cfg)[0] == "B" else "group"', 'return "point" if parse_config(cfg)[0] == "L" else "group"', "the group loss is trained by the pointwise loss and the other way round"),
    "T27": (TR, "zb = z[torch.arange(B, device=idx.device)[:, None, None], idx].mean(2)", "zb = z[torch.arange(B, device=idx.device)[:, None, None], idx].sum(2)", "the neighbourhood embedding is a sum"),
    "T28": (TR, "hand[..., 5:9] / 10.0 * float(self.cp)]", "hand[..., 5:9] / 10.0]", "the profile switch does nothing"),
    "T29": (TR, "(hand[..., 4] / k)[..., None]", "(hand[..., 4] / (k + 1))[..., None]", "the unrouted share divides by k + 1"),
    "T30": (TR, "z = torch.relu(self.node2(torch.relu(self.node1(X))))", "z = self.node2(torch.relu(self.node1(X)))", "the node embedding has no last relu"),
    "T31": (TR, "return ((hand - self.mean) / self.std) @ self.w", "return (hand - self.mean) @ self.w", "H2 does not divide by the deviation"),
    "T32": (TR, "rows = torch.cat([c[\"hand\"][c[\"valid\"]] for _, c in cells])", "rows = torch.cat([c[\"hand\"].reshape(-1, M2.N_HAND) for _, c in cells])", "the standardisation counts the excluded rows"),
    "T33": (TR, "return rows.mean(0), rows.std(0).clamp(min=1e-6)", "return rows.mean(0), rows.std(0, unbiased=False).clamp(min=1e-6)", "the population deviation, not the sample one"),
    # --- the driver: selection, G-off, parity, freeze
    'R1': (RUN, 'PASS_MEAN = 0.5 ', 'PASS_MEAN = 0.4 ', 'G3c needs only 0.4 run'),
    'R2': (RUN, 'GOFF_SHARE = 0.10 ', 'GOFF_SHARE = 0.05 ', 'G-off needs only five percent'),
    'R3': (RUN, 'PARITY_TOL = 1e-4', 'PARITY_TOL = 1e-3', 'the parity tolerance is 1e-3'),
    'R4': (RUN, '    if lower > 0 and mean >= PASS_MEAN:', '    if lower > 0 or mean >= PASS_MEAN:', 'a pass needs the bound or the mean'),
    'R5': (RUN, '    if lower > 0 or mean >= PASS_MEAN:\n        return "borderline"', '    if lower > 0:\n        return "borderline"', 'a mean over the bar with a low bound is a fail'),
    'R6': (RUN, 'key=lambda i: (mean[i], -i)', 'key=lambda i: (mean[i], i)', 'equal epochs pick the later one'),
    'R7': (RUN, 'return (-score, d, cp)', 'return (-score, -d, cp)', 'equal scores pick the larger d'),
    'R8': (RUN, 'return (-score, d, cp)', 'return (-score, d, -cp)', 'equal scores pick the profile switch on'),
    'R9': (RUN, 'per["H"]["score"] >= per[out["l2_config"]]["score"]', 'per["H"]["score"] > per[out["l2_config"]]["score"]', 'a tie goes to the larger model'),
    'R10': (RUN, '"at_best": {c: p[c][e] for c in cells}', '"at_best": {c: p[c][-1] for c in cells}', "the cell values are the last epoch's"),
    'R11': (RUN, 'bool(s["lower"] > 0 and s["mean"] >= GOFF_SHARE * cover_mean)', 'bool(s["lower"] > 0 or s["mean"] >= GOFF_SHARE * cover_mean)', 'G-off needs the bound or the mean'),
    'R12': (RUN, 's["mean"] >= GOFF_SHARE * cover_mean)', 's["mean"] >= GOFF_SHARE)', 'G-off compares the mean with 0.10, not with a tenth of the coverage value'),
    'R13': (RUN, '"threshold_mean": GOFF_SHARE * cover_mean', '"threshold_mean": GOFF_SHARE', 'the threshold is not scaled'),
    'R14': (RUN, '    if seen != list(range(len(cells))):', '    if False:', 'folds that miss a cell are accepted'),
    'R15': (RUN, 't = {k: v[e].astype(np.float64) for k, v in z.items()}', 't = {k: v[-1].astype(np.float64) for k, v in z.items()}', "every epoch is read with the last epoch's weights"),
    'R16': (RUN, 'else EV.scores_l2(model, data[c])', 'else EV.scores_l2(model, data[cells[0]])', 'every cell is scored as the first cell'),
    'R17': (RUN, 'M2.L2Model(t, d, cp)\n', 'M2.L2Model(t, d, 1 - cp)\n', 'the profile switch is flipped in the recomputation'),
    'R18': (RUN, '    if rest or None in (cvdir, gdir, out):\n        sys.exit(__doc__)\n    if os.path.exists(out):', '    if rest or None in (cvdir, gdir, out):\n        sys.exit(__doc__)\n    if False:', 'the selection file is overwritten'),
    'R19': (RUN, 'diff = max(abs(a_ - b_) for', 'diff = max((a_ - b_) for', 'the torch-numpy difference is signed'),
    'R20': (RUN, '"oracle": EV.cell_pg_oracle(d)}', '"oracle": EV.cell_pg_random(d)}', 'the oracle reference is the random one'),
    'R21': (RUN, 'bce = "B%dc%d" % (d, cp)', 'bce = "B%dc%d" % (d, 1 - cp)', 'the comparison arm has the other profile switch'),
    'R22': (RUN, ' or cv["cells"] != g["cells"]:', ':', 'the comparison table may hold other cells'),
    'R23': (RUN, 'bool(score < g["configs"][g["l2_config"]]["score"])', 'bool(score > g["configs"][g["l2_config"]]["score"])', 'the loss comparison is reversed'),
    'R24': (RUN, '    if rest or None in (cvdir, gdir, goff, out):\n        sys.exit(__doc__)\n    if os.path.exists(out):', '    if rest or None in (cvdir, gdir, goff, out):\n        sys.exit(__doc__)\n    if False:', 'the comparison file is overwritten'),
    'R25': (RUN, 'return 0 if worst <= PARITY_TOL else 3', 'return 0', 'the parity command never fails'),
    'R26': (RUN, 'worst = max(worst, e32)', 'worst = max(worst, e64)', 'the float64 pass is the one compared'),
    'R27': (RUN, '    if not g["passed"]:\n        sys.exit("G-off did not pass', '    if False:\n        sys.exit("G-off did not pass', 'a failed G-off freezes'),
    'R28': (RUN, ' or log["epochs"] != g["configs"][want]["best_epoch"]', '', 'the final training may have any number of epochs'),
    'R29': (RUN, ' or log["trained_on"] != g["cells"]:', ':', 'the final training may leave cells out'),
    'R30': (RUN, '        if log["model"] != mid:', '        if False:', 'the log may name another model'),
    'R31': (RUN, 'want = "H" if name == "H2" else g["l2_config"]', 'want = "H" if name == "H2" else g["M_config"]', 'L2 is trained as the config of M'),
    'R32': (RUN, '"model_id": models[g["M"]]["id"]', '"model_id": models["L2"]["id"]', 'the frozen model is always L2'),
    'R33': (RUN, '"b0_k": b0["k"]', '"b0_k": b2["k"]', 'B0 takes the k of B2'),
    'R34': (RUN, 'cfg = {"M": g["M"], "k": b2["k"]', 'cfg = {"M": g["M"], "k": b0["k"]', 'the learned arms take the k of B0'),
    'R35': (RUN, '(args["cv"], "cv.json"), (args["manifest"], "data-manifest.json")', '(args["cv"], "data-manifest.json"), (args["manifest"], "cv.json")', 'the copied inputs swap names'),
    'R36': (RUN, 'epochs_max=g["epochs"]', 'epochs_max=0', 'the epoch cap is not recorded'),
    'R37': (RUN, '"sha256": B.sha256_file(w), "config"', '"sha256": B.sha256_file(args["goff"]), "config"', "the recorded sha256 is another file's"),
    'R38': (RUN, '    if b0["mode"] != "rand" or b0["k"] != c["b0_k"]:', '    if b0["mode"] != "rand":', "B0's k is not checked against M-3a"),
    'R39': (RUN, '    if b0["mode"] != "rand" or b0["k"] != c["b0_k"]:', '    if b0["k"] != c["b0_k"]:', "B0's mode is not checked against M-3a"),
    'R40': (RUN, '        if B.sha256_file(p) != ent["sha256"]:', '        if False:', 'a changed weights file loads'),
    'R41': (RUN, '        if models[name].id != ent["id"]:', '        if False:', 'a weights file under another id loads'),
    'R42': (RUN, ' or c["model_id"] != c["models"][c["M"]]["id"]:', ':', 'the model id of M is not checked'),
    'R43': (RUN, '    if check_git and not B.frozen_ok(config_path):', '    if False:', 'an uncommitted freeze loads'),
    'R44': (RUN, '"model_ids": {n: c["models"][n]["id"] for n in models}}', '"model_ids": {n: c["model_id"] for n in models}}', "both models carry M's id"),
    'R45': (RUN, '"k": c["k"], "n_draw": c["n_draw"], "M": c["M"]', '"k": c["b0_k"], "n_draw": c["n_draw"], "M": c["M"]', "the frozen k is B0's"),
    # --- the driver: one run and a read
    'R46': (RUN, '    if name not in ("H2", "L2"):', '    if False:', 'an unknown method is run as L2'),
    'R47': (RUN, 'M2.Ls2Scorer(inst, hmodel=models["H2"]) if name == "H2" else', 'M2.Ls2Scorer(inst, hmodel=models["H2"]) if name == "L2" else', "H2 and L2 use each other's model"),
    'R48': (RUN, '    left = budget - (time.perf_counter() - t0)\n', '    t0 = time.perf_counter()\n    left = budget\n', 'the clock starts after the scorer is built'),
    'R49': (RUN, '"over_budget": bool(wall > B.OVER * budget)', '"over_budget": bool(wall > budget)', 'over budget is any overrun'),
    'R50': (RUN, '"over_budget": bool(wall > B.OVER * budget)', '"over_budget": bool(wall > 2 * B.OVER * budget)', 'over budget needs twice the margin'),
    'R51': (RUN, '"k": cfg["k"], "n_draw": cfg["n_draw"], "routed": ev["routed"]', '"k": cfg["k"], "n_draw": 1, "routed": ev["routed"]', 'the record says one neighbourhood'),
    'R52': (RUN, '    info.pop("wall", None)\n', '', "the info keeps the solver's wall"),
    'R53': (RUN, '    for seed in seeds:\n        for m in METHODS:\n            r = run_method', '    for seed in seeds[::-1]:\n        for m in METHODS:\n            r = run_method', 'the seeds are read in reverse'),
    'R54': (RUN, '    b = per_run * n\n', '    b = per_run\n', 'the budget is per run, not per cell'),
    'R55': (RUN, 'rp = run_method(inst, m, cfg, seeds[0], float("inf")', 'rp = run_method(inst, m, cfg, seeds[-1], float("inf")', 'the replay uses another seed'),
    'R56': (RUN, '    if os.path.exists(final):\n        sys.exit("exists: %s" % final)\n    cfg, models = load_frozen(config)', '    cfg, models = load_frozen(config)', 'a cell is read twice'),
    # --- the driver: the gate
    'R57': (RUN, '        if rd["config"] != first or rd["config"]["M"] != cfg_m:', '        if rd["config"] != first:', 'reads of another arm than the frozen M pass'),
    'R58': (RUN, '            if len(runs) != len(seeds):', '            if False:', 'a missing run is not a problem'),
    'R59': (RUN, '                if not run_ok(r):', '                if False:', 'an invalid or over-budget run is not a problem'),
    'R60': (RUN, '                if m != "B0" and (r["k"], r["n_draw"])', '                if False and (r["k"], r["n_draw"])', 'the k and N of the arms are not checked'),
    'R61': (RUN, '                if m != "B0" and (r["k"], r["n_draw"])', '                if True and (r["k"], r["n_draw"])', 'B0 is checked against the k and N of the others'),
    'R62': (RUN, '            if not rd["replay"][m]["equal"]:', '            if False:', 'a replay that differs is not a problem'),
    'R63': (RUN, 'r["routed"] for r in reads[c]["methods"][m]) / len(seeds) for c in cells] for m in METHODS}', 'r["routed"] for r in reads[c]["methods"][m]) / 1 for c in cells] for m in METHODS}', 'the cell value is the sum over seeds'),
    'R64': (RUN, '    V["M"] = V[cfg_m]', '    V["M"] = V["L2"]', 'M is always L2'),
    'R65': (RUN, 'main = stat(diff("M", "B2"))', 'main = stat(diff("M", "B0"))', 'the gate compares M with B0'),
    'R66': (RUN, 'reads[c]["methods"][cfg_m][i]["routed"] - reads[c]["methods"]["B2"][i]["routed"] for c in cells', 'reads[c]["methods"][cfg_m][i]["routed"] - reads[c]["methods"]["B0"][i]["routed"] for c in cells', 'the units are against B0'),
    'R67': (RUN, '["sol"] == reads[c]["methods"]["B2"][i]["sol"])', '["sol"] != reads[c]["methods"]["B2"][i]["sol"])', 'the equal-solution count counts the different ones'),
    'R68': (RUN, 'by_seed.setdefault(as1.parse(c)[2], [])', 'by_seed.setdefault(as1.parse(c)[1], [])', 'the cells are grouped by their size'),
    'R69': (RUN, '/ (len(cells) * len(seeds)) for m in METHODS}', '/ len(cells) for m in METHODS}', 'the iterations are the sum over seeds'),
    'R70': (RUN, 'return (i["score_s"] + i.get("rebuild_s", 0.0)) / r["wall"]', 'return i["score_s"] / r["wall"]', 'the score share leaves out the rebuild'),
    'R71': (RUN, '"weak_power": len(cells) < 10', '"weak_power": len(cells) < 5', 'five cells are strong enough'),
    'R72': (RUN, '"weak_power": len(cells) < 10', '"weak_power": len(cells) <= 10', 'ten cells are weak'),
    'R73': (RUN, '            as1.refuse(os.path.join(root, d))\n', '            pass\n', 'a sealed cell is not refused'),
    'R74': (RUN, '    g["problems"] += freeze_before_reads(config, paths)\n', '', 'the freeze order is not checked'),
    'R75': (RUN, '    return 0 if g["ok"] else 1\n', '    return 0\n', 'a gate with problems exits clean'),
    'R76': (RUN, 'if os.path.getmtime(p) < t_freeze]', 'if os.path.getmtime(p) > t_freeze]', 'a read older than the freeze commit is fine'),
    'R77': (RUN, '    if not B.frozen_ok(config_path):\n        bad.append', '    if False:\n        bad.append', 'a changed freeze directory is fine'),
    'R78': (RUN, '    if r.returncode != 0 or not r.stdout.strip():\n        return ["the frozen', '    if r.returncode != 0:\n        return ["the frozen', 'an uncommitted freeze crashes the check'),
    'R79': (RUN, '    if g["g3c"]["verdict"] == "fail" or not g["ok"]:', '    if g["g3c"]["verdict"] == "fail":', 'a gate with problems may be verified'),
    'R80': (RUN, '    if g["g3c"]["verdict"] == "fail" or not g["ok"]:', '    if not g["ok"]:', 'a failed G3c may be verified'),
    'R81': (RUN, '    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):', '    if False:', 'the ship root is not checked'),
    'R82': (RUN, 'for label, meth in (("b2", "B2"), (m.lower(), m)):', 'for label, meth in (("b2", "B0"), (m.lower(), m)):', 'B0 is verified as b2'),
    'R83': (RUN, 'runs = [r for r in rd["methods"][meth] if r["seed"] == seed]', 'runs = [r for r in rd["methods"][meth] if r["seed"] == 1]', 'the verified seed is always 1'),
    'R84': (RUN, '"lower": m0b_gate.bootstrap_lower(values), "values": list(values)}', '"lower": m0b_gate.bootstrap_lower(values[:-1]), "values": list(values)}', 'the bound leaves out the last cell'),
    'R85': (RUN, '_CFG = re.compile(r"^(?:([LB])(\\d+)c([01])|(H))$")', '_CFG = re.compile(r"^(?:([LB])(\\d+)c([01])|(H))")', 'a config name may have a tail'),
}


def run_tests(rl, scripts, tests):
    """Red test names over the test files (a list); None and the tail of the output when a file did not run at all."""
    env = dict(os.environ, M3_RL=rl, M3_SCRIPTS=scripts, PYTHONDONTWRITEBYTECODE="1")
    env.pop("M0B_RL", None)
    env.pop("M0B_SCRIPTS", None)
    reds = []
    for test in tests:
        try:
            r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", test), "-f"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=env, cwd=REPO, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            reds.append("<hang>")
            continue
        out = r.stdout + r.stderr
        red = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
        if r.returncode != 0 and not red:
            return None, out[-600:]
        reds += red
        if reds:
            break
    return reds, ""


def build_tree(tmp):
    """The copy a mutant is run in: rl/*.py, scripts/*.py, bench/ship, packs and the two frozen configurations the driver reads (M-3a, M-3b)."""
    rl, sc = os.path.join(tmp, "rl"), os.path.join(tmp, "scripts")
    m3_ablate.copy_tree(os.path.join(REPO, "rl"), rl)
    m3_ablate.copy_tree(os.path.join(REPO, "scripts"), sc)
    os.makedirs(os.path.join(tmp, "bench"))
    m3_ablate.copy_tree(os.path.join(REPO, "bench", "ship"), os.path.join(tmp, "bench", "ship"), (".py", ".json"))
    shutil.copytree(os.path.join(REPO, "packs"), os.path.join(tmp, "packs"))
    for d in ("m3a", "m3b"):
        os.makedirs(os.path.join(tmp, "rl", "data", d))
        shutil.copy2(os.path.join(REPO, "rl", "data", d, "config.json"), os.path.join(tmp, "rl", "data", d, "config.json"))
    return rl, sc


def main():
    names = sys.argv[1:] or list(MUT)
    green, bad = [], []
    for tests in sorted({tuple(TESTS[MUT[n][0]]) for n in names}):
        tests = [t for t in tests if os.path.exists(os.path.join(REPO, "tests", t))]
        with tempfile.TemporaryDirectory() as tmp:                      # the unmutated copy: what the mutants are compared with
            rl, sc = build_tree(tmp)
            red0, err = run_tests(rl, sc, tests)
        if red0 != []:
            sys.exit("the unmutated tests %s are not green: %s %s" % (tests, red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl, sc = build_tree(tmp)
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
