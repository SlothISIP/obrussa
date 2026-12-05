"""The mutation table of M-2 (docs/orders/m2-agent-order.md): what tests/test_as_env.py guards.
  python scripts/as2_ablate.py [name ...]        (no names: every mutant)
Each mutant is one text change in rl/as_env.py, rl/as_gen.py, rl/as_run.py, rl/as_learn.py, scripts/as_ei.py, scripts/as2_reads.py or scripts/as2_freeze.py. For each: copy rl/*.py, scripts/*.py,
rl/data/as1/labels.json and bench/ship/families.json to a temporary directory, change the copy, run tests/test_as_env.py (tests/test_as_ei.py for the
driver) against it (AS2_RL and AS2_SCRIPTS name the copies) and
print which tests went red. The tree is never touched. A mutant no test catches stays green and is listed as such; the order says which ones
are documented (the frozen cells in build/as1 are read where they are)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 240
ENV, GEN, RUN, LRN = "rl/as_env.py", "rl/as_gen.py", "rl/as_run.py", "rl/as_learn.py"
EI, RD, FZ = "scripts/as_ei.py", "scripts/as2_reads.py", "scripts/as2_freeze.py"
TESTS = {EI: "test_as_ei.py", RD: "test_as2_reads.py", FZ: "test_as2_reads.py"}          # the test file of a mutated script; every other mutant runs test_as_env.py

# name: (file, old text, new text, what it does)
MUT = {
    # the game
    "G1": (ENV, "        killed = np.concatenate([nb[st.alive[nb]], sb[st.alive[sb]]])", "        killed = np.concatenate([nb[st.alive[nb]], np.array([i])])",
           "a step leaves the run-mates of the chosen candidate alive"),
    "G2": (ENV, "        killed = np.concatenate([nb[st.alive[nb]], sb[st.alive[sb]]])", "        killed = np.concatenate([nb[:0], sb[st.alive[sb]]])",
           "a step leaves the conflict neighbours alive"),
    "G3": (ENV, "        deg = st.deg - np.bincount(np.concatenate(parts), minlength=g.n) if parts else st.deg.copy()", "        deg = st.deg.copy()",
           "the alive degrees are never lowered"),
    "G4": (ENV, "        return State(alive, deg, st.chosen + (int(i),), st.n_alive - len(killed))", "        return State(alive, deg, st.chosen + (int(i),), st.n_alive - 1)",
           "the alive count drops by one per step"),
    "G5": (ENV, "        return int(c[np.argmin(self.g.score[c])])", "        return int(c[0])", "min-kill ties go to the lowest index, not the lowest S"),
    "G6": (ENV, "        return int(c[np.argmin(self.g.score[c])])", "        return int(c[np.argmax(self.g.score[c])])", "min-kill ties go to the highest S"),
    "G7": (ENV, "        c = idx[d == d.min()]", "        c = idx[d == d.max()]", "the rollout takes the most conflicted candidate"),
    "G8": (ENV, "        return self.inst.legalize(sorted(self.solution(st)))", "        return sorted(self.solution(st))", "the final assignment skips the whole-document recheck"),
    "G9": (ENV, "        return st.n_alive == 0", "        return st.n_alive <= 1", "the game ends one candidate early"),
    # the features
    "F1": (ENV, '        o = idx[np.argsort(sc[idx], kind="stable")]', '        o = idx[np.argsort(-sc[idx], kind="stable")]', "the static rank runs from the dearest candidate"),
    "F2": (ENV, "        np.log(sc / run_min(sc)), rank,", "        np.log(sc), rank,", "the score feature is not relative to the run"),
    "F3": (ENV, "        length / run_min(length) - 1.0,", "        length / run_min(length),", "the length feature has no zero for the shortest"),
    "F4": (ENV, "        nfill[i] += 1\n", "        nfill[i] += 2\n", "the number of fill rows is counted twice"),
    "F5": (ENV, "            worst[i] = 3.0\n", "            worst[i] = 2.0\n", "a closed fill row is worth less than the cap"),
    "F6": (ENV, '    k_seq = max(float(inst.pool.get("k", 1)) - 1.0, 1.0)', '    k_seq = max(float(inst.pool.get("k", 1)), 1.0)', "the sequence index is scaled by k, not k - 1"),
    "F7": (ENV, "        rank[order] = np.arange(len(idx)) / max(len(idx) - 1, 1)", "        rank[order] = (len(idx) - 1 - np.arange(len(idx))) / max(len(idx) - 1, 1)",
           "the dynamic rank runs from the most conflicted candidate"),
    "F8": (ENV, "(run_alive[g.runk[idx]] - 1.0) / 10.0", "run_alive[g.runk[idx]] / 10.0", "the run-mates alive include the candidate itself"),
    "F9": (ENV, "G = np.array([len(st.chosen) / g.nr,", "G = np.array([len(st.chosen) / g.n,", "the chosen fraction is divided by the candidates"),
    # the weights
    "W1": (ENV, "h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF", "h = (h * 1099511628213) & 0xFFFFFFFFFFFFFFFF", "the FNV prime is wrong"),
    "W2": (ENV, '    return "as-%016x" % fnv64(data)', '    return "as-%016x" % fnv64(data[:-1])', "the id leaves out the last byte"),
    "W3": (ENV, '"tensors": body}, sort_keys=True, separators=(",", ":")).encode("utf-8")', '"tensors": body}, separators=(",", ":")).encode("utf-8")',
           "the top level of the weight file is not sorted"),
    "W5": (ENV, 'assert d["format"] == FORMAT and d["arch"] == arch(), "weight file of another architecture"', 'assert d["format"] == FORMAT',
           "another architecture is accepted"),
    # the network
    "N1": (ENV, '            h = h + _relu(h @ w["ws.%d.weight" % i].T', '            h = _relu(h @ w["ws.%d.weight" % i].T', "the embedding has no residual"),
    "N2": (ENV, "        self.Am = sp.csr_matrix((np.repeat(inv, self.deg0), self.indices, self.indptr), shape=(n, n))",
           "        self.Am = sp.csr_matrix((np.repeat(np.ones(n), self.deg0), self.indices, self.indptr), shape=(n, n))", "the neighbour mean is a sum"),
    "N3": (ENV, "            gm = (g.Gm @ h) / g.cnt[:, None]", "            gm = (g.Gm @ h)", "the run mean is a sum"),
    "N4": (ENV, '        x = np.concatenate([ctx["h"][idx].mean(0), G])', '        x = np.concatenate([ctx["h"].mean(0), G])', "the value head averages every candidate, alive or not"),
    "N5": (ENV, "    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))", "    return 1.0 / (1.0 + math.exp(x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))",
           "the sigmoid is flipped for positive inputs"),
    "N6": (ENV, '        z = _relu(ctx["Hp"][idx] + D @ ctx["Pd"] + G @ ctx["Pg"])', '        z = _relu(ctx["Hp"][idx] + D @ ctx["Pd"])', "the policy ignores the global features"),
    "N7": (ENV, "        return -(ad - ad.min())", "        return (ad - ad.min())", "the H prior prefers the most conflicted candidate"),
    # the search
    "S1": (ENV, "math.sqrt(pn)", "pn", "the exploration term has no square root"),
    "S2": (ENV, "        return max(root.kids, key=lambda c: (c.N, c.P, -c.act))", "        return max(root.kids, key=lambda c: (c.N, c.P, c.act))", "a pick tie goes to the higher index"),
    "S3": (ENV, "            for _ in range(self.sims):", "            for _ in range(self.sims + 1):", "one simulation too many"),
    "S4": (ENV, "        order = np.lexsort((idx, -lg))[:self.K]", "        order = np.lexsort((idx, -lg))[:self.K + 1]", "K + 1 actions"),
    "S5": (ENV, "        order = np.lexsort((idx, -lg))[:self.K]", "        order = np.lexsort((-idx, -lg))[:self.K]", "equal logits are broken toward the higher index"),
    "S6": (ENV, "self.qmin, self.qmax = min(self.qmin, v), max(self.qmax, v)", "self.qmin, self.qmax = 0.0, 1.0", "the value is not normalised by the values seen"),
    "S7": (ENV, "            return self.lam * self.pol.value(self.ctx, st, idx, G) + (1.0 - self.lam) * r", "            return (1.0 - self.lam) * self.pol.value(self.ctx, st, idx, G) + self.lam * r",
           "the teacher mixes network and rollout the wrong way round"),
    "S8": (ENV, "            return len(game.final(st)) / nr", "            return len(st.chosen) / nr", "a terminal leaf is worth the chosen count, not the recheck's"),
    "S9": (ENV, "        if len(root.kids) > 1:\n            visits", "        if len(root.kids) > 0:\n            visits", "a decision with one action is a sample"),
    "S10": (ENV, '"probs": probs, "dyn": root.D[root.order]', '"probs": probs, "dyn": root.D[:len(root.kids)]', "the dynamic features of a sample are the first rows, not the chosen actions'"),
    "S11": (ENV, "            probs = visits / max(visits.sum(), 1.0)", "            probs = visits", "the sample probabilities are raw counts"),
    "S12": (ENV, "            if rng is not None and move < sample_moves:", "            if move < sample_moves:", "the evaluation draws from the visits, too"),
    # the tools
    "T1": (GEN, "        z = len(sol) / nr", "        z = len(sol) / game.g.n", "the game result is divided by the candidates"),
    "T2": (GEN, "(a.seed * 0x9E3779B97F4A7C15)", "(0 * 0x9E3779B97F4A7C15)", "the seed is ignored"),
    "T3": (GEN, "    acts = np.full((n_s, K), -1, dtype=np.int64)", "    acts = np.full((n_s, K), 0, dtype=np.int64)", "the action padding is candidate 0"),
    "T4": (GEN, "        d[\"y\"] = np.array([1.0 if int(c) in sol else 0.0 for c in g.ids], dtype=np.float32)", "        d[\"y\"] = np.array([0.0 if int(c) in sol else 1.0 for c in g.ids], dtype=np.float32)",
           "the best-known membership is inverted"),
    "T5": (RUN, '        raise SystemExit("refusing the test split")', "        pass", "the evaluation tool does not refuse the test split by name"),
    "T6": (RUN, "    return 25 if runs < 60 else 100 if runs < 150 else 250 if runs < 380 else 500", "    return 25 if runs < 120 else 100 if runs < 150 else 250 if runs < 380 else 500",
           "a 100-run cell is read as a 25-run cell"),
    "T7": (RUN, "\"invalid\": sum(not r[\"valid\"] for r in sub)}", "\"invalid\": 0}", "the summary hides invalid solutions"),
    "T8": (RUN, '"proved": r["bk"]["proved_optimal"], "b_star": r["b_star"]["routed"], "budget_s": r["budget_s"],\n                "routed": r["routed"]}',
           '"proved": r["bk"]["proved_optimal"], "b_star": r["bk"]["routed"], "budget_s": r["budget_s"],\n                "routed": r["routed"]}', "B* is read from BK"),
    "T9": (RUN, "    out = {\"model\": E.model_id(a.weights),", "    out = {\"model\": \"as-0000000000000000\",", "the evaluation names the wrong model"),
    # the trainer
    "L1": (LRN, '            lp = torch.log_softmax(lg, -1).masked_fill(d["acts"] < 0, 0.0)', '            lp = torch.log_softmax(lg, -1)', "the padded actions are not masked out of the loss"),
    "L2": (LRN, '            if a.arm == "EB":', '            if a.arm == "E":', "the arms swap their auxiliary loss"),
    "L3": (LRN, "    if a.init:\n        load_into(net, a.init)", "    if False:\n        load_into(net, a.init)", "the initial weights are not loaded"),
    "L4": (LRN, "    val = (1.0 / deg.clamp(min=1).to(dtype)).repeat_interleave(deg)", "    val = torch.ones(int(deg.sum()), device=dev, dtype=dtype)", "the trainer's neighbour mean is a sum"),
    "L5": (LRN, '            h = h + torch.relu(self.ws[i](h) + self.wn[i](nb) + self.wg[i](gm)[gr["runk"]])', '            h = h + torch.relu(self.ws[i](h) + self.wn[i](nb))',
           "the trainer's embedding has no run mean"),
    "L6": (LRN, "        x = torch.cat([hk, dyn, glob[:, None, :].expand(-1, acts.shape[1], -1)], -1)", "        x = torch.cat([hk, glob[:, None, :].expand(-1, acts.shape[1], -1), dyn], -1)",
           "the trainer's policy input is in another order"),
    "L7": (LRN, "        hm = (alive @ h) / alive.sum(1, keepdim=True).clamp(min=1.0)", "        hm = (alive @ h) / h.shape[0]", "the trainer's value head divides by every candidate"),
    "L8": (LRN, 'target = {"z": d["z"], "q": d["q"], "mix": 0.5 * (d["z"] + d["q"])}[a.value_target]', 'target = {"z": d["q"], "q": d["z"], "mix": 0.5 * (d["z"] + d["q"])}[a.value_target]',
           "the value targets z and q are swapped"),
    "L9": (LRN, 'target = {"z": d["z"], "q": d["q"], "mix": 0.5 * (d["z"] + d["q"])}[a.value_target]', 'target = {"z": d["z"], "q": d["q"], "mix": d["z"]}[a.value_target]',
           "the mixed value target is the game result"),
    "T10": (GEN, '"z": np.array([s["z"] for s in rows]), "q": np.array([s["q"] for s in rows])}', '"z": np.array([s["z"] for s in rows]), "q": np.array([s["z"] for s in rows])}',
            "the sample file stores the game result as the search value"),
    "H1": (ENV, "            if h not in order:\n                order[-1] = h", "            if False:\n                order[-1] = h", "the anchor never adds the min-kill choice"),
    "H2": (ENV, "                order[-1] = h", "                order[0] = h", "the anchor displaces the best-prior action"),
    "H3": (GEN, "sample_moves=10, anchor=a.anchor)", "sample_moves=10)", "the teach tool drops --anchor"),
    "S13": (ENV, '"glob": root.G, "q": root.W / max(root.N, 1)})', '"glob": root.G, "q": root.v})', "the search value of a sample is the root's own, not the mean of its simulations"),
    # the expert-iteration driver (tests/test_as_ei.py)
    "D1": (EI, '    if ref is None or h["val100"] > ref + min_gain:', '    if ref is None or h["val100"] >= ref + min_gain:', "a gain of exactly the threshold is an improvement"),
    "D2": (EI, 'history[i]["val25"], -i))', 'history[i]["val25"], i))', "a tie between rounds goes to the later one"),
    "D3": (EI, "    return best, since >= patience", "    return best, since > patience", "one round more than the patience"),
    "D4": (EI, 'return [c for c in as1.cells() if c["split"] == "fit"]', 'return [c for c in as1.cells() if c["split"] != "test"]', "the training cells include the validation cells"),
    "D5": (EI, "return g25 if runs < 60 else g100", "return g25 if runs < 150 else g100", "a 100-run cell plays the 25-run number of games"),
    "D6": (EI, "str(args.epochs0 if init is None else args.epochs)", "str(args.epochs if init is None else args.epochs0)", "the epochs of round 0 and of the later rounds swap"),
    "D7": (EI, '"--sims", str(args.sims), "--seed", str(rnd),', '"--sims", str(args.sims), "--seed", "0",', "every round plays with the seed of round 0"),
    "D8": (EI, '        if weights:\n            cmd += ["--weights", weights]', '        if False:\n            cmd += ["--weights", weights]', "the teacher never uses the network"),
    "D9": (EI, "        prev = w\n", "        prev = None\n", "a round starts again from the H teacher and from scratch"),
    "D11": (EI, '"--sims", str(args.eval_sims),', '"--sims", str(args.sims),', "the evaluation uses the teacher's number of simulations"),
    "D12": (EI, 'str(games_for(c["runs"], args.games25, args.games100))', "str(args.games25)", "every cell plays the 25-run number of games"),
    "D14": (EI, "        if not os.path.exists(w):\n", "        if True:\n", "a finished round is recomputed on resume"),
    "D16": (EI, "        if stop:\n            break", "        if False:\n            break", "the run never stops early"),
    "D19": (EI, "range(rnd + 1) if a.aggregate else [rnd]", "[rnd]", "--aggregate trains on the last round only"),
    "D20": (EI, '        if args.anchor:\n            cmd += ["--anchor"]', '        if False:\n            cmd += ["--anchor"]', "the driver never passes --anchor"),
    "D21": (EI, "range(rnd + 1) if a.aggregate else [rnd]", "range(rnd + 1)", "the rounds always aggregate"),
    "D18": (EI, '"--cell", c["name"], "--labels", LABELS,', '"--cell", c["name"],', "the graphs are made without the best known assignment"),
    "D22": (EI, '"--sharpen", str(args.sharpen), ', "", "the driver never passes --sharpen"),
    "D23": (EI, '"--value-target", args.value_target, ', "", "the driver never passes --value-target"),
    # the target sharpening of the trainer (tests/test_as_env.py)
    "P1": (LRN, "        if sharpen != 1.0:", "        if False:", "the visit fractions are never sharpened"),
    "P2": (LRN, '            cat["probs"] /= cat["probs"].sum(1, keepdims=True)', '            cat["probs"] /= 1.0', "the sharpened fractions are not renormalised"),
    "P3": (LRN, '            cat["probs"] = cat["probs"] ** sharpen', '            cat["probs"] = cat["probs"] ** (1.0 / sharpen)', "the power is inverted"),
    "P4": (LRN, '"sharpen": a.sharpen,', '"sharpen": 1.0,', "the training log records no sharpening"),
    # the reads (tests/test_as2_reads.py)
    "R1": (RD, '("runs", "routed", "valid", "sol", "work", "budget_s", "label")', '("runs", "routed", "valid", "work", "budget_s", "label")', "the determinism check ignores the solution"),
    "R2": (RD, '("runs", "routed", "valid", "sol", "work", "budget_s", "label")', '("runs", "routed", "valid", "sol", "budget_s", "label")', "the determinism check ignores the work counters"),
    "R3": (RD, '(agent - bstar) / room', '(agent - bk) / room', "the closure starts from the best known assignment"),
    "R4": (RD, 'bool(s["gap_bk_pct"] <= G3A_LIMIT_PCT)', 'bool(s["gap_bk_pct"] < G3A_LIMIT_PCT)', "exactly five percent fails G3a"),
    "R5": (RD, 'closure"] >= CLOSURE_MIN', 'closure"] > CLOSURE_MIN', "exactly the registered closure fails G3b"),
    "R6": (RD, ' and s["vs_b_star"] and s["vs_b_star"]["lower"] > 0)', ')', "G3b needs no bound above zero"),
    "R7": (RD, 'd.append(r["routed"] - base)', 'd.append(base - r["routed"])', "the paired difference runs from the baseline to the agent"),
    "R8": (RD, '"lower": float(bootstrap_lower([float(x) for x in d]))', '"lower": float(np.mean(d))', "the lower bound is the mean"),
    "R9": (RD, 'return 25 if runs < 60 else', 'return 25 if runs < 26 else', "a 27-run cell is a 100-run cell"),
    "R10": (RD, '"wins": int(sum(x > 0 for x in d))', '"wins": int(sum(x >= 0 for x in d))', "a tie is a win"),
    "R11": (RD, '"gap_bk_pct": 100.0 * (bk - agent) / bk', '"gap_bk_pct": 100.0 * (bstar - agent) / bstar', "the gap is taken from B*"),
    "R12": (RD, 'base = r["label"]["b_star"] if ref == "b_star" else r["label"]["routed"].get(ref)', 'base = r["label"]["b_star"] if ref == "b_star" else r["label"]["routed"].get(ref, 0)', "a baseline a label lacks counts as zero"),
    "R13": (RD, '"invalid": int(sum(not r["valid"] for r in rows))', '"invalid": int(sum(r["valid"] for r in rows))', "the invalid count counts the valid ones"),
    "R14": (RD, '        return 0 if not diff else 1', '        return 0', "the determinism command never fails"),
    "R15": (RD, '    for name in sorted(set(ca) ^ set(cb)):', '    for name in sorted(set(ca) & set()):', "a cell only one file has is no difference"),
    # the freezing (tests/test_as2_reads.py)
    "Z1": (FZ, "if best is None or key > best[0]:", "if best is None or key >= best[0]:", "a tie between arms goes to the later one"),
    "Z2": (FZ, 'key = (rec["val100"], rec["val25"])', 'key = (rec["val100"], 0)', "the 25-run mean never breaks a tie"),
    "Z3": (FZ, 'key = (rec["val100"], rec["val25"])', 'key = (rec["val25"], rec["val100"])', "the 25-run mean decides first"),
    "Z4": (FZ, "if mid != rj[\"selected_model\"] or mid != rec[\"model\"]:", "if False:", "weights that are not the selected ones are copied"),
    "Z5": (FZ, '"selected_round": rj["selected_round"],', '"selected_round": 0,', "the manifest records round 0 as selected"),
    "Z6": (FZ, '"rounds": [{k: r.get(k) for k in ("round", "model", "val100", "val25", "fit100", "invalid")} for r in rj["rounds"]],', '"rounds": [dict(r) for r in rj["rounds"]],', "the manifest keeps every key of the round records"),
    "Z7": (FZ, '"args": {k: rj["args"].get(k) for k in KEPT_ARGS}}', '"args": rj["args"]}', "the manifest keeps every option of the run"),
    "Z8": (FZ, 'man = {"format": FORMAT, "arms": {}, "labels_sha256": sha256(labels)}', 'man = {"format": FORMAT, "arms": {}, "labels_sha256": ""}', "the manifest records no label hash"),
    "Z9": (FZ, "        shutil.copyfile(control, dst)", "        pass", "the control is not copied"),
    "Z10": (FZ, 'man["selected_arm"] = winner(chosen)', 'man["selected_arm"] = chosen[0][0]', "the first arm is always the selected one"),
}


def run_tests(rl, scripts=None, test="test_as_env.py"):
    env = dict(os.environ, AS2_RL=rl, PYTHONDONTWRITEBYTECODE="1")
    if scripts:
        env["AS2_SCRIPTS"] = scripts
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(REPO, "tests", test)], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, cwd=REPO, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return ["<hang>"], ""
    out = r.stdout + r.stderr
    red = re.findall(r"^(?:FAIL|ERROR): (\w+)", out, re.M)
    if r.returncode != 0 and not red:
        return None, out[-600:]
    return red, ""


def make_tree(tmp):
    """rl/*.py and what they read next to themselves: the label file and the registry."""
    rl = os.path.join(tmp, "rl")
    os.makedirs(os.path.join(rl, "data", "as1"))
    os.makedirs(os.path.join(tmp, "bench", "ship"))
    os.makedirs(os.path.join(tmp, "scripts"))
    for n in os.listdir(os.path.join(REPO, "scripts")):
        if n.endswith(".py"):
            shutil.copy2(os.path.join(REPO, "scripts", n), os.path.join(tmp, "scripts", n))
    for n in os.listdir(os.path.join(REPO, "rl")):
        if n.endswith(".py"):
            shutil.copy2(os.path.join(REPO, "rl", n), os.path.join(rl, n))
    shutil.copy2(os.path.join(REPO, "rl", "data", "as1", "labels.json"), os.path.join(rl, "data", "as1", "labels.json"))
    shutil.copy2(os.path.join(REPO, "bench", "ship", "families.json"), os.path.join(tmp, "bench", "ship", "families.json"))
    return rl


def main():
    names = sys.argv[1:] or list(MUT)
    green, bad = [], []
    for test in sorted({TESTS.get(MUT[n][0], "test_as_env.py") for n in names}):
        red0, err = run_tests(os.path.join(REPO, "rl"), os.path.join(REPO, "scripts") if test != "test_as_env.py" else None, test)
        if red0 != []:
            sys.exit("the unmutated tests are not green: %s %s" % (red0, err))
    for n in names:
        rel, old, new, why = MUT[n]
        with tempfile.TemporaryDirectory() as tmp:
            rl = make_tree(tmp)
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
            red, err = run_tests(rl, os.path.join(tmp, "scripts") if rel in TESTS else None, TESTS.get(rel, "test_as_env.py"))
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
