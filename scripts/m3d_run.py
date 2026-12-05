"""M-3d driver: the offline gates G-B3 and G-L3, the freeze, the official reads and the gates G3d and G3e (docs/orders/m3d-screen-order.md).
  python scripts/m3d_run.py check <root>:<cell> ...
        the integrity of built cells (the M-3a check)
  python scripts/m3d_run.py select --groups <replay dir> --manifest <replay manifest.json> --out <goff.json> --weights-out <h3.json>
        the twelve spent cells: the proxy gain of random, B2, B3, L3 (the leave-one-cell-out H3) and the oracle, the costs, the gain rates, the gates
        G-B3 and G-L3 (section 4.6), the final H3 trained on all twelve cells; refuses a replay file that is not the manifest's (D2)
  python scripts/m3d_run.py freeze --goff <goff.json> --h3 <h3.json> --manifest <replay manifest.json> --out <rl/data/m3d>
        the frozen directory: config.json, the weights under their id, goff.json, the data manifest; refuses unless a gate passed
  python scripts/m3d_run.py read <root> <cell> <name> [--config rl/data/m3d/config.json] [--out <dir>] [--budget-per-run 0.1]
        B2 and the frozen arms (B3, L3) on one cell, seeds 1, 2, 3 in this order, then a replay (no clock) of the seed-1 run of each
        -> <out or root>/<cell>/m3d.<name>.json. Refuses unless rl/data/m3d is committed and unchanged; refuses a second read of a cell.
  python scripts/m3d_run.py gate <out.json> --root <root> --reads <dir> --name <name> [--config rl/data/m3d/config.json]
        G3d (L3 against the stronger non-learned arm read) and G3e (B3 against B2), the report items, the integrity of the reads
  python scripts/m3d_run.py verify <root> <cell> <name> [--seed 1] [--out <dir>] --gate <g3d.json>
        the kernel's AssignCheck on the B2 and the read arms' assignments of one read (SHIP_ROOT must be <root>); refused unless section 4.9 holds
Cells are loaded through rl/as1.load_cell, which refuses a sealed test cell. One thread, one run at a time: the budgets are wall seconds
(run the official stages on an idle machine). A run's budget covers its preprocessing, the scorer's construction and the min-kill start; the
instance and the weights are loaded before the clock starts. Nothing here draws a path or makes a coordinate."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls3_eval as E3  # noqa: E402
import ls3_model as LS3  # noqa: E402
import m0b_gate  # noqa: E402
import m3_run as MR  # noqa: E402
import m3b_run as B  # noqa: E402
import m3d_groups as G  # noqa: E402

ARMS = ("B2", "B3", "L3")
READ_SEEDS = B.READ_SEEDS
PASS_MEAN = 0.5                              # G3d: the mean of L3 - R must be at least this many runs
GATE_SHARE = 0.10                            # G-B3, G-L3: the mean gain over the reference must be at least this share of the reference rate
M_CASCADE = LS3.M_CASCADE
FROZEN = os.path.join(REPO, "rl", "data", "m3d")
CONFIG = os.path.join(FROZEN, "config.json")
B2_CONFIG = B.CONFIG
DESIGN_SEEDS = (8, 9)
GATE_SEEDS = (10, 11)
SPENT = (("build/m0b", "f1-n500-s9"), ("build/m0b", "f3-n500-s9"), ("build/m0b", "f5-n500-s9"),
         ("build/m3", "f1-n500-s10"), ("build/m3", "f3-n500-s10"), ("build/m3", "f5-n500-s10"),
         ("build/m3b", "f1-n500-s8"), ("build/m3b", "f3-n500-s8"), ("build/m3b", "f5-n500-s8"),
         ("build/m3b", "f1-n500-s11"), ("build/m3b", "f3-n500-s11"), ("build/m3b", "f5-n500-s11"))     # the order of M-3c section 4.3: the cell index
JUDGING = tuple("f%d-n500-s%d" % (f, s) for s in (12, 13, 14, 15) for f in (1, 3, 5))


def opt(rest, name, default, cast=int):
    return MR.opt(rest, name, default, cast)


def stat(values):
    return {"mean": sum(values) / len(values), "lower": m0b_gate.bootstrap_lower(values), "values": list(values)}


def cell_role(cell):
    """design (seeds 8, 9: the cells the features and the cut were chosen on), gate (seeds 10, 11) or other."""
    seed = as1.parse(cell)[2]
    return "design" if seed in DESIGN_SEEDS else "gate" if seed in GATE_SEEDS else "other"


def spent_name(root, cell):
    return "%s.%s" % (os.path.basename(os.path.normpath(root)), cell)


# ---------------------------------------------------------------------------------------------------------------------------- the gates
def gate_stat(delta, ref, roles):
    """One offline gate (section 4.6). delta, ref: the per-cell rate difference and the reference arm's rate; roles: the cell roles. The gate passes
    when the lower bound over the cells is above 0 and the mean is at least GATE_SHARE of the reference mean, and the mean over the gate cells
    (seeds 10, 11) is at least GATE_SHARE of the reference mean over the same cells."""
    s = stat(delta)
    ref_mean = sum(ref) / len(ref)
    sel = [i for i, r in enumerate(roles) if r == "gate"]
    des = [i for i, r in enumerate(roles) if r == "design"]
    gate_mean = sum(delta[i] for i in sel) / len(sel)
    gate_ref = sum(ref[i] for i in sel) / len(sel)
    s.update({"ref_mean": ref_mean, "threshold_mean": GATE_SHARE * ref_mean, "relative_gain": s["mean"] / ref_mean,
              "gate_cells_mean": gate_mean, "gate_cells_ref_mean": gate_ref, "gate_cells_threshold": GATE_SHARE * gate_ref,
              "design_cells_mean": sum(delta[i] for i in des) / len(des),
              "passed": bool(s["lower"] > 0 and s["mean"] >= GATE_SHARE * ref_mean and gate_mean >= GATE_SHARE * gate_ref)})
    return s


def analyse(names, data, m=M_CASCADE):
    """The offline table and the gates G-B3 and G-L3 for the cells `names` (in the order that fixes the draw orders), data: their replay arrays.
    Returns (the result dict, the final H3 tensors, the leave-one-out tensors)."""
    n = len(names)
    roles = [cell_role(c.split(".", 1)[1]) for c in names]
    ds = list(data)
    perms = [E3.perms(i, *ds[i]["gain"].shape) for i in range(n)]
    loco = E3.loco(ds)
    nine = [E3.fit_linear(ds[:i] + ds[i + 1:], range(9)) for i in range(n)]
    table = {}
    for i, c in enumerate(names):
        d, p = ds[i], perms[i]
        zeros = np.zeros(d["gain"].shape)
        h3 = LS3.H3Model(loco[i][0])
        cost = E3.costs(d, m)
        nm, ns, nw, _ = nine[i]
        sc9 = E3.scores_linear(d, range(9), nm, ns, nw)
        row = {"random": E3.cell_pg(d, p, zeros, None), "cover": E3.cell_pg_cover(d, p), "b3": E3.cell_pg(d, p, E3.scores_hand_rule(d), m),
               "l3": E3.cell_pg(d, p, E3.scores_h3(h3, d), m), "oracle": EV.cell_pg_oracle(d), "oracle_cascade": E3.cell_pg_oracle_in_cascade(d, p, m),
               "nine": E3.cell_pg(d, p, sc9, None), "nine_cascade": E3.cell_pg(d, p, sc9, m), "role": roles[i], "costs": cost}
        row["rate"] = {"B2": E3.pgr(row["cover"], cost["c0"], 0.0), "B3": E3.pgr(row["b3"], cost["c0"], cost["s"]),
                       "L3": E3.pgr(row["l3"], cost["c0"], cost["s"])}
        table[c] = row
    rate = {a: [table[c]["rate"][a] for c in names] for a in ARMS}
    gb3 = gate_stat([x - y for x, y in zip(rate["B3"], rate["B2"])], rate["B2"], roles)
    ref = "B3" if gb3["passed"] else "B2"
    gl3 = gate_stat([x - y for x, y in zip(rate["L3"], rate[ref])], rate[ref], roles)
    gl3["ref"] = ref
    final, info = E3.fit_h3(ds)
    mean = lambda key: sum(table[c][key] for c in names) / n          # noqa: E731
    g_col = LS3.H3_NAMES.index("g_gain")
    res = {"cells": list(names), "roles": roles, "M": m, "perm_seed": E3.PERM_SEED, "n_perm": E3.N_PERM, "seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS,
           "table": table, "rate": rate, "means": {k: mean(k) for k in ("random", "cover", "b3", "l3", "oracle", "oracle_cascade", "nine", "nine_cascade")},
           "g_b3": gb3, "g_l3": gl3, "passed": bool(gb3["passed"] or gl3["passed"]), "arms": ["B2"] + (["B3"] if gb3["passed"] else []) +
           (["L3"] if gl3["passed"] else []),
           "random_below_cover": sum(1 for c in names if table[c]["random"] < table[c]["cover"]),
           "final": {"features": LS3.H3_NAMES, "w": [float(x) for x in final["w"]], "mean": [float(x) for x in final["mean"]],
                     "std": [float(x) for x in final["std"]], "fit": info},
           "loco": {"w": [[float(x) for x in t["w"]] for t, _ in loco], "g_gain_weight_range": [min(float(t["w"][g_col]) for t, _ in loco),
                                                                                                max(float(t["w"][g_col]) for t, _ in loco)],
                    "fit_success": [bool(i["success"]) for _, i in loco], "nine_fit_success": [bool(x[3]["success"]) for x in nine]}}
    return res, final


def load_replays(groups_dir, manifest, cells=SPENT):
    """(names, data): the replay files of `cells` in order, each with the sha256 and the D2 verdict of the manifest (stop S3 otherwise)."""
    names, data = [], []
    for root, cell in cells:
        name = spent_name(root, cell)
        ent = manifest["cells"].get(name)
        if ent is None:
            sys.exit("the manifest has no cell %s" % name)
        path = G.G3C.group_path(groups_dir, root, cell)
        if not ent["d2_ok"]:
            sys.exit("%s fails D2 in the manifest" % name)
        if G.sha256_file(path) != ent["sha256"]:
            sys.exit("%s is not the file of the manifest" % name)
        names.append(name)
        data.append(EV.load(path)[0])
    return names, data


def print_select(r):
    for c in r["cells"]:
        t = r["table"][c]
        print("  %-18s %-6s random %.5f cover %.5f B3 %.5f L3 %.5f oracle %.5f | rate B2 %.5f B3 %.5f L3 %.5f  (S %.1f ms, C0 %.0f ms)" % (
            c, t["role"], t["random"], t["cover"], t["b3"], t["l3"], t["oracle"], t["rate"]["B2"], t["rate"]["B3"], t["rate"]["L3"],
            1e3 * t["costs"]["s"], 1e3 * t["costs"]["c0"]))
    print("  means: " + "  ".join("%s %.5f" % (k, v) for k, v in r["means"].items()))
    for key, label in (("g_b3", "G-B3  B3 - B2"), ("g_l3", "G-L3  L3 - %s" % r["g_l3"]["ref"])):
        g = r[key]
        print("%s: mean %.5f lower %.5f  need mean >= %.5f  gate cells %.5f (need %.5f)  design cells %.5f  -> %s" % (
            label, g["mean"], g["lower"], g["threshold_mean"], g["gate_cells_mean"], g["gate_cells_threshold"], g["design_cells_mean"],
            "PASSES" if g["passed"] else "FAILS"))
    print("-> %s" % ("arms to read: %s" % " ".join(r["arms"]) if r["passed"] else "S-off: both gates fail, the judging cells are not read"))


def cmd_select(a):
    rest = list(a)
    groups = opt(rest, "--groups", None, str)
    manifest = opt(rest, "--manifest", None, str)
    out = opt(rest, "--out", None, str)
    wout = opt(rest, "--weights-out", None, str)
    if rest or None in (groups, manifest, out, wout):
        sys.exit(__doc__)
    for p in (out, wout):
        if os.path.exists(p):
            sys.exit("exists: %s" % p)
    with open(manifest, encoding="utf-8") as f:
        mf = json.load(f)
    names, data = load_replays(groups, mf)
    r, final = analyse(names, data)
    LS3.save_h3(wout, final)
    r["final"]["model_id"] = LS3.file_id(wout)
    r["final"]["weights_sha256"] = B.sha256_file(wout)
    r["manifest_sha256"] = B.sha256_file(manifest)
    print_select(r)
    print("final H3 %s  g_gain weight %.4f  (leave-one-out range %.4f .. %.4f)" % (
        r["final"]["model_id"], r["final"]["w"][-1], *r["loco"]["g_gain_weight_range"]))
    MR.write_new(out, r)
    return 0


# ------------------------------------------------------------------------------------------------------------------------------ freeze
def cmd_freeze(a):
    rest = list(a)
    args = {n: opt(rest, "--" + n, None, str) for n in ("goff", "h3", "manifest", "out")}
    if rest or None in args.values():
        sys.exit(__doc__)
    if os.path.exists(args["out"]):
        sys.exit("exists: %s" % args["out"])
    with open(args["goff"], encoding="utf-8") as f:
        g = json.load(f)
    if not g["passed"]:
        sys.exit("neither gate passed: nothing is frozen")
    mid = LS3.file_id(args["h3"])
    if mid != g["final"]["model_id"] or B.sha256_file(args["h3"]) != g["final"]["weights_sha256"]:
        sys.exit("the weights file is not the final model of %s" % args["goff"])
    if B.sha256_file(args["manifest"]) != g["manifest_sha256"]:
        sys.exit("the replay manifest is not the one %s was made from" % args["goff"])
    with open(B2_CONFIG, encoding="utf-8") as f:
        b2 = json.load(f)
    os.makedirs(args["out"])
    for src, dst in ((args["h3"], mid + ".json"), (args["goff"], "goff.json"), (args["manifest"], "data-manifest.json")):
        with open(src, "rb") as f, open(os.path.join(args["out"], dst), "wb") as o:
            o.write(f.read())
    cfg = {"k": b2["k"], "n_draw": b2["n_draw"], "M": g["M"], "arms": g["arms"], "model_id": mid, "weights_file": mid + ".json",
           "weights_sha256": g["final"]["weights_sha256"],
           "g_off": {"g_b3": {k: g["g_b3"][k] for k in ("mean", "lower", "passed", "gate_cells_mean")},
                     "g_l3": {k: g["g_l3"][k] for k in ("mean", "lower", "passed", "gate_cells_mean", "ref")}},
           "goff_sha256": B.sha256_file(args["goff"]), "data_manifest_sha256": g["manifest_sha256"]}
    with open(os.path.join(args["out"], "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
    print("frozen %s: arms %s, H3 %s" % (args["out"], " ".join(g["arms"]), mid))
    return 0


# -------------------------------------------------------------------------------------------------------------------------------- read
def load_frozen(config_path=None, b2_path=None, check_git=True):
    """(cfg, H3Model): the frozen configuration and the weights it names (sha256 and id checked); k and N must be those of B2."""
    config_path = config_path or CONFIG
    with open(config_path, encoding="utf-8") as f:
        c = json.load(f)
    with open(b2_path or B2_CONFIG, encoding="utf-8") as f:
        b2 = json.load(f)
    if (c["k"], c["n_draw"]) != (b2["k"], b2["n_draw"]):
        sys.exit("the frozen k and N are not those of B2: %s" % ((c["k"], c["n_draw"]),))
    if c["M"] != M_CASCADE or c["arms"][:1] != ["B2"] or any(x not in ARMS for x in c["arms"]) or len(set(c["arms"])) != len(c["arms"]):
        sys.exit("the frozen arms or cut are not the pre-registered ones: %s" % ((c["M"], c["arms"]),))
    p = os.path.join(os.path.dirname(os.path.abspath(config_path)), c["weights_file"])
    if B.sha256_file(p) != c["weights_sha256"]:
        sys.exit("the weights file does not match the frozen sha256: %s" % p)
    model = LS3.H3Model.load(p)
    if model.id != c["model_id"]:
        sys.exit("the weights file has the id %s, the configuration names %s" % (model.id, c["model_id"]))
    if check_git and not B.frozen_ok(config_path):
        sys.exit("%s is not committed and unchanged: freeze before reading (D5)" % os.path.dirname(config_path))
    return {"k": c["k"], "n_draw": c["n_draw"], "M": c["M"], "arms": list(c["arms"]), "model_id": c["model_id"]}, model


def run_method(inst, name, cfg, seed, budget, h3, max_iters=None, skip=()):
    """One run of B2, B3 or L3: the record of rl/m3b_run.run_method. B2 is that function; B3 and L3 are B2 with the cascade scorer, whose
    construction is inside the budget."""
    if name == "B2":
        return B.run_method(inst, "B2", cfg, seed, budget, None, max_iters=max_iters, skip=skip)
    if name not in ("B3", "L3"):
        raise ValueError("method %r" % (name,))
    t0 = time.perf_counter()
    scorer = LS3.CascadeScorer(inst, h3 if name == "L3" else None, cfg["M"])
    left = budget - (time.perf_counter() - t0)
    sol, info = L2.lns2(inst, left, cfg["k"], cfg["n_draw"], scorer, seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL, max_iters=max_iters,
                        skip_iters=skip)
    wall = time.perf_counter() - t0
    ev = inst.evaluate(sol)
    info = dict(info)
    info.pop("wall", None)
    return {"method": name, "seed": seed, "k": cfg["k"], "n_draw": cfg["n_draw"], "routed": ev["routed"], "cost": round(ev["cost"], 3),
            "valid": bool(ev["valid"]), "wall": round(wall, 3), "over_budget": bool(wall > B.OVER * budget), "info": info, "sol": sorted(sol)}


def read_cell(inst, cell, cfg, h3, per_run=0.1, seeds=READ_SEEDS, log=print):
    """The frozen arms on one instance: seeds in order, B2 B3 L3 within a seed; then the replay of the first seed of each arm."""
    arms = cfg["arms"]
    n = len(inst.runs)
    b = per_run * n
    res = {"cell": cell, "runs": n, "budget_s": b, "sub_det": B.SUB_DET, "sub_wall": B.SUB_WALL, "seeds": list(seeds),
           "config": {k: cfg[k] for k in ("k", "n_draw", "M", "arms", "model_id")}, "methods": {m: [] for m in arms}, "replay": {}}
    for seed in seeds:
        for m in arms:
            r = run_method(inst, m, cfg, seed, b, h3)
            res["methods"][m].append(r)
            i = r["info"]
            log("  seed %d %-2s  routed %4d (start %4d)  valid %s  wall %6.2f s%s  iters %5d  gain %3d  time_cut %d  legalized %d" % (
                seed, m, r["routed"], i["start"], r["valid"], r["wall"], "  OVER BUDGET" if r["over_budget"] else "", i["iters"],
                i["gain"], i["time_cut"], i["legalized"]))
    for m in arms:
        first = res["methods"][m][0]
        t0 = time.perf_counter()
        rp = run_method(inst, m, cfg, seeds[0], float("inf"), h3, max_iters=first["info"]["iters"], skip=first["info"]["cut_iters"])
        res["replay"][m] = {"equal": rp["sol"] == first["sol"], "routed": rp["routed"], "wall": round(time.perf_counter() - t0, 3)}
        log("  replay %-2s %s (routed %d)" % (m, "equal" if res["replay"][m]["equal"] else "DIFFERENT", rp["routed"]))
    return res


def cmd_read(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = list(a[3:])
    config = opt(rest, "--config", CONFIG, str)
    out = opt(rest, "--out", root, str)
    per_run = opt(rest, "--budget-per-run", 0.1, float)
    if rest:
        sys.exit(__doc__)
    final = os.path.join(out, cell, "m3d.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg, h3 = load_frozen(config)
    inst, pool, tab = as1.load_cell(root, cell)
    print("%s: %d runs, %d candidates, budget %.1f s, k %d N %d M %d, arms %s, H3 %s" % (
        cell, len(inst.runs), len(inst.ids), per_run * len(inst.runs), cfg["k"], cfg["n_draw"], cfg["M"], " ".join(cfg["arms"]), cfg["model_id"]), flush=True)
    res = read_cell(inst, cell, cfg, h3, per_run, log=lambda s: print(s, flush=True))
    res["head"] = B.head_commit()
    MR.write_new(final, res)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------- gate
def classify_d(mean, lower):
    """G3d: pass when the lower bound is above 0 and the mean is at least half a run; a borderline when only one of the two holds."""
    if lower > 0 and mean >= PASS_MEAN:
        return "pass"
    if lower > 0 or mean >= PASS_MEAN:
        return "borderline"
    return "fail"


def classify_e(lower):
    """G3e: pass when the lower bound is above 0 (the rule of the M-3b ladder)."""
    return "pass" if lower > 0 else "fail"


def run_ok(r):
    return B.run_ok(r)


def share(r):
    i = r["info"]
    if "score_s" not in i:
        return None
    return (i["score_s"] + i.get("rebuild_s", 0.0)) / r["wall"] if r["wall"] > 0 else None


def freeze_before_reads(config_path, read_paths):
    """Problems (stop S5): a read file older than the freeze commit, or the frozen directory changed since it."""
    d = os.path.dirname(os.path.abspath(config_path))
    r = subprocess.run(["git", "-C", REPO, "log", "-1", "--format=%ct", "--", d], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return ["the frozen directory has no commit"]
    t_freeze = int(r.stdout.strip())
    bad = ["%s was written before the freeze commit" % os.path.basename(os.path.dirname(p)) for p in read_paths if os.path.getmtime(p) < t_freeze]
    if not B.frozen_ok(config_path):
        bad.append("the frozen directory is not committed and unchanged")
    return bad


def gate_reads(reads, arms, expected=JUDGING):
    """reads: {cell: the read file}. The verdicts G3d (when L3 was read) and G3e (when B3 was read), the report items, the integrity of the runs.
    arms: the arms of the frozen configuration. R of G3d is B3 when B3 was read, else B2."""
    cells = sorted(reads)
    seeds = reads[cells[0]]["seeds"]
    first = reads[cells[0]]["config"]
    bad = ["%s was not read" % c for c in expected if c not in reads] + ["%s is not a judging cell" % c for c in cells if c not in expected]
    for c in cells:
        rd = reads[c]
        if rd["config"] != first or rd["config"]["arms"] != list(arms):
            bad.append("%s: another configuration" % c)
        for m in arms:
            runs = rd["methods"].get(m, [])
            if len(runs) != len(seeds):
                bad.append("%s %s has %d runs" % (c, m, len(runs)))
            for r in runs:
                if not run_ok(r):
                    bad.append("%s %s seed %d: valid %s over_budget %s legalized %d" % (c, m, r["seed"], r["valid"], r["over_budget"], r["info"]["legalized"]))
                if (r["k"], r["n_draw"]) != (rd["config"]["k"], rd["config"]["n_draw"]):
                    bad.append("%s %s seed %d: k %s N %s" % (c, m, r["seed"], r["k"], r["n_draw"]))
            if not rd["replay"].get(m, {}).get("equal"):
                bad.append("%s %s: the replay differs" % (c, m))
    def runs(c, m):
        return reads[c]["methods"].get(m, [])

    nan = float("nan")                                          # a cell with the wrong number of runs has already been named a problem
    V = {m: [sum(r["routed"] for r in runs(c, m)) / len(seeds) if len(runs(c, m)) == len(seeds) else nan for c in cells] for m in arms}

    def diff(x, y):
        return [p - q for p, q in zip(V[x], V[y])]

    out = {"cells": cells, "seeds": seeds, "seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS, "pass_mean": PASS_MEAN, "arms": list(arms),
           "weak_power": len(cells) < 10, "ok": not bad, "problems": bad, "values": V, "g3d": None, "g3e": None}
    if "L3" in arms:
        ref = "B3" if "B3" in arms else "B2"
        s = stat(diff("L3", ref))
        s.update({"ref": ref, "verdict": classify_d(s["mean"], s["lower"])})
        out["g3d"] = s
    if "B3" in arms:
        s = stat(diff("B3", "B2"))
        s["verdict"] = classify_e(s["lower"])
        out["g3e"] = s
    pairs = {}
    for x, y in (("B3", "B2"), ("L3", "B2"), ("L3", "B3")):
        if x in arms and y in arms:
            pairs["%s-%s" % (x, y)] = {"pairs": sum(1 for c in cells for a, b in zip(runs(c, x), runs(c, y)) if a["sol"] == b["sol"]),
                                       "of": len(cells) * len(seeds)}
    shares = {m: [share(r) for c in cells for r in runs(c, m)] for m in arms}
    by_seed = {}
    for m in arms:
        for c, v in zip(cells, V[m]):
            by_seed.setdefault(m, {}).setdefault(as1.parse(c)[2], []).append(v)
    out.update({"same_solution": pairs, "iters": {m: sum(r["info"]["iters"] for c in cells for r in runs(c, m)) / (len(cells) * len(seeds)) for m in arms},
                "score_share": {m: (sum(v) / len(v) if v and all(x is not None for x in v) else None) for m, v in shares.items()},
                "by_seed": {m: {str(s): sum(v) / len(v) for s, v in sorted(d.items())} for m, d in by_seed.items()}})
    return out


def cmd_gate(a):
    if len(a) < 1:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    root = opt(rest, "--root", None, str)
    reads_dir = opt(rest, "--reads", None, str)
    name = opt(rest, "--name", "m3d", str)
    config = opt(rest, "--config", CONFIG, str)
    if rest or root is None or reads_dir is None:
        sys.exit(__doc__)
    reads, paths = {}, []
    for d in sorted(os.listdir(root)):
        p = os.path.join(reads_dir, d, "m3d.%s.json" % name)
        if os.path.isfile(p):
            as1.refuse(os.path.join(root, d))
            with open(p, encoding="utf-8") as f:
                reads[d] = json.load(f)
            paths.append(p)
    if not reads:
        sys.exit("no reads under %s" % reads_dir)
    with open(config, encoding="utf-8") as f:
        arms = json.load(f)["arms"]
    g = gate_reads(reads, arms)
    g["problems"] += freeze_before_reads(config, paths)
    g["ok"] = not g["problems"]
    print("cells: %s" % " ".join(g["cells"]))
    for m in g["arms"]:
        print("  V(%-2s) %s" % (m, " ".join("%7.2f" % v for v in g["values"][m])))
    for key in ("g3d", "g3e"):
        s = g[key]
        if s is not None:
            label = "G3d L3 - %s" % s["ref"] if key == "g3d" else "G3e B3 - B2"
            print("%s:  mean %6.2f  lower %6.2f  -> %s%s" % (label, s["mean"], s["lower"], s["verdict"].upper(),
                                                              "   (weak power: fewer than 10 cells)" if g["weak_power"] else ""))
            print("  per cell: %s" % " ".join("%6.2f" % v for v in s["values"]))
    print("  same solution: %s   iterations %s   score share %s" % (g["same_solution"], {m: round(v, 1) for m, v in g["iters"].items()},
                                                                  {m: (round(v, 3) if v is not None else None) for m, v in g["score_share"].items()}))
    if not g["ok"]:
        print("PROBLEMS (stop S5/S6): %s" % "; ".join(g["problems"]))
    MR.write_new(out, g)
    return 0 if g["ok"] else 1


# ------------------------------------------------------------------------------------------------------------------------------ kernel
def verify_allowed(g):
    """Section 4.9: the kernel check is for a G3d that passed or is borderline, or a G3e that passed; and the reads must be sound."""
    if not g["ok"]:
        return False
    d, e = g.get("g3d"), g.get("g3e")
    return bool((d is not None and d["verdict"] in ("pass", "borderline")) or (e is not None and e["verdict"] == "pass"))


def cmd_verify(a):
    if len(a) < 3:
        sys.exit(__doc__)
    root, cell, name = a[:3]
    rest = list(a[3:])
    seed = opt(rest, "--seed", 1)
    out = opt(rest, "--out", root, str)
    gate = opt(rest, "--gate", None, str)
    if rest or gate is None:
        sys.exit(__doc__)
    with open(gate, encoding="utf-8") as f:
        g = json.load(f)
    if not verify_allowed(g):
        sys.exit("the kernel check is for a G3d that passed or is borderline or a G3e that passed (section 4.9): g3d %s, g3e %s, ok %s" % (
            (g.get("g3d") or {}).get("verdict"), (g.get("g3e") or {}).get("verdict"), g["ok"]))
    import ship_run
    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):
        sys.exit("set SHIP_ROOT=%s (ship_run.SHIP is %s)" % (root, ship_run.SHIP))
    final = os.path.join(out, cell, "m3d.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3d.%s.json" % name), encoding="utf-8") as f:
        rd = json.load(f)
    named = []
    for meth in rd["config"]["arms"]:
        runs = [r for r in rd["methods"][meth] if r["seed"] == seed]
        if len(runs) != 1:
            sys.exit("no %s run of seed %d in the read" % (meth, seed))
        named.append((meth.lower(), runs[0]["sol"]))
    inst, pool, tab = as1.load_cell(root, cell)
    pool_f = os.path.join(root, cell, "pool.%s.json" % as1.POOL_TAG)
    v = B.verify_sols(cell, pool_f, inst, named)
    v.update({"cell": cell, "name": name, "seed": seed, "runs": len(inst.runs), "arms": rd["config"]["arms"],
              "routed": {meth.lower(): next(r["routed"] for r in rd["methods"][meth] if r["seed"] == seed) for meth in rd["config"]["arms"]}})
    MR.write_new(final, v)
    print(json.dumps({k: x for k, x in v.items() if k != "files"}, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    cmds = {"check": MR.cmd_check, "select": cmd_select, "freeze": cmd_freeze, "read": cmd_read, "gate": cmd_gate, "verify": cmd_verify}
    if a and a[0] in cmds:
        return cmds[a[0]](a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
