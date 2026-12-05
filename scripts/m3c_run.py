"""M-3c driver: the offline selection and gate G-off, the freeze, the official reads and the gate G3c (docs/orders/m3c-learning-order.md).
  python scripts/m3c_run.py check <root>:<cell> ...
        the integrity of built cells (the M-3a check)
  python scripts/m3c_run.py select <cv.json> --dir <fold weights dir> --groups <group files dir> --out <goff.json>
        the pre-registered selection from the table rl/ls2_train.py cv writes, recomputed in numpy float64 from the saved fold weights
        (this process never imports torch): per config the best epoch (the mean over the twelve held-out cells), the L2 config, M, and G-off
  python scripts/m3c_run.py bce <cv.json> --dir <fold weights dir> --groups <dir> --goff <goff.json> --out <bce.json>
        the comparison arm (the pointwise loss, the chosen d and cp) with the same recomputation; a report, not a gate
  python scripts/m3c_run.py parity <group file> <weights.json> ... [--pairs 200]
        D4 c: the torch forward against the numpy forward on random (state, neighbourhood) pairs of a group file; exit 3 above 1e-4
  python scripts/m3c_run.py freeze --goff <goff.json> --h2 <w.json> --h2-log <log.json> --l2 <w.json> --l2-log <log.json> --cv <cv.json>
        --manifest <groups manifest.json> --out <rl/data/m3c>
        the frozen directory: the two weight files under their ids, config.json, goff.json, cv.json, the data manifest; refuses unless G-off passed
  python scripts/m3c_run.py read <root> <cell> <name> [--config rl/data/m3c/config.json] [--out <dir>] [--budget-per-run 0.1]
        B0 B2 H2 L2 on one cell, seeds 1, 2, 3 in this order, then a replay (no clock) of the seed-1 run of each
        -> <out or root>/<cell>/m3c.<name>.json. Refuses unless rl/data/m3c is committed and unchanged; refuses a second read of a cell.
  python scripts/m3c_run.py gate <out.json> --root <root> --reads <dir> --name <name> [--config rl/data/m3c/config.json]
        G3c (M - B2 over the cells, bootstrap lower bound > 0 and mean >= 0.5 run), the report items (a)-(d), the integrity of the reads
  python scripts/m3c_run.py verify <root> <cell> <name> [--seed 1] [--out <dir>] --gate <g3c.json>
        the kernel's AssignCheck on the B2 and M assignments of one read (SHIP_ROOT must be <root>); refused when G3c failed
Cells are loaded through rl/as1.load_cell, which refuses a sealed test cell. One thread, one run at a time: the budgets are wall seconds
(run the official stages on an idle machine). A run's budget covers its preprocessing, the scorer's construction and the min-kill start; the
instance and the weights are loaded before the clock starts. Nothing here draws a path or makes a coordinate."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402
import m0b_gate  # noqa: E402
import m3_run as M3  # noqa: E402
import m3b_run as B  # noqa: E402

METHODS = ("B0", "B2", "H2", "L2")
READ_SEEDS = B.READ_SEEDS
PASS_MEAN = 0.5                              # G3c: the mean of M - B2 must be at least this many runs
GOFF_SHARE = 0.10                            # G-off: the mean gain over the coverage score must be at least this share of the coverage PG
PARITY_TOL = 1e-4
FROZEN = os.path.join(REPO, "rl", "data", "m3c")
CONFIG = os.path.join(FROZEN, "config.json")
M3A_CONFIG = B.M3A_CONFIG
TRAIN = os.path.join(REPO, "rl", "ls2_train.py")
HPARAMS = {"lr": 1e-3, "wd": 1e-4, "batch": 8, "seed": 20261021, "loss": "group"}
LADDER = (("B2", "B0"), ("M", "B0"), ("H2", "B2"), ("L2", "B2"))
_CFG = re.compile(r"^(?:([LB])(\d+)c([01])|(H))$")


def opt(rest, name, default, cast=int):
    return M3.opt(rest, name, default, cast)


def parse_cfg(text):
    """(kind, d, cp): kind L, B or H; d and cp are None for H."""
    m = _CFG.match(text)
    if not m:
        raise ValueError("config %r" % (text,))
    return ("H", None, None) if m.group(4) else (m.group(1), int(m.group(2)), int(m.group(3)))


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def stat(values):
    return {"mean": sum(values) / len(values), "lower": m0b_gate.bootstrap_lower(values), "values": list(values)}


# ------------------------------------------------------------------------------------------------------------------------- selection
def fold_pg(cv, cvdir, data, configs=None):
    """{config: {cell: [PG after every epoch]}}: the held-out cells of every fold, scored in numpy float64 with the saved fold weights."""
    cells, folds = cv["cells"], cv["folds"]
    seen = sorted(i for held in folds for i in held)
    if seen != list(range(len(cells))):
        raise ValueError("the folds hold every cell out exactly once: %s" % (folds,))
    out = {}
    for cfg in configs or sorted(cv["configs"]):
        kind, d, cp = parse_cfg(cfg)
        pg = {c: [] for c in cells}
        for j, held in enumerate(folds):
            z = load_npz(os.path.join(cvdir, "%s.f%d.npz" % (cfg, j)))
            epochs = {v.shape[0] for v in z.values()}
            if len(epochs) != 1:
                raise ValueError("the epochs of %s fold %d differ: %s" % (cfg, j, epochs))
            for e in range(epochs.pop()):
                t = {k: v[e].astype(np.float64) for k, v in z.items()}
                model = M2.H2Model(t) if kind == "H" else M2.L2Model(t, d, cp)
                for i in held:
                    c = cells[i]
                    sc = EV.scores_h2(model, data[c]) if kind == "H" else EV.scores_l2(model, data[c])
                    pg[c].append(EV.cell_pg(data[c], sc))
        out[cfg] = pg
    return out


def best_epoch(pg_cells, cells):
    """(the mean over the cells after every epoch, the 0-based best epoch (the first of equal ones), its mean)."""
    n = len(pg_cells[cells[0]])
    mean = [sum(pg_cells[c][e] for c in cells) / len(cells) for e in range(n)]
    e = max(range(n), key=lambda i: (mean[i], -i))
    return mean, e, mean[e]


def l2_order(cfg, score):
    """The key of the L2 pick: the highest score, then the smaller d, then the smaller cp."""
    _, d, cp = parse_cfg(cfg)
    return (-score, d, cp)


def pick(cv, pg, ref):
    """The pre-registered choice (section 4.5, 4.6) from the recomputed table."""
    cells = cv["cells"]
    per = {}
    for cfg, p in pg.items():
        mean, e, score = best_epoch(p, cells)
        per[cfg] = {"mean_by_epoch": mean, "best_epoch": e + 1, "score": score, "at_best": {c: p[c][e] for c in cells}}
    ls = [c for c in per if parse_cfg(c)[0] == "L"]
    out = {"configs": per}
    out["l2_config"] = min(ls, key=lambda c: l2_order(c, per[c]["score"])) if ls else None
    if "H" in per:
        use_h = out["l2_config"] is None or per["H"]["score"] >= per[out["l2_config"]]["score"]    # a tie goes to the small model
    else:
        use_h = False
    out["M"] = "H2" if use_h else "L2"
    out["M_config"] = "H" if use_h else out["l2_config"]
    m = per[out["M_config"]]
    cover = [ref[c]["cover"] for c in cells]
    delta = [m["at_best"][c] - ref[c]["cover"] for c in cells]
    s = stat(delta)
    cover_mean = sum(cover) / len(cover)
    out.update({"delta": s, "cover_mean": cover_mean, "threshold_mean": GOFF_SHARE * cover_mean,
                "passed": bool(s["lower"] > 0 and s["mean"] >= GOFF_SHARE * cover_mean), "relative_gain": s["mean"] / cover_mean})
    return out


def load_groups(cv, groups_dir):
    return {c: EV.load(os.path.join(groups_dir, c + ".npz"))[0] for c in cv["cells"]}


def references(data):
    return {c: {"random": EV.cell_pg_random(d), "cover": EV.cell_pg(d, EV.scores_cov(d)), "oracle": EV.cell_pg_oracle(d)} for c, d in data.items()}


def cmd_select(a):
    if len(a) < 1:
        sys.exit(__doc__)
    cvf, rest = a[0], list(a[1:])
    cvdir = opt(rest, "--dir", None, str)
    gdir = opt(rest, "--groups", None, str)
    out = opt(rest, "--out", None, str)
    if rest or None in (cvdir, gdir, out):
        sys.exit(__doc__)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    with open(cvf, encoding="utf-8") as f:
        cv = json.load(f)
    data = load_groups(cv, gdir)
    ref = references(data)
    pg = fold_pg(cv, cvdir, data)
    r = pick(cv, pg, ref)
    diff = max(abs(a_ - b_) for cfg in pg for c in pg[cfg] for a_, b_ in zip(pg[cfg][c], cv["configs"][cfg]["pg"][c]))
    r.update({"cells": cv["cells"], "folds": cv["folds"], "reference": ref, "epochs": cv["epochs"], "seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS,
              "torch_numpy_max_pg_diff": diff, "cv_sha256": B.sha256_file(cvf)})
    for cfg in sorted(r["configs"]):
        c = r["configs"][cfg]
        print("  %-6s best epoch %2d  mean PG %.5f  (x400 %.2f)%s" % (cfg, c["best_epoch"], c["score"], 400 * c["score"],
                                                                     "   <- L2" if cfg == r["l2_config"] else ""))
    print("  references (mean over the cells): random %.5f cover %.5f oracle %.5f" % tuple(
        sum(ref[c][k] for c in cv["cells"]) / len(cv["cells"]) for k in ("random", "cover", "oracle")))
    print("M = %s (%s)  delta over cover: mean %.5f lower %.5f  threshold %.5f  -> G-off %s   (torch vs numpy PG, max abs %.2e)" % (
        r["M"], r["M_config"], r["delta"]["mean"], r["delta"]["lower"], r["threshold_mean"], "PASSES" if r["passed"] else "FAILS", diff))
    M3.write_new(out, r)
    return 0


def cmd_bce(a):
    if len(a) < 1:
        sys.exit(__doc__)
    cvf, rest = a[0], list(a[1:])
    cvdir = opt(rest, "--dir", None, str)
    gdir = opt(rest, "--groups", None, str)
    goff = opt(rest, "--goff", None, str)
    out = opt(rest, "--out", None, str)
    if rest or None in (cvdir, gdir, goff, out):
        sys.exit(__doc__)
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    with open(cvf, encoding="utf-8") as f:
        cv = json.load(f)
    with open(goff, encoding="utf-8") as f:
        g = json.load(f)
    kind, d, cp = parse_cfg(g["l2_config"])
    bce = "B%dc%d" % (d, cp)
    if list(cv["configs"]) != [bce] or cv["cells"] != g["cells"]:
        sys.exit("the table must hold %s on the cells of %s" % (bce, goff))
    data = load_groups(cv, gdir)
    pg = fold_pg(cv, cvdir, data)
    mean, e, score = best_epoch(pg[bce], cv["cells"])
    ref = g["reference"]
    r = {"config": bce, "best_epoch": e + 1, "score": score, "mean_by_epoch": mean, "l2_config": g["l2_config"], "l2_score": g["configs"][g["l2_config"]]["score"],
         "cover_mean": g["cover_mean"], "delta_vs_cover": stat([pg[bce][c][e] - ref[c]["cover"] for c in cv["cells"]]),
         "lower_than_group_loss": bool(score < g["configs"][g["l2_config"]]["score"])}
    print("%s best epoch %d mean PG %.5f against %s %.5f -> the pointwise loss is %s" % (
        bce, e + 1, score, g["l2_config"], r["l2_score"], "lower" if r["lower_than_group_loss"] else "not lower"))
    M3.write_new(out, r)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------- parity
def cmd_parity(a):
    rest = list(a)
    pairs = opt(rest, "--pairs", 200)
    if len(rest) < 2:
        sys.exit(__doc__)
    data, _ = EV.load(rest[0])
    rng = np.random.default_rng(20261021)
    S, G = data["gain"].shape
    pick_s, pick_g = rng.integers(0, S, pairs), rng.integers(0, G, pairs)
    inp = {"Xagg": data["Xagg"][pick_s], "idx": data["idx"][pick_s, pick_g][:, None, :], "hand": data["hand"][pick_s, pick_g][:, None, :],
           "lg": np.zeros((pairs, 1)), "gain": np.ones((pairs, 1), dtype=np.int16), "w": np.ones(pairs, dtype=np.float32)}
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        i = os.path.join(tmp, "i.npz")
        np.savez(i, **inp)
        for w in rest[1:]:
            o = os.path.join(tmp, "o.npz")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, "-W", "ignore", TRAIN, "selftest", "--inp", i, "--weights", w, "--out", o], capture_output=True,
                               text=True, env=env, cwd=REPO)
            if r.returncode != 0:
                sys.exit("selftest failed: %s" % r.stderr[-600:])
            z = load_npz(o)
            fmt = json.load(open(w, encoding="utf-8"))["format"]
            if fmt == M2.FORMAT_H:
                model = M2.H2Model.load(w)
                ref = np.stack([model.score_group(inp["hand"][n].astype(np.float64)) for n in range(pairs)])
            else:
                model = M2.L2Model.load(w)
                ref = np.stack([model.score_group(inp["Xagg"][n], inp["idx"][n].astype(np.int64), inp["hand"][n].astype(np.float64))
                                for n in range(pairs)])
            scale = max(1.0, float(np.abs(ref).max()))
            e64 = float(np.abs(z["logit64"] - ref).max()) / scale
            e32 = float(np.abs(z["logit32"] - ref).max()) / scale
            worst = max(worst, e32)
            print("%s: %d pairs  torch float64 vs numpy %.2e  torch float32 vs numpy %.2e (relative to max(1, |logit|))" % (os.path.basename(w), pairs, e64, e32))
    return 0 if worst <= PARITY_TOL else 3


# ------------------------------------------------------------------------------------------------------------------------------ freeze
def cmd_freeze(a):
    rest = list(a)
    args = {n: opt(rest, "--" + n, None, str) for n in ("goff", "h2", "h2-log", "l2", "l2-log", "cv", "manifest", "out")}
    if rest or None in args.values():
        sys.exit(__doc__)
    if os.path.exists(args["out"]):
        sys.exit("exists: %s" % args["out"])
    with open(args["goff"], encoding="utf-8") as f:
        g = json.load(f)
    if not g["passed"]:
        sys.exit("G-off did not pass: nothing is frozen")
    models = {}
    for name, w, lg in (("H2", args["h2"], args["h2-log"]), ("L2", args["l2"], args["l2-log"])):
        with open(lg, encoding="utf-8") as f:
            log = json.load(f)
        mid = M2.file_id(w)
        if log["model"] != mid:
            sys.exit("%s: the log names %s, the file is %s" % (name, log["model"], mid))
        want = "H" if name == "H2" else g["l2_config"]
        if log["config"] != want or log["epochs"] != g["configs"][want]["best_epoch"] or log["trained_on"] != g["cells"]:
            sys.exit("%s: the final training (%s, %s epochs, %d cells) is not the pre-registered pick (%s, %s epochs, %d cells)" % (
                name, log["config"], log["epochs"], len(log["trained_on"]), want, g["configs"][want]["best_epoch"], len(g["cells"])))
        models[name] = {"id": mid, "file": mid + ".json", "sha256": B.sha256_file(w), "config": log["config"], "epochs": log["epochs"]}
    os.makedirs(args["out"])
    for name, w in (("H2", args["h2"]), ("L2", args["l2"])):
        with open(w, "rb") as f, open(os.path.join(args["out"], models[name]["file"]), "wb") as o:
            o.write(f.read())
    for src, dst in ((args["goff"], "goff.json"), (args["cv"], "cv.json"), (args["manifest"], "data-manifest.json")):
        with open(src, "rb") as f, open(os.path.join(args["out"], dst), "wb") as o:
            o.write(f.read())
    with open(M3A_CONFIG, encoding="utf-8") as f:
        b0 = json.load(f)["500"]
    with open(os.path.join(REPO, "rl", "data", "m3b", "config.json"), encoding="utf-8") as f:
        b2 = json.load(f)
    cfg = {"M": g["M"], "k": b2["k"], "n_draw": b2["n_draw"], "b0_k": b0["k"], "model_id": models[g["M"]]["id"], "weights_sha256": models[g["M"]]["sha256"],
           "models": models, "hparams": dict(HPARAMS, folds=g["folds"], epochs_max=g["epochs"]),
           "g_off": {"passed": g["passed"], "mean": g["delta"]["mean"], "lower": g["delta"]["lower"], "cover_mean": g["cover_mean"],
                     "relative_gain": g["relative_gain"], "M_config": g["M_config"]},
           "goff_sha256": B.sha256_file(args["goff"]), "cv_sha256": B.sha256_file(args["cv"]), "data_manifest_sha256": B.sha256_file(args["manifest"])}
    with open(os.path.join(args["out"], "config.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
    print("frozen %s: M %s (%s), H2 %s, L2 %s" % (args["out"], g["M"], models[g["M"]]["id"], models["H2"]["id"], models["L2"]["id"]))
    return 0


# -------------------------------------------------------------------------------------------------------------------------------- read
def load_frozen(config_path=None, m3a_path=None, check_git=True):
    """(cfg, {"H2": H2Model, "L2": L2Model}): the frozen configuration and the weights it names (sha256 and id checked)."""
    config_path = config_path or CONFIG
    with open(config_path, encoding="utf-8") as f:
        c = json.load(f)
    with open(m3a_path or M3A_CONFIG, encoding="utf-8") as f:
        b0 = json.load(f)["500"]
    if b0["mode"] != "rand" or b0["k"] != c["b0_k"]:
        sys.exit("the M-3a configuration of 500 runs is not the frozen B0: %s" % (b0,))
    d = os.path.dirname(os.path.abspath(config_path))
    models = {}
    for name, cls in (("H2", M2.H2Model), ("L2", M2.L2Model)):
        ent = c["models"][name]
        p = os.path.join(d, ent["file"])
        if B.sha256_file(p) != ent["sha256"]:
            sys.exit("the weights file does not match the frozen sha256: %s" % p)
        models[name] = cls.load(p)
        if models[name].id != ent["id"]:
            sys.exit("the weights file has the id %s, the configuration names %s" % (models[name].id, ent["id"]))
    if c["M"] not in models or c["model_id"] != c["models"][c["M"]]["id"]:
        sys.exit("the configuration's M does not name its model")
    if check_git and not B.frozen_ok(config_path):
        sys.exit("%s is not committed and unchanged: freeze before reading (D5)" % d)
    cfg = {"b0_k": c["b0_k"], "k": c["k"], "n_draw": c["n_draw"], "M": c["M"], "model_ids": {n: c["models"][n]["id"] for n in models}}
    return cfg, models


def run_method(inst, name, cfg, seed, budget, models, max_iters=None, skip=()):
    """One run of B0, B2, H2 or L2: the record of rl/m3b_run.run_method. B0 and B2 are that function; H2 and L2 are B2 with another scorer, the
    scorer's construction inside the budget."""
    if name in ("B0", "B2"):
        return B.run_method(inst, name, cfg, seed, budget, None, max_iters=max_iters, skip=skip)
    if name not in ("H2", "L2"):
        raise ValueError("method %r" % (name,))
    t0 = time.perf_counter()
    scorer = M2.Ls2Scorer(inst, hmodel=models["H2"]) if name == "H2" else M2.Ls2Scorer(inst, model=models["L2"])
    left = budget - (time.perf_counter() - t0)
    sol, info = L2.lns2(inst, left, cfg["k"], cfg["n_draw"], scorer, seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL, max_iters=max_iters,
                        skip_iters=skip)
    wall = time.perf_counter() - t0
    ev = inst.evaluate(sol)
    info = dict(info)
    info.pop("wall", None)
    return {"method": name, "seed": seed, "k": cfg["k"], "n_draw": cfg["n_draw"], "routed": ev["routed"], "cost": round(ev["cost"], 3),
            "valid": bool(ev["valid"]), "wall": round(wall, 3), "over_budget": bool(wall > B.OVER * budget), "info": info, "sol": sorted(sol)}


def read_cell(inst, cell, cfg, models, per_run=0.1, seeds=READ_SEEDS, log=print):
    """The four methods on one instance: seeds in order, B0 B2 H2 L2 within a seed; then the replay of the first seed of each method."""
    n = len(inst.runs)
    b = per_run * n
    res = {"cell": cell, "runs": n, "budget_s": b, "sub_det": B.SUB_DET, "sub_wall": B.SUB_WALL, "seeds": list(seeds),
           "config": {k: cfg[k] for k in ("b0_k", "k", "n_draw", "M", "model_ids")}, "methods": {m: [] for m in METHODS}, "replay": {}}
    for seed in seeds:
        for m in METHODS:
            r = run_method(inst, m, cfg, seed, b, models)
            res["methods"][m].append(r)
            i = r["info"]
            log("  seed %d %-2s  routed %4d (start %4d)  valid %s  wall %6.2f s%s  iters %5d  gain %3d  time_cut %d  legalized %d" % (
                seed, m, r["routed"], i["start"], r["valid"], r["wall"], "  OVER BUDGET" if r["over_budget"] else "", i["iters"],
                i["gain"], i["time_cut"], i["legalized"]))
    for m in METHODS:
        first = res["methods"][m][0]
        t0 = time.perf_counter()
        rp = run_method(inst, m, cfg, seeds[0], float("inf"), models, max_iters=first["info"]["iters"], skip=first["info"]["cut_iters"])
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
    final = os.path.join(out, cell, "m3c.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg, models = load_frozen(config)
    inst, pool, tab = as1.load_cell(root, cell)
    print("%s: %d runs, %d candidates, budget %.1f s, B0 k %d, B2/H2/L2 k %d N %d, M %s %s" % (
        cell, len(inst.runs), len(inst.ids), per_run * len(inst.runs), cfg["b0_k"], cfg["k"], cfg["n_draw"], cfg["M"], cfg["model_ids"][cfg["M"]]), flush=True)
    res = read_cell(inst, cell, cfg, models, per_run, log=lambda s: print(s, flush=True))
    res["head"] = B.head_commit()
    M3.write_new(final, res)
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------- gate
def classify(mean, lower):
    """G3c: pass when the lower bound is above 0 and the mean is at least half a run; a borderline when only one of the two holds."""
    if lower > 0 and mean >= PASS_MEAN:
        return "pass"
    if lower > 0 or mean >= PASS_MEAN:
        return "borderline"
    return "fail"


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


def gate_reads(reads, cfg_m):
    """reads: {cell: the read file}. The G3c verdict (M - B2 over the cells), the report items, the integrity of the 144 runs. cfg_m: the M of the
    frozen configuration (H2 or L2)."""
    cells = sorted(reads)
    seeds = reads[cells[0]]["seeds"]
    first = reads[cells[0]]["config"]
    bad = []
    for c in cells:
        rd = reads[c]
        if rd["config"] != first or rd["config"]["M"] != cfg_m:
            bad.append("%s: another configuration" % c)
        for m in METHODS:
            runs = rd["methods"][m]
            if len(runs) != len(seeds):
                bad.append("%s %s has %d runs" % (c, m, len(runs)))
            for r in runs:
                if not run_ok(r):
                    bad.append("%s %s seed %d: valid %s over_budget %s legalized %d" % (c, m, r["seed"], r["valid"], r["over_budget"], r["info"]["legalized"]))
                if m != "B0" and (r["k"], r["n_draw"]) != (rd["config"]["k"], rd["config"]["n_draw"]):
                    bad.append("%s %s seed %d: k %s N %s" % (c, m, r["seed"], r["k"], r["n_draw"]))
            if not rd["replay"][m]["equal"]:
                bad.append("%s %s: the replay differs" % (c, m))
    V = {m: [sum(r["routed"] for r in reads[c]["methods"][m]) / len(seeds) for c in cells] for m in METHODS}
    V["M"] = V[cfg_m]

    def diff(a, b):
        return [x - y for x, y in zip(V[a], V[b])]

    main = stat(diff("M", "B2"))
    main["verdict"] = classify(main["mean"], main["lower"])
    ladder = {}
    for a, b in LADDER:
        s = stat(diff(a, b))
        s["all_positive"] = all(v > 0 for v in s["values"])
        ladder["%s-%s" % (a, b)] = s
    units = [reads[c]["methods"][cfg_m][i]["routed"] - reads[c]["methods"]["B2"][i]["routed"] for c in cells for i in range(len(seeds))]
    same = sum(1 for c in cells for i in range(len(seeds)) if reads[c]["methods"][cfg_m][i]["sol"] == reads[c]["methods"]["B2"][i]["sol"])
    by_seed = {}
    for c, d in zip(cells, main["values"]):
        by_seed.setdefault(as1.parse(c)[2], []).append(d)
    iters = {m: sum(r["info"]["iters"] for c in cells for r in reads[c]["methods"][m]) / (len(cells) * len(seeds)) for m in METHODS}
    shares = {m: [share(r) for c in cells for r in reads[c]["methods"][m]] for m in METHODS}
    shares = {m: (sum(v) / len(v) if all(x is not None for x in v) else None) for m, v in shares.items()}
    return {"cells": cells, "seeds": seeds, "seed": m0b_gate.SEED, "draws": m0b_gate.DRAWS, "pass_mean": PASS_MEAN, "M": cfg_m,
            "weak_power": len(cells) < 10, "ok": not bad, "problems": bad, "values": V, "g3c": main, "ladder": ladder,
            "sens_units": dict(stat(units), n=len(units)), "sens_by_seed": {str(s): sum(v) / len(v) for s, v in sorted(by_seed.items())},
            "sens_same_solution": {"pairs": same, "of": len(cells) * len(seeds)}, "iters": iters, "score_share": shares}


def cmd_gate(a):
    if len(a) < 1:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    root = opt(rest, "--root", None, str)
    reads_dir = opt(rest, "--reads", None, str)
    name = opt(rest, "--name", "m3c", str)
    config = opt(rest, "--config", CONFIG, str)
    if rest or root is None or reads_dir is None:
        sys.exit(__doc__)
    reads, paths = {}, []
    for d in sorted(os.listdir(root)):
        p = os.path.join(reads_dir, d, "m3c.%s.json" % name)
        if os.path.isfile(p):
            as1.refuse(os.path.join(root, d))
            with open(p, encoding="utf-8") as f:
                reads[d] = json.load(f)
            paths.append(p)
    if not reads:
        sys.exit("no reads under %s" % reads_dir)
    with open(config, encoding="utf-8") as f:
        cfg_m = json.load(f)["M"]
    g = gate_reads(reads, cfg_m)
    g["problems"] += freeze_before_reads(config, paths)
    g["ok"] = not g["problems"]
    print("cells: %s" % " ".join(g["cells"]))
    for m in METHODS:
        print("  V(%-2s) %s" % (m, " ".join("%7.2f" % v for v in g["values"][m])))
    print("G3c %s - B2:  mean %6.2f  lower %6.2f  -> %s%s" % (g["M"], g["g3c"]["mean"], g["g3c"]["lower"], g["g3c"]["verdict"].upper(),
                                                              "   (weak power: fewer than 10 cells)" if g["weak_power"] else ""))
    print("  d_c: %s" % " ".join("%6.2f" % v for v in g["g3c"]["values"]))
    for k, s in g["ladder"].items():
        print("  %-6s mean %6.2f  lower %6.2f  all cells positive %-5s  %s" % (k, s["mean"], s["lower"], s["all_positive"],
                                                                              " ".join("%6.2f" % v for v in s["values"])))
    print("  (a) cell x seed units (%d): mean %.2f lower %.2f   (b) by seed: %s   (c) %s = B2 in %d of %d pairs" % (
        g["sens_units"]["n"], g["sens_units"]["mean"], g["sens_units"]["lower"], g["sens_by_seed"], g["M"], g["sens_same_solution"]["pairs"],
        g["sens_same_solution"]["of"]))
    print("  (d) iterations %s   score share %s" % ({m: round(v, 1) for m, v in g["iters"].items()},
                                                  {m: (round(v, 3) if v is not None else None) for m, v in g["score_share"].items()}))
    if not g["ok"]:
        print("PROBLEMS (stop S5/S6): %s" % "; ".join(g["problems"]))
    M3.write_new(out, g)
    return 0 if g["ok"] else 1


# ------------------------------------------------------------------------------------------------------------------------------ kernel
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
    if g["g3c"]["verdict"] == "fail" or not g["ok"]:
        sys.exit("the kernel check is for a G3c that passed or is borderline (section 4.8): verdict %s, ok %s" % (g["g3c"]["verdict"], g["ok"]))
    import ship_run
    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):
        sys.exit("set SHIP_ROOT=%s (ship_run.SHIP is %s)" % (root, ship_run.SHIP))
    final = os.path.join(out, cell, "m3c.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3c.%s.json" % name), encoding="utf-8") as f:
        rd = json.load(f)
    m = rd["config"]["M"]
    named = []
    for label, meth in (("b2", "B2"), (m.lower(), m)):
        runs = [r for r in rd["methods"][meth] if r["seed"] == seed]
        if len(runs) != 1:
            sys.exit("no %s run of seed %d in the read" % (meth, seed))
        named.append((label, runs[0]["sol"]))
    inst, pool, tab = as1.load_cell(root, cell)
    pool_f = os.path.join(root, cell, "pool.%s.json" % as1.POOL_TAG)
    v = B.verify_sols(cell, pool_f, inst, named)
    v.update({"cell": cell, "name": name, "seed": seed, "runs": len(inst.runs), "M": m,
              "routed": {lab: next(r["routed"] for r in rd["methods"][meth] if r["seed"] == seed) for lab, meth in (("b2", "B2"), (m.lower(), m))}})
    M3.write_new(final, v)
    print(json.dumps({k: x for k, x in v.items() if k != "files"}, sort_keys=True))
    return 0


def main():
    a = sys.argv[1:]
    cmds = {"check": M3.cmd_check, "select": cmd_select, "bce": cmd_bce, "parity": cmd_parity, "freeze": cmd_freeze, "read": cmd_read,
            "gate": cmd_gate, "verify": cmd_verify}
    if a and a[0] in cmds:
        return cmds[a[0]](a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
