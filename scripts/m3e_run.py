"""M-3e driver: the freeze, the official reads of B2 / B4 / P on the fresh cells and the gates G3f and G3g (docs/orders/m3e-potential-order.md).
  python scripts/m3e_run.py freeze [--weights <p-weights.json>] [--without-p] --out <rl/data/m3e>
        config.json of the frozen arms: B2, B4 (the hand potential frag), P (the trained weights, sha256 of their file; no P arm with --without-p,
        without weights, or when the weights equal the hand potential); refuses a weights file that is not the one scripts/m3e_train.py wrote,
        and a directory that already has a config.json
  python scripts/m3e_run.py read <root> <cell> <name> [--config rl/data/m3e/config.json] [--out <dir>] [--budget-per-run 0.1]
        B2 and the frozen arms on one fresh cell, seeds 1, 2, 3 in this order (B2 B4 P within a seed), then a replay (no clock) of the seed-1 run
        of each -> <out or root>/<cell>/m3e.<name>.json. Refuses a cell that is not one of the twelve fresh cells, unless rl/data/m3e is
        committed and unchanged, and a second read of a cell.
  python scripts/m3e_run.py gate <out.json> --root <root> --reads <dir> --name <name> [--config rl/data/m3e/config.json]
        G3f (B4 against B2: the hand potential), G3g (P against B4: the learning), G3h (P against B2), the report items, the integrity of the reads
  python scripts/m3e_run.py verify <root> <cell> <name> [--seed 1] [--out <dir>] --gate <gate.json>
        the kernel's AssignCheck on the B2 and the read arms' assignments of one read (SHIP_ROOT must be <root>); refused unless a gate passed or is borderline
Cells are loaded through rl/as1.load_cell. One thread, one run at a time: the budgets are wall seconds (run the official stages on an idle
machine). A run's budget covers its preprocessing, the scorer's construction, the feature computation of the potential and the min-kill start;
the instance is loaded before the clock starts. Nothing here draws a path or makes a coordinate."""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import as1  # noqa: E402
import assign_lns2 as L2  # noqa: E402
import m0b_gate  # noqa: E402
import m3_run as MR  # noqa: E402
import m3b_run as B  # noqa: E402
import m3d_run as R  # noqa: E402
import m3e_pot as P  # noqa: E402

ARMS = ("B2", "B4", "P")
ROOT = "build/m3e"
FRESH = tuple("f%d-n500-s%d" % (f, s) for s in (16, 17, 18, 19) for f in (1, 3, 5))
READ_SEEDS = B.READ_SEEDS
PASS_MEAN = 0.5                                              # G3f, G3g: the mean difference must be at least this many runs
FROZEN = os.path.join(REPO, "rl", "data", "m3e")
CONFIG = os.path.join(FROZEN, "config.json")
B4_WEIGHTS = [0.0, 0.0, 1.0, 0.0, 0.0]                       # the hand potential: frag
SCALE = 4.0
B2_CONFIG = R.B2_CONFIG


def opt(rest, name, default, cast=int):
    return MR.opt(rest, name, default, cast)


def stat(values):
    return {"mean": sum(values) / len(values), "lower": m0b_gate.bootstrap_lower(values), "values": list(values)}


# ---------------------------------------------------------------------------------------------------------------------------- freeze
def cmd_freeze(a):
    rest = list(a)
    weights = opt(rest, "--weights", None, str)
    out = opt(rest, "--out", FROZEN, str)
    without_p = "--without-p" in rest
    if without_p:
        rest.remove("--without-p")
    if rest:
        sys.exit(__doc__)
    w = None
    if weights is not None:
        with open(weights, encoding="utf-8") as f:
            w = json.load(f)
        if list(w["names"]) != list(P.NAMES) or len(w["w"]) != len(P.NAMES) or len(w["z"]) != len(P.NAMES) or w["scale"] != SCALE:
            sys.exit("the weights file is not the trainer's: %s" % weights)
    with open(B2_CONFIG, encoding="utf-8") as f:
        b2 = json.load(f)
    path = os.path.join(out, "config.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    # P is read when it has weights of its own and the screen let it up (--without-p says it did not); a search that found nothing above its
    # start leaves P equal to the hand potential: there is no second arm
    why = "no weights" if w is None else "--without-p" if without_p else "equals B4" if [float(x) for x in w["w"]] == B4_WEIGHTS else None
    c = {"k": b2["k"], "n_draw": b2["n_draw"], "arms": ["B2", "B4"] if why else list(ARMS), "scale": SCALE, "names": list(P.NAMES), "b4_w": B4_WEIGHTS,
         "p_w": None, "p_z": None, "weights_file": None, "weights_sha256": None, "p_not_read": why}
    if w is not None:
        c["train"] = {k: w.get(k) for k in ("J_train", "J_start_train", "confirm", "n_evals")}
        c["weights_sha256_of_record"] = B.sha256_file(weights)
    if not why:
        dst = os.path.join(out, os.path.basename(weights))
        same = os.path.exists(dst) and os.path.samefile(dst, weights)
        if os.path.exists(dst) and not same:
            sys.exit("exists: %s" % dst)
        c.update({"p_w": [float(x) for x in w["w"]], "p_z": [float(x) for x in w["z"]], "weights_file": os.path.basename(weights),
                  "weights_sha256": B.sha256_file(weights)})
        os.makedirs(out, exist_ok=True)
        if not same:
            with open(weights, "rb") as f, open(dst, "wb") as o:
                o.write(f.read())
    os.makedirs(out, exist_ok=True)
    MR.write_new(path, c)
    print("frozen %s: arms %s%s" % (out, " ".join(c["arms"]), ", P weights %s" % c["p_w"] if not why else " (P not read: %s)" % why))
    return 0


def load_frozen(config_path=None, check_git=True):
    """The frozen configuration; k and N must be those of B2, the weights file (when P is read) must match its sha256, the directory must be committed."""
    config_path = config_path or CONFIG
    with open(config_path, encoding="utf-8") as f:
        c = json.load(f)
    with open(B2_CONFIG, encoding="utf-8") as f:
        b2 = json.load(f)
    if (c["k"], c["n_draw"]) != (b2["k"], b2["n_draw"]):
        sys.exit("the frozen k and N are not those of B2: %s" % ((c["k"], c["n_draw"]),))
    if c["arms"] not in (list(ARMS), ["B2", "B4"]):
        sys.exit("the frozen arms are not the pre-registered ones: %s" % (c["arms"],))
    if c["scale"] != SCALE or c["names"] != list(P.NAMES) or c["b4_w"] != B4_WEIGHTS:
        sys.exit("the frozen potential is not the pre-registered one")
    if "P" in c["arms"]:
        if c["p_w"] is None or c["p_w"] == c["b4_w"] or len(c["p_w"]) != len(P.NAMES):
            sys.exit("P has to have weights of its own: %s" % (c["p_w"],))
        wp = os.path.join(os.path.dirname(os.path.abspath(config_path)), c["weights_file"])
        if B.sha256_file(wp) != c["weights_sha256"]:
            sys.exit("the weights file does not match the frozen sha256: %s" % wp)
        with open(wp, encoding="utf-8") as f:
            if [float(x) for x in json.load(f)["w"]] != c["p_w"]:
                sys.exit("the weights file does not hold the frozen weights")
    elif c["p_w"] is not None or c["weights_sha256"] is not None:
        sys.exit("P is not read but the configuration holds weights for it")
    if check_git and not B.frozen_ok(config_path):
        sys.exit("%s is not committed and unchanged: freeze before reading" % os.path.dirname(config_path))
    return {k: c[k] for k in ("k", "n_draw", "arms", "scale", "b4_w", "p_w", "weights_sha256")}


# ------------------------------------------------------------------------------------------------------------------------------- reads
def arm_weights(name, cfg):
    return {"B4": cfg["b4_w"], "P": cfg["p_w"]}[name]


def run_method(inst, name, cfg, seed, budget, max_iters=None, skip=()):
    """One run of B2, B4 or P: the record of rl/m3b_run.run_method. B2 is that function; B4 and P are B2 with the sub-model of the potential,
    whose feature computation is inside the budget like everything else."""
    if name == "B2":
        return B.run_method(inst, "B2", cfg, seed, budget, None, max_iters=max_iters, skip=skip)
    if name not in ("B4", "P"):
        raise ValueError("method %r" % (name,))
    t0 = time.perf_counter()
    sub = P.make_sub(arm_weights(name, cfg), cfg["scale"])
    scorer = L2.Cover(inst)
    left = budget - (time.perf_counter() - t0)
    sol, info = L2.lns2(inst, left, cfg["k"], cfg["n_draw"], scorer, seed, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL, max_iters=max_iters,
                        skip_iters=skip, sub=sub)
    wall = time.perf_counter() - t0
    ev = inst.evaluate(sol)
    info = dict(info)
    info.pop("wall", None)
    return {"method": name, "seed": seed, "k": cfg["k"], "n_draw": cfg["n_draw"], "routed": ev["routed"], "cost": round(ev["cost"], 3),
            "valid": bool(ev["valid"]), "wall": round(wall, 3), "over_budget": bool(wall > B.OVER * budget), "info": info, "sol": sorted(sol)}


def read_cell(inst, cell, cfg, per_run=0.1, seeds=READ_SEEDS, log=print):
    """The frozen arms on one instance: seeds in order, B2 B4 P within a seed; then the replay of the first seed of each arm."""
    arms = cfg["arms"]
    n = len(inst.runs)
    b = per_run * n
    res = {"cell": cell, "runs": n, "budget_s": b, "sub_det": B.SUB_DET, "sub_wall": B.SUB_WALL, "seeds": list(seeds),
           "config": {k: cfg[k] for k in ("k", "n_draw", "arms", "scale", "b4_w", "p_w", "weights_sha256")}, "methods": {m: [] for m in arms},
           "replay": {}}
    for seed in seeds:
        for m in arms:
            r = run_method(inst, m, cfg, seed, b)
            res["methods"][m].append(r)
            i = r["info"]
            log("  seed %d %-2s  routed %4d (start %4d)  valid %s  wall %6.2f s%s  iters %5d  gain %3d  time_cut %d  legalized %d" % (
                seed, m, r["routed"], i["start"], r["valid"], r["wall"], "  OVER BUDGET" if r["over_budget"] else "", i["iters"],
                i["gain"], i["time_cut"], i["legalized"]))
    for m in arms:
        first = res["methods"][m][0]
        t0 = time.perf_counter()
        rp = run_method(inst, m, cfg, seeds[0], float("inf"), max_iters=first["info"]["iters"], skip=first["info"]["cut_iters"])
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
    if cell not in FRESH or os.path.normpath(root) != os.path.normpath(ROOT):
        sys.exit("%s:%s is not one of the fresh cells" % (root, cell))
    final = os.path.join(out, cell, "m3e.%s.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cfg = load_frozen(config)
    inst, pool, tab = as1.load_cell(root, cell)
    print("%s: %d runs, %d candidates, budget %.1f s, k %d N %d, arms %s" % (
        cell, len(inst.runs), len(inst.ids), per_run * len(inst.runs), cfg["k"], cfg["n_draw"], " ".join(cfg["arms"])), flush=True)
    res = read_cell(inst, cell, cfg, per_run, log=lambda s: print(s, flush=True))
    res["head"] = B.head_commit()
    MR.write_new(final, res)
    return 0


# ----------------------------------------------------------------------------------------------------------------------------- gates
def classify(mean, lower):
    """G3f, G3g: pass when the lower bound is above 0 and the mean is at least half a run; a borderline when only one of the two holds."""
    if lower > 0 and mean >= PASS_MEAN:
        return "pass"
    if lower > 0 or mean >= PASS_MEAN:
        return "borderline"
    return "fail"


def gate_reads(reads, arms, expected=FRESH):
    """reads: {cell: the read file}. The verdicts G3f (B4 - B2) and G3g (P - B4), the report items, the integrity of the runs."""
    cells = sorted(reads)
    seeds = reads[cells[0]]["seeds"]
    first = reads[cells[0]]["config"]
    bad = ["%s was not read" % c for c in expected if c not in reads] + ["%s is not a fresh cell" % c for c in cells if c not in expected]
    for c in cells:
        rd = reads[c]
        if rd["config"] != first or rd["config"]["arms"] != list(arms):
            bad.append("%s: another configuration" % c)
        for m in arms:
            runs = rd["methods"].get(m, [])
            if len(runs) != len(seeds):
                bad.append("%s %s has %d runs" % (c, m, len(runs)))
            for r in runs:
                if not B.run_ok(r):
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
           "weak_power": len(cells) < 10, "ok": not bad, "problems": bad, "values": V, "g3f": None, "g3g": None, "p_minus_b2": None}
    if "B4" in arms:
        s = stat(diff("B4", "B2"))
        s["verdict"] = classify(s["mean"], s["lower"])
        out["g3f"] = s
    if "P" in arms and "B4" in arms:
        s = stat(diff("P", "B4"))
        s["verdict"] = classify(s["mean"], s["lower"])
        out["g3g"] = s
    if "P" in arms:
        s = stat(diff("P", "B2"))
        s["verdict"] = classify(s["mean"], s["lower"])
        out["p_minus_b2"] = s
    pairs = {}
    for x, y in (("B4", "B2"), ("P", "B2"), ("P", "B4")):
        if x in arms and y in arms:
            pairs["%s-%s" % (x, y)] = {"pairs": sum(1 for c in cells for a, b in zip(runs(c, x), runs(c, y)) if a["sol"] == b["sol"]),
                                       "of": len(cells) * len(seeds)}
    by_family = {}
    for m in arms:
        for c, v in zip(cells, V[m]):
            by_family.setdefault(m, {}).setdefault(as1.parse(c)[0], []).append(v)
    out.update({"same_solution": pairs, "iters": {m: sum(r["info"]["iters"] for c in cells for r in runs(c, m)) / (len(cells) * len(seeds)) for m in arms},
                "by_family": {m: {str(f): sum(v) / len(v) for f, v in sorted(d.items())} for m, d in by_family.items()}})
    return out


def cmd_gate(a):
    if len(a) < 1:
        sys.exit(__doc__)
    out, rest = a[0], list(a[1:])
    root = opt(rest, "--root", None, str)
    reads_dir = opt(rest, "--reads", None, str)
    name = opt(rest, "--name", "m3e", str)
    config = opt(rest, "--config", CONFIG, str)
    if rest or root is None or reads_dir is None:
        sys.exit(__doc__)
    reads, paths = {}, []
    for d in sorted(os.listdir(root)):
        p = os.path.join(reads_dir, d, "m3e.%s.json" % name)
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
    g["problems"] += R.freeze_before_reads(config, paths)
    g["ok"] = not g["problems"]
    print("cells: %s" % " ".join(g["cells"]))
    for m in g["arms"]:
        print("  V(%-2s) %s" % (m, " ".join("%7.2f" % v for v in g["values"][m])))
    for key, label in (("g3f", "G3f B4 - B2"), ("g3g", "G3g P - B4"), ("p_minus_b2", "G3h P - B2")):
        s = g[key]
        if s is not None:
            print("%s:  mean %6.2f  lower %6.2f  -> %s%s" % (label, s["mean"], s["lower"], s.get("verdict", "-").upper(),
                                                              "   (weak power: fewer than 10 cells)" if g["weak_power"] else ""))
            print("  per cell: %s" % " ".join("%6.2f" % v for v in s["values"]))
    print("  same solution: %s   iterations %s" % (g["same_solution"], {m: round(v, 1) for m, v in g["iters"].items()}))
    if not g["ok"]:
        print("PROBLEMS: %s" % "; ".join(g["problems"]))
    MR.write_new(out, g)
    return 0 if g["ok"] else 1


# ---------------------------------------------------------------------------------------------------------------------------- kernel
def verify_allowed(g):
    """The kernel check is for a G3f or a G3g that passed or is borderline; and the reads must be sound."""
    if not g["ok"]:
        return False
    return any(g.get(k) is not None and g[k]["verdict"] in ("pass", "borderline") for k in ("g3f", "g3g"))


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
        sys.exit("the kernel check is for a G3f or G3g that passed or is borderline: g3f %s, g3g %s, ok %s" % (
            (g.get("g3f") or {}).get("verdict"), (g.get("g3g") or {}).get("verdict"), g["ok"]))
    import ship_run
    if os.path.abspath(ship_run.SHIP) != os.path.abspath(root):
        sys.exit("set SHIP_ROOT=%s (ship_run.SHIP is %s)" % (root, ship_run.SHIP))
    final = os.path.join(out, cell, "m3e.%s.verify.json" % name)
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    with open(os.path.join(out, cell, "m3e.%s.json" % name), encoding="utf-8") as f:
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
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "freeze":
        return cmd_freeze(rest)
    if cmd == "read":
        return cmd_read(rest)
    if cmd == "gate":
        return cmd_gate(rest)
    if cmd == "verify":
        return cmd_verify(rest)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
