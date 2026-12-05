"""Expert iteration for the assignment agent (docs/orders/m2-agent-order.md). Orchestrates the tools of rl/as_gen.py, rl/as_learn.py and
rl/as_run.py; nothing here computes a solution.

  python scripts/as_ei.py run --arm E|EB --out build/as2/E [--rounds 4] [--patience 2] [--min-gain 0.1] [--workers 14]
                              [--games25 8] [--games100 4] [--sims 48] [--eval-sims 16] [--epochs0 80] [--epochs 40]
                              [--cells a,b] [--val-names a,b]

Round 0: the teacher is PUCT whose prior is the min-kill preference and whose leaf value is the min-kill rollout (no network). Round r >= 1:
the teacher's prior is the network of round r - 1 and its leaf value mixes that network with the rollout (lam 0.5). Each round trains on
the samples of that round only (`--aggregate`: of every round so far), from the weights of the previous round (round 0 from scratch);
`--anchor` makes the min-kill choice one of the teacher's actions. After each round the weights are evaluated
net-only on the validation cells; a round counts as an improvement when its mean routed on the 100-run validation cells beats the
reference by more than `--min-gain`; the run stops after `--patience` rounds without one or at `--rounds`. The selected round is the one with
the highest 100-run validation mean (then the 25-run mean, then the earlier round).

The training data are the fit cells only; the validation cells are read by the evaluation; a test cell is refused by rl/as1.py. A stage whose
output file exists is skipped, so a stopped run resumes."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL = os.path.join(REPO, "rl")
sys.path.insert(0, RL)
import as1  # noqa: E402

PY = sys.executable
LABELS = os.path.join(RL, "data", "as1", "labels.json")


def fit_cells():
    return [c for c in as1.cells() if c["split"] == "fit"]


def val_cells():
    return [c for c in as1.cells() if c["split"] == "val"]


def games_for(runs, g25, g100):
    return g25 if runs < 60 else g100


def decide(history, patience, min_gain):
    """history: per round {"val100", "val25"}. Returns (index of the selected round, whether to stop)."""
    ref, since = None, 0
    for h in history:
        if ref is None or h["val100"] > ref + min_gain:
            ref, since = h["val100"], 0
        else:
            since += 1
    best = max(range(len(history)), key=lambda i: (history[i]["val100"], history[i]["val25"], -i))
    return best, since >= patience


def sh(cmd, log=None, cwd=REPO):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.perf_counter()
    r = subprocess.run([PY, "-W", "ignore"] + cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=cwd)
    if log:
        with open(log, "w", encoding="utf-8") as f:
            f.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit("failed (%d): %s\n%s" % (r.returncode, " ".join(cmd[:4]), (r.stdout + r.stderr)[-1500:]))
    return time.perf_counter() - t0


def stage_prep(root, gdir, cells, workers):
    os.makedirs(gdir, exist_ok=True)
    todo = [c for c in cells if not os.path.exists(os.path.join(gdir, c["name"] + ".npz"))]

    def one(c):
        return sh([os.path.join(RL, "as_gen.py"), "prep", "--root", root, "--cell", c["name"], "--labels", LABELS, "--out", gdir])

    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(one, todo))


def stage_teach(root, sdir, cells, weights, args, rnd, workers):
    os.makedirs(sdir, exist_ok=True)
    todo = [c for c in cells if not os.path.exists(os.path.join(sdir, c["name"] + ".json"))]      # the .json is written last

    def one(c):
        cmd = [os.path.join(RL, "as_gen.py"), "teach", "--root", root, "--cell", c["name"], "--games", str(games_for(c["runs"], args.games25, args.games100)),
               "--sims", str(args.sims), "--seed", str(rnd), "--lam", str(args.lam), "--out", os.path.join(sdir, c["name"] + ".npz")]
        if args.anchor:
            cmd += ["--anchor"]
        if weights:
            cmd += ["--weights", weights]
        if getattr(args, "teacher_proposal", "policy") != "policy":
            cmd += ["--proposal", args.teacher_proposal]
        if getattr(args, "visit_once", False):
            cmd += ["--visit-once"]
        if getattr(args, "capacity_mask", False):
            cmd += ["--capacity-mask"]
        return sh(cmd)

    with ThreadPoolExecutor(workers) as ex:
        return sum(ex.map(one, todo))


def stage_train(gdir, sdirs, cells, out, init, args, rnd):
    cmd = [os.path.join(RL, "as_learn.py"), "train", "--graphs", gdir, "--samples"] + [os.path.join(d, c["name"] + ".npz") for d in sdirs for c in cells] + [
        "--out", out, "--arm", args.arm, "--value-target", args.value_target, "--sharpen", str(args.sharpen), "--epochs", str(args.epochs0 if init is None else args.epochs), "--seed", str(rnd), "--log", out[:-5] + ".train.json"]
    if init:
        cmd += ["--init", init]
    if getattr(args, "policy_support", "k") != "k":
        cmd += ["--policy-support", args.policy_support]
    return sh(cmd, log=out[:-5] + ".train.txt")


def stage_eval(root, weights, out, args, split, scale=None, names=None):
    cmd = [os.path.join(RL, "as_run.py"), "eval", "--root", root, "--weights", weights, "--sims", str(args.eval_sims), "--split", split, "--out", out]
    if scale:
        cmd += ["--scale", str(scale)]
    if names:
        cmd += ["--names", ",".join(names)]
    if getattr(args, "capacity_mask", False):
        cmd += ["--capacity-mask"]
    return sh(cmd, log=out[:-5] + ".txt")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def cmd_run(a):
    root = os.path.join(REPO, a.root) if not os.path.isabs(a.root) else a.root
    out = a.out if os.path.isabs(a.out) else os.path.join(REPO, a.out)
    os.makedirs(out, exist_ok=True)
    fit = fit_cells()
    if a.cells:
        names = a.cells.split(",")
        fit = [c for c in fit if c["name"] in names]
        assert len(fit) == len(names), "every --cells name must be a fit cell"
    val_names = a.val_names.split(",") if a.val_names else [c["name"] for c in val_cells()]
    assert all(c["split"] == "fit" for c in fit)
    gdir = os.path.join(a.graphs or os.path.join(os.path.dirname(out), "graphs"))
    gdir = gdir if os.path.isabs(gdir) else os.path.join(REPO, gdir)
    log = []
    man_path = os.path.join(out, "run.json")
    t_prep = stage_prep(root, gdir, fit, a.workers)
    print("prep %.1fs (%d fit cells)" % (t_prep, len(fit)), flush=True)
    prev = None
    for rnd in range(a.rounds):
        rd = os.path.join(out, "r%d" % rnd)
        os.makedirs(rd, exist_ok=True)
        w = os.path.join(rd, "w.json")
        rec = {"round": rnd}
        if not os.path.exists(w):
            rec["teach_s"] = stage_teach(root, os.path.join(rd, "samples"), fit, prev, a, rnd, a.workers)
            sdirs = [os.path.join(out, "r%d" % k, "samples") for k in (range(rnd + 1) if a.aggregate else [rnd])]
            rec["train_s"] = stage_train(gdir, sdirs, fit, w, prev, a, rnd)
        ev = os.path.join(rd, "val.json")
        if not os.path.exists(ev):
            rec["eval_s"] = stage_eval(root, w, ev, a, "val", names=val_names)
        fe = os.path.join(rd, "fit100.json")
        if not os.path.exists(fe):
            rec["fit_eval_s"] = stage_eval(root, w, fe, a, "fit", scale=100, names=[c["name"] for c in fit if c["runs"] == 100] or None) if any(c["runs"] == 100 for c in fit) else 0.0
        v, f = jload(ev)["summary"], (jload(fe)["summary"] if os.path.exists(fe) else {})
        from_model = jload(ev)["model"]
        rec.update({"model": from_model, "val100": v.get("100", {}).get("agent", 0.0), "val25": v.get("25", {}).get("agent", 0.0),
                    "fit100": f.get("100", {}).get("agent"), "invalid": sum(s["invalid"] for s in v.values()), "val": v})
        log.append(rec)
        best, stop = decide(log, a.patience, a.min_gain)
        print("round %d %s val100 %.2f val25 %.2f fit100 %s invalid %d  (best round %d%s)" % (
            rnd, rec["model"], rec["val100"], rec["val25"], "%.2f" % rec["fit100"] if rec["fit100"] is not None else "-", rec["invalid"], best,
            ", stop" if stop else ""), flush=True)
        prev = w
        if stop:
            break
    best, _stop = decide(log, a.patience, a.min_gain)
    sel = os.path.join(out, "selected.json")
    shutil.copyfile(os.path.join(out, "r%d" % best, "w.json"), sel)
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump({"arm": a.arm, "args": vars(a), "rounds": log, "selected_round": best, "selected_model": log[best]["model"]}, f, indent=1, sort_keys=True)
    print("selected round %d %s -> %s" % (best, log[best]["model"], sel), flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=("E", "EB"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--root", default="build/as1")
    r.add_argument("--graphs")
    r.add_argument("--rounds", type=int, default=4)
    r.add_argument("--patience", type=int, default=2)
    r.add_argument("--min-gain", type=float, default=0.1, dest="min_gain")
    r.add_argument("--workers", type=int, default=14)
    r.add_argument("--games25", type=int, default=8)
    r.add_argument("--games100", type=int, default=4)
    r.add_argument("--sims", type=int, default=48)
    r.add_argument("--lam", type=float, default=0.5)
    r.add_argument("--value-target", choices=("z", "q", "mix"), default="q", dest="value_target")
    r.add_argument("--sharpen", type=float, default=1.0)
    r.add_argument("--policy-support", choices=("k", "alive"), default="k")
    r.add_argument("--aggregate", action="store_true")
    r.add_argument("--anchor", action="store_true")
    r.add_argument("--teacher-proposal", choices=("policy", "diverse"), default="policy")
    r.add_argument("--visit-once", action="store_true")
    r.add_argument("--capacity-mask", action="store_true")
    r.add_argument("--eval-sims", type=int, default=16, dest="eval_sims")
    r.add_argument("--epochs0", type=int, default=80)
    r.add_argument("--epochs", type=int, default=40)
    r.add_argument("--cells")
    r.add_argument("--val-names", dest="val_names")
    a = ap.parse_args(argv)
    cmd_run(a)


if __name__ == "__main__":
    main(sys.argv[1:])
