"""Round RF controlled repairs. Preregistered opened cells only; sequential execution, exclusive output."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import rl_diagnose as D
import as_run

ROOT = D.ROOT


def run(command, log, env=None):
    started = time.perf_counter()
    with open(log, "x", encoding="utf-8") as f:
        p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line.rstrip(), flush=True)
        D.require(p.wait() == 0, "subprocess failed: " + str(log))
    return time.perf_counter() - started


def evaluate(out, tag, weight, sims):
    path = out / f"eval.{tag}.s{sims}.json"
    seconds = run([sys.executable, "-B", "rl/as_run.py", "eval", "--root", "build/as1", "--weights", str(weight),
                   "--sims", str(sims), "--k", "8", "--split", "val", "--out", str(path)], path.with_suffix(".log"))
    result = D.jload(path)
    D.require(all(r["valid"] for r in result["cells"]), "invalid evaluation")
    return result, seconds


def same(actual, reference):
    D.require(actual["model"] == reference["model"] and actual["sims"] == reference["sims"] and actual["k"] == reference["k"], "reference settings")
    expected = {r["cell"]: r for r in reference["cells"]}
    D.require(len(expected) == len(actual["cells"]), "reference row count")
    for row in actual["cells"]:
        for key in ("sol", "work", "routed", "valid", "runs"):
            D.require(row[key] == expected[row["cell"]][key], "legacy differs: " + row["cell"] + " " + key)


def capacity(out, weights):
    rows = []
    for group, (root, refpath, sims, names) in D.REFERENCES.items():
        refs = {r["cell"]: r for r in D.jload(refpath)["cells"]}
        for name in names:
            inst, _, _ = D.as1.load_cell(str(ROOT / root), name)
            for policy in ("rl", "h"):
                for enabled in (False, True):
                    t0 = time.perf_counter()
                    game = D.TraceGame(inst, capacity_mask=enabled)
                    if policy == "rl":
                        pol = D.E.NetNP(weights)
                        sol, _, work = D.E.play(game, pol, pol.prep(game), sims, K=8)
                    else:
                        st = game.rollout_h(game.init())
                        sol, work = game.final(st), {"decisions": len(st.chosen)}
                    work.update(game.work)
                    wall = time.perf_counter() - t0
                    ev = inst.evaluate(sol)
                    D.require(ev["valid"], "invalid repaired output")
                    if policy == "rl" and not enabled:
                        expected = refs[name]
                        D.require(sorted(sol) == expected["sol"] and work == expected["work"] and len(sol) == expected["routed"], "capacity legacy differs")
                    trace = D.capacity_trace(inst, game.last_order, sol)
                    if enabled:
                        D.require(trace["first_invalid"] is None and not trace["drops"] and not trace["raw_failure_hist"], "capacity prefix or final drops")
                    tag = f"{group}.{name}.{policy}.{int(enabled)}"
                    D.write_json(out / f"trace.{tag}.json", trace)
                    row = {"group": group, "cell": name, "policy": policy, "mask": enabled, "sims": sims if policy == "rl" else 0,
                           "chosen": len(game.last_order), "routed": len(sol), "drops": len(trace["drops"]), "valid": ev["valid"],
                           "raw_failure_hist": trace["raw_failure_hist"], "drop_failure_hist": trace["drop_failure_hist"],
                           "wall_s": wall, "work": work, "cost": ev.get("cost")}
                    rows.append(row)
                    print(f"capacity {tag}: {row['chosen']} -> {row['routed']} drop={row['drops']} {wall:.3f}s", flush=True)
    summary = []
    for group in D.REFERENCES:
        for policy in ("rl", "h"):
            for enabled in (False, True):
                sub = [r for r in rows if (r["group"], r["policy"], r["mask"]) == (group, policy, enabled)]
                entry = {"group": group, "policy": policy, "mask": enabled, "n": len(sub)}
                for key in ("chosen", "routed", "drops", "wall_s"):
                    entry[key] = sum(r[key] for r in sub)
                for key in ("raw_failure_hist", "drop_failure_hist"):
                    counts = Counter()
                    for r in sub:
                        counts.update(r[key])
                    entry[key] = dict(counts)
                summary.append(entry)
    D.write_json(out / "capacity.json", {"rows": rows, "summary": summary})
    return summary


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D.require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip(), "dirty source tree")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    fit = [c["name"] for c in D.as1.cells() if c["split"] == "fit"]
    samples = [f"build/as2/EB/r1/samples/{c}.npz" for c in fit]
    source = ["rl/as_env.py", "rl/as_learn.py", "rl/as_run.py", "scripts/as_ei.py", "scripts/rl_repair.py", "tests/test_as_repair.py",
              "docs/orders/rf-repair-order.md", "rl/data/as1/labels.json", "rl/data/as2/EB/model.json", D.weight_path(0),
              "build/rr-repro-1116/repro16.json", "build/rr-repro-1116/repro64.json", "build/rf-guards-1117/report.json"]
    source += samples + [f"build/as2/graphs/{c}.npz" for c in fit]
    source += D.capacity_paths(D.REFERENCES)
    source += [f"build/as1/{c}/{f}" for c in fit for f in ("pool.l2.json", "table.n1.json")]
    before = D.hashes(source)
    D.write_json(out / "hashes.before.json", before)
    D.require(D.sha(D.weight_path(0)) == D.WEIGHT_SHA[0], "r0 SHA")
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "training": {}, "eval_seconds": {}, "numpy": D.np.__version__, "scipy": D.scipy.__version__}
    t0 = time.perf_counter()
    try:
        evaluations = {}
        for sims in (16, 64, 0):
            ev, sec = evaluate(out, "r0", ROOT / D.weight_path(0), sims)
            evaluations[("r0", sims)] = ev
            record["eval_seconds"][f"r0.s{sims}"] = sec
            if sims:
                same(ev, D.jload(f"build/rr-repro-1116/repro{sims}.json"))
        train_env = dict(os.environ)
        prefix = ROOT / ".deps/rl"
        train_env["PATH"] = str(prefix) + os.pathsep + str(prefix / "Library/bin") + os.pathsep + train_env["PATH"]
        for support in ("k", "alive"):
            target = out / f"{support}.json"
            command = [str(prefix / "python.exe"), "-B", "-W", "ignore", "rl/as_learn.py", "train", "--graphs", "build/as2/graphs",
                       "--samples", *samples, "--out", str(target), "--init", D.weight_path(0), "--arm", "EB", "--value-target", "q",
                       "--sharpen", "1", "--epochs", "40", "--lr", ".001", "--seed", "1", "--device", "cpu",
                       "--policy-support", support, "--log", str(out / f"{support}.train.json")]
            sec = run(command, out / f"{support}.train.log", train_env)
            log = D.jload(out / f"{support}.train.json")
            D.require(log["samples"] == 8475 and len(log["log"]) == 40 and all(D.np.isfinite(r[k]) for r in log["log"] for k in ("policy", "value", "aux")), "training output invalid")
            record["training"][support] = {"wall_s": sec, "sha": D.sha(target), "model": log["model"], "torch": log["torch"], "device": log["device"]}
        for support in ("k", "alive"):
            for sims in (0, 16, 64):
                ev, sec = evaluate(out, support, out / f"{support}.json", sims)
                evaluations[(support, sims)] = ev
                record["eval_seconds"][f"{support}.s{sims}"] = sec
        policy_rows = [{"model": tag, "sims": sims, "summary": ev["summary"]} for (tag, sims), ev in evaluations.items()]
        eligible = all(evaluations[("alive", s)]["summary"]["100"]["agent"] > evaluations[(tag, s)]["summary"]["100"]["agent"]
                       and evaluations[("alive", s)]["summary"]["25"]["agent"] >= evaluations[(tag, s)]["summary"]["25"]["agent"]
                       for s in (16, 64) for tag in ("r0", "k"))
        eligible = eligible and all(r["wall_s"] <= r["budget_s"] for s in (16, 64) for r in evaluations[("alive", s)]["cells"])
        D.write_json(out / "policy.json", {"rows": policy_rows, "development_candidate": eligible, "new_rl_claim": False})
        record["policy_candidate"] = eligible
        record["capacity_summary"] = capacity(out, D.E.load_weights(str(ROOT / D.weight_path(0))))
    except BaseException as e:
        record["failure"] = repr(e)
        raise
    finally:
        after = D.hashes(source)
        D.write_json(out / "hashes.after.json", after)
        record["changed"] = [p for p in before if before[p] != after[p]]
        record["wall_s"] = time.perf_counter() - t0
        D.write_json(out / "run.json", record)
        D.require(not record["changed"], "input changed")
    print("RF DONE", flush=True)


if __name__ == "__main__":
    main()
