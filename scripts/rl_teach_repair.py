"""Round RH: paired teacher data, actual retraining, and opened-cell comparisons. Serial and exclusive."""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import rl_diagnose as D
from rl_repair import run
import as_gen
import as_run
import as_teacher
import m3e_run

ROOT = D.ROOT
ARMS = ("policy", "diverse")
GROUPS = {
    "val0": ("build/as1", 0, [c["name"] for c in D.as1.cells() if c["split"] == "val"]),
    "val16": ("build/as1", 16, [c["name"] for c in D.as1.cells() if c["split"] == "val"]),
    **{g: (r, s, ns) for g, (r, _, s, ns) in D.REFERENCES.items() if g != "dev500s4"},
}


def evaluate(out, tag, weights, group):
    root, sims, names = GROUPS[group]
    path = out / f"eval.{tag}.{group}.json"
    run([sys.executable, "-B", "rl/as_run.py", "eval", "--root", root, "--weights", str(weights),
         "--sims", str(sims), "--k", "8", "--names", ",".join(names), "--capacity-mask", "--out", str(path)],
        path.with_suffix(".log"))
    result = D.jload(path)
    D.require(all(r["valid"] for r in result["cells"]), "invalid evaluation")
    if tag == "r0" and group in D.REFERENCES:
        refs = {r["cell"]: r for r in D.jload("build/rf-repair-1117/capacity.json")["rows"]
                if r["group"] == group and r["policy"] == "rl" and r["mask"]}
        for row in result["cells"]:
            ref = refs[row["cell"]]
            trace = D.jload(f"build/rf-repair-1117/trace.{group}.{row['cell']}.rl.1.json")
            D.require(row["routed"] == ref["routed"] and row["work"] == ref["work"], "masked r0 work/count differs")
            D.require(row["sol"] == sorted(trace["solution"]), "masked r0 solution differs")
    return result


def collect(out, fit, weights):
    for arm in ARMS:
        (out / arm / "samples").mkdir(parents=True)
    rows = []
    for name in fit:
        inst, _, _ = D.as1.load_cell("build/as1", name)
        t0 = time.perf_counter()
        def progress(n, total, seconds):
            if n % 8 == 0 or n == total:
                print(f"teacher {name} state {n}/{total} {seconds:.1f}s", flush=True)
        graph, data, meta = as_teacher.collect(inst, weights, max_states=24, sims=96, progress=progress)
        with D.np.load(ROOT / "build/as2/graphs" / (name + ".npz")) as frozen:
            for key, value in as_gen.graph_arrays(graph).items():
                D.require(D.np.array_equal(frozen[key], value), "frozen graph differs: " + name + " " + key)
        D.require(len(data["policy"]) == len(data["diverse"]) > 0, "paired sample counts")
        for a, b in zip(data["policy"], data["diverse"]):
            for key in ("alive", "glob"):
                D.require(D.np.array_equal(a[key], b[key]), "paired source states differ")
        for arm, width in (("policy", 8), ("diverse", 80)):
            with open(out / arm / "samples" / (name + ".npz"), "xb") as f:
                D.np.savez(f, cell=D.np.array(name), **as_gen.pack(data[arm], graph.n, width))
        meta.update(cell=name, wall_s=time.perf_counter() - t0)
        D.write_json(out / f"teacher.{name}.json", meta)
        rows.extend(dict(r, cell=name) for r in meta["records"])
        print(f"teacher DONE {name}: {meta['states']} paired samples {meta['wall_s']:.1f}s", flush=True)
    summary = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = {"samples": len(sub), "improved": sum(r["delta"] > 0 for r in sub),
                        "outside_labels": sum(r["outside_label"] for r in sub),
                        "sum_conditional_delta": sum(r["delta"] for r in sub),
                        "delta_hist": dict(Counter(r["delta"] for r in sub)),
                        "mean_outside_visit_mass": float(D.np.mean([r["outside_visit_mass"] for r in sub]))}
    p = {(r["cell"], r["state"]): r for r in rows if r["arm"] == "policy"}
    ds = [r["routed"] - p[r["cell"], r["state"]]["routed"] for r in rows if r["arm"] == "diverse"]
    summary["paired_delta_hist"] = dict(Counter(ds))
    summary["sum_paired_conditional_delta"] = sum(ds)
    summary["not_online_gain"] = True
    D.write_json(out / "teacher.json", summary)
    return summary


def train(out, fit, samples):
    env = dict(os.environ)
    prefix = ROOT / ".deps/rl"
    env["PATH"] = str(prefix) + os.pathsep + str(prefix / "Library/bin") + os.pathsep + env["PATH"]
    result = {}
    for arm in ARMS:
        paths = [str(out / arm / "samples" / (name + ".npz")) for name in fit]
        target = out / f"{arm}.json"
        seconds = run([str(prefix / "python.exe"), "-B", "-W", "ignore", "rl/as_learn.py", "train",
                       "--graphs", "build/as2/graphs", "--samples", *paths, "--out", str(target),
                       "--init", D.weight_path(0), "--arm", "EB", "--value-target", "z", "--policy-support", "alive",
                       "--sharpen", "1", "--epochs", "40", "--lr", ".001", "--seed", "1", "--device", "cpu",
                       "--log", str(out / f"{arm}.train.json")], out / f"{arm}.train.log", env)
        log = D.jload(out / f"{arm}.train.json")
        D.require(log["samples"] == samples and len(log["log"]) == 40 and
                  all(D.np.isfinite(r[k]) for r in log["log"] for k in ("policy", "value", "aux")), "invalid training output")
        result[arm] = {"model": log["model"], "sha": D.sha(target), "samples": log["samples"], "wall_s": seconds,
                       "torch": log["torch"], "device": log["device"]}
    return result


def baselines(out):
    cfg = m3e_run.load_frozen("rl/data/m3e/config.json")
    labels = D.jload("rl/data/as1/labels.json")["cells"]
    rows = []
    for group in ("val64", "dev250", "dev500s8"):
        root, _, names = GROUPS[group]
        for name in names:
            inst, _, _ = D.as1.load_cell(root, name)
            lab = as_run.label_of(root, name, labels)
            for arm in ("B2", "B4"):
                record = m3e_run.run_method(inst, arm, cfg, seed=1, budget=lab["budget_s"])
                D.require(record["valid"] and record["info"]["legalized"] == 0, "invalid baseline or final drops")
                record.update(cell=name, group=group, budget_s=lab["budget_s"],
                              strict_over_budget=record["wall"] > lab["budget_s"],
                              budget_excess_s=max(0., record["wall"] - lab["budget_s"]))
                rows.append(record)
                D.write_json(out / f"baseline.{arm}.{name}.json", record)
                print(f"baseline {arm} {name}: {record['routed']} {record['wall']:.3f}/{lab['budget_s']:.1f}s", flush=True)
    D.write_json(out / "baselines.json", {"rows": rows, "seed": 1, "strict_deadline": False})
    return rows


def gate(evaluations):
    def total(tag, group, scale=None):
        return sum(r["routed"] for r in evaluations[tag, group]["cells"]
                   if scale is None or as_run.scale_of(r["runs"]) == scale)
    checks = {}
    for ref in ("r0", "policy"):
        for group in ("val16", "val64"):
            checks[f"100.{group}.above.{ref}"] = total("diverse", group, 100) > total(ref, group, 100)
            checks[f"25.{group}.noninferior.{ref}"] = total("diverse", group, 25) >= total(ref, group, 25)
        checks[f"250.noninferior.{ref}"] = total("diverse", "dev250") >= total(ref, "dev250")
        checks[f"500.above.{ref}"] = total("diverse", "dev500s8") > total(ref, "dev500s8")
    checks["within_budget"] = all(r["wall_s"] <= r["budget_s"] for g in GROUPS if g != "val0"
                                   for r in evaluations["diverse", g]["cells"])
    return {"checks": checks, "development_candidate": all(checks.values()), "new_rl_claim": False,
            "default_replaced": False}


def write_comparison(out, report):
    D.write_json(out / "comparison.json", report)


def finish_report(out):
    """Recover only RH's checkpoint/report name collision, preserving all completed measurements."""
    previous = D.jload(out / "run.json")
    D.require(previous["failure"] == "FileExistsError(17, 'File exists')" and previous["changed"] == [],
              "not the preregistered reporting collision")
    before = D.jload(out / "hashes.before.json")
    D.require(before == D.jload(out / "hashes.after.json"), "original run changed inputs")
    now = D.hashes(before.keys())
    changed = sorted(p for p in before if before[p] != now[p])
    D.require(changed == ["docs/orders/rh-teacher-order.md", "scripts/rl_teach_repair.py"], "unapproved recovery changes")
    evaluations = {}
    for tag in ("r0", *ARMS):
        weight = ROOT / D.weight_path(0) if tag == "r0" else out / f"{tag}.json"
        if tag != "r0":
            D.require(D.sha(weight) == previous["training"][tag]["sha"], "checkpoint changed")
            log = D.jload(out / f"{tag}.train.json")
            D.require(log["samples"] == 918 and len(log["log"]) == 40, "incomplete training")
        for group, (_, sims, names) in GROUPS.items():
            ev = D.jload(out / f"eval.{tag}.{group}.json")
            D.require(ev["model"] == D.E.model_id(str(weight)) and ev["sims"] == sims and ev["k"] == 8 and ev["capacity_mask"],
                      "evaluation settings changed")
            D.require([r["cell"] for r in ev["cells"]] == names and all(r["valid"] for r in ev["cells"]), "incomplete evaluation")
            evaluations[tag, group] = ev
    # All prior outputs are immutable recovery inputs. No training/evaluation is repeated.
    paths = list(now) + [str(p.relative_to(ROOT)).replace("\\", "/") for p in out.rglob("*") if p.is_file()]
    paths += ["tests/test_rl_teach_repair.py"]
    protected = D.hashes(paths)
    target = out / "finish"
    target.mkdir(exist_ok=False)
    D.write_json(target / "hashes.before.json", protected)
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "previous_commit": previous["commit"], "previous_failure": previous["failure"], "failure": None,
              "source_changes": changed}
    started = time.perf_counter()
    try:
        report = gate(evaluations)
        report["rows"] = [{"model": t, "group": g, "summary": ev["summary"]} for (t, g), ev in evaluations.items()]
        write_comparison(target, report)
        record["development_candidate"] = report["development_candidate"]
        baselines(target)
    except BaseException as e:
        record["failure"] = repr(e)
        raise
    finally:
        after = D.hashes(paths)
        D.write_json(target / "hashes.after.json", after)
        record["changed"] = [p for p in protected if protected[p] != after[p]]
        record["wall_s"] = time.perf_counter() - started
        D.write_json(target / "run.json", record)
        D.require(not record["changed"], "recovery input changed")
    print("RH FINISH DONE", flush=True)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--finish-report", action="store_true")
    a = ap.parse_args()
    D.require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip(), "dirty source tree")
    out = ROOT / a.out
    if a.finish_report:
        finish_report(out)
        return
    out.mkdir(parents=True, exist_ok=False)
    fit = [c["name"] for c in D.as1.cells() if c["split"] == "fit"]
    source = D.SOURCES + ["rl/as_teacher.py", "rl/as_run.py", "scripts/as_ei.py", "scripts/rl_teach_repair.py",
                         "scripts/rl_repair.py", "scripts/m3e_run.py", "scripts/m3b_run.py", "scripts/m3e_pot.py",
                         "rl/assign_lns2.py", "rl/assign_lns.py", "rl/assign_scale.py", "scripts/m3_run.py", "rl/data/m3b/config.json",
                         "rl/data/m3e/config.json", "rl/data/as1/labels.json", "rl/data/as2/EB/model.json",
                         "docs/orders/rh-teacher-order.md", "tests/test_as_teacher.py", "tests/test_as_repair.py", D.weight_path(0),
                         "build/rf-repair-1117/capacity.json", "build/rh-guards-1117.json"]
    source += [f"build/as2/graphs/{c}.npz" for c in fit]
    source += [f"build/as1/{c}/{f}" for c in fit for f in ("pool.l2.json", "table.n1.json")]
    for group in ("val64", "dev250", "dev500s8"):
        root, _, names = GROUPS[group]
        source += [f"{root}/{c}/{f}" for c in names for f in ("pool.l2.json", "table.n1.json")]
        source += [f"build/rf-repair-1117/trace.{group}.{c}.rl.1.json" for c in names]
        if root == "build/m0b":
            source += [f"{root}/{c}/m0b.m1.json" for c in names]
    before = D.hashes(source)
    D.write_json(out / "hashes.before.json", before)
    D.require(D.sha(D.weight_path(0)) == D.WEIGHT_SHA[0], "r0 SHA")
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "numpy": D.np.__version__, "scipy": D.scipy.__version__}
    started = time.perf_counter()
    try:
        evaluations = {("r0", g): evaluate(out, "r0", ROOT / D.weight_path(0), g) for g in GROUPS}
        record["teacher"] = collect(out, fit, D.E.load_weights(str(ROOT / D.weight_path(0))))
        record["training"] = train(out, fit, record["teacher"]["policy"]["samples"])
        for arm in ARMS:
            for group in GROUPS:
                evaluations[arm, group] = evaluate(out, arm, out / f"{arm}.json", group)
        report = gate(evaluations)
        report["rows"] = [{"model": t, "group": g, "summary": ev["summary"]} for (t, g), ev in evaluations.items()]
        write_comparison(out, report)
        record["development_candidate"] = report["development_candidate"]
        baselines(out)
    except BaseException as e:
        record["failure"] = repr(e)
        raise
    finally:
        after = D.hashes(source)
        D.write_json(out / "hashes.after.json", after)
        record["changed"] = [p for p in before if before[p] != after[p]]
        record["wall_s"] = time.perf_counter() - started
        D.write_json(out / "run.json", record)
        D.require(not record["changed"], "input changed")
    print("RH DONE", flush=True)


if __name__ == "__main__":
    main()
