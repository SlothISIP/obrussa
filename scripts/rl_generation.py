"""RJ: serial, preregistered candidate-generation expert iteration on opened N7 cells."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))
import numpy as np
import gen_env as E
import gen_model as M
import gen_search as S
import n7_room as N7

CELLS = tuple(f"f{f}-n250-s9" for f in range(1, 6))
FIT, DEV = CELLS[:3], CELLS[3:]
ARMS = ("H", "BC", "EI1", "EI2", "EI2-static", "T4", "PF-G", "CG-G", "OM-G", "OM-L")


def write(path, value):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pins():
    files = []
    for c in CELLS:
        d = ROOT / "build/m0b" / c
        files.extend(d / n for n in ("pool.l2.json", "table.n1.json", "m0b.m1.json",
                                    c + ".scene.json", c + ".obrussa.pairs.json", c + ".groups.json"))
        files.extend(ROOT / "build/n7/n1" / c / n for n in ("pool.u1.json", "table.v1.json"))
        scene = json.loads((d / (c + ".scene.json")).read_text(encoding="utf-8"))
        files.append(Path(E.D.N3.PACKS) / (scene["pack"] + ".json"))
    files += [ROOT / "rl/data/n4" / n for n in ("model.json", "kind.json")]
    files += [ROOT / "build/as2/EB/r0/w.json", ROOT / "rl/data/as2/EB/model.json"]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files}


def summary(env, state, final, read, wall):
    return {"cell": env.cell, "runs": len(env.dc.runs), "budget": env.budget,
            "start": len(env.initial.sol), "start_ids": list(env.initial.sol),
            "attempts": list(state.attempted), "keys": [env.dc.keys[c] for c in state.attempted],
            "accepted": list(state.accepted), "refused": list(state.refused),
            "refusal_hist": {"U1_ABSENT_OR_DUP": len(state.refused)},
            "before_final_read": len(state.sol), "routed": len(final.sol), "sol": list(final.sol),
            "valid": True, "work": dict(env.work), "final_read": read, "wall_s": wall,
            "replay_only": True, "kernel_checked": False}


def collect(out, tag, model):
    folder = out / tag
    folder.mkdir()
    paths, report = [], []
    for cell in FIT:
        env = E.Environment(cell)
        state = env.initial
        at = set(np.linspace(0, env.budget - 1, 16, dtype=int).tolist())
        samples, records = [], []
        t0 = time.perf_counter()
        while not env.terminal(state):
            step = len(state.attempted)
            if step in at:
                if tag == "bc":
                    obs = env.observation(state)
                    q = E.heuristic(obs)
                    ids = np.flatnonzero(obs["mask"])
                    targets = q[ids]
                    action = E.select(obs, q)
                    rec = {"incumbent": action, "chosen": action, "imitation_only": True}
                else:
                    action, obs, ids, targets, rec = S.search(env, state, model, sims=12, depth=2)
                samples.append((obs, ids, targets, len(state.sol)))
                records.append(dict(rec, step=step, prefix=list(state.attempted), start_routed=len(state.sol)))
                print(f"collect {tag} {cell} {step}/{env.budget}: routed={len(state.sol)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            else:
                obs = env.observation(state)
                q = model.predict(obs)[0] if model else E.heuristic(obs)
                action = E.select(obs, q)
            state = env.step(state, action)
        final, read = env.finish(state)
        for i, (obs, ids, targets, count) in enumerate(samples):
            path = folder / f"{cell}.{i:02d}.npz"
            with open(path, "xb") as f:
                np.savez_compressed(f, **{k: obs[k] for k in ("x", "run", "adj")}, ids=ids.astype(np.int64),
                                    target=targets.astype(np.float32), **{"return": np.array(len(final.sol)-count, np.float32)})
            paths.append(path)
        row = summary(env, state, final, read, time.perf_counter()-t0)
        row["records"] = records
        write(out / f"collect.{tag}.{cell}.json", row)
        report.append(row)
        print(f"collect DONE {tag} {cell}: {len(final.sol)}", flush=True)
    write(out / f"collect.{tag}.json", {"cells": report, "samples": len(paths)})
    return paths


def train(out, tag, paths, init=None, kind=None):
    py = ROOT / ".deps/rl/python.exe"
    env = dict(os.environ)
    env["PATH"] = str(py.parent) + os.pathsep + str(py.parent / "Library/bin") + os.pathsep + env["PATH"]
    target = out / f"{tag}.model.json"
    args = [str(py), "-B", "rl/gen_model.py", "--samples", *map(str, paths), "--out", str(target),
            "--epochs", "24", "--kind", kind or ("bc" if tag == "bc" else "ei")]
    if init:
        args += ["--init", str(init)]
    print(f"TRAIN {tag}: {len(paths)} samples, CPU conda-forge Torch", flush=True)
    with open(out / f"{tag}.train.log", "x", encoding="utf-8") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"TRAIN DONE {tag}: {sha(target)}", flush=True)
    return M.Model(target)


def evaluate(out, models, reuse=None, arms=ARMS):
    results = []
    for cell in CELLS:
        qtab = meta = None
        for arm in arms:
            prior = (reuse.get((cell, arm)) if isinstance(reuse, dict) else
                     None if reuse is None else reuse / f"eval.{cell}.{arm}.json")
            if (arm != "T4" or isinstance(reuse, dict)) and prior is not None and prior.exists():
                row = json.loads(prior.read_text(encoding="utf-8"))
                if row["cell"] != cell or row["arm"] != arm or not row["valid"]:
                    raise RuntimeError("invalid reusable evaluation")
                row["reused_from"] = {"path": str(prior.relative_to(ROOT)), "sha256": sha(prior)}
                write(out / f"eval.{cell}.{arm}.json", row)
                results.append(row)
                print(f"REUSE {arm} {cell}: {row['routed']}", flush=True)
                continue
            print(f"EVAL START {arm} {cell}", flush=True)
            env = E.Environment(cell)
            t0 = time.perf_counter()
            if arm in ("T4", "PF-G", "CG-G", "OM-G", "OM-L"):
                meta = E.D.N3.Meta(env.dc)
                if arm == "OM-L":
                    print(f"OM-L public parent geometry/pair predictions START {cell}", flush=True)
                    with N7.fresh():
                        qtab, qinfo = E.D.q_table(env.dc, meta)
                    write(out / f"q.{cell}.json", qinfo)
                    print(f"OM-L predictions DONE {cell}: {qinfo['U']} pairs", flush=True)
                state = E.baseline(env, arm, meta, qtab if arm == "OM-L" else None)
            else:
                state = env.initial
                fixed = None
                while not env.terminal(state):
                    obs = env.observation(state)
                    if arm == "H":
                        q = E.heuristic(obs)
                    elif arm == "EI2-static" and fixed is not None:
                        q = fixed
                    else:
                        key = "EI2" if arm == "EI2-static" else arm
                        q = models[key].predict(obs)[0]
                        if arm == "EI2-static":
                            fixed = q.copy()
                    state = env.step(state, E.select(obs, q))
                    if len(state.attempted) % 20 == 0:
                        print(f"eval {arm} {cell}: {len(state.attempted)}/{env.budget}, routed={len(state.sol)}", flush=True)
            final, read = env.finish(state)
            row = dict(summary(env, state, final, read, time.perf_counter()-t0), arm=arm, split="fit" if cell in FIT else "dev")
            write(out / f"eval.{cell}.{arm}.json", row)
            results.append(row)
            print(f"EVAL DONE {arm} {cell}: {row['routed']} ({row['wall_s']:.1f}s)", flush=True)
    write(out / "evaluation.json", results)
    return results


def gate(rows, arms=ARMS, rivals=None):
    table = {cell: {r["arm"]: r["routed"] for r in rows if r["cell"] == cell} for cell in CELLS}
    rivals = rivals or ("H", "T4", "PF-G", "CG-G", "OM-G", "OM-L")
    gains = {c: table[c]["EI2"] - max(table[c][a] for a in rivals) for c in CELLS}
    checks = {
        "legal": all(r["valid"] and not r["final_read"]["legalized"] for r in rows),
        "budget": all(len(r["attempts"]) <= r["budget"] and len(set(r["attempts"])) == len(r["attempts"]) for r in rows),
        "same_starts": all(len({tuple(r["start_ids"]) for r in rows if r["cell"] == c}) == 1 for c in CELLS),
        "dev_above_each_rival": all(gains[c] >= 0 for c in DEV) and sum(gains[c] for c in DEV) >= 2,
        "dev_above_bc": sum(table[c]["EI2"] - table[c]["BC"] for c in DEV) >= 2,
        "dev_above_static": sum(table[c]["EI2"] - table[c]["EI2-static"] for c in DEV) > 0,
    }
    if "BC-extra" in arms:
        checks["dev_above_matched_imitation"] = sum(table[c]["EI2"] - table[c]["BC-extra"] for c in DEV) >= 2
    return {"arms": arms, "rivals": rivals, "table": table, "totals": {a: sum(table[c][a] for c in CELLS) for a in arms},
            "dev_totals": {a: sum(table[c][a] for c in DEV) for a in arms}, "gain_vs_cell_best": gains,
            "checks": checks, "development_pass": all(checks.values()), "production_adoption": False,
            "heldout_claim": False, "real_wall_claim": False}


def screen(original):
    """Same acceptance gate, cheaper evaluation order. A subset can prove failure,
    never success. All slow rivals run when the necessary screen passes.
    Registered before any dev evaluation; training/checkpoints are fixed.
    """
    before = json.loads((original / "inputs.json").read_text(encoding="utf-8"))
    if pins() != before:
        raise RuntimeError("input pins differ")
    older = json.loads((original / "finish/preserved.json").read_text(encoding="utf-8"))
    if any(sha(ROOT / p) != digest for p, digest in older.items()):
        raise RuntimeError("original artifacts changed")
    model_paths = {"BC": original / "bc.model.json", "EI1": original / "ei1.model.json",
                   "EI2": original / "ei2.model.json", "BC-extra": original / "finish/imitation2.model.json"}
    expected = {
        "BC": "cae82b6744cae989b88be89c0d614dab8535d2bea56b3abc308426d50b4cda4b",
        "EI1": "259f1dceb1c752a0aa5aac505804f91b8fbd4828ad7981dd071ab7c80d5eb2fa",
        "EI2": "fef0fbce36fb7273be327236d59a18518de2a476ae94eaafca191c42087a93f9",
        "BC-extra": "c468c1471ffd3f98ea610b42b7b91612cb5170f40e14149d11140586bce31eb9",
    }
    if any(sha(model_paths[k]) != v for k, v in expected.items()):
        raise RuntimeError("a frozen comparison model changed")
    preserved = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in original.rglob("*") if p.is_file()}
    out = original / "screen"
    out.mkdir(exist_ok=False)
    write(out / "inputs.json", before)
    write(out / "preserved.json", preserved)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "failure": None, "changed": [], "original_changed": [], "models": expected}
    try:
        models = {k: M.Model(p) for k, p in model_paths.items()}
        slow = ("CG-G", "OM-G", "OM-L")
        fast = tuple(a for a in ARMS if a not in slow) + ("BC-extra",)
        reuse = {}
        for c in CELLS:
            for arm in fast:
                for folder in (original / "finish", original):
                    if arm == "T4" and folder == original:
                        continue
                    path = folder / f"eval.{c}.{arm}.json"
                    if path.exists():
                        reuse[c, arm] = path
                        break
        (out / "fast").mkdir()
        rows = evaluate(out / "fast", models, reuse=reuse, arms=fast)
        necessary = gate(rows, fast, ("H", "T4", "PF-G"))
        write(out / "necessary.json", necessary)
        if not all(necessary["checks"][k] for k in ("legal", "budget", "same_starts")):
            raise RuntimeError("mechanical screen guard failed")
        passed = necessary["development_pass"]
        if passed:
            print("NECESSARY SCREEN PASSED: all slow rivals required", flush=True)
            (out / "slow").mkdir()
            rows += evaluate(out / "slow", models, arms=slow)
            result = gate(rows, ARMS + ("BC-extra",))
        else:
            print("NECESSARY SCREEN FAILED: full acceptance is already impossible; skip slow rivals", flush=True)
            result = necessary
        result.update(screen_pass=passed, full_comparison_complete=passed,
                      skipped_arms=[] if passed else list(slow), failure_proved_by_subset=not passed)
        write(out / "evaluation.json", rows)
        write(out / "gate.json", result)
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [p for p, digest in before.items() if sha(ROOT / p) != digest]
        status["original_changed"] = [p for p, digest in preserved.items() if sha(ROOT / p) != digest]
        if status["changed"] or status["original_changed"]:
            status["failure"] = (status["failure"] or "") + "\nPRESERVATION GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        write(out / "run.json", status)
        if status["changed"] or status["original_changed"]:
            raise RuntimeError("preservation guard failed")


def imitation_samples(folder, sources):
    folder.mkdir()
    paths = []
    for i, source in enumerate(sources):
        with np.load(source, allow_pickle=False) as z:
            row = {k: z[k].copy() for k in z.files}
        x = row["x"]
        ids = np.flatnonzero((x[:, 3:6].sum(1) > 0) & (x[:, 18] == 0))
        row["ids"] = ids.astype(np.int64)
        row["target"] = E.heuristic({"x": x})[ids]
        path = folder / (f"{i:03d}." + source.name)
        with open(path, "xb") as f:
            np.savez_compressed(f, **row)
        paths.append(path)
    return paths


def finish(original):
    """Narrow recovery: preserve training and valid rows; replace the faulty T4 arm.

The extra imitation control was registered before evaluating either dev cell.
It uses the same states, initial model, sample counts, updates and V targets as
EI, with the H-imitation policy objective instead of search targets.
"""
    before = json.loads((original / "inputs.json").read_text(encoding="utf-8"))
    if pins() != before:
        raise RuntimeError("original input pins differ")
    expected_models = {
        "bc": "cae82b6744cae989b88be89c0d614dab8535d2bea56b3abc308426d50b4cda4b",
        "ei1": "259f1dceb1c752a0aa5aac505804f91b8fbd4828ad7981dd071ab7c80d5eb2fa",
        "ei2": "fef0fbce36fb7273be327236d59a18518de2a476ae94eaafca191c42087a93f9",
    }
    for tag, count in (("bc", 48), ("ei1", 48), ("ei2", 96)):
        if sha(original / f"{tag}.model.json") != expected_models[tag]:
            raise RuntimeError("original model differs from completed training")
        model = M.Model(original / f"{tag}.model.json")
        if model.meta["samples"] != count or model.meta["epochs"] != 24:
            raise RuntimeError("original training incomplete")
    preserved = {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in original.rglob("*") if p.is_file()}
    out = original / "finish"
    out.mkdir(exist_ok=False)
    write(out / "preserved.json", preserved)
    write(out / "inputs.json", before)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "original_head": "751055e", "failure": None, "changed": [], "original_changed": [],
              "training_reused": ["bc", "ei1", "ei2"], "old_T4_excluded": True}
    try:
        one = sorted((original / "ei1").glob("*.npz"))
        two = sorted((original / "ei2").glob("*.npz"))
        if len(one) != 48 or len(two) != 48:
            raise RuntimeError("incomplete original samples")
        p1 = imitation_samples(out / "imitation1", one)
        p2 = imitation_samples(out / "imitation2", one + two)
        train(out, "imitation1", p1, original / "bc.model.json", kind="bc")
        matched = train(out, "imitation2", p2, out / "imitation1.model.json", kind="bc")
        models = {k.upper(): M.Model(original / f"{k}.model.json") for k in ("bc", "ei1", "ei2")}
        models["BC-extra"] = matched
        arms = ARMS + ("BC-extra",)
        rows = evaluate(out, models, reuse=original, arms=arms)
        write(out / "gate.json", gate(rows, arms))
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [p for p, digest in before.items() if sha(ROOT / p) != digest]
        status["original_changed"] = [p for p, digest in preserved.items() if sha(ROOT / p) != digest]
        if status["changed"] or status["original_changed"]:
            status["failure"] = (status["failure"] or "") + "\nPRESERVATION GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        write(out / "run.json", status)
        if status["changed"] or status["original_changed"]:
            raise RuntimeError("preservation guard failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="build/rj-generation-1118")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.out
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("official execution requires a committed clean tree")
    if args.finish and args.screen:
        raise RuntimeError("choose one recovery stage")
    if args.screen:
        screen(out)
        return
    if args.finish:
        finish(out)
        return
    out.mkdir(exist_ok=False)
    before = pins()
    write(out / "inputs.json", before)
    start = time.perf_counter()
    status = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "fit": FIT, "dev": DEV, "failure": None, "changed": []}
    try:
        bc_paths = collect(out, "bc", None)
        bc = train(out, "bc", bc_paths)
        ei1_paths = collect(out, "ei1", bc)
        ei1 = train(out, "ei1", ei1_paths, out / "bc.model.json")
        ei2_paths = collect(out, "ei2", ei1)
        ei2 = train(out, "ei2", ei1_paths + ei2_paths, out / "ei1.model.json")
        rows = evaluate(out, {"BC": bc, "EI1": ei1, "EI2": ei2})
        write(out / "gate.json", gate(rows))
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [p for p, digest in before.items() if sha(ROOT / p) != digest]
        if status["changed"]:
            status["failure"] = (status["failure"] or "") + "\nINPUT HASH GUARD FAILED"
        status["wall_s"] = time.perf_counter() - start
        write(out / "run.json", status)
        if status["changed"]:
            raise RuntimeError("input hash guard failed")


if __name__ == "__main__":
    main()
