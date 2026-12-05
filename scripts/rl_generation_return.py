"""RK paired short/terminal-return policy improvement on already opened cells."""
import argparse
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
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import numpy as np
import gen_env as E
import gen_model as M
import gen_search as S
import gen_return as T
import rl_generation as R

OLD = ROOT / "build/rj-generation-1118"
MODEL = OLD / "ei2.model.json"
DIGEST = "fef0fbce36fb7273be327236d59a18518de2a476ae94eaafca191c42087a93f9"
ARMS = ("EI2", "short", "terminal", "terminal-static")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def compare_replay(new, old):
    fields = ("cell", "budget", "start_ids", "attempts", "accepted", "refused", "sol", "routed")
    changed = [k for k in fields if new[k] != old[k]]
    if changed:
        raise RuntimeError(f"frozen EI2 replay changed: {new['cell']} {changed}")


def restore_label(source, env, state, model):
    """Validate a complete pair after external process loss; never reuse a partial label."""
    rec = read(source)
    if rec["cell"] != env.cell or rec["prefix"] != list(state.attempted) or rec["start_routed"] != len(state.sol):
        raise RuntimeError("recovery label belongs to another state")
    obs = env.observation(state)
    q, _ = model.predict(obs)
    incumbent = E.select(obs, q)
    ids = np.asarray(S.shortlist(obs, q, offset=len(state.attempted)), np.int64)
    name = source.name.removeprefix("label.").removesuffix(".json") + ".npz"
    files = {}
    for tag in ("short", "terminal"):
        path = source.parent / tag / name
        with np.load(path, allow_pickle=False) as z:
            if rec[tag]["incumbent"] != incumbent or rec[tag]["actions"] != ids.tolist():
                raise RuntimeError("recovery proposals changed")
            for key in ("x", "run", "adj"):
                if z[key].dtype != obs[key].dtype or z[key].shape != obs[key].shape or z[key].tobytes() != obs[key].tobytes():
                    raise RuntimeError("recovery observation changed")
            raw = np.asarray(rec[tag]["targets"], np.float32)
            if not np.array_equal(z["ids"], ids) or int(z["incumbent"]) != incumbent:
                raise RuntimeError("recovery sample actions changed")
            if not np.array_equal(z["target"], T.centered(ids, raw, incumbent)):
                raise RuntimeError("recovery sample target changed")
            if float(z["return"]) != rec["incumbent_return"]:
                raise RuntimeError("recovery sample value changed")
        files[tag] = path
    rec["reused_from"] = {"path": str(source.relative_to(ROOT)), "sha256": R.sha(source)}
    return rec, files


def collect(out, model, resume=None):
    paths = {tag: [] for tag in ("short", "terminal")}
    for tag in paths:
        (out / tag).mkdir()
    reports = []
    for cell in R.FIT:
        env = E.Environment(cell)
        state = env.initial
        at = set(np.linspace(0, env.budget - 1, 4, dtype=int).tolist())
        records = []
        t0 = time.perf_counter()
        while not env.terminal(state):
            step = len(state.attempted)
            if step in at:
                index = len(records)
                source = None if resume is None else resume / f"label.{cell}.{index:02d}.json"
                if source is not None and source.exists():
                    rec, files = restore_label(source, env, state, model)
                    for tag, old in files.items():
                        dest = out / tag / old.name
                        with open(dest, "xb") as f:
                            f.write(old.read_bytes())
                        paths[tag].append(dest)
                    R.write(out / source.name, rec)
                    records.append(rec)
                    state = env.step(state, rec["terminal"]["incumbent"])
                    print(f"REUSED LABEL {cell} step={step}: exact observation/proposal/sample check passed", flush=True)
                    continue
                print(f"LABEL START {cell} step={step}/{env.budget}", flush=True)
                _, obs, ids, values, long = T.search(env, state, model, progress=lambda a, n:
                    print(f"  terminal action={a} routed={n} elapsed={time.perf_counter()-t0:.1f}s", flush=True))
                _, short_obs, short_ids, short_values, short = S.search(env, state, model, sims=12, depth=2)
                if not np.array_equal(ids, short_ids) or long["incumbent"] != short["incumbent"]:
                    raise RuntimeError("paired root proposals/incumbent differ")
                if step == env.budget - 1 and not np.array_equal(values, short_values):
                    raise RuntimeError("terminal short/long returns differ")
                for key in ("x", "run", "adj", "mask"):
                    if obs[key].dtype != short_obs[key].dtype or obs[key].tobytes() != short_obs[key].tobytes():
                        raise RuntimeError("branch work changed root observation")
                incumbent = long["incumbent"]
                ret = values[int(np.flatnonzero(ids == incumbent)[0])]
                rec = dict(cell=cell, step=step, prefix=list(state.attempted), start_routed=len(state.sol),
                           short=short, terminal=long, incumbent_return=float(ret))
                index = len(records)
                for tag, target in (("short", short_values), ("terminal", values)):
                    path = out / tag / f"{cell}.{index:02d}.npz"
                    with open(path, "xb") as f:
                        np.savez_compressed(f, **{k: obs[k] for k in ("x", "run", "adj")}, ids=ids,
                            target=T.centered(ids, target, incumbent), incumbent=np.array(incumbent, np.int64),
                            **{"return": np.array(ret, np.float32)})
                    paths[tag].append(path)
                R.write(out / f"label.{cell}.{index:02d}.json", rec)
                records.append(rec)
                action = incumbent  # Collection never follows the counterfactual teacher.
            else:
                obs = env.observation(state)
                action = E.select(obs, model.predict(obs)[0])
            state = env.step(state, action)
        final, finish = env.finish(state)
        row = R.summary(env, state, final, finish, time.perf_counter() - t0)
        compare_replay(row, read(OLD / "screen/fast" / f"eval.{cell}.EI2.json"))
        # Every incumbent branch must complete the exact same frozen trajectory.
        for rec in records:
            branch = next(b for b in rec["terminal"]["rollouts"] if b["action"] == rec["terminal"]["incumbent"])
            for key in ("attempts", "accepted", "refused", "sol", "routed"):
                if branch[key] != row[key]:
                    raise RuntimeError(f"incumbent continuation changed: {cell} {rec['step']} {key}")
        row["label_states"] = len(records)
        R.write(out / f"collect.{cell}.json", row)
        reports.append(row)
        print(f"COLLECT DONE {cell}: {row['routed']} ({row['wall_s']:.1f}s)", flush=True)
    R.write(out / "collection.json", reports)
    return paths


def train(out, tag, paths):
    py = ROOT / ".deps/rl/python.exe"
    env = dict(os.environ)
    env["PATH"] = str(py.parent) + os.pathsep + str(py.parent / "Library/bin") + os.pathsep + env["PATH"]
    target = out / f"{tag}.model.json"
    cmd = [str(py), "-B", "rl/gen_model.py", "--samples", *map(str, paths), "--out", str(target),
           "--init", str(MODEL), "--epochs", "24", "--kind", "adv"]
    with open(out / f"{tag}.train.log", "x", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"TRAIN DONE {tag}: {R.sha(target)}", flush=True)
    return target


def diagnostics(out):
    records = [read(p) for p in sorted(out.glob("label.*.json"))]
    rows = []
    for rec in records:
        sh, lo = rec["short"], rec["terminal"]
        true = dict(zip(lo["actions"], lo["targets"]))
        rows.append(dict(cell=rec["cell"], step=rec["step"], short_pick=sh["chosen"],
            terminal_pick=lo["chosen"], short_pick_return=true[sh["chosen"]],
            terminal_pick_return=true[lo["chosen"]], incumbent_return=true[lo["incumbent"]],
            regret=true[lo["chosen"]] - true[sh["chosen"]],
            improvement=true[lo["chosen"]] - true[lo["incumbent"]],
            short_spread=max(sh["targets"]) - min(sh["targets"]),
            terminal_spread=max(lo["targets"]) - min(lo["targets"])))
    result = dict(states=rows, total_regret=sum(r["regret"] for r in rows),
                  states_short_misses=sum(r["regret"] > 0 for r in rows),
                  improving_states=sum(r["improvement"] > 0 for r in rows),
                  terminal_ties=sum(r["terminal_spread"] <= 1e-6 for r in rows),
                  short_ties=sum(r["short_spread"] <= 1e-6 for r in rows),
                  diagnostic_only=True, heldout_claim=False)
    R.write(out / "diagnosis.json", result)


def evaluate(out, models):
    folder = out / "eval"
    folder.mkdir()
    rows = []
    for cell in R.CELLS:
        for arm in ARMS:
            print(f"EVAL START {cell} {arm}", flush=True)
            env = E.Environment(cell)
            state, fixed = env.initial, None
            model = models["terminal" if arm == "terminal-static" else arm]
            t0 = time.perf_counter()
            while not env.terminal(state):
                obs = env.observation(state)
                q = fixed if fixed is not None else model.predict(obs)[0]
                if arm == "terminal-static":
                    fixed = q
                state = env.step(state, E.select(obs, q))
            final, finish = env.finish(state)
            row = dict(R.summary(env, state, final, finish, time.perf_counter() - t0), arm=arm,
                       split="fit" if cell in R.FIT else "dev")
            if arm == "EI2":
                compare_replay(row, read(OLD / "screen/fast" / f"eval.{cell}.EI2.json"))
            R.write(folder / f"eval.{cell}.{arm}.json", row)
            rows.append(row)
            print(f"EVAL DONE {cell} {arm}: {row['routed']} ({row['wall_s']:.1f}s)", flush=True)
    # Environment, inputs and old EI2 trajectories are unchanged. Reuse the frozen
    # competitors, but never treat their earlier timing as a new paired timing run.
    for cell in R.CELLS:
        for arm in ("H", "T4", "PF-G", "BC", "BC-extra"):
            p = OLD / "screen/fast" / f"eval.{cell}.{arm}.json"
            row = read(p)
            row["reused_from"] = {"path": str(p.relative_to(ROOT)), "sha256": R.sha(p)}
            if row["start_ids"] != next(r["start_ids"] for r in rows if r["cell"] == cell):
                raise RuntimeError("rival initial assignment changed")
            rows.append(row)
    R.write(out / "evaluation.json", rows)
    return rows


def gate(rows):
    table = {c: {r["arm"]: r["routed"] for r in rows if r["cell"] == c} for c in R.CELLS}
    gains = {c: table[c]["terminal"] - max(table[c][a] for a in ("H", "T4", "PF-G")) for c in R.CELLS}
    checks = dict(
        valid=all(r["valid"] and not r["final_read"]["legalized"] for r in rows),
        budgets=all(len(r["attempts"]) == r["budget"] == len(set(r["attempts"])) for r in rows),
        nonregression=all(table[c]["terminal"] >= table[c]["EI2"] for c in R.DEV),
        improvement=sum(table[c]["terminal"] - table[c]["EI2"] for c in R.DEV) >= 2,
        matched_control=sum(table[c]["terminal"] - table[c]["short"] for c in R.DEV) >= 2,
        dynamic=sum(table[c]["terminal"] - table[c]["terminal-static"] for c in R.DEV) > 0)
    return dict(table=table, checks=checks, mechanism_pass=all(checks.values()),
                fast_rival_gaps=gains, fast_necessary_pass=all(gains[c] >= 0 for c in R.DEV)
                    and sum(gains[c] for c in R.DEV) >= 2,
                full_rival_comparison=False, production_adoption=False, heldout_claim=False,
                actual_kernel_check=False, real_wall_claim=False)


def main(out, resume=None):
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
        raise RuntimeError("commit code and order before execution")
    if R.sha(MODEL) != DIGEST or R.pins() != read(OLD / "inputs.json"):
        raise RuntimeError("frozen model or inputs changed")
    before = R.pins()
    preserved = {str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p) for p in OLD.rglob("*") if p.is_file()}
    if resume is not None:
        if read(resume / "inputs.json") != before:
            raise RuntimeError("recovery inputs differ")
        if any(R.sha(ROOT / p) != h for p, h in read(resume / "preserved.json").items()):
            raise RuntimeError("recovery preserved artifacts changed")
        preserved.update({str(p.relative_to(ROOT)).replace("\\", "/"): R.sha(p)
                          for p in resume.rglob("*") if p.is_file()})
    out.mkdir(exist_ok=False)
    R.write(out / "inputs.json", before)
    R.write(out / "preserved.json", preserved)
    status = dict(head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  failure=None, changed=[], original_changed=[], resume_from=str(resume) if resume else None)
    start = time.perf_counter()
    try:
        model = M.Model(MODEL)
        paths = collect(out, model, resume)
        diagnostics(out)
        trained = {tag: train(out, tag, paths[tag]) for tag in ("short", "terminal")}
        R.write(out / "freeze.json", dict(init=DIGEST, models={k: R.sha(p) for k, p in trained.items()},
            samples={k: {str(p.relative_to(out)): R.sha(p) for p in paths[k]} for k in paths},
            dev_used_for_selection=False))
        rows = evaluate(out, {"EI2": model, **{k: M.Model(p) for k, p in trained.items()}})
        result = gate(rows)
        R.write(out / "gate.json", result)
        if not result["checks"]["valid"] or not result["checks"]["budgets"]:
            raise RuntimeError("mechanical evaluation guard failed")
        print(json.dumps(result), flush=True)
    except BaseException:
        status["failure"] = traceback.format_exc()
        raise
    finally:
        status["changed"] = [p for p, digest in before.items() if R.sha(ROOT / p) != digest]
        status["original_changed"] = [p for p, digest in preserved.items() if R.sha(ROOT / p) != digest]
        status["wall_s"] = time.perf_counter() - start
        R.write(out / "run.json", status)
    if status["changed"] or status["original_changed"]:
        raise RuntimeError("immutable artifacts changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    main(args.out.resolve(), args.resume_from.resolve() if args.resume_from else None)
