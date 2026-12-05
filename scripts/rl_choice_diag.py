"""Round RG: fixed legal states, action coverage versus selection error. Never trains a model."""
import argparse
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

ROOT = D.ROOT
NAMES = [f"f{f}-n500-s9" for f in (1, 3, 5)]
FRACTIONS = (1, 2, 3)  # quarters of the frozen RF masked trajectory, floor


def trace_path(name):
    return f"build/rf-repair-1117/trace.dev500s8.{name}.rl.1.json"


def probes(idx, logits, deg, score):
    """A fixed, outcome-independent subset; positions map back to candidate indices."""
    policy = idx[D.np.lexsort((idx, -logits))]
    heuristic = idx[D.np.lexsort((idx, score[idx], deg[idx]))]
    spread = idx[D.np.linspace(0, len(idx) - 1, min(64, len(idx)), dtype=int)]
    chosen = D.np.unique(D.np.concatenate([policy[:32], heuristic[:32], spread]))
    return policy[:8], chosen


def gaps(top, chosen, values):
    """All gaps are relative to the same downstream continuation, never an optimality claim."""
    top = set(int(i) for i in top)
    D.require(chosen in top and top <= values.keys(), "missing root action")
    best_top = max(values[i] for i in top)
    best_all = max(values.values())
    outside = [i for i in values if i not in top]
    best_outside = max(outside, key=lambda i: (values[i], -i)) if outside else None
    return {"coverage_gap": best_all - best_top, "within_top8_regret": best_top - values[chosen],
            "total_gap": best_all - values[chosen], "chosen_value": values[chosen], "best_top8": best_top,
            "best_probe": best_all, "outside_action": best_outside,
            "outside_value": values[best_outside] if best_outside is not None else None}


def checked_final(game, state, forced):
    raw = sorted(game.solution(state))
    sol = sorted(game.final(state))
    D.require(raw == sol, "legalizer removed a choice")
    D.require(set(forced) <= set(sol), "prefix or forced action lost")
    D.require(game.inst.evaluate(sol)["valid"], "invalid completion")
    return sol


def finish_rl(game, state, pol, ctx, sims=8):
    """Same deterministic loop as E.play, beginning at a supplied prefix instead of the empty state."""
    forced = game.solution(state)
    order = []
    while not game.done(state):
        root = D.E.Search(game, pol, ctx, sims=sims, K=8).run(state)
        choice = D.E.Search.pick(root)
        order.append(int(game.g.ids[choice.act]))
        state = game.step(state, choice.act)
    return checked_final(game, state, forced), order


def child_value(game, child, pol, ctx):
    if game.done(child):
        return len(game.final(child)) / game.g.nr
    idx, _, glob = game.dyn(child)
    return pol.value(ctx, child, idx, glob)


def rank_errors(rows):
    """Within-state value pair order only; equal completion returns are not ranking errors."""
    comparable = inversions = ties = 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            dy = a["h_routed"] - b["h_routed"]
            if dy == 0:
                continue
            comparable += 1
            dv = a["child_v"] - b["child_v"]
            inversions += dv * dy < 0
            ties += dv == 0
    return {"pairs": comparable, "inversions": int(inversions), "value_ties": int(ties)}


def direction(rows):
    """Development triage only: repeated prefixes never become independent evidence."""
    for metric, name in (("coverage_gap", "broaden_teacher"), ("within_top8_regret", "value_and_state_audit")):
        values = [r["rl"][metric] for r in rows]
        cells = {r["cell"] for r in rows if r["rl"][metric] > 0}
        if sum(v > 0 for v in values) >= 3 and sum(values) >= len(rows) and len(cells) >= 2:
            return name
    return "insufficient_single_action_signal"


def analyze_state(game, st, prefix, frozen_order, name, quarter, out, pol, ctx):
    idx, dyn, glob = game.dyn(st)
    logits = pol.logits(ctx, st, idx, dyn, glob)
    top, candidates = probes(idx, logits, st.deg, game.g.score)
    root = D.E.Search(game, pol, ctx, sims=8, K=8).run(st)
    choice = D.E.Search.pick(root).act
    D.require({c.act for c in root.kids} == set(top), "diagnostic top8 differs from production")
    D.require(int(game.g.ids[choice]) == frozen_order[len(prefix)], "RF prefix action differs")
    # First reproduce the complete remainder, not merely the next action.
    baseline, tail = finish_rl(game, st, pol, ctx)
    D.require(tail == frozen_order[len(prefix):], "RF suffix differs")
    D.require(baseline == sorted(frozen_order), "RF terminal differs")
    rows = []
    t0 = time.perf_counter()
    for k, action in enumerate(candidates):
        action = int(action)
        child = game.step(st, action)
        t1 = time.perf_counter()
        end = game.rollout_h(child)
        sol = checked_final(game, end, prefix + [int(game.g.ids[action])])
        position = int(D.np.searchsorted(idx, action))
        row = {"action": action, "candidate": int(game.g.ids[action]), "in_top8": action in top,
               "logit": float(logits[position]), "dyn": dyn[position].tolist(), "child_v": child_value(game, child, pol, ctx),
               "h_routed": len(sol), "h_solution": sol, "h_wall_s": time.perf_counter() - t1,
               "alive_after": child.n_alive}
        rows.append(row)
        if (k + 1) % 32 == 0:
            print(f"probe {name} q{quarter} {k+1}/{len(candidates)} {time.perf_counter()-t0:.1f}s", flush=True)
    h = gaps(top, choice, {r["action"]: r["h_routed"] for r in rows})
    # The outside candidate is nominated by H, before looking at any of these RL completion outcomes.
    compared = sorted(set(int(i) for i in top) | ({h["outside_action"]} if h["outside_action"] is not None else set()))
    rl_rows = []
    for action in compared:
        t1 = time.perf_counter()
        sol, tail = finish_rl(game, game.step(st, action), pol, ctx)
        D.require(set(prefix + [int(game.g.ids[action])]) <= set(sol), "forced RL action lost")
        rl_rows.append({"action": action, "candidate": int(game.g.ids[action]), "routed": len(sol), "solution": sol,
                        "suffix": tail, "wall_s": time.perf_counter() - t1})
    rv = {r["action"]: r["routed"] for r in rl_rows}
    D.require(rv[choice] == len(baseline), "forced chosen continuation differs")
    rl = gaps(top, choice, rv)
    row_by_action = {r["action"]: r for r in rows}
    best_v = max((int(i) for i in top), key=lambda i: (row_by_action[i]["child_v"], -i))
    result = {"cell": name, "quarter": quarter, "prefix": prefix, "prefix_len": len(prefix), "alive": len(idx),
              "probes": len(candidates), "top8": top.tolist(), "selected": choice, "baseline_routed": len(baseline),
              "h": h, "rl": rl, "value_order": rank_errors(rows), "top8_value_argmax": best_v,
              "h_value_argmax_return": row_by_action[best_v]["h_routed"], "h_policy_argmax_return": row_by_action[int(top[0])]["h_routed"],
              "h_rows": rows, "rl_rows": rl_rows, "wall_s": time.perf_counter() - t0}
    D.write_json(out / f"state.{name}.q{quarter}.json", result)
    print(f"state {name} q{quarter}: H coverage={h['coverage_gap']} within={h['within_top8_regret']}; RL coverage={rl['coverage_gap']} within={rl['within_top8_regret']}", flush=True)
    return {k: v for k, v in result.items() if k not in ("h_rows", "rl_rows", "prefix")}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D.require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip(), "dirty tree")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    paths = D.SOURCES + ["scripts/rl_choice_diag.py", "tests/test_rl_choice_diag.py", "docs/orders/rg-choice-order.md", D.weight_path(0),
                         "build/rg-guards-1117.json", "build/rg-timing-1117.json"]
    paths += [trace_path(n) for n in NAMES]
    paths += [f"build/m0b/{n}/{f}" for n in NAMES for f in ("pool.l2.json", "table.n1.json")]
    before = D.hashes(paths)
    D.write_json(out / "hashes.before.json", before)
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "failure": None}
    t0 = time.perf_counter()
    rows = []
    try:
        D.require(D.sha(D.weight_path(0)) == D.WEIGHT_SHA[0], "r0 weight changed")
        weights = D.E.load_weights(str(ROOT / D.weight_path(0)))
        for name in NAMES:
            inst, _, _ = D.as1.load_cell(str(ROOT / "build/m0b"), name)
            frozen = D.jload(trace_path(name))["order"]
            game = D.E.Game(inst, capacity_mask=True)
            pol = D.E.NetNP(weights)
            ctx = pol.prep(game)
            positions = {int(c): i for i, c in enumerate(game.g.ids)}
            for quarter in FRACTIONS:
                prefix = frozen[:len(frozen) * quarter // 4]
                st = game.init()
                for c in prefix:
                    st = game.step(st, positions[c])
                D.require(checked_final(game, st, prefix) == sorted(prefix), "RF prefix invalid")
                rows.append(analyze_state(game, st, prefix, frozen, name, quarter, out, pol, ctx))
        D.require(len(rows) == 9, "missing states")
        summary = {}
        for target in ("h", "rl"):
            summary[target] = {k: [r[target][k] for r in rows] for k in ("coverage_gap", "within_top8_regret", "total_gap")}
        # A direction for the next development round, not a success/generalisation gate.
        decision = direction(rows)
        D.write_json(out / "report.json", {"rows": rows, "summary": summary, "next_direction": decision,
                                          "new_rl_claim": False, "states_are_independent": False})
    except BaseException as e:
        record["failure"] = repr(e)
        raise
    finally:
        after = D.hashes(paths)
        D.write_json(out / "hashes.after.json", after)
        record.update(changed=[p for p in before if before[p] != after[p]], states_finished=len(rows), wall_s=time.perf_counter() - t0)
        D.write_json(out / "run.json", record)
        D.require(not record["changed"], "input changed")
    print("RG DONE", flush=True)


if __name__ == "__main__":
    main()
