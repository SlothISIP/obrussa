"""RI: observation sufficiency and absorption of RH teacher improvements. No training or held-out reads."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import rl_diagnose as D
from assign_sparse import SparseInstance

ROOT = D.ROOT
RH = "build/rh-teacher-1117"
WEIGHTS = {"r0": D.weight_path(0), "policy": RH + "/policy.json", "diverse": RH + "/diverse.json"}


def synthetic_game():
    """Two alternatives of run0 consume different trays. Remaining two runs each consume four of ten units."""
    cands = []
    for cid, run, tray in ((0, 0, "T"), (1, 0, "U"), (2, 1, "T"), (3, 2, "T")):
        cands.append({"id": cid, "pair": run, "S": 100. + cid, "L": 1000., "B": 0,
                      "seq": cid if run == 0 else 0, "slot": 0,
                      "fill": {"own": [{"c": tray, "A": 10., "closed": False}], "mem": {"d": [tray]}}})
    pool = {"eps": 0., "cands": cands, "pairs": [{"spec": "S"} for _ in range(3)], "k": 2, "lanes": 1,
            "specs": {"S": {"area": 4., "ds": "d", "limit": 1., "od": 1.}}}
    return D.E.Game(SparseInstance(pool, {}), capacity_mask=True)


def same_observation(game, a, b):
    if a.n_alive == 0 or b.n_alive == 0:
        return False
    return all(D.np.array_equal(x, y) for x, y in zip(game.dyn(a), game.dyn(b)))


def exhaustive_count(game, st):
    if game.done(st):
        sol = game.final(st)
        D.require(len(sol) == len(st.chosen) and game.inst.evaluate(sol)["valid"], "invalid synthetic leaf")
        return len(sol)
    return max(exhaustive_count(game, game.step(st, int(a))) for a in D.np.flatnonzero(st.alive))


def synthetic_witness(weights):
    game = synthetic_game()
    a, b = (game.step(game.init(), i) for i in (0, 1))
    D.require(same_observation(game, a, b), "synthetic observations not equal")
    D.require(not D.np.array_equal(a.fill, b.fill), "synthetic capacity not different")
    aa, bb = game.step(a, 2), game.step(b, 2)
    D.require(not D.np.array_equal(aa.alive, bb.alive), "missing transition alias")
    pol = D.E.NetNP(weights)
    ctx = pol.prep(game)
    ia, da, ga = game.dyn(a)
    ib, db, gb = game.dyn(b)
    D.require(D.np.array_equal(pol.logits(ctx, a, ia, da, ga), pol.logits(ctx, b, ib, db, gb)), "logits differ")
    D.require(pol.value(ctx, a, ia, ga) == pol.value(ctx, b, ib, gb), "values differ")
    return {"prefixes": [[0], [1]], "same_observation": True, "same_network_output": True,
            "alive": [int(game.g.ids[i]) for i in ia], "after_action": 2,
            "next_alive": [D.np.flatnonzero(st.alive).tolist() for st in (aa, bb)],
            "optimal_final_counts": [exhaustive_count(game, st) for st in (a, b)],
            "synthetic_only": True}


def label_metrics(idx, logits, target):
    order = D.np.lexsort((idx, -logits))
    position = int(D.np.flatnonzero(idx == target)[0])
    rank = int(D.np.flatnonzero(idx[order] == target)[0]) + 1
    logz = float(D.logsumexp(logits))
    return {"rank": rank, "top1": rank == 1, "top8": rank <= 8,
            "prob": float(D.np.exp(logits[position] - logz)), "ce": logz - float(logits[position]),
            "argmax": int(idx[order[0]])}


def absorption(out, names, policies):
    rows, value_rows = [], []
    for name in names:
        inst, _, _ = D.as1.load_cell("build/as1", name)
        game = D.E.Game(inst, capacity_mask=True)
        ctx = {k: p.prep(game) for k, p in policies.items()}
        meta = D.jload(f"{RH}/teacher.{name}.json")
        records = {(r["arm"], r["state"]): r for r in meta["records"]}
        ix = {int(c): i for i, c in enumerate(game.g.ids)}
        longest = max(meta["records"], key=lambda r: len(r["prefix"]))["prefix"]
        states = {0: game.init()}
        for cid in longest:
            states[len(states)] = game.step(states[len(states) - 1], ix[cid])
        child_predictions = {}
        for teacher in ("policy", "diverse"):
            with D.np.load(ROOT / RH / teacher / "samples" / (name + ".npz")) as data:
                for n, packed in enumerate(data["alive"]):
                    rec = records[teacher, n]
                    alive = D.np.unpackbits(packed)[:game.g.n].astype(bool)
                    state = states[len(rec["prefix"])]
                    D.require(game.solution(state) == rec["prefix"] and D.np.array_equal(alive, state.alive), "prefix replay differs")
                    idx, dyn, glob = game.dyn(state)
                    valid = data["acts"][n] >= 0
                    acts = data["acts"][n][valid]
                    D.require(D.np.array_equal(glob, data["glob"][n]) and
                              D.np.allclose(dyn[D.np.searchsorted(idx, acts)], data["dyn"][n][valid], atol=1e-12, rtol=0), "saved feature mismatch")
                    target = int(data["acts"][n][data["probs"][n].argmax()])
                    D.require(int(game.g.ids[target]) == rec["selected"], "saved target mismatch")
                    for model, policy in policies.items():
                        m = label_metrics(idx, policy.logits(ctx[model], state, idx, dyn, glob), target)
                        m["argmax"] = int(game.g.ids[m["argmax"]])
                        known = {v["candidate"]: v["routed"] for v in rec["nominees"]}
                        m.update(cell=name, scale=25 if game.g.nr < 60 else 100, state=n, teacher=teacher, model=model,
                                 improved=rec["delta"] > 0, outside=rec["outside_label"],
                                 value_error_runs=policy.value(ctx[model], state, idx, glob) * game.g.nr - rec["routed"],
                                 argmax_known=m["argmax"] in known,
                                 argmax_known_tie=known.get(m["argmax"], -1) == rec["routed"])
                        if model == "r0":
                            D.require((m["rank"] > 8) == rec["outside_label"], "r0 support differs from RH")
                        rows.append(m)
                        predicted = {}
                        for cid in known:
                            key = (n, cid, model)
                            if key not in child_predictions:
                                child = game.step(state, ix[cid])
                                if game.done(child):
                                    value = len(game.final(child))
                                else:
                                    ci, _, cg = game.dyn(child)
                                    value = policy.value(ctx[model], child, ci, cg) * game.g.nr
                                child_predictions[key] = value
                            predicted[cid] = child_predictions[key]
                        ids = sorted(known)
                        comparable = inversions = ties = 0
                        for ai, left in enumerate(ids):
                            for right in ids[ai + 1:]:
                                dy = known[left] - known[right]
                                if dy:
                                    comparable += 1
                                    dv = predicted[left] - predicted[right]
                                    inversions += dv * dy < 0
                                    ties += dv == 0
                        picked = max(ids, key=lambda cid: (predicted[cid], -cid))
                        value_rows.append({"cell": name, "scale": m["scale"], "state": n, "teacher": teacher, "model": model,
                                           "pairs": comparable, "inversions": int(inversions), "ties": int(ties),
                                           "known_choice_gap": max(known.values()) - known[picked],
                                           "completed": known, "predicted": predicted})
        print(f"absorption {name} {meta['states']} paired states", flush=True)
    summary = []
    for teacher in ("policy", "diverse"):
        for model in policies:
            for scale in (25, 100):
                for group in ("all", "improved", "outside", "preserved"):
                    sub = [r for r in rows if r["teacher"] == teacher and r["model"] == model and r["scale"] == scale and
                           (group == "all" or group == "preserved" and not r["improved"] or group in ("improved", "outside") and r[group])]
                    if not sub:
                        continue
                    item = {"teacher": teacher, "model": model, "scale": scale, "group": group, "n": len(sub)}
                    for key in ("top1", "top8", "prob", "ce", "rank", "argmax_known", "argmax_known_tie"):
                        item[key] = float(D.np.mean([r[key] for r in sub]))
                    item["value_rmse_runs"] = float(D.np.sqrt(D.np.mean([r["value_error_runs"] ** 2 for r in sub])))
                    summary.append(item)
    D.write_json(out / "absorption.json", {"rows": rows, "summary": summary, "training_states_only": True})
    D.write_json(out / "child_values.json", {"rows": value_rows, "continuation": "frozen-r0-S8", "not_optimal_action_values": True})


def real_aliases(out, weights):
    records = []
    policy = D.E.NetNP(weights)
    for family in range(1, 6):
        name = f"f{family}-n100-s0"
        inst, _, _ = D.as1.load_cell("build/as1", name)
        game = D.E.Game(inst, capacity_mask=True)
        ctx = policy.prep(game)
        ix = {int(c): i for i, c in enumerate(game.g.ids)}
        refs = [r for r in D.jload(f"{RH}/teacher.{name}.json")["records"] if r["arm"] == "policy"]
        for position in (0, len(refs) // 3, 2 * len(refs) // 3):
            prefix = refs[position]["prefix"]
            st = game.init()
            for cid in prefix:
                st = game.step(st, ix[cid])
            buckets = defaultdict(list)
            for i in D.np.flatnonzero(st.alive):
                child = game.step(st, int(i))
                if child.n_alive:
                    buckets[(int(game.g.runk[i]), child.alive.tobytes())].append((int(i), child))
            pairs = []
            for members in buckets.values():
                first = members[0]
                for other in members[1:]:
                    if not D.np.array_equal(first[1].fill, other[1].fill):
                        pairs.append((first, other))
            pairs.sort(key=lambda pair: (pair[0][0], pair[1][0]))
            row = {"cell": name, "position": position, "prefix": prefix, "possible_pairs": len(pairs), "checked_pairs": 0, "witnesses": []}
            for (a, sa), (b, sb) in pairs[:8]:
                D.require(same_observation(game, sa, sb), "alias observations differ")
                idx, dyn, glob = game.dyn(sa)
                D.require(D.np.array_equal(policy.logits(ctx, sa, idx, dyn, glob), policy.logits(ctx, sb, idx, dyn, glob)), "alias logits differ")
                D.require(policy.value(ctx, sa, idx, glob) == policy.value(ctx, sb, idx, glob), "alias values differ")
                row["checked_pairs"] += 1
                probes = idx[D.np.linspace(0, len(idx) - 1, min(64, len(idx)), dtype=int)]
                differences = []
                for action in probes:
                    aa, bb = game.step(sa, int(action)), game.step(sb, int(action))
                    if not D.np.array_equal(aa.alive, bb.alive):
                        differences.append({"action": int(game.g.ids[action]), "alive_counts": [aa.n_alive, bb.n_alive]})
                if differences:
                    sols = [game.final(game.rollout_h(state)) for state in (sa, sb)]
                    D.require(all(inst.evaluate(sol)["valid"] for sol in sols), "invalid alias completion")
                    row["witnesses"].append({"alternative_ids": [int(game.g.ids[a]), int(game.g.ids[b])],
                                             "same_observation": True, "probed": len(probes), "different_transitions": differences,
                                             "h_final_counts": [len(sol) for sol in sols], "h_solutions": sols})
            records.append(row)
            print(f"alias {name} prefix={len(prefix)} pairs={len(pairs)} checked={row['checked_pairs']} witnesses={len(row['witnesses'])}", flush=True)
    D.write_json(out / "aliases.json", {"rows": records, "bounded_search": True})


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D.require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip(), "dirty tree")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    fit = [c["name"] for c in D.as1.cells() if c["split"] == "fit"]
    paths = D.SOURCES + list(WEIGHTS.values()) + ["scripts/rl_role_diag.py", "tests/test_rl_role_diag.py", "docs/orders/ri-role-order.md"]
    paths += [f"{RH}/teacher.{n}.json" for n in fit]
    paths += [f"{RH}/{arm}/samples/{n}.npz" for n in fit for arm in ("policy", "diverse")]
    paths += [f"build/as1/{n}/{file}" for n in fit for file in ("pool.l2.json", "table.n1.json")]
    before = D.hashes(paths)
    D.write_json(out / "hashes.before.json", before)
    record = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "failure": None}
    start = time.perf_counter()
    try:
        weights = {k: D.E.load_weights(str(ROOT / p)) for k, p in WEIGHTS.items()}
        D.write_json(out / "synthetic.json", synthetic_witness(weights["r0"]))
        absorption(out, fit, {k: D.E.NetNP(w) for k, w in weights.items()})
        real_aliases(out, weights["r0"])
    except BaseException as error:
        record["failure"] = repr(error)
        raise
    finally:
        after = D.hashes(paths)
        D.write_json(out / "hashes.after.json", after)
        record.update(changed=[p for p in before if before[p] != after[p]], wall_s=time.perf_counter() - start)
        D.write_json(out / "run.json", record)
        D.require(not record["changed"], "input changed")
    print("RI DONE", flush=True)


if __name__ == "__main__":
    main()
