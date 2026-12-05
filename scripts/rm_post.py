"""RM post-hoc diagnosis (not preregistered, report only; no gate, no training).

Reads build/rm-diverse-1118 and writes <out>/post.json (exclusive):
  * evaluation rows: slot kinds attempted/used, unique runs, runs newly routed
  * per proposal source: deterministic-label advantage vs perturbed-mean advantage
  * split-half replication: pick each state's best proposal on two perturbation
    seeds, measure its advantage over the incumbent on the other two
  * finish improvements and refusal codes
Usage: python -B scripts/rm_post.py [--rm build/rm-diverse-1118] [--out build/rm-diverse-1118-post]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "rl"), str(ROOT / "scripts")]
import gen_div as V  # noqa: E402
import gen_env as E  # noqa: E402
import rl_generation as R  # noqa: E402

BOOT, BOOT_SEED = 10000, 20261118


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def boot(values):
    v = np.asarray(values, float)
    rng = np.random.default_rng(BOOT_SEED)
    m = v[rng.integers(0, len(v), (BOOT, len(v)))].mean(1)
    return dict(n=len(v), mean=float(v.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)))


def group(arm):
    if arm.startswith("EI2~g"):
        return "EI2~g"
    if arm == "EI2" or arm.startswith("EI2-s"):
        return "EI2"
    return arm.split("-s")[0]


def rows_table(rm):
    rows = read(rm / "evaluation.json")
    out = []
    for cell in R.CELLS:
        env = E.Environment(cell)
        dc, start = env.dc, set(env.initial.sol)
        routed0 = {dc.run_of[c] for c in start}
        for r in (r for r in rows if r["cell"] == cell):
            att, sol = r["attempts"], set(r["sol"])
            new = sol - start
            per_run = Counter(dc.run_of[a] for a in att)
            out.append(dict(cell=cell, arm=r["arm"], group=group(r["arm"]), routed=r["routed"],
                            finish_gain=r["routed"] - r["before_final_read"],
                            status=r["final_read"]["status"],
                            kinds=dict(Counter(V.kind_name(dc.K[a]) for a in att)),
                            kinds_used=dict(Counter(V.kind_name(dc.K[a]) for a in new)),
                            unique_runs=len(per_run), max_per_run=max(per_run.values()),
                            to_unrouted0=sum(dc.run_of[a] not in routed0 for a in att),
                            new_runs=len({dc.run_of[c] for c in sol} - routed0),
                            refusal_hist=r["refusal_hist"]))
        del env
    summary = {}
    for g in sorted({o["group"] for o in out}):
        mine = [o for o in out if o["group"] == g]
        cells = {}
        for cell in R.CELLS:
            c = [o for o in mine if o["cell"] == cell]
            n = sum(sum(o["kinds"].values()) for o in c)
            k = Counter()
            for o in c:
                k.update(o["kinds"])
            cells[cell] = dict(rows=len(c), kind_share={a: v / n for a, v in sorted(k.items())},
                               new_runs=float(np.mean([o["new_runs"] for o in c])),
                               unique_runs=float(np.mean([o["unique_runs"] for o in c])),
                               max_per_run=float(np.mean([o["max_per_run"] for o in c])))
        summary[g] = cells
    return out, summary


def labels_analysis(rm):
    labels = [read(p) for p in sorted((rm / "labels").glob("*.json"))]
    det_adv, pert_adv = defaultdict(list), defaultdict(list)
    rep = dict(pick_det=[], pick_half=[], pick_all_inc_rel=[])
    for lab in labels:
        inc = lab["D"][0]
        pert = {a: np.asarray(lab["pert"][str(a)], float) for a in lab["D"]}
        det = {a: float(lab["det"][str(a)]) for a in lab["D"]}
        for a, why in zip(lab["D"], lab["why"]):
            if why == "inc":
                continue
            det_adv[why].append(det[a] - det[inc])
            pert_adv[why].append(float(pert[a].mean() - pert[inc].mean()))
        # deterministic argmax (ties to the earliest proposal), judged on the four perturbed seeds
        a_det = max(lab["D"], key=lambda a: (det[a], -lab["D"].index(a)))
        rep["pick_det"].append(float(pert[a_det].mean() - pert[inc].mean()))
        # split halves: choose on seeds {1,2}, measure on {3,4}; and the swap; average the two
        vals = []
        for pick, test in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
            a = max(lab["D"], key=lambda x: (pert[x][list(pick)].mean(), -lab["D"].index(x)))
            vals.append(float(pert[a][list(test)].mean() - pert[inc][list(test)].mean()))
        rep["pick_half"].append(float(np.mean(vals)))
        a_all = max(lab["D"], key=lambda x: (pert[x].mean(), -lab["D"].index(x)))
        rep["pick_all_inc_rel"].append(float(pert[a_all].mean() - pert[inc].mean()))
    return dict(states=len(labels),
                by_source={k: dict(det=boot(det_adv[k]), pert=boot(pert_adv[k])) for k in sorted(det_adv)},
                replication={k: boot(v) for k, v in rep.items()},
                note="pick_all_inc_rel is in-sample (selection and measurement on the same seeds); "
                     "pick_half selects and measures on disjoint seeds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm", default="build/rm-diverse-1118")
    ap.add_argument("--out", default="build/rm-diverse-1118-post")
    a = ap.parse_args()
    rm, out = ROOT / a.rm, ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    rows, summary = rows_table(rm)
    result = dict(post_hoc=True, preregistered=False, rows=rows, summary=summary, labels=labels_analysis(rm),
                  finish_gain_nonzero=sum(r["finish_gain"] != 0 for r in rows),
                  status=dict(Counter(r["status"] for r in rows)),
                  refusals=dict(sum((Counter(r["refusal_hist"]) for r in rows), Counter())))
    with open(out / "post.json", "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print("POST DONE", len(rows), "rows", result["labels"]["states"], "states")


if __name__ == "__main__":
    main()
