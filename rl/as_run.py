"""Run the trained agent on cells and compare it with the labels (docs/orders/m2-agent-order.md). numpy and scipy only; no torch.

  python rl/as_run.py eval --root build/as1 --weights W.json --sims 16 --split val|fit [--scale 25|100] --out FILE.json
  python rl/as_run.py eval --root build/m0b --weights W.json --sims 16 --names f1-n250-s9,... --out FILE.json     (dev cells)

One process, one thread, the cells in the order of rl/as1.py cells(). For each cell: the graph, the embedding, the search and the
whole-document recheck are timed together (the instance is already loaded, as for the baselines of scripts/m0b_run.py); the
solution is checked by `inst.evaluate`. The output holds, per cell, the solution, `valid`, the work counters (which do not
depend on the machine) and the wall seconds (which do), and the labels' numbers next to them. A sealed cell is refused by
rl/as1.py load_cell; this tool has no flag that opens one."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import as1  # noqa: E402
import as_env as E  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = os.path.join(REPO, "rl", "data", "as1", "labels.json")


def scale_of(runs):
    return 25 if runs < 60 else 100 if runs < 150 else 250 if runs < 380 else 500


def label_of(root, name, labels):
    """The numbers of a cell's label: the committed M-1b labels for fit and val cells, the M-0b report for a dev cell."""
    if name in labels:
        r = labels[name]
        return {"bk": r["bk"]["routed"], "proved": r["bk"]["proved_optimal"], "b_star": r["b_star"]["routed"], "budget_s": r["budget_s"],
                "routed": r["routed"]}
    with open(os.path.join(root, name, "m0b.m1.json"), encoding="utf-8") as f:
        r = json.load(f)
    ran = {m: v["routed"] for m, v in r["methods"].items() if "skipped" not in v}
    return {"bk": r["bk"]["routed"], "proved": r["bk"]["proved_optimal"], "b_star": r["b_star"]["routed"], "budget_s": r["budget_s"], "routed": ran}


def pick_names(a):
    if a.names:
        return a.names.split(",")
    if a.split == "test":
        raise SystemExit("refusing the test split")
    return [c["name"] for c in as1.cells() if c["split"] == a.split and (not a.scale or c["runs"] == a.scale)]


def summary(rows):
    out = {}
    for sc in sorted({scale_of(r["runs"]) for r in rows}):
        sub = [r for r in rows if scale_of(r["runs"]) == sc]

        def m(k):
            return float(np.mean([r["label"]["routed"][k] for r in sub]))

        out[str(sc)] = {"n": len(sub), "agent": float(np.mean([r["routed"] for r in sub])), "mk": m("mk"), "hrest": m("hrest"), "swap": m("swap"),
                        "b_star": float(np.mean([r["label"]["b_star"] for r in sub])), "bk": float(np.mean([r["label"]["bk"] for r in sub])),
                        "wall_mean": float(np.mean([r["wall_s"] for r in sub])), "wall_max": max(r["wall_s"] for r in sub),
                        "budget": float(np.mean([r["budget_s"] for r in sub])), "invalid": sum(not r["valid"] for r in sub)}
    return out


def cmd_eval(a):
    with open(LABELS, encoding="utf-8") as f:
        labels = json.load(f)["cells"]
    w = E.load_weights(a.weights)
    rows = []
    for name in pick_names(a):
        inst, _p, _t = as1.load_cell(a.root, name)
        t0 = time.perf_counter()
        sol, info = E.agent_solve(inst, w, a.sims, a.k, capacity_mask=getattr(a, "capacity_mask", False))
        wall = time.perf_counter() - t0
        ev = inst.evaluate(sol)
        lab = label_of(a.root, name, labels)
        rows.append({"cell": name, "runs": len(inst.runs), "routed": ev["routed"], "valid": ev["valid"], "wall_s": round(wall, 3),
                     "budget_s": lab["budget_s"], "work": info["work"], "sol": sorted(sol), "label": lab})
        print("%-12s routed %3d valid %s %.2fs (budget %.1fs)  mk %s hrest %s swap %s B* %s BK %s" % (
            name, ev["routed"], ev["valid"], wall, lab["budget_s"], lab["routed"].get("mk"), lab["routed"].get("hrest"),
            lab["routed"].get("swap"), lab["b_star"], lab["bk"]), flush=True)
    out = {"model": E.model_id(a.weights), "sims": a.sims, "k": a.k, "cells": rows, "summary": summary(rows)}
    if getattr(a, "capacity_mask", False):
        out["capacity_mask"] = True
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, sort_keys=True)
    for sc, s in sorted(out["summary"].items(), key=lambda kv: int(kv[0])):
        print("scale %s: n %d agent %.2f mk %.2f hrest %.2f swap %.2f B* %.2f BK %.2f  wall mean %.2fs max %.2fs budget %.1fs  invalid %d" % (
            sc, s["n"], s["agent"], s["mk"], s["hrest"], s["swap"], s["b_star"], s["bk"], s["wall_mean"], s["wall_max"], s["budget"], s["invalid"]))
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--root", required=True)
    e.add_argument("--weights", required=True)
    e.add_argument("--sims", type=int, default=16)
    e.add_argument("--k", type=int, default=E.K_ACTIONS)
    e.add_argument("--capacity-mask", action="store_true")
    e.add_argument("--split", default="val", choices=("fit", "val", "test"))
    e.add_argument("--scale", type=int)
    e.add_argument("--names")
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cmd_eval(a)


if __name__ == "__main__":
    main(sys.argv[1:])
