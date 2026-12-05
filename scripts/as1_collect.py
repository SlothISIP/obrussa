"""M-1b: the numbers of the §8 report from the manifest, the cell logs and the label file (docs/orders/m1b-data-order.md).
  python scripts/as1_collect.py <manifest.json> <logs-dir> [--labels <labels.json>] [--out <summary.json>]
Reads rl/data/as1/manifest.json (what each cell is), build/as1-logs/<cell>.log (the step times and the kernel summary lines) and
the label file. Prints, per (split, runs): the cell count, runs, candidates, candidates per run, runs with a candidate, the pool failure
codes, table rows, failing rows, timeouts, the audit; the spread of the candidate count inside a (split, family, runs) group; the
steps' wall times; and, for the label cells, the proofs, the headroom histogram and the B* methods. Reads no pool and no table."""
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rl"))
import as1  # noqa: E402

_MARK = re.compile(r"^== (\w+) (\d\d):(\d\d):(\d\d)")


def log_of(logs, name):
    """The step durations (s) and the kernel summary lines of a cell log."""
    path = os.path.join(logs, name + ".log")
    out = {"steps": {}, "done": False, "failed": False, "warn": 0}
    if not os.path.isfile(path):
        out["missing"] = True
        return out
    marks = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = _MARK.match(ln)
            if m:
                marks.append((m.group(1), int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))))
                continue
            if ln.startswith("WARN"):
                out["warn"] += 1
            if ln.startswith("{"):
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if "cost" in d and "runs_with_cand" in d:
                    out["pool"] = d
                elif "kernel_wall_s" in d:
                    out["table"] = d
    for (a, t0), (_b, t1) in zip(marks, marks[1:]):
        out["steps"][a] = (t1 - t0) % 86400
    out["done"] = any(a == "done" for a, _ in marks)
    out["failed"] = any(a == "FAILED" for a, _ in marks)
    out["stamp"] = os.path.getmtime(path)
    return out


def span(v):
    return "-" if not v else ("%s" % v[0] if min(v) == max(v) else "%s–%s" % (min(v), max(v)))


def main():
    a = sys.argv[1:]
    labels = out_f = None
    if "--labels" in a:
        i = a.index("--labels")
        labels = a[i + 1]
        del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out")
        out_f = a[i + 1]
        del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    with open(a[0], encoding="utf-8") as f:
        man = json.load(f)
    reg = as1.registry()
    split_of = {c["name"]: c["split"] for c in as1.cells(reg)}
    groups = defaultdict(list)
    for rec in man["cells"]:
        groups[(split_of.get(rec["name"], "?"), rec["runs_target"])].append(rec)
    summary = {"cells": len(man["cells"]), "groups": {}, "spread": {}, "bad": []}
    for (split, n), recs in sorted(groups.items(), key=lambda kv: (as1.SPLITS.index(kv[0][0]) if kv[0][0] in as1.SPLITS else 9, kv[0][1])):
        logs = [log_of(a[1], r["name"]) for r in recs]
        fail = Counter()
        for r in recs:
            fail.update(r["fail"])
        g = {"cells": len(recs), "done": sum(1 for lg in logs if lg["done"]), "failed": sum(1 for lg in logs if lg["failed"]),
             "warn": sum(lg["warn"] for lg in logs),
             "runs": [min(r["n_run"] for r in recs), max(r["n_run"] for r in recs)],
             "cands": [min(r["n_cand"] for r in recs), max(r["n_cand"] for r in recs)],
             "cands_per_run": [round(min(r["n_cand"] / r["n_run"] for r in recs), 2), round(max(r["n_cand"] / r["n_run"] for r in recs), 2)],
             "runs_without_cand": sum(r["n_run"] - r["runs_with_cand"] for r in recs),
             "cells_with_runs_without_cand": [r["name"] for r in recs if r["runs_with_cand"] != r["n_run"]],
             "fail": dict(sorted(fail.items())),
             "rows": [min(r["table"]["rows"] for r in recs), max(r["table"]["rows"] for r in recs)],
             "fail_rows": [min(r["table"]["fail_rows"] for r in recs), max(r["table"]["fail_rows"] for r in recs)],
             "n_timeout": sum(r["table"]["n_timeout"] for r in recs),
             "audit_asked": sum((r["table"]["audit"] or {}).get("asked", 0) for r in recs),
             "audit_fail": sum((r["table"]["audit"] or {}).get("n_fail", 0) for r in recs),
             "pool_wall_s": [min((lg.get("pool") or {}).get("wall_s", 0) for lg in logs), max((lg.get("pool") or {}).get("wall_s", 0) for lg in logs)],
             "table_wall_s": [min((lg.get("table") or {}).get("kernel_wall_s", 0) for lg in logs),
                              max((lg.get("table") or {}).get("kernel_wall_s", 0) for lg in logs)],
             "cell_wall_s": [min(sum(lg["steps"].values()) for lg in logs), max(sum(lg["steps"].values()) for lg in logs)],
             "pool_peak_mb": max((lg.get("pool") or {}).get("max_peak_mb", 0) for lg in logs),
             "table_peak_mb": max((lg.get("table") or {}).get("max_peak_mb", 0) for lg in logs),
             "disk_mb": round(sum(f["bytes"] for r in recs for f in r["files"].values()) / 1e6, 1)}
        starts = [lg["stamp"] - sum(lg["steps"].values()) for lg in logs if "stamp" in lg]
        ends = [lg["stamp"] for lg in logs if "stamp" in lg]
        if starts:
            g["stage_wall_h"] = round((max(ends) - min(starts)) / 3600, 2)
        summary["groups"]["%s-%d" % (split, n)] = g
        by_fam = defaultdict(list)
        for r in recs:
            by_fam[r["family"]].append(r["n_cand"])
        for fam, v in sorted(by_fam.items()):
            if len(v) > 1:
                summary["spread"]["%s-%d-%s" % (split, n, fam)] = round((max(v) - min(v)) / (sum(v) / len(v)), 3)
    if labels:
        with open(labels, encoding="utf-8") as f:
            lab = json.load(f)["cells"]
        by = defaultdict(list)
        for name, v in lab.items():
            by[(split_of.get(name, "?"), man_runs(man, name))].append((name, v))
        summary["labels"] = {}
        for (split, n), items in sorted(by.items()):
            head = Counter(v["headroom"] for _n, v in items)
            meth = Counter(v["b_star"]["method"] for _n, v in items)
            bad = [nm for nm, v in items if not all(v["valid"].values()) or v["bk"]["routed"] < max(v["routed"].values())]
            summary["labels"]["%s-%d" % (split, n)] = {
                "cells": len(items), "proved": sum(1 for _n, v in items if v["bk"]["proved_optimal"]),
                "not_proved": [nm for nm, v in items if not v["bk"]["proved_optimal"]],
                "headroom": dict(sorted(head.items())), "b_star_method": dict(sorted(meth.items())),
                "bk_method": dict(sorted(Counter(v["bk"]["method"] for _n, v in items).items())), "bad": bad}
            summary["bad"] += bad
    for k, g in summary["groups"].items():
        print(k, json.dumps(g, sort_keys=True))
    print("spread", json.dumps(summary["spread"], sort_keys=True))
    for k, g in summary.get("labels", {}).items():
        print("label", k, json.dumps(g, sort_keys=True))
    if out_f:
        if os.path.exists(out_f):
            sys.exit("exists: " + out_f)
        with open(out_f, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", out_f, time.strftime("%H:%M:%S"))
    return 1 if summary["bad"] else 0


def man_runs(man, name):
    for r in man["cells"]:
        if r["name"] == name:
            return r["runs_target"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
