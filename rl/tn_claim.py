"""Attempt metrics for the four tray-net methods (docs/orders/rl-gnn-order.md §1.6).

  python rl/tn_claim.py ROWS GRAPHS

Y is Yen order. H reorders Yen's top sequences by one feature chosen on fit
(n_los0, corners, n_hop, len), ascending, ties by i. Prints both halves and
exits 1 when Y is not the frozen headroom (fit 2.797 / val 3.085, 730 / 188).
Refuses a non-train split or a test path unless --allow-test.
"""
import json
import math
import random
import sys

import tn_poly as poly

CANDS = ("n_los0", "corners", "n_hop", "len")
BOOT_N = 10000
BOOT_SEED = 20260925


def part_of(scene):
    return "val" if int(scene.split("_s")[1][:3]) >= 40 else "fit"


def guard(rows, graphs, allow):
    for r in rows:
        poly.refuse(r.get("scene", ""), allow)
        if r.get("split") != "train" and not allow:
            raise SystemExit("refusing non-train row %s" % r.get("scene"))
    for g in graphs:
        poly.refuse(g.get("scene", ""), allow)
        if g.get("split") != "train" and not allow:
            raise SystemExit("refusing non-train graph %s" % g.get("scene"))


def h_value(s, name):
    if name == "len":
        return s["len"]
    if name == "corners":
        return s["corners"]
    if name == "n_hop":
        return s["n_hop"]
    return s["n_los0"]


def annotate(P, seqs, i0=0):
    out = []
    for k, s in enumerate(seqs):
        edges = tuple(int(e) for e in s["edges"])
        o = poly.seq_of(P, edges, True)
        st = poly.seq_stats(P, edges, o["len"], o["corners"])
        out.append({
            "edges": edges,
            "i": int(s["i"]) if "i" in s else i0 + k,
            "out": s["out"],
            "S": None if "S" not in s else float(s["S"]),
            "len": float(s["len"]),
            "corners": int(s["corners"]),
            "key": poly.dup_key(o["simp"]) if o["simp"] else (),
            "n_los0": st[2],
            "n_hop": st[3],
            "stats": st,
        })
    return out


def order_y(ann):
    return sorted(range(len(ann)), key=lambda k: ann[k]["i"])


def order_h(ann, name):
    return sorted(range(len(ann)), key=lambda k: (h_value(ann[k], name), ann[k]["i"]))


def order_score(ann, scores):
    return sorted(range(len(ann)), key=lambda k: (-float(scores[k]), ann[k]["i"]))


def subs_of(ann, order):
    seen = set()
    out = []
    for k in order:
        key = ann[k]["key"]
        if key in seen:
            continue
        seen.add(key)
        out.append(ann[k])
    return out


def play_subs(subs):
    n_att = n_vc = 0
    for s in subs:
        n_att += 1
        out = s["out"]
        if out == "solved" or (isinstance(out, str) and out.startswith("illegal")):
            n_vc += 1
        if out == "solved":
            return {"n_att": n_att, "n_vc": n_vc, "S": float(s["S"]), "solved": True}
    return {"n_att": n_att, "n_vc": n_vc, "S": None, "solved": False}


def load_joined(rows_path, graphs_path, allow=False):
    poly.refuse(rows_path, allow)
    poly.refuse(graphs_path, allow)
    rows = poly.load_jsonl(rows_path, allow)
    graphs = poly.load_jsonl(graphs_path, allow)
    guard(rows, graphs, allow)
    by = {(g["scene"], int(g["pair"])): g for g in graphs}
    out = []
    mismatched = 0
    for r in rows:
        g = by.get((r["scene"], int(r["pair"])))
        if g is None:
            raise SystemExit("no graph for %s %s" % (r["scene"], r["pair"]))
        if g["graph_fp"] != r["graph_fp"]:
            raise SystemExit("graph_fp mismatch %s %s" % (r["scene"], r["pair"]))
        P = poly.prepare(g)
        ann = annotate(P, r["seqs"])
        y = play_subs(subs_of(ann, order_y(ann)))
        yen_att = (int(r["first_ok"]) + 1) if int(r["first_ok"]) >= 0 else None
        if yen_att is not None and y["n_att"] != yen_att:
            mismatched += 1
        out.append({
            "scene": r["scene"],
            "pair": int(r["pair"]),
            "part": part_of(r["scene"]),
            "split": r["split"],
            "base_solved": r.get("base", {}).get("out") == "solved",
            "first_ok": int(r["first_ok"]),
            "P": P,
            "yen": ann,
            "extra": [],
            "y": y,
            "yen_att": yen_att,
        })
    out.sort(key=lambda r: (r["scene"], r["pair"]))
    return out, mismatched


def plays_for(rows, order_fn):
    plays = []
    for row in rows:
        plays.append(play_subs(subs_of(row["yen"], order_fn(row["yen"]))))
    return plays


def recs(rows, plays):
    out = []
    for row, play in zip(rows, plays):
        y = row["y"]
        cohort = bool(y["solved"])
        out.append({
            "scene": row["scene"],
            "part": row["part"],
            "cohort": cohort,
            "solved": bool(play["solved"]),
            "n_att": play["n_att"] if cohort else None,
            "n_vc": play["n_vc"] if cohort else None,
            "S": play["S"] if cohort and play["solved"] else None,
            "y_att": y["n_att"] if cohort else None,
            "y_S": y["S"] if cohort else None,
            "base_solved": row["base_solved"],
        })
    return out


def _pct(xs, p):
    s = sorted(xs)
    if not s:
        return None
    k = (p / 100.0) * (len(s) - 1)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def bootstrap(recs_part):
    by = {}
    for r in recs_part:
        by.setdefault(r["scene"], [])
        if r["cohort"]:
            if r["n_att"] is None:
                raise SystemExit("cohort pair did not pass")
            by[r["scene"]].append((r["y_att"], r["n_att"]))
    scenes = sorted(by)
    rng = random.Random(BOOT_SEED)
    n = len(scenes)
    deltas = []
    for _ in range(BOOT_N):
        ys, xs = [], []
        for __ in range(n):
            for ya, xa in by[scenes[rng.randrange(n)]]:
                ys.append(ya)
                xs.append(xa)
        if ys:
            deltas.append(sum(ys) / len(ys) - sum(xs) / len(xs))
    return _pct(deltas, 2.5)


def summarize(records, part):
    sub = [r for r in records if r["part"] == part]
    cohort = [r for r in sub if r["cohort"]]
    if any(r["n_att"] is None for r in cohort):
        raise SystemExit("cohort pair did not pass (%s)" % part)
    solved = [r for r in sub if r["solved"]]
    atts = [r["n_att"] for r in cohort]
    yatts = [r["y_att"] for r in cohort]
    vcs = [r["n_vc"] for r in cohort]
    mean = sum(atts) / len(atts) if atts else 0.0
    ymean = sum(yatts) / len(yatts) if yatts else 0.0
    delta = ymean - mean
    s_m = sum(r["S"] for r in cohort)
    s_y = sum(r["y_S"] for r in cohort)
    return {
        "pairs": len(sub),
        "solved": len(solved),
        "cohort": len(cohort),
        "att_mean": mean,
        "y_mean": ymean,
        "delta": delta,
        "gap": (delta / (ymean - 1.0)) if ymean > 1.0 else 0.0,
        "boot": bootstrap(sub),
        "vc_mean": (sum(vcs) / len(vcs)) if vcs else 0.0,
        "s_ratio": (s_m / s_y) if s_y else 0.0,
        "rescue": sum(1 for r in solved if not r["base_solved"]),
    }


def y_ok(fit, val):
    return (
        fit["solved"] == 730
        and val["solved"] == 188
        and abs(fit["att_mean"] - 2.7973) < 5e-4
        and abs(val["att_mean"] - 3.0851) < 5e-4
    )


def choose_h(rows):
    """Feature with the best (lowest) fit attempt mean. Ties keep CANDS order."""
    table = {}
    best = None
    for name in CANDS:
        sm = summarize(recs(rows, plays_for(rows, lambda ann, n=name: order_h(ann, n))), "fit")
        table[name] = sm["att_mean"]
        if best is None or sm["att_mean"] < table[best] - 1e-12:
            best = name
    return best, table


def report_pair(rows, plays):
    got = recs(rows, plays)
    return {"fit": summarize(got, "fit"), "val": summarize(got, "val"), "recs": got}


def main(argv):
    allow = "--allow-test" in argv
    args = [a for a in argv if a != "--allow-test"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    rows, mismatched = load_joined(args[0], args[1], allow)
    y = report_pair(rows, [r["y"] for r in rows])
    h_name, h_fit = choose_h(rows)
    h = report_pair(rows, plays_for(rows, lambda ann, n=h_name: order_h(ann, n)))
    out = {
        "rows": len(rows),
        "yen_att_mismatch": mismatched,
        "Y": {"fit": y["fit"], "val": y["val"]},
        "H": {"feat": h_name, "fit_table": h_fit, "fit": h["fit"], "val": h["val"]},
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    if not y_ok(y["fit"], y["val"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
