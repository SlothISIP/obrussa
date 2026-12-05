"""Frozen tray-net model on one held-out split (docs/rl-order.md §13.4). It is run once per split.

  .deps\\rl\\python.exe rl/tn_test.py val ROWS GRAPHS OUTDIR                 dry run on train val
  .deps\\rl\\python.exe rl/tn_test.py testA ROWS GRAPHS OUTDIR --allow-test
  .deps\\rl\\python.exe rl/tn_test.py testB ROWS GRAPHS OUTDIR --allow-test

Loads rl/data/tn1/gn1/model.json and checks its id. Scores Y, H (the model's h_feat), R and M the
way tn_gnn.run() scored round 0: known outcomes are the Yen labels, M's new sequences go through
TrayNetEval on the split's own scenes. The R scorer is packed with outcomes hidden. The dry run
must give val.json's Y, H, R and proposal sha; M may move on slow rows. Writes OUTDIR/summary.json
(four methods, the §13.4 checks, the claim) and OUTDIR/proposals.jsonl. OUTDIR is a new
build/rl/r3b-test-* directory.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tn_gnn as G
import tn_claim as claim
import tn_poly as poly
import traynet_report as tr

REPO = G.REPO
SCENES = {"val": "build/traynet/train", "testA": "build/traynet/testA", "testB": "build/traynet/testB"}
ROW_SPLIT = {"val": "train", "testA": "testA", "testB": "testB"}
GN = os.path.join(REPO, "rl", "data", "tn1", "gn1")


def load_model():
    doc = json.load(open(os.path.join(GN, "model.json"), encoding="utf-8"))
    model = G.Net().double()
    sd = model.state_dict()
    if sorted(sd) != sorted(doc["params"]):
        raise SystemExit("model.json keys differ from Net")
    for k, v in doc["params"].items():
        sd[k].copy_(G.torch.tensor(v, dtype=G.torch.float64))
    model.load_state_dict(sd)
    model.eval()
    mid = G.model_id(model.state_dict())
    if mid != doc["id"]:
        raise SystemExit("model id %s != %s" % (mid, doc["id"]))
    return model, doc


def scene_items(scene_dir):
    def items(groups):
        out = []
        for scene, pair, seqs in groups:
            if seqs:
                out.append({"scene_path": os.path.join(REPO, scene_dir, scene), "pair": pair,
                            "seqs": [list(e) for e in seqs]})
        return out
    return items


def scene_eval(scene_dir):
    """tn_gnn.kernel_eval without its train-only check: every item must sit in scene_dir."""
    root = os.path.normcase(os.path.abspath(os.path.join(REPO, scene_dir)))

    def kernel_eval(items, outdir):
        if os.path.exists(outdir):
            raise SystemExit("exists " + outdir)
        ip = outdir + ".items.jsonl"
        with open(ip, "w", encoding="utf-8", newline="\n") as f:
            for it in items:
                if os.path.normcase(os.path.dirname(os.path.abspath(it["scene_path"]))) != root:
                    raise SystemExit("scene outside %s: %s" % (scene_dir, it["scene_path"]))
                f.write(json.dumps(it, separators=(",", ":")) + "\n")
        if not items:
            os.makedirs(outdir)
            open(os.path.join(outdir, "rows.jsonl"), "w", encoding="utf-8").close()
            return []
        print("eval items %d -> %s" % (len(items), outdir), flush=True)
        r = subprocess.run(
            [sys.executable, os.path.join(REPO, "rl", "tn_eval.py"), "eval", ip, outdir, "--shards", "12"],
            cwd=REPO, text=True, encoding="utf-8", errors="replace", capture_output=True,
        )
        print(r.stdout[-400:] if r.stdout else "", flush=True)
        if r.returncode != 0:
            raise SystemExit("tn_eval failed\n" + ((r.stdout or "") + (r.stderr or ""))[-800:])
        return poly.load_jsonl(os.path.join(outdir, "rows.jsonl"), True)
    return kernel_eval


def summary(pairs, plays):
    """claim.summarize on part val. A Yen-passing pair the method loses keeps its attempts and
    drops out of the ScoreRun ratio (§13.4 compares first passes on pairs both solve)."""
    rs = claim.recs(pairs, plays)
    lost = [r for r in rs if r["cohort"] and not r["solved"]]
    if lost:
        common = [r for r in rs if r["cohort"] and r["solved"]]
        ratio = sum(r["S"] for r in common) / sum(r["y_S"] for r in common)
        rs = [dict(r, S=r["y_S"]) if (r["cohort"] and not r["solved"]) else r for r in rs]
    sm = claim.summarize(rs, "val")
    if lost:
        sm["s_ratio"] = ratio
    sm["lost"] = len(lost)
    return sm, rs


def checks(x, y):
    return {
        "gap": x["delta"] >= 0.5 * (y["att_mean"] - 1.0),
        "boot": x["boot"] is not None and x["boot"] > 0.0,
        "solved": x["solved"] >= y["solved"],
        "s_ratio": x["s_ratio"] <= 1.01,
        "vc": x["vc_mean"] <= y["vc_mean"],
    }


def by_family(pairs, recs_of):
    out = {}
    for fam in sorted({r["scene"].split("_")[1] for r in pairs}):
        row = {}
        for name, rs in recs_of.items():
            c = [r for r in rs if r["cohort"] and r["scene"].split("_")[1] == fam]
            row[name] = sum(r["n_att"] for r in c) / len(c) if c else None
            row["cohort"] = len(c)
        out[fam] = row
    return out


def main(argv):
    allow = "--allow-test" in argv
    args = [a for a in argv if a != "--allow-test"]
    if len(args) != 4 or args[0] not in SCENES:
        raise SystemExit(__doc__)
    split, rows_path, graphs_path, outdir = args
    if (split == "val") == allow:
        raise SystemExit("--allow-test goes with testA/testB only")
    if "r3b-test-" not in os.path.basename(os.path.normpath(outdir)):
        raise SystemExit("OUTDIR must be build/rl/r3b-test-*")
    if os.path.exists(outdir):
        raise SystemExit("exists " + outdir)
    os.makedirs(outdir)
    t0 = time.time()
    scene_dir = SCENES[split]
    corpus0 = tr.corpus_sha256(os.path.join(REPO, scene_dir))
    model, doc = load_model()
    pairs, mismatched = claim.load_joined(rows_path, graphs_path, allow)
    if mismatched:
        raise SystemExit("Y attempt count disagrees with first_ok on %d pairs" % mismatched)
    if any(r["split"] != ROW_SPLIT[split] for r in pairs):
        raise SystemExit("rows are not all %s" % ROW_SPLIT[split])
    if split == "val":
        pairs = [r for r in pairs if r["part"] == "val"]
    if any(r["part"] != "val" for r in pairs):
        raise SystemExit("a %s scene falls in fit" % split)
    for r in pairs:
        G.featurize(r["P"])
    print("model %s split %s pairs %d" % (doc["id"], split, len(pairs)), flush=True)

    plays = {"Y": [r["y"] for r in pairs]}
    plays["H"] = claim.plays_for(pairs, lambda ann: claim.order_h(ann, doc["h_feat"]))
    hidden = G.pack(pairs, lambda r: [dict(s, out="hidden") for s in r["yen"]])
    plays["R"] = G.r_plays(pairs, G.score_pairs(model, hidden))
    props = G.proposals_of(model, pairs)
    sha = G.write_props(os.path.join(outdir, "proposals.jsonl"), props)
    G._items = scene_items(scene_dir)
    G.kernel_eval = scene_eval(scene_dir)
    plays["M"], _fresh, n_new, n_pass, eval_sec = G.judge(pairs, props, outdir)
    corpus1 = tr.corpus_sha256(os.path.join(REPO, scene_dir))
    if corpus1 != corpus0:
        raise SystemExit("corpus changed during the run")

    ms, recs_of = {}, {}
    for name in ("Y", "H", "R", "M"):
        ms[name], recs_of[name] = summary(pairs, plays[name])
    table = {name: checks(ms[name], ms["Y"]) for name in ("H", "R", "M")}
    passed = [name for name in ("H", "R", "M") if all(table[name].values())]
    out = {
        "split": split,
        "model": doc["id"],
        "h_feat": doc["h_feat"],
        "corpus_sha256": corpus0,
        "exe_sha256": hashlib.sha256(open(os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe"), "rb").read()).hexdigest(),
        "proposals_sha256": sha,
        "m_new": n_new,
        "m_new_pass": n_pass,
        "m_eval_sec": eval_sec,
        "sec": time.time() - t0,
        "methods": ms,
        "checks": table,
        "claim": passed[0] if passed else None,
        "by_family": by_family(pairs, recs_of),
    }
    if split == "val":
        ref = json.load(open(os.path.join(GN, "val.json"), encoding="utf-8"))
        dry = {name: ms[name]["att_mean"] - ref[name]["val"]["att_mean"] for name in ("Y", "H", "R", "M")}
        out["dry"] = {"att_diff": dry, "sha_same": sha == ref["sha256"][0]}
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    for name in ("Y", "H", "R", "M"):
        m = ms[name]
        print("%s solved %d cohort %d att %.4f gap %.4f boot %s vc %.4f S %.4f lost %d rescue %d" % (
            name, m["solved"], m["cohort"], m["att_mean"], m["gap"],
            "None" if m["boot"] is None else "%.4f" % m["boot"], m["vc_mean"], m["s_ratio"], m["lost"], m["rescue"]))
    for name in ("H", "R", "M"):
        print(name, table[name])
    print("claim", out["claim"], "sha", sha, "sec %.0f" % out["sec"])
    if split == "val":
        print("dry", out["dry"])
        if not out["dry"]["sha_same"] or any(abs(out["dry"]["att_diff"][k]) > 1e-9 for k in ("Y", "H", "R")):
            raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
