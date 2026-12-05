"""Freeze the M-2 agent (docs/orders/m2-agent-order.md): copy the selected weights of each expert-iteration arm and the untrained control
next to the repository's data and write the manifest that names them.

  python scripts/as2_freeze.py --run E=build/as2/E --run EB=build/as2/EB --control build/as2/ctl/untrained.json --out rl/data/as2

`--run ARM=DIR` takes DIR/selected.json (the weights of the selected round) and DIR/run.json (the driver's record). The arm whose
selected round has the higher mean routed on the 100-run validation cells wins, then the higher mean on the 25-run cells, then the arm named
first. The weight files are copied byte for byte: the model id is "as-" + the FNV-1a of the file (rl/as_env.py), so a copy that
differs is a different model. The manifest holds the ids, the sha256 of the files, the round table of every arm, the options of the
runs and the sha256 of the label file the training read."""
import argparse
import hashlib
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
import as_env  # noqa: E402

KEPT_ARGS = ("arm", "rounds", "patience", "min_gain", "games25", "games100", "sims", "lam", "value_target", "sharpen", "aggregate", "anchor",
             "eval_sims", "epochs0", "epochs")
FORMAT = "as2-manifest-1"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def winner(arms):
    """arms: list of (name, selected round record) in the order given. The first arm with the highest (val100, val25)."""
    best = None
    for name, rec in arms:
        key = (rec["val100"], rec["val25"])
        if best is None or key > best[0]:
            best = (key, name)
    return best[1]


def freeze(runs, control, out, labels):
    os.makedirs(out, exist_ok=True)
    man = {"format": FORMAT, "arms": {}, "labels_sha256": sha256(labels)}
    chosen = []
    for name, d in runs:
        rj = jload(os.path.join(d, "run.json"))
        sel = os.path.join(d, "selected.json")
        rec = rj["rounds"][rj["selected_round"]]
        dst = os.path.join(out, name, "model.json")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(sel, dst)
        mid = as_env.model_id(dst)
        if mid != rj["selected_model"] or mid != rec["model"]:
            raise SystemExit("arm %s: the selected weights are %s, the run says %s / %s" % (name, mid, rj["selected_model"], rec["model"]))
        man["arms"][name] = {"model": mid, "file": "%s/model.json" % name, "sha256": sha256(dst), "selected_round": rj["selected_round"],
                             "rounds": [{k: r.get(k) for k in ("round", "model", "val100", "val25", "fit100", "invalid")} for r in rj["rounds"]],
                             "args": {k: rj["args"].get(k) for k in KEPT_ARGS}}
        chosen.append((name, rec))
    man["selected_arm"] = winner(chosen)
    man["selected_model"] = man["arms"][man["selected_arm"]]["model"]
    if control:
        dst = os.path.join(out, "control", "untrained.json")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(control, dst)
        man["control"] = {"model": as_env.model_id(dst), "file": "control/untrained.json", "sha256": sha256(dst)}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return man


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="ARM=DIR")
    ap.add_argument("--control")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=os.path.join(REPO, "rl", "data", "as1", "labels.json"))
    a = ap.parse_args(argv)
    runs = [tuple(r.split("=", 1)) for r in a.run]
    man = freeze(runs, a.control, a.out, a.labels)
    for name, arm in man["arms"].items():
        print("%-3s %s round %d val100 %.2f val25 %.2f" % (name, arm["model"], arm["selected_round"], arm["rounds"][arm["selected_round"]]["val100"],
                                                         arm["rounds"][arm["selected_round"]]["val25"]))
    print("selected arm %s %s" % (man["selected_arm"], man["selected_model"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
