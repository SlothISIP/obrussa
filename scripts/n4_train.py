"""N-4: trains the pair-verdict model (docs/orders/n4-learn-order.md §3.3) with sklearn's HistGradientBoostingClassifier and
writes it as JSON that scripts/n4_learn.py reads with numpy and scipy (no sklearn there).

  python scripts/n4_train.py loco     the twenty fold models: for each dev 100-run cell h and each grid G in (15, 63) a model
                                      trained on the 23 dev cells other than h and its 25-run twin
                                      -> $N4_ROOT/loco/<h>.l<G>.json (a model that is there is not trained again)
  python scripts/n4_train.py final    the model of the grid $N4_ROOT/loco.json chose, trained on the 25 dev cells
                                      -> $N4_ROOT/final/model.json
A training set is the samples of its cells (n4_learn.py pairs, checked against their sha256) in the order of the dev cells.
OpenMP has two threads. The file holds per tree its nodes' feature_idx, num_threshold, missing_go_to_left, left, right,
is_leaf and value, the baseline, the feature names, the training cells and rows, the grid, the versions and the threads;
no time and no id (the id is the file's: n4_learn.Model). Prints one JSON line per model."""
import os

os.environ["OMP_NUM_THREADS"] = "2"    # before numpy, scipy and sklearn load OpenMP (order §3.3: two threads)
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n4_learn as L  # noqa: E402

THREADS = 2
PARAMS = {"loss": "log_loss", "learning_rate": 0.1, "max_iter": 400, "l2_regularization": 0.0, "max_bins": 255,
          "min_samples_leaf": 20, "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 20,
          "tol": 1e-7, "random_state": 20261105}


def training_set(cells):
    bad = [x for x in cells if x not in L.DEV25]
    if bad:
        sys.exit("not dev cells (n4_train trains on the 25 dev cells only): %s" % bad)
    cells = [x for x in L.DEV25 if x in cells]
    Xs, ys = zip(*(L.load_pairs(x) for x in cells))
    return cells, np.concatenate(Xs), np.concatenate(ys).astype(np.int64)


def export(clf, cells, y, leaves):
    """The model file's content of a fitted classifier: its trees' nodes, the baseline, what it was trained on."""
    if [int(v) for v in clf.classes_] != [0, 1] or clf.n_trees_per_iteration_ != 1:
        sys.exit("not a binary model")
    trees = []
    for it in clf._predictors:
        (p,) = it
        n = p.nodes
        if n["is_categorical"].any():
            sys.exit("a categorical split")
        trees.append({"feature_idx": n["feature_idx"].tolist(), "num_threshold": n["num_threshold"].tolist(),
                      "missing_go_to_left": n["missing_go_to_left"].astype(int).tolist(), "left": n["left"].tolist(),
                      "right": n["right"].tolist(), "is_leaf": n["is_leaf"].astype(int).tolist(),
                      "value": n["value"].tolist()})
    base = clf._baseline_prediction
    if base.shape != (1, 1):
        sys.exit("a baseline of shape %s" % (base.shape,))
    return {"format": "n4-pq", "features": list(L.FEATURES), "classes": [0, 1], "baseline": float(base[0, 0]),
            "trees": trees, "params": PARAMS, "leaves": leaves, "cells": list(cells), "rows": int(len(y)),
            "fails": int(np.sum(y)), "n_iter": int(clf.n_iter_), "sklearn": sklearn.__version__, "numpy": np.__version__,
            "threads": THREADS}


def fit(cells, leaves):
    cells, X, y = training_set(cells)
    clf = HistGradientBoostingClassifier(max_leaf_nodes=leaves, **PARAMS)
    t0 = time.perf_counter()
    clf.fit(X, y)
    wall = round(time.perf_counter() - t0, 1)
    return export(clf, cells, y, leaves), X, clf, wall


def write(path, model):
    """The model's JSON (compact, sorted keys, LF) through a temporary file, so a model that is there is whole."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(model, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def check(path, X, clf):
    """n4_learn's numpy inference of the file against sklearn's predict_proba on (up to 20,000 of) the training rows."""
    m = L.Model(path)
    Xs = X[:: max(1, len(X) // 20000)][:20000]
    a = m.proba(Xs)
    b = clf.predict_proba(Xs)[:, 1]
    return int(np.sum(a != b)), m.id


def one(path, cells, leaves):
    if os.path.exists(path):
        print(json.dumps({"file": path, "skipped": "exists"}, sort_keys=True))
        return
    model, X, clf, wall = fit(cells, leaves)
    write(path, model)
    diff, mid = check(path, X, clf)
    print(json.dumps({"file": L.rel(path), "id": mid, "leaves": leaves,
                      "cells": len(model["cells"]), "rows": model["rows"], "fails": model["fails"],
                      "n_iter": model["n_iter"], "wall_s": wall, "differ": diff}, sort_keys=True), flush=True)
    if diff:
        sys.exit("%s: the numpy inference differs from sklearn's on %d rows" % (path, diff))


def cmd_loco():
    for h in L.DEV100:
        for g in L.GRID:
            one(os.path.join(L.N4, "loco", "%s.l%d.json" % (h, g)), L.loco_cells(h), g)
    return 0


def cmd_final():
    lo = L.A.load(os.path.join(L.N4, "loco.json"))
    if lo["grid"] not in L.GRID:
        sys.exit("loco.json chose no grid")
    path = os.path.join(L.N4, "final", "model.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    one(path, list(L.DEV25), lo["grid"])
    return 0


def main():
    a = sys.argv[1:]
    if a == ["loco"]:
        return cmd_loco()
    if a == ["final"]:
        return cmd_final()
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
