"""N-8: trains the pair-verdict model again with 250-run data (docs/orders/n8-learn250-order.md §3.2): N-4's trainer
(scripts/n4_train.py: its parameters, its export, its file format and its check) on N-8's cells.
  python scripts/n8_train.py loco     for each of N-7's five 250-run cells h and each grid G in (15, 63) a model trained on
                                      n8_learn.fold_cells(h) -> $N8_ROOT/loco/<h>.l<G>.json (one that is there is skipped)
  python scripts/n8_train.py final    the model of the grid $N8_ROOT/loco.json chose, trained on the thirty cells
                                      -> $N8_ROOT/final/model.json
A training set is the samples of its cells (N-4's 25 dev cells in $N8_N4DEV, N-7's in $N8_ROOT, each checked against its
sha256) in n8_learn.TRAIN's order. OpenMP has two threads. Prints one JSON line per model."""
import os

os.environ["OMP_NUM_THREADS"] = "2"    # before numpy, scipy and sklearn load OpenMP (N-4's two threads)
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n4_train as T  # noqa: E402
import n8_learn as E  # noqa: E402


def training_set(cells):
    bad = [x for x in cells if x not in E.TRAIN]
    if bad:
        sys.exit("not training cells of N-8: %s" % bad)
    cells = [x for x in E.TRAIN if x in cells]
    Xs, ys = zip(*(E.load_pairs(x) for x in cells))
    return cells, np.concatenate(Xs), np.concatenate(ys).astype(np.int64)


def one(path, cells, leaves):
    if os.path.exists(path):
        print(json.dumps({"file": path, "skipped": "exists"}, sort_keys=True))
        return
    cells, X, y = training_set(cells)
    clf = HistGradientBoostingClassifier(max_leaf_nodes=leaves, **T.PARAMS)
    t0 = time.perf_counter()
    clf.fit(X, y)
    wall = round(time.perf_counter() - t0, 1)
    model = T.export(clf, cells, y, leaves)
    T.write(path, model)
    diff, mid = T.check(path, X, clf)
    print(json.dumps({"file": E.L.rel(path), "id": mid, "leaves": leaves, "cells": len(model["cells"]),
                      "rows": model["rows"], "fails": model["fails"], "n_iter": model["n_iter"], "wall_s": wall,
                      "differ": diff}, sort_keys=True), flush=True)
    if diff:
        sys.exit("%s: the numpy inference differs from sklearn's on %d rows" % (path, diff))


def cmd_loco():
    for h in E.DEV:
        for g in E.L.GRID:
            one(os.path.join(E.N8, "loco", "%s.l%d.json" % (h, g)), E.fold_cells(h), g)
    return 0


def cmd_final():
    lo = E.A.load(os.path.join(E.N8, "loco.json"))
    if lo["grid"] not in E.L.GRID:
        sys.exit("loco.json chose no grid")
    path = os.path.join(E.N8, "final", "model.json")
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    one(path, list(E.TRAIN), lo["grid"])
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
