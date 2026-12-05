"""The trainer of the neighbourhood scorer L (docs/orders/m3b-ladder-order.md section 1.4): torch, GPU float32 (docs/rl-order.md 14.5).

  python rl/ls_train.py cv --data DS.npz [DS.npz ...] --out CV.json [--grid 16:1,16:2,32:1,32:2] [--epochs 30] [--seed 0] [--device cuda]
  python rl/ls_train.py final --data DS.npz [DS.npz ...] --d 16 --T 2 --epochs E --out W.json [--seed 0] [--device cuda] [--log L.json]
  python rl/ls_train.py selftest --inp I.npz --weights W.json --out O.npz

This process never runs a numpy matrix product: on this machine the pip build of torch and numpy's BLAS in one process abort with OMP Error 15
(docs/rl-order.md 14.5). It reads the dataset files that `scripts/m3b_run.py prep` writes (one per cell) and writes a weight file in the
canonical JSON of rl/ls_model.py. The claim stands on the weight file, not on this run being repeatable.

A sample is one iteration of a plain (B1) LNS run: the node inputs of the 60 runs it freed (rl/ls_model.py), the coverage score / 10, the
share of unrouted runs, and the label y = 1 when the exact sub-solve gained a run. Loss: binary cross entropy with the positive weight
sqrt(negatives / positives), Adam (lr 1e-3, weight decay 1e-4), batches of 256. `cv` leaves one cell out at a time (the cells are the
folds), trains every grid point for the epochs, and writes the tail AUC (iterations from 10 s on) of the held-out cell after every epoch,
next to two hand-made references: the coverage score alone and a logistic regression on the five hand-made features. Nothing is chosen
here: scripts/m3b_run.py select applies the pre-registered rule to the table."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import ls_model as M  # noqa: E402  (numpy and scipy first, then torch)
import torch  # noqa: E402

TAIL_S = 10.0
BATCH = 256
LR, WD = 1e-3, 1e-4


class Net(torch.nn.Module):
    """The network of rl/ls_model.py LsModel, with the same tensor names."""

    def __init__(self, d, T):
        super().__init__()
        self.d, self.T = d, T
        self.node1 = torch.nn.Linear(M.in_dim(T), d)
        self.node2 = torch.nn.Linear(d, d)
        self.head1 = torch.nn.Linear(d + 2, M.HIDDEN)
        self.head2 = torch.nn.Linear(M.HIDDEN, 1)

    def forward(self, X, covn, frac):
        """X (B, k, in_dim) -> logits (B,)."""
        z = torch.relu(self.node2(torch.relu(self.node1(X))))
        u = torch.cat([z.mean(1), covn[:, None], frac[:, None]], dim=1)
        return self.head2(torch.relu(self.head1(u)))[:, 0]


def load_into(net, path):
    t, d, T = M.load_weights(path)
    assert (d, T) == (net.d, net.T), "weight file of another architecture"
    with torch.no_grad():
        for k, p in net.state_dict().items():
            p.copy_(torch.from_numpy(t[k]).to(p.device, p.dtype))


def weights_of(net):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}


def load_ds(paths, dev, T):
    """{cell: dict of tensors}. The T = 1 input is the first 24 columns of the T = 2 input."""
    out = {}
    for p in paths:
        z = np.load(p)
        cell = os.path.basename(p)[:-4]
        X = torch.from_numpy(z["X"])[..., :M.in_dim(T)].to(dev, torch.float32)
        out[cell] = {"X": X, "covn": torch.from_numpy(z["covn"]).to(dev, torch.float32), "frac": torch.from_numpy(z["frac"]).to(dev, torch.float32),
                     "hand": torch.from_numpy(z["hand"]).to(dev, torch.float32), "y": torch.from_numpy(z["y"]).to(dev, torch.float32),
                     "t": torch.from_numpy(z["t"]).to(dev, torch.float32)}
    return out


def cat(parts):
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def auc(score, y):
    """Area under the ROC curve by the rank formula, ties averaged. score, y: 1-d numpy."""
    y = y > 0.5
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    i = 0
    n = len(s)
    r = np.arange(1, n + 1, dtype=np.float64)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = r[i:j + 1].mean()
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def scores_of(net, d, bs=2048):
    out = []
    with torch.no_grad():
        for i in range(0, len(d["y"]), bs):
            out.append(net(d["X"][i:i + bs], d["covn"][i:i + bs], d["frac"][i:i + bs]))
    return torch.cat(out).cpu().numpy().astype(np.float64)


def train_net(tr, d, T, epochs, seed, dev, val=None, log=None):
    """Train a fresh net on `tr` for `epochs`; after every epoch call log(epoch, net) when given. Returns the net."""
    torch.manual_seed(seed)
    net = Net(d, T).to(dev, torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    y = tr["y"]
    pos, neg = float(y.sum()), float((1 - y).sum())
    pw = torch.tensor((neg / max(pos, 1.0)) ** 0.5, device=dev, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen).to(dev)
        for i in range(0, n, BATCH):
            ix = perm[i:i + BATCH]
            lg = net(tr["X"][ix], tr["covn"][ix], tr["frac"][ix])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, y[ix], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if log is not None:
            log(ep, net)
    return net


def logistic(tr, va, dev, steps=300):
    """Logistic regression on the five hand-made features (standardised on the training part); returns the validation scores."""
    h = tr["hand"]
    mu, sd = h.mean(0), h.std(0).clamp(min=1e-6)
    w = torch.zeros(h.shape[1], device=dev, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=steps, line_search_fn="strong_wolfe")
    x = (h - mu) / sd
    y = tr["y"]
    pw = torch.tensor((float((1 - y).sum()) / max(float(y.sum()), 1.0)) ** 0.5, device=dev, dtype=torch.float32)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits((x * w).sum(1) + b, y, pos_weight=pw) + 1e-4 * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return (((va["hand"] - mu) / sd) * w).sum(1).cpu().numpy().astype(np.float64)


def tail_auc(score, d):
    t = d["t"].cpu().numpy()
    y = d["y"].cpu().numpy()
    m = t >= TAIL_S
    return auc(score[m], y[m]), auc(score, y)


def cmd_cv(a):
    dev = torch.device(a.device)
    grid = [tuple(int(v) for v in g.split(":")) for g in a.grid.split(",")]
    t0 = time.perf_counter()
    cells = None
    result = {"epochs": a.epochs, "seed": a.seed, "tail_s": TAIL_S, "grid": [], "folds": None, "reference": {}}
    ds1 = load_ds(a.data, dev, 2)
    cells = sorted(ds1)
    result["folds"] = cells
    ref = {"cover": {}, "logistic": {}}
    for c in cells:
        va = ds1[c]
        tr = cat([ds1[o] for o in cells if o != c])
        ref["cover"][c] = tail_auc(va["covn"].cpu().numpy().astype(np.float64), va)
        ref["logistic"][c] = tail_auc(logistic(tr, va, dev), va)
        print("fold %-14s cover tail %.4f all %.4f | hand logistic tail %.4f all %.4f" % (c, *ref["cover"][c], *ref["logistic"][c]), flush=True)
    result["reference"] = ref
    for (d, T) in grid:
        dsT = ds1 if T == 2 else load_ds(a.data, dev, 1)
        table = {c: [] for c in cells}
        for c in cells:
            va = dsT[c]
            tr = cat([dsT[o] for o in cells if o != c])

            def log(ep, net, c=c, va=va):
                table[c].append(tail_auc(scores_of(net, va), va))
            train_net(tr, d, T, a.epochs, a.seed, dev, log=log)
            print("grid d %d T %d fold %-14s tail AUC by epoch (last %.4f, best %.4f) %.0fs" % (
                d, T, c, table[c][-1][0], max(v[0] for v in table[c]), time.perf_counter() - t0), flush=True)
        result["grid"].append({"d": d, "T": T, "tail": {c: [v[0] for v in table[c]] for c in cells}, "all": {c: [v[1] for v in table[c]] for c in cells}})
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True)
    print("wrote %s %.0fs" % (a.out, time.perf_counter() - t0), flush=True)
    return 0


def cmd_final(a):
    dev = torch.device(a.device)
    ds = load_ds(a.data, dev, a.T)
    tr = cat([ds[c] for c in sorted(ds)])
    t0 = time.perf_counter()
    net = train_net(tr, a.d, a.T, a.epochs, a.seed, dev)
    mid = M.save_weights(a.out, weights_of(net), a.d, a.T)
    sc = scores_of(net, tr)
    y = tr["y"].cpu().numpy()
    print("wrote %s %s samples %d epochs %d train AUC %.4f %.1fs" % (a.out, mid, len(y), a.epochs, auc(sc, y), time.perf_counter() - t0), flush=True)
    if a.log:
        with open(a.log, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"model": mid, "d": a.d, "T": a.T, "epochs": a.epochs, "seed": a.seed, "samples": int(len(y)), "positives": int(y.sum()),
                       "train_auc": auc(sc, y), "cells": sorted(ds)}, f, sort_keys=True)
    return 0


def cmd_selftest(a):
    """torch against numpy: the node embeddings of Xagg, and the logits of the neighbourhoods `idx` (rows of Xagg) with covn and frac, in
    float64 on the CPU and float32 on the GPU, written for the numpy side to compare (tests/test_ls_torch.py)."""
    z = np.load(a.inp)
    t, d, T = M.load_weights(a.weights)
    out = {}
    for tag, dev, dtype in (("64", "cpu", torch.float64), ("32", "cuda" if torch.cuda.is_available() else "cpu", torch.float32)):
        dv = torch.device(dev)
        net = Net(d, T).to(dv, dtype)
        load_into(net, a.weights)
        with torch.no_grad():
            Xa = torch.from_numpy(z["Xagg"]).to(dv, dtype)
            emb = torch.relu(net.node2(torch.relu(net.node1(Xa))))
            idx = torch.from_numpy(z["idx"]).to(dv)
            lg = net(Xa[idx], torch.from_numpy(z["covn"]).to(dv, dtype), torch.from_numpy(z["frac"]).to(dv, dtype))
        out["emb" + tag], out["logit" + tag] = emb.cpu().numpy(), lg.cpu().numpy()
    np.savez(a.out, **out)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cv")
    c.add_argument("--data", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--grid", default="16:1,16:2,32:1,32:2")
    c.add_argument("--epochs", type=int, default=30)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    f = sub.add_parser("final")
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--d", type=int, required=True)
    f.add_argument("--T", type=int, required=True)
    f.add_argument("--epochs", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--log")
    f.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    s = sub.add_parser("selftest")
    s.add_argument("--inp", required=True)
    s.add_argument("--weights", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd != "selftest":
        for p in (a.out,):
            if os.path.exists(p):
                sys.exit("exists: %s" % p)
    return {"cv": cmd_cv, "final": cmd_final, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
