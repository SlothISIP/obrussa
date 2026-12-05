"""The trainer of the M-3c scorers (docs/orders/m3c-learning-order.md sections 4.4 and 4.5): torch, GPU float32 (docs/rl-order.md 14.5).

  python rl/ls2_train.py cv --data G1.npz ... G12.npz --out CV.json --dir CVDIR [--configs L16c0,L16c1,L32c0,L32c1,H] [--epochs 40] [--seed 20261021]
  python rl/ls2_train.py final --data G1.npz ... --config L32c1 --epochs E --out W.json [--log LOG.json] [--seed 20261021]
  python rl/ls2_train.py selftest --inp I.npz --weights W.json --out O.npz

This process never runs a numpy matrix product: on this machine the pip build of torch and numpy's BLAS in one process abort with OMP Error 15
(docs/rl-order.md 14.5). It reads the group files of scripts/m3c_groups.py (rl/ls2_eval.py) and writes weight files in the canonical JSON of
rl/ls2_model.py. The claim stands on the weight file, not on this run being repeatable (GPU index backward is not deterministic).

Configs: `L<d>c<cp>` the GNN L2 with the group loss, `B<d>c<cp>` the same network with the pointwise loss (the comparison of section 4.5), `H`
the linear scorer H2. Loss (group): for a group of G neighbourhoods of one state, with P the neighbourhoods whose exact gain is > 0 and the
excluded (gain < 0) left out, `-log sum_{i in P} softmax(score)_i`; a group without a positive is skipped. Pointwise loss: binary cross
entropy with the positive weight sqrt(negatives / positives) of the training part. Adam, learning rate 1e-3, weight decay 1e-4, batches of 8
states of one cell. `cv` holds out the cells {j, j + n/2} (n files: 12 give the six folds of the order), trains every config on the rest, and
after every epoch writes the proxy gain PG (rl/ls2_eval.py) of the held-out cells and keeps the weights of every epoch in
CVDIR/<config>.f<j>.npz. Nothing is chosen here: scripts/m3c_run.py select applies the pre-registered rule."""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import ls2_eval as EV  # noqa: E402
import ls2_model as M2  # noqa: E402  (numpy and scipy first, then torch)
import torch  # noqa: E402

LR, WD = 1e-3, 1e-4
BATCH = 8
EPOCHS = 40
SEED = 20261021
NEG = -1e30
_CFG = re.compile(r"^(?:([LB])(\d+)c([01])|(H))$")


def parse_config(text):
    """(kind, d, cp) with kind in L, B, H; d and cp are None for H."""
    m = _CFG.match(text)
    if not m:
        raise ValueError("config %r" % (text,))
    if m.group(4):
        return "H", None, None
    return m.group(1), int(m.group(2)), int(m.group(3))


class Net(torch.nn.Module):
    """The network of rl/ls2_model.py L2Model, with the same tensor names."""

    def __init__(self, d, cp):
        super().__init__()
        self.d, self.cp = d, cp
        self.node1 = torch.nn.Linear(M2.IN_DIM, d)
        self.node2 = torch.nn.Linear(d, d)
        self.head1 = torch.nn.Linear(d + 2 + M2.N_PROF, M2.HIDDEN)
        self.head2 = torch.nn.Linear(M2.HIDDEN, 1)

    def forward(self, X, idx, hand):
        """X (B, n, 24), idx (B, G, k) run indices, hand (B, G, 9) -> logits (B, G)."""
        z = torch.relu(self.node2(torch.relu(self.node1(X))))
        B, G, k = idx.shape
        zb = z[torch.arange(B, device=idx.device)[:, None, None], idx].mean(2)
        u = torch.cat([zb, (hand[..., 0] / 10.0)[..., None], (hand[..., 4] / k)[..., None], hand[..., 5:9] / 10.0 * float(self.cp)], dim=-1)
        return self.head2(torch.relu(self.head1(u)))[..., 0]


class Lin(torch.nn.Module):
    """H2: ((hand - mean) / std) . w with the mean and standard deviation of the training part."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.w = torch.nn.Parameter(torch.zeros(M2.N_HAND, dtype=mean.dtype, device=mean.device))

    def forward(self, X, idx, hand):
        return ((hand - self.mean) / self.std) @ self.w


def weights_of(net):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}


def load_into(net, path, kind):
    if kind == "H":
        t = M2.load_h2_weights(path)
    else:
        t, d, cp = M2.load_l2_weights(path)
        assert (d, cp) == (net.d, net.cp), "weight file of another architecture"
    with torch.no_grad():
        for k, p in net.state_dict().items():
            p.copy_(torch.from_numpy(t[k]).to(p.device, p.dtype))


# ---------------------------------------------------------------------------------------------------------------------------- data
def load_cells(paths, dev):
    """[(name, dict of tensors)] in the order of `paths`."""
    out = []
    for p in paths:
        data, meta = EV.load(p)
        gain = torch.from_numpy(data["gain"].astype(np.float32)).to(dev)
        out.append(("%s.%s" % (os.path.basename(meta["root"]), meta["cell"]),
                    {"X": torch.from_numpy(data["Xagg"]).to(dev, torch.float32), "idx": torch.from_numpy(data["idx"].astype(np.int64)).to(dev),
                     "hand": torch.from_numpy(data["hand"]).to(dev, torch.float32), "gain": gain, "valid": gain >= 0,
                     "w": torch.from_numpy(data["w"]).to(dev, torch.float32)}))
    return out


def hand_stats(cells):
    """Mean and standard deviation of the hand features over the valid neighbourhoods of the training cells."""
    rows = torch.cat([c["hand"][c["valid"]] for _, c in cells])
    return rows.mean(0), rows.std(0).clamp(min=1e-6)


# ---------------------------------------------------------------------------------------------------------------------------- losses
def group_loss(lg, gain):
    """The multi-positive softmax loss over the groups (rows) of lg (B, G); gain < 0 is excluded; rows without a positive are skipped."""
    valid, pos = gain >= 0, gain > 0
    all_lse = torch.logsumexp(lg.masked_fill(~valid, NEG), dim=1)
    pos_lse = torch.logsumexp(lg.masked_fill(~pos, NEG), dim=1)
    has = pos.any(1)
    if not bool(has.any()):
        return lg.sum() * 0.0
    return (all_lse - pos_lse)[has].mean()


def point_loss(lg, gain, pw):
    valid = gain >= 0
    return torch.nn.functional.binary_cross_entropy_with_logits(lg[valid], (gain[valid] > 0).to(lg.dtype), pos_weight=pw)


def pos_weight(cells, dev):
    pos = sum(float((c["gain"] > 0).sum()) for _, c in cells)
    neg = sum(float(((c["gain"] == 0)).sum()) for _, c in cells)
    return torch.tensor((neg / max(pos, 1.0)) ** 0.5, device=dev, dtype=torch.float32)


# ---------------------------------------------------------------------------------------------------------------------------- metric
def top1_values(scores, c):
    """(expected gain of the first-ranked neighbourhood per state with ties averaged (S,), whether the state has a valid neighbourhood (S,))."""
    valid, gain = c["valid"], c["gain"]
    s = scores.masked_fill(~valid, -float("inf"))
    best = s.max(1, keepdim=True).values
    sel = (s == best) & valid
    n = sel.sum(1)
    return (gain * sel).sum(1) / n.clamp(min=1), n > 0


def pg_of(scores, c):
    tg, ok = top1_values(scores, c)
    w = c["w"] * ok
    return float((w * tg).sum() / w.sum())


def scores_of(net, c, bs=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(c["gain"]), bs):
            out.append(net(c["X"][i:i + bs], c["idx"][i:i + bs], c["hand"][i:i + bs]))
    return torch.cat(out)


def references(c):
    cover = c["hand"][..., 0]
    oracle = c["gain"].masked_fill(~c["valid"], -1.0).max(1).values
    ok = c["valid"].any(1)
    w = c["w"] * ok
    mean = (c["gain"] * c["valid"]).sum(1) / c["valid"].sum(1).clamp(min=1)
    return {"random": float((w * mean).sum() / w.sum()), "cover": pg_of(cover, c), "oracle": float((w * oracle.clamp(min=0)).sum() / w.sum())}


# ---------------------------------------------------------------------------------------------------------------------------- training
def loss_name(cfg):
    return "point" if parse_config(cfg)[0] == "B" else "group"


def make_net(cfg, tr, dev):
    kind, d, cp = parse_config(cfg)
    if kind == "H":
        mean, std = hand_stats(tr)
        return Lin(mean, std).to(dev, torch.float32)
    return Net(d, cp).to(dev, torch.float32)


def train_net(tr, cfg, epochs, seed, dev, on_epoch=None):
    """Train a fresh net on the cells `tr` for `epochs`; after every epoch call on_epoch(epoch, net). Returns the net."""
    point = loss_name(cfg) == "point"
    torch.manual_seed(seed)
    net = make_net(cfg, tr, dev)
    net.trained_on = [name for name, _ in tr]
    opt = torch.optim.Adam([p for p in net.parameters()], lr=LR, weight_decay=WD)
    pw = pos_weight(tr, dev) if point else None
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        batches = []
        for ci, (_, c) in enumerate(tr):
            perm = torch.randperm(len(c["gain"]), generator=gen)
            batches += [(ci, perm[i:i + BATCH].to(dev)) for i in range(0, len(perm), BATCH)]
        for b in torch.randperm(len(batches), generator=gen).tolist():
            ci, ix = batches[b]
            c = tr[ci][1]
            lg = net(c["X"][ix], c["idx"][ix], c["hand"][ix])
            loss = point_loss(lg, c["gain"][ix], pw) if point else group_loss(lg, c["gain"][ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if on_epoch is not None:
            on_epoch(ep, net)
    return net


def fold_cells(n, j):
    half = n // 2
    return [j, j + half]


def cmd_cv(a):
    dev = torch.device(a.device)
    cfgs = a.configs.split(",")
    for c in cfgs:
        parse_config(c)
    cells = load_cells(a.data, dev)
    n = len(cells)
    if n % 2 or n < 4:
        sys.exit("an even number of cell files, at least four")
    folds = [fold_cells(n, j) for j in range(n // 2)]
    os.makedirs(a.dir, exist_ok=True)
    t0 = time.perf_counter()
    result = {"epochs": a.epochs, "seed": a.seed, "cells": [name for name, _ in cells], "folds": folds, "lr": LR, "wd": WD, "batch": BATCH,
              "reference": {name: references(c) for name, c in cells}, "configs": {}}
    for name, r in result["reference"].items():
        print("%-26s PG random %.4f cover %.4f oracle %.4f" % (name, r["random"], r["cover"], r["oracle"]), flush=True)
    for cfg in cfgs:
        pg = {name: [] for name, _ in cells}
        trained_on = []
        for j, held in enumerate(folds):
            tr = [cells[i] for i in range(n) if i not in held]
            snaps = []

            def on_epoch(ep, net, held=held):
                for i in held:
                    pg[cells[i][0]].append(pg_of(scores_of(net, cells[i][1]), cells[i][1]))
                snaps.append(weights_of(net))
            trained_on.append(train_net(tr, cfg, a.epochs, a.seed, dev, on_epoch=on_epoch).trained_on)
            path = os.path.join(a.dir, "%s.f%d.npz" % (cfg, j))
            if os.path.exists(path):
                sys.exit("exists: %s" % path)
            np.savez(path, **{k: np.stack([s[k] for s in snaps]) for k in snaps[0]})
            last = [pg[cells[i][0]][-1] for i in held]
            best = [max(pg[cells[i][0]]) for i in held]
            print("config %-5s fold %d held out %s: PG last %s best %s  %.0fs" % (
                cfg, j, [cells[i][0] for i in held], ["%.4f" % v for v in last], ["%.4f" % v for v in best], time.perf_counter() - t0), flush=True)
        result["configs"][cfg] = {"pg": pg, "loss": loss_name(cfg), "trained_on": trained_on}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True)
    print("wrote %s %.0fs" % (a.out, time.perf_counter() - t0), flush=True)
    return 0


def cmd_final(a):
    dev = torch.device(a.device)
    kind, d, cp = parse_config(a.config)
    cells = load_cells(a.data, dev)
    t0 = time.perf_counter()
    net = train_net(cells, a.config, a.epochs, a.seed, dev)
    w = weights_of(net)
    mid = M2.save_h2(a.out, w) if kind == "H" else M2.save_l2(a.out, w, d, cp)
    pgs = {name: pg_of(scores_of(net, c), c) for name, c in cells}
    print("wrote %s %s config %s epochs %d train PG mean %.4f (cover %.4f) %.1fs" % (
        a.out, mid, a.config, a.epochs, sum(pgs.values()) / len(pgs), sum(references(c)["cover"] for _, c in cells) / len(cells), time.perf_counter() - t0),
        flush=True)
    if a.log:
        with open(a.log, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"model": mid, "config": a.config, "loss": loss_name(a.config), "epochs": a.epochs, "seed": a.seed, "cells": [n for n, _ in cells],
                       "trained_on": net.trained_on, "train_pg": pgs}, f, sort_keys=True)
    return 0


def cmd_selftest(a):
    """torch against numpy for rl/ls2_model.py and tests/test_ls2_torch.py: the logits of the groups of the input (Xagg (S, n, 24), idx (S, G, k),
    hand (S, G, 9)) in float64 on the CPU and float32 on the GPU; and the losses and the top-1 values of logits and gains given in `lg`, `gain`."""
    z = np.load(a.inp)
    kind = "H" if json.load(open(a.weights, encoding="utf-8"))["format"] == M2.FORMAT_H else "L"
    out = {}
    for tag, dev, dtype in (("64", "cpu", torch.float64), ("32", "cuda" if torch.cuda.is_available() else "cpu", torch.float32)):
        dv = torch.device(dev)
        if kind == "H":
            t = M2.load_h2_weights(a.weights)
            net = Lin(torch.from_numpy(t["mean"]), torch.from_numpy(t["std"])).to(dv, dtype)
        else:
            _, d, cp = M2.load_l2_weights(a.weights)
            net = Net(d, cp).to(dv, dtype)
        load_into(net, a.weights, kind)
        with torch.no_grad():
            X = torch.from_numpy(z["Xagg"]).to(dv, dtype)
            idx = torch.from_numpy(z["idx"].astype(np.int64)).to(dv)
            hand = torch.from_numpy(z["hand"]).to(dv, dtype)
            out["logit" + tag] = net(X, idx, hand).cpu().numpy()
    lg = torch.from_numpy(z["lg"]).to(torch.float64)
    gain = torch.from_numpy(z["gain"].astype(np.float64))
    out["group_loss"] = np.array([float(group_loss(lg, gain))])
    out["point_loss"] = np.array([float(point_loss(lg, gain, torch.tensor(1.5, dtype=torch.float64)))])
    out["pos_weight"] = np.array([float(pos_weight([("x", {"gain": gain})], torch.device("cpu")))])
    c = {"valid": gain >= 0, "gain": gain, "w": torch.from_numpy(z["w"].astype(np.float64))}
    tg, ok = top1_values(lg, c)
    out["top1"], out["top1_ok"], out["pg"] = tg.numpy(), ok.numpy(), np.array([pg_of(lg, c)])
    np.savez(a.out, **out)
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dflt = "cuda" if torch.cuda.is_available() else "cpu"
    c = sub.add_parser("cv")
    c.add_argument("--data", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--dir", required=True)
    c.add_argument("--configs", default="L16c0,L16c1,L32c0,L32c1,H")
    c.add_argument("--epochs", type=int, default=EPOCHS)
    c.add_argument("--seed", type=int, default=SEED)
    c.add_argument("--device", default=dflt)
    f = sub.add_parser("final")
    f.add_argument("--data", nargs="+", required=True)
    f.add_argument("--config", required=True)
    f.add_argument("--epochs", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--seed", type=int, default=SEED)
    f.add_argument("--log")
    f.add_argument("--device", default=dflt)
    s = sub.add_parser("selftest")
    s.add_argument("--inp", required=True)
    s.add_argument("--weights", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd != "selftest" and os.path.exists(a.out):
        sys.exit("exists: %s" % a.out)
    return {"cv": cmd_cv, "final": cmd_final, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
