"""The trainer of the assignment agent (docs/orders/m2-agent-order.md): torch, GPU float32 (docs/rl-order.md 14.5).

  python rl/as_learn.py train --graphs DIR --samples S.npz [S.npz ...] --out W.json [--init W.json] [--arm E|EB]
                              [--value-target z|q|mix] [--sharpen 1.0] [--epochs N] [--lr 1e-3] [--seed 0] [--device cuda] [--log L.json]
  python rl/as_learn.py selftest --inp I.npz --weights W.json --out O.npz

This process never runs a numpy matrix product: on this machine the pip build of torch and numpy's BLAS in one process abort
with OMP Error 15 (docs/rl-order.md 14.5). It reads graph files (rl/as_gen.py prep) and sample files (rl/as_gen.py teach),
writes a weight file (rl/as_env.py canonical JSON). The claim stands on the weight file, not on this run being repeatable.

Loss of a sample (one decision of the teacher's search):
  policy   cross entropy over the teacher's K actions (legacy) or all alive candidates (--policy-support alive).
           The latter gives unvisited candidates zero target mass; this is an experimental assumption, not an oracle label.
  value    squared error between the value head and the target: z = the routed fraction the game ended with, q = the search value
           of the root at that decision (the mean leaf value of its simulations), mix = their mean
  aux      (arm EB only, allowed by docs/rl-order.md 14.2) binary cross entropy of the best known assignment's membership
           of every candidate of the cell"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import as_env as E  # noqa: E402  (numpy and scipy first, then torch)
import torch  # noqa: E402

W, L = E.WIDTH, E.LAYERS
W_VALUE, W_AUX = 0.5, 0.3


class Net(torch.nn.Module):
    """The network of rl/as_env.py NetNP, with the same tensor names."""

    def __init__(self):
        super().__init__()
        self.inp = torch.nn.Linear(E.F_STATIC, W)
        self.ws = torch.nn.ModuleList([torch.nn.Linear(W, W) for _ in range(L)])
        self.wn = torch.nn.ModuleList([torch.nn.Linear(W, W, bias=False) for _ in range(L)])
        self.wg = torch.nn.ModuleList([torch.nn.Linear(W, W, bias=False) for _ in range(L)])
        self.pol1 = torch.nn.Linear(W + E.F_DYN + E.F_GLOB, W)
        self.pol2 = torch.nn.Linear(W, 1)
        self.val1 = torch.nn.Linear(W + E.F_GLOB, W)
        self.val2 = torch.nn.Linear(W, 1)
        self.aux = torch.nn.Linear(W, 1)

    def embed(self, gr):
        h = torch.relu(self.inp(gr["X"]))
        for i in range(L):
            nb = torch.sparse.mm(gr["A"], h)
            gm = torch.zeros(gr["nr"], W, dtype=h.dtype, device=h.device).index_add_(0, gr["runk"], h) / gr["cnt"][:, None]
            h = h + torch.relu(self.ws[i](h) + self.wn[i](nb) + self.wg[i](gm)[gr["runk"]])
        return h

    def policy(self, h, acts, dyn, glob):
        """acts (S,K) candidate indices (-1 padded), dyn (S,K,F_DYN), glob (S,F_GLOB) -> logits (S,K), padded ones -inf."""
        pad = acts < 0
        hk = h[acts.clamp(min=0)]
        x = torch.cat([hk, dyn, glob[:, None, :].expand(-1, acts.shape[1], -1)], -1)
        lg = self.pol2(torch.relu(self.pol1(x)))[..., 0]
        return lg.masked_fill(pad, float("-inf"))

    def value(self, h, alive, glob):
        """alive (S,N) float mask -> value (S,) in (0, 1)."""
        hm = (alive @ h) / alive.sum(1, keepdim=True).clamp(min=1.0)
        return torch.sigmoid(self.val2(torch.relu(self.val1(torch.cat([hm, glob], -1))))[:, 0])


def load_graph(path, dev, dtype):
    z = np.load(path)
    n = z["X"].shape[0]
    indptr = torch.from_numpy(z["indptr"]).to(dev)
    deg = indptr[1:] - indptr[:-1]
    val = (1.0 / deg.clamp(min=1).to(dtype)).repeat_interleave(deg)
    indices = torch.from_numpy(z["indices"]).to(dev)
    return {"X": torch.from_numpy(z["X"]).to(dev, dtype), "A": torch.sparse_csr_tensor(indptr, indices, val, size=(n, n)),
            "raw_A": torch.sparse_csr_tensor(indptr, indices, torch.ones_like(val), size=(n, n)),
            "runk": torch.from_numpy(z["runk"]).to(dev), "nr": int(z["runk"].max()) + 1,
            "cnt": torch.bincount(torch.from_numpy(z["runk"]).to(dev)).to(dtype), "n": n,
            "y": torch.from_numpy(z["y"]).to(dev, dtype) if "y" in z.files else None}


def full_dynamic(gr, alive):
    """Game.dyn for every alive candidate, using torch only (no numpy BLAS in the trainer).

    Dead positions are zero. Stable degree rank uses candidate index as the tie break, just as Game.dyn.
    Reconstruct in float64 before the float32 training cast, matching the saved teacher features.
    """
    a = alive.to(torch.float64)
    mask = alive.bool()
    adj = gr["raw_A"].to(torch.float64)
    deg0 = (adj.crow_indices()[1:] - adj.crow_indices()[:-1]).to(torch.float64)
    md = deg0.mean().clamp(min=1.)
    ad = torch.sparse.mm(adj, a.T.contiguous()).T
    counts = torch.zeros(len(a), gr["nr"], device=a.device, dtype=a.dtype)
    counts.scatter_add_(1, gr["runk"][None].expand(len(a), -1), a)
    ranked = ad.masked_fill(~mask, float("inf"))
    order = torch.argsort(ranked, dim=1, stable=True)
    rank = torch.empty_like(ad)
    rank.scatter_(1, order, torch.arange(gr["n"], device=a.device, dtype=a.dtype)[None].expand_as(ad))
    rank /= (a.sum(1, keepdim=True) - 1).clamp(min=1.)
    minimum = ranked.min(1, keepdim=True).values
    dyn = torch.stack([ad / md, ad / (deg0 + 1), (counts[:, gr["runk"]] - 1) / 10,
                       (ad - minimum) / md, rank], -1)
    return dyn.masked_fill(~mask[:, :, None], 0).to(alive.dtype)


def alive_cross_entropy(logits, alive, acts, probs):
    """Full alive denominator, sparse teacher numerator; padding never contributes 0 * -inf."""
    lp = torch.log_softmax(logits.masked_fill(~alive.bool(), float("-inf")), dim=1)
    target_lp = lp.gather(1, acts.clamp(min=0)).masked_fill(acts < 0, 0.)
    return -(probs * target_lp).sum(1).mean()


def load_samples(paths, graphs, dev, dtype, sharpen=1.0):
    """cell -> dict of tensors: the samples of every file for that cell, concatenated. The visit fractions are raised to the power
    `sharpen` and renormalised (1 = as the teacher's search left them)."""
    acc = {}
    for p in paths:
        z = np.load(p)
        cell = str(z["cell"])
        n = graphs[cell]["n"]
        d = acc.setdefault(cell, {"alive": [], "acts": [], "probs": [], "dyn": [], "glob": [], "z": [], "q": []})
        d["alive"].append(np.unpackbits(z["alive"], axis=1)[:, :n])
        for k in ("acts", "probs", "dyn", "glob", "z", "q"):
            d[k].append(z[k])
    out = {}
    for cell, d in acc.items():
        cat = {k: np.concatenate(v, 0) for k, v in d.items()}
        if sharpen != 1.0:
            cat["probs"] = cat["probs"] ** sharpen
            cat["probs"] /= cat["probs"].sum(1, keepdims=True)
        out[cell] = {"alive": torch.from_numpy(cat["alive"]).to(dev, dtype), "acts": torch.from_numpy(cat["acts"]).to(dev),
                     "probs": torch.from_numpy(cat["probs"]).to(dev, dtype), "dyn": torch.from_numpy(cat["dyn"]).to(dev, dtype),
                     "glob": torch.from_numpy(cat["glob"]).to(dev, dtype), "z": torch.from_numpy(cat["z"]).to(dev, dtype),
                     "q": torch.from_numpy(cat["q"]).to(dev, dtype)}
    return out


def load_into(net, path):
    w = E.load_weights(path)
    with torch.no_grad():
        for k, p in net.state_dict().items():
            p.copy_(torch.from_numpy(w[k]).to(p.device, p.dtype))


def weights_of(net):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}


def cmd_train(a):
    dev = torch.device(a.device)
    dtype = torch.float32
    torch.manual_seed(a.seed)
    graphs = {}
    for f in sorted(os.listdir(a.graphs)):
        if f.endswith(".npz"):
            graphs[f[:-4]] = load_graph(os.path.join(a.graphs, f), dev, dtype)
    data = load_samples(a.samples, graphs, dev, dtype, a.sharpen)
    if a.policy_support == "alive":
        for c, d in data.items():
            d["full_dyn"] = full_dynamic(graphs[c], d["alive"])
            valid = d["acts"] >= 0
            rows = torch.arange(len(valid), device=dev)[:, None].expand_as(valid)
            assert d["alive"][rows[valid], d["acts"][valid]].bool().all(), "teacher action is dead"
            assert torch.allclose(d["full_dyn"][rows[valid], d["acts"][valid]], d["dyn"][valid], rtol=0, atol=1e-6), "teacher dynamic features differ"
            assert (d["probs"][~valid] == 0).all() and torch.allclose(d["probs"].sum(1), torch.ones(len(valid), device=dev)), "invalid target"
    net = Net().to(dev, dtype)
    if a.init:
        load_into(net, a.init)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    cells = sorted(data)
    gen = torch.Generator().manual_seed(a.seed)
    log = []
    t0 = time.perf_counter()
    for ep in range(a.epochs):
        tot = np.zeros(3)
        for k in torch.randperm(len(cells), generator=gen).tolist():
            c = cells[k]
            gr, d = graphs[c], data[c]
            h = net.embed(gr)
            if a.policy_support == "alive":
                acts = torch.arange(gr["n"], device=dev)[None].expand(len(d["z"]), -1)
                lg = net.policy(h, acts, d["full_dyn"], d["glob"])
                pol = alive_cross_entropy(lg, d["alive"], d["acts"], d["probs"])
            else:
                lg = net.policy(h, d["acts"], d["dyn"], d["glob"])
                lp = torch.log_softmax(lg, -1).masked_fill(d["acts"] < 0, 0.0)
                pol = -(d["probs"] * lp).sum(1).mean()
            target = {"z": d["z"], "q": d["q"], "mix": 0.5 * (d["z"] + d["q"])}[a.value_target]
            val = ((net.value(h, d["alive"], d["glob"]) - target) ** 2).mean()
            loss = pol + W_VALUE * val
            aux = torch.zeros((), device=dev, dtype=dtype)
            if a.arm == "EB":
                y = gr["y"]
                pw = ((1 - y).sum() / y.sum().clamp(min=1)).clamp(max=8.0)
                aux = torch.nn.functional.binary_cross_entropy_with_logits(net.aux(h)[:, 0], y, pos_weight=pw)
                loss = loss + W_AUX * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += [float(pol.detach()), float(val.detach()), float(aux.detach())]
        tot /= len(cells)
        log.append({"epoch": ep, "policy": tot[0], "value": tot[1], "aux": tot[2]})
        if ep % 10 == 0 or ep == a.epochs - 1:
            print("ep %3d policy %.4f value %.5f aux %.4f" % (ep, *tot), flush=True)
    mid = E.save_weights(a.out, weights_of(net))
    print("wrote %s %s cells %d samples %d %.1fs" % (a.out, mid, len(cells), sum(len(d["z"]) for d in data.values()), time.perf_counter() - t0), flush=True)
    if a.log:
        with open(a.log, "w", encoding="utf-8") as f:
            json.dump({"model": mid, "arm": a.arm, "value_target": a.value_target, "policy_support": a.policy_support, "device": a.device, "torch": torch.__version__, "sharpen": a.sharpen, "samples": sum(len(d["z"]) for d in data.values()), "epochs": a.epochs, "lr": a.lr, "seed": a.seed, "init": a.init, "log": log}, f)


def cmd_selftest(a):
    """torch against numpy: the embedding, the policy logits of `idx` and the value of the state in which `idx` is alive, in float64 on the CPU
    and float32 on the GPU, written for the numpy side to compare (tests/test_as_env.py)."""
    z = np.load(a.inp)
    out = {}
    for tag, dev, dtype in (("64", "cpu", torch.float64), ("32", "cuda" if torch.cuda.is_available() else "cpu", torch.float32)):
        d = torch.device(dev)
        tmp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "selftest_graph.npz")
        np.savez(tmp, **{k: z[k] for k in ("X", "indptr", "indices", "runk")})
        gr = load_graph(tmp, d, dtype)
        net = Net().to(d, dtype)
        load_into(net, a.weights)
        with torch.no_grad():
            h = net.embed(gr)
            idx = torch.from_numpy(z["idx"]).to(d)
            dyn = torch.from_numpy(z["dyn"]).to(d, dtype)[None]
            glob = torch.from_numpy(z["glob"]).to(d, dtype)[None]
            lg = net.policy(h, idx[None], dyn, glob)[0]
            alive = torch.zeros(1, gr["n"], device=d, dtype=dtype)
            alive[0, idx] = 1.0                                                    # the value head averages the alive candidates only
            v = net.value(h, alive, glob)[0]
        out["h" + tag], out["logit" + tag], out["value" + tag] = h.cpu().numpy(), lg.cpu().numpy(), np.array([float(v)])
    np.savez(a.out, **out)


def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--graphs", required=True)
    t.add_argument("--samples", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init")
    t.add_argument("--arm", choices=("E", "EB"), default="E")
    t.add_argument("--value-target", choices=("z", "q", "mix"), default="q", dest="value_target")
    t.add_argument("--sharpen", type=float, default=1.0)
    t.add_argument("--policy-support", choices=("k", "alive"), default="k")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--log")
    s = sub.add_parser("selftest")
    s.add_argument("--inp", required=True)
    s.add_argument("--weights", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"train": cmd_train, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main(sys.argv[1:])
