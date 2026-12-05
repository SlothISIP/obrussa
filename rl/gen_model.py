"""RJ dynamic run-graph network; NumPy inference and conda-forge Torch training."""
import argparse
import json
from pathlib import Path
import os
import time

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

FORMAT = "generation-gnn-1"
WIDTH = 32


def mean_runs(x, runs, n):
    out = np.zeros((n, x.shape[1]), np.float32)
    np.add.at(out, runs, x)
    return out / np.maximum(1, np.bincount(runs, minlength=n))[:, None]


class Model:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data["format"] != FORMAT:
            raise ValueError("not a generation model")
        self.meta = data["meta"]
        self.w = {k: np.asarray(v, np.float32) for k, v in data["weights"].items()}

    def layer(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def predict(self, obs):
        x, run, adj = obs["x"], obs["run"], obs["adj"]
        sh = np.maximum(0, self.layer(x, "slot"))
        h = mean_runs(sh, run, len(adj)).astype(np.float32)
        for i in range(2):
            h = np.maximum(0, self.layer(np.concatenate((h, adj @ h), 1), "msg" + str(i)))
        z = np.maximum(0, self.layer(np.concatenate((sh, h[run]), 1), "head"))
        q = self.layer(z, "q")[:, 0]
        v = float(self.layer(h.mean(0), "v")[0])
        return q, v


def torch_model(features):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.slot = nn.Linear(features, WIDTH)
            self.msg0 = nn.Linear(2 * WIDTH, WIDTH)
            self.msg1 = nn.Linear(2 * WIDTH, WIDTH)
            self.head = nn.Linear(2 * WIDTH, WIDTH)
            self.q = nn.Linear(WIDTH, 1)
            self.v = nn.Linear(WIDTH, 1)

        def forward(self, x, run, adj):
            sh = self.slot(x).relu()
            h = torch.zeros((len(adj), WIDTH), dtype=x.dtype)
            h.index_add_(0, run, sh)
            h = h / torch.bincount(run, minlength=len(adj)).clamp(min=1)[:, None]
            for layer in (self.msg0, self.msg1):
                h = layer(torch.cat((h, adj @ h), 1)).relu()
            z = self.head(torch.cat((sh, h[run]), 1)).relu()
            return self.q(z)[:, 0], self.v(h.mean(0))[0]
    return Net()


def train(samples, out, init=None, epochs=24, kind="ei", seed=1, anchor_weight=.05):
    import torch
    torch.set_num_threads(1)
    # seed=1 is the original RJ/RK schedule bit for bit (RM checks this).
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    data = []
    for path in samples:
        with np.load(path, allow_pickle=False) as z:
            row = {k: torch.from_numpy(z[k].copy()) for k in z.files}
        data.append(row)
    model = torch_model(data[0]["x"].shape[1])
    anchor = None
    if init:
        raw = json.loads(Path(init).read_text(encoding="utf-8"))
        model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in raw["weights"].items()})
        anchor = torch_model(data[0]["x"].shape[1])
        anchor.load_state_dict(model.state_dict())
        anchor.eval()
    if anchor is not None:
        with torch.no_grad():
            for row in data:
                aq, _ = anchor(row["x"].float(), row["run"].long(), row["adj"].float())
                alive = (row["x"][:, 3:6].sum(1) > 0) & (row["x"][:, 18] == 0)
                row["alive"] = alive
                row["anchor_prob"] = torch.softmax(aq[alive], 0)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    log = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        sums = [0., 0.]
        for i in torch.randperm(len(data), generator=torch.Generator().manual_seed(1000 * seed + ep)).tolist():
            row = data[i]
            q, v = model(row["x"].float(), row["run"].long(), row["adj"].float())
            ids, target = row["ids"].long(), row["target"].float()
            if kind == "bc":
                policy = (q[ids] - target).square().mean()
            elif kind == "uniform":
                # RM control: the same proposals and anchor with NO return information.
                policy = -torch.log_softmax(q[ids], dim=0).mean()
                ap = row["anchor_prob"]
                policy = policy + anchor_weight * (ap * (ap.clamp(min=1e-30).log()
                                                         - torch.log_softmax(q[row["alive"]], 0))).sum()
            else:
                # Only measured actions receive a target. Unvisited actions are NOT negatives.
                prob = torch.softmax(target / .5, dim=0)
                policy = -(prob * torch.log_softmax(q[ids], dim=0)).sum()
                predicted = q[ids]
                if kind == "adv":
                    # A paired RK experiment learns differences from the same
                    # incumbent. Common future gain must not move every logit.
                    predicted = predicted - q[row["incumbent"].long()]
                policy = policy + .05 * (predicted - target).square().mean()
                if kind == "adv" and float(target.max() - target.min()) <= 1e-6:
                    # Equal measured returns supply no policy-improvement signal.
                    # Do not teach an arbitrary uniform distribution over the six.
                    policy = 0. * policy
                # Trust-region regularization to the previous full-support policy,
                # not invented failure labels for unmeasured actions.
                ap = row["anchor_prob"]
                policy = policy + anchor_weight * (ap * (ap.clamp(min=1e-30).log()
                                                         - torch.log_softmax(q[row["alive"]], 0))).sum()
            value = (v - row["return"].float()).square()
            loss = policy + .05 * value
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            sums[0] += float(policy.detach())
            sums[1] += float(value.detach())
        log.append(dict(epoch=ep + 1, policy=sums[0] / len(data), value=sums[1] / len(data)))
        print(json.dumps(log[-1]), flush=True)
    result = {"format": FORMAT, "meta": {"samples": len(data), "epochs": epochs, "kind": kind,
              "init": str(init), "torch": torch.__version__, "device": "cpu", "seed": seed, "anchor_weight": anchor_weight,
              "wall_s": time.perf_counter() - t0, "log": log},
              "weights": {k: v.detach().numpy().tolist() for k, v in model.state_dict().items()}}
    with open(out, "x", encoding="utf-8") as f:
        json.dump(result, f)
    numpy_model = Model(out)
    row = data[0]
    oq, ov = numpy_model.predict({k: row[k].numpy() for k in ("x", "run", "adj")})
    with torch.no_grad():
        tq, tv = model(row["x"].float(), row["run"].long(), row["adj"].float())
    if not np.allclose(oq, tq.numpy(), rtol=2e-5, atol=2e-5) or abs(ov - float(tv)) > 2e-5:
        raise RuntimeError("NumPy/Torch predictions differ")
    return result["meta"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--kind", choices=("ei", "bc", "adv", "uniform"), default="ei")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--anchor", type=float, default=.05)
    a = p.parse_args()
    train(a.samples, a.out, a.init, a.epochs, a.kind, a.seed, a.anchor)
