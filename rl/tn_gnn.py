"""Tray-net GNN: train, reorder Yen (R), MCTS proposals (M). docs/orders/rl-gnn-order.md.

  .deps\\rl\\python.exe rl/tn_gnn.py run ROWS GRAPHS OUTDIR

Train on fit, early-stop on val R, propose M, expert-iteration up to 3 rounds.
Writes the frozen model to rl/data/tn1/gn1/ when the run finishes.
Refuses a non-train split or a test path unless --allow-test (not used here).
OUTDIR must be a new build/rl/r3b2-* directory.
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tn_claim as claim
import tn_poly as poly

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT_VER = 1
WIDTH = 32
LAYERS = 3
LR = 1e-3
WD = 1e-4
EPOCHS = 300
EVERY = 10
PATIENCE = 5
BUDGET = 32
SIMS = 64
C_PUCT = 1.5
SEED = 0
NODE_F, EDGE_F, LEG_F, SEQ_F = 13, 9, 3, 5
POL_IN = WIDTH + WIDTH + EDGE_F + LEG_F + WIDTH
VAL_IN = WIDTH + WIDTH + SEQ_F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def fnv64(data):
    h = 14695981039346656037
    for c in data:
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.node = torch.nn.Linear(NODE_F, WIDTH)
        self.w = torch.nn.ModuleList([torch.nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(LAYERS)])
        self.m1 = torch.nn.ModuleList([torch.nn.Linear(WIDTH + EDGE_F, WIDTH) for _ in range(LAYERS)])
        self.m2 = torch.nn.ModuleList([torch.nn.Linear(WIDTH, WIDTH) for _ in range(LAYERS)])
        self.eemb = torch.nn.Linear(EDGE_F, WIDTH)
        self.pol1 = torch.nn.Linear(POL_IN, WIDTH)
        self.pol2 = torch.nn.Linear(WIDTH, 1)
        self.val1 = torch.nn.Linear(VAL_IN, WIDTH)
        self.val2 = torch.nn.Linear(WIDTH, 1)
        self.seq1 = torch.nn.Linear(VAL_IN, WIDTH)
        self.seq2 = torch.nn.Linear(WIDTH, 1)

    def encode(self, node_x, src, dst, xe):
        h = self.node(node_x)
        for i in range(LAYERS):
            msg = self.m2[i](torch.relu(self.m1[i](torch.cat([h[src], xe], -1))))
            agg = torch.zeros_like(h)
            agg.index_add_(0, dst, msg)
            h = h + torch.relu(self.w[i](h) + agg)
        return h


def featurize(P):
    R = P["R"]
    D = P["D"] if P["D"] > 0.0 else 1.0
    span = P["span"] if P["span"] != 0.0 else 1.0
    pB = P["pB"]
    xs = []
    for n in P["nodes"]:
        if n["kind"] == "island":
            oh = (1.0, 0.0, 0.0)
        elif n["kind"] == "port_a":
            oh = (0.0, 1.0, 0.0)
        else:
            oh = (0.0, 0.0, 1.0)
        lo, hi = poly.xyz(n["lo"]), poly.xyz(n["hi"])
        size = ((hi[0] - lo[0]) / R, (hi[1] - lo[1]) / R, (hi[2] - lo[2]) / R)
        c = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5)
        cd = (c[0] / D, c[1] / D, c[2] / D)
        cb = ((c[0] - pB[0]) / D, (c[1] - pB[1]) / D, (c[2] - pB[2]) / D)
        dist = poly.length(poly.sub(c, pB)) / D
        xs.append(oh + size + cd + cb + (dist,))
    src, dst, xe = [], [], []
    kind_i = {"contact": 0, "hop": 1, "port": 2}
    for E in P["edges"]:
        leng = poly.length(poly.sub(E["pb"], E["pa"])) / R
        oh = [0.0, 0.0, 0.0]
        oh[kind_i[E["kind"]]] = 1.0
        tail = [leng, E["u_est"] / span, float(E["los"])]
        for u, v in ((E["a"], E["b"]), (E["b"], E["a"])):
            d = poly.travel_dir(P, E, u, v)
            src.append(u)
            dst.append(v)
            xe.append(oh + tail + [d[0], d[1], d[2]])
    P["node_x"] = np.asarray(xs, np.float64)
    P["src"] = np.asarray(src, np.int64)
    P["dst"] = np.asarray(dst, np.int64)
    P["xe"] = np.asarray(xe, np.float64)
    if P["node_x"].shape[1] != NODE_F or P["xe"].shape[1] != EDGE_F:
        raise SystemExit("feature width")
    return P


def _did(E, u):
    return 2 * E["i"] + (0 if u == E["a"] else 1)


def _other(E, u):
    return E["b"] if E["a"] == u else E["a"]


def pack(pairs, labels_of):
    """labels_of(row) -> sequences the loss or the scorer sees, in index order."""
    nodes, srcs, dsts, xes = [], [], [], []
    n_off = e_off = 0
    seq_dids, seq_st, seq_y, seq_pair, seq_local = [], [], [], [], []
    val_v, val_g, val_st, val_y = [], [], [], []
    pol = []
    offs = []
    for pi, row in enumerate(pairs):
        P = row["P"]
        labels = labels_of(row)
        offs.append((n_off, e_off))
        nodes.append(P["node_x"])
        srcs.append(P["src"] + n_off)
        dsts.append(P["dst"] + n_off)
        xes.append(P["xe"])
        goal = n_off + P["nB"]
        for li, s in enumerate(labels):
            dids, u = [], P["nA"]
            for ei in s["edges"]:
                E = P["edges"][ei]
                dids.append(e_off + _did(E, u))
                u = _other(E, u)
            seq_dids.append(dids)
            seq_st.append(s["stats"])
            seq_y.append(1.0 if s["out"] == "solved" else 0.0)
            seq_pair.append(pi)
            seq_local.append(li)
        pref = {}
        for s in labels:
            solved = 1.0 if s["out"] == "solved" else 0.0
            acc, u = [], P["nA"]
            raw = [P["pA"], P["sA"]]
            slot = pref.setdefault((), [n_off + u, (0.0, 0.0, 0.0, 0.0, 0.0), 0.0])
            if solved > slot[2]:
                slot[2] = solved
            eds = s["edges"]
            for k, ei in enumerate(eds):
                E = P["edges"][ei]
                v = _other(E, u)
                poly.append_contrib(P, E, u, v, raw)
                acc.append(ei)
                u = v
                if k + 1 == len(eds):
                    break
                _ok, ln, corners, _s = poly.eval_poly(raw, P["R"], P["keep"], False)
                st = poly.seq_stats(P, acc, ln, corners)
                slot = pref.setdefault(tuple(acc), [n_off + u, st, 0.0])
                if solved > slot[2]:
                    slot[2] = solved
        for node, st, y in pref.values():
            val_v.append(node)
            val_g.append(goal)
            val_st.append(st)
            val_y.append(y)
        solved_s = [s for s in labels if s["out"] == "solved" and s["S"] is not None]
        if solved_s:
            target = min(solved_s, key=lambda s: (s["S"], s["i"]))
            u, prev, e_in = P["nA"], None, None
            visited, raw = {u}, [P["pA"], P["sA"]]
            for ei in target["edges"]:
                acts = poly.legal(P, u, visited, raw)
                if ei not in acts:
                    raise SystemExit("masked target %s p%s" % (row["scene"], row["pair"]))
                rec = []
                for a in acts:
                    E = P["edges"][a]
                    v = _other(E, u)
                    leg = (0.0, 0.0, 0.0) if e_in is None else poly.leg_feat(P, u, e_in, a, prev, v)
                    rec.append((n_off + v, e_off + _did(E, u), leg))
                pol.append({"v": n_off + u, "goal": goal, "acts": rec, "tgt": acts.index(ei)})
                E = P["edges"][ei]
                v = _other(E, u)
                poly.append_contrib(P, E, u, v, raw)
                prev, e_in, u = u, ei, v
                visited.add(v)
        n_off += P["nN"]
        e_off += int(P["xe"].shape[0])
    S = len(seq_dids)
    L = max((len(d) for d in seq_dids), default=1)
    seq_i = np.zeros((S, L), np.int64)
    seq_m = np.zeros((S, L), np.bool_)
    for i, d in enumerate(seq_dids):
        if d:
            seq_i[i, : len(d)] = d
            seq_m[i, : len(d)] = True
    npol = len(pol)
    A = max((len(p["acts"]) for p in pol), default=1)
    pol_v = np.zeros((npol, A), np.int64)
    pol_n = np.zeros((npol, A), np.int64)
    pol_x = np.zeros((npol, A), np.int64)
    pol_leg = np.zeros((npol, A, LEG_F), np.float64)
    pol_mask = np.zeros((npol, A), np.bool_)
    pol_tgt = np.zeros((npol,), np.int64)
    pol_g = np.zeros((npol,), np.int64)
    for i, p in enumerate(pol):
        pol_g[i] = p["goal"]
        pol_tgt[i] = p["tgt"]
        for j, (nv, xe_i, leg) in enumerate(p["acts"]):
            pol_v[i, j] = p["v"]
            pol_n[i, j] = nv
            pol_x[i, j] = xe_i
            pol_leg[i, j] = leg
            pol_mask[i, j] = True
    def T(a, dtype=torch.float64):
        return torch.tensor(a, dtype=dtype)
    return {
        "node": T(np.concatenate(nodes)),
        "src": torch.tensor(np.concatenate(srcs), dtype=torch.long),
        "dst": torch.tensor(np.concatenate(dsts), dtype=torch.long),
        "xe": T(np.concatenate(xes)),
        "seq_i": torch.tensor(seq_i, dtype=torch.long),
        "seq_m": torch.tensor(seq_m),
        "seq_st": T(np.asarray(seq_st, np.float64)),
        "seq_y": T(np.asarray(seq_y, np.float64)),
        "seq_pair": seq_pair,
        "seq_local": seq_local,
        "nlab": [len(labels_of(r)) for r in pairs],
        "val_v": torch.tensor(val_v, dtype=torch.long),
        "val_g": torch.tensor(val_g, dtype=torch.long),
        "val_st": T(np.asarray(val_st, np.float64) if val_st else np.zeros((0, SEQ_F))),
        "val_y": T(np.asarray(val_y, np.float64) if val_y else np.zeros((0,))),
        "pol_v": torch.tensor(pol_v, dtype=torch.long),
        "pol_n": torch.tensor(pol_n, dtype=torch.long),
        "pol_x": torch.tensor(pol_x, dtype=torch.long),
        "pol_leg": T(pol_leg),
        "pol_mask": torch.tensor(pol_mask),
        "pol_tgt": torch.tensor(pol_tgt, dtype=torch.long),
        "pol_g": torch.tensor(pol_g, dtype=torch.long),
        "n_pol": npol,
    }


def seq_logit(model, h, b):
    emb = model.eemb(b["xe"])
    got = emb[b["seq_i"].clamp(min=0)]
    m = b["seq_m"].unsqueeze(-1)
    got = got * m
    mean = got.sum(1) / b["seq_m"].sum(1).clamp(min=1).unsqueeze(-1)
    mx = got.masked_fill(~m, -1e300).max(1).values
    return model.seq2(torch.relu(model.seq1(torch.cat([mean, mx, b["seq_st"]], -1)))).squeeze(-1)


def loss_of(model, b, bce):
    h = model.encode(b["node"], b["src"], b["dst"], b["xe"])
    loss = bce(seq_logit(model, h, b), b["seq_y"])
    if b["val_y"].numel():
        vin = torch.cat([h[b["val_v"]], h[b["val_g"]], b["val_st"]], -1)
        loss = loss + bce(model.val2(torch.relu(model.val1(vin))).squeeze(-1), b["val_y"])
    if b["n_pol"]:
        A = b["pol_v"].shape[1]
        hv = h[b["pol_v"]]
        hn = h[b["pol_n"]]
        xe = b["xe"][b["pol_x"]]
        goal = h[b["pol_g"]].unsqueeze(1).expand(-1, A, -1)
        inp = torch.cat([hv, hn, xe, b["pol_leg"], goal], -1)
        logit = model.pol2(torch.relu(model.pol1(inp))).squeeze(-1)
        logit = logit.masked_fill(~b["pol_mask"], -1e30)
        logp = logit - torch.logsumexp(logit, 1, keepdim=True)
        loss = loss + (-logp[torch.arange(b["n_pol"]), b["pol_tgt"]]).mean()
    return loss


def score_pairs(model, b):
    model.eval()
    with torch.inference_mode():
        h = model.encode(b["node"], b["src"], b["dst"], b["xe"])
        logit = seq_logit(model, h, b).cpu().numpy()
    out = [np.zeros(n, np.float64) for n in b["nlab"]]
    for i, (pi, li) in enumerate(zip(b["seq_pair"], b["seq_local"])):
        out[pi][li] = logit[i]
    return out


def r_plays(pairs, scores):
    plays = []
    for row, sc in zip(pairs, scores):
        plays.append(claim.play_subs(claim.subs_of(row["yen"], claim.order_score(row["yen"], sc))))
    return plays


def train(fit, val, fit_pack, val_pack):
    torch.manual_seed(SEED)
    model = Net().double()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    bce = torch.nn.BCEWithLogitsLoss()
    best_att, best_state, best_epoch, stall = float("inf"), None, 0, 0
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        loss = loss_of(model, fit_pack, bce)
        if not torch.isfinite(loss):
            raise SystemExit("non-finite loss at epoch %d" % epoch)
        loss.backward()
        opt.step()
        if epoch % EVERY != 0:
            continue
        model.eval()
        att = claim.summarize(claim.recs(val, r_plays(val, score_pairs(model, val_pack))), "val")["att_mean"]
        print("epoch %d loss %.4f val_R %.4f sec %.0f" % (epoch, float(loss.detach()), att, time.time() - t0), flush=True)
        if att < best_att - 1e-9:
            best_att, stall, best_epoch = att, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stall += 1
            if stall >= PATIENCE:
                break
    if best_state is None:
        best_epoch = epoch
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    print("train done epoch %d best_val_R %.4f" % (best_epoch, best_att), flush=True)
    return model, {"epoch": best_epoch, "val_R": best_att}


def np_weights(model):
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}


def _mlp(w1, b1, w2, b2, x):
    h = np.maximum(x @ w1.T + b1, 0.0)
    return h @ w2.T + b2


def _sig(x):
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def embed_np(model, P):
    with torch.inference_mode():
        h = model.encode(
            torch.tensor(P["node_x"], dtype=torch.float64),
            torch.tensor(P["src"], dtype=torch.long),
            torch.tensor(P["dst"], dtype=torch.long),
            torch.tensor(P["xe"], dtype=torch.float64),
        )
    return h.cpu().numpy()


def _policy(w, h, xe, u, goal, actions):
    X = np.stack([np.concatenate([h[u], h[v], xe[xi], np.asarray(leg, np.float64), h[goal]]) for v, xi, leg in actions])
    logit = _mlp(w["pol1.weight"], w["pol1.bias"], w["pol2.weight"], w["pol2.bias"], X)[:, 0]
    m = float(logit.max())
    e = np.exp(logit - m)
    return e / e.sum()


def _value(w, h, u, goal, stats):
    x = np.concatenate([h[u], h[goal], np.asarray(stats, np.float64)])
    logit = _mlp(w["val1.weight"], w["val1.bias"], w["val2.weight"], w["val2.bias"], x)
    return _sig(float(logit[0]))


def _seq_score(w, xe, dids, stats):
    emb = xe[dids] @ w["eemb.weight"].T + w["eemb.bias"]
    x = np.concatenate([emb.mean(0), emb.max(0), np.asarray(stats, np.float64)])
    logit = _mlp(w["seq1.weight"], w["seq1.bias"], w["seq2.weight"], w["seq2.bias"], x)
    return _sig(float(logit[0]))


class _N:
    __slots__ = ("edge", "u", "prev", "parent", "P", "N", "W", "kids", "expanded", "blocked", "emitted", "terminal", "value", "visited", "raw", "edges", "stats")

    def __init__(self, edge, u):
        self.edge, self.u, self.prev, self.parent = edge, u, None, None
        self.P = self.W = self.value = 0.0
        self.N = 0
        self.kids = []
        self.expanded = self.blocked = self.emitted = self.terminal = False
        self.visited = self.raw = self.edges = self.stats = None


def mcts(P, w, h):
    xe = P["xe"]
    nA, nB = P["nA"], P["nB"]
    root = _N(None, nA)
    root.parent = None
    root.visited = {nA}
    root.raw = [P["pA"], P["sA"]]
    root.edges = ()
    root.stats = (0.0, 0.0, 0.0, 0.0, 0.0)

    def ensure(node):
        if node.stats is not None:
            return
        done = node.u == nB
        _ok, ln, corners, _s = poly.eval_poly(node.raw, P["R"], P["keep"], done)
        node.stats = poly.seq_stats(P, node.edges, ln, corners)

    def expand(node):
        if node.expanded:
            return node.value
        ensure(node)
        if node.u == nB or node.terminal:
            node.terminal = node.expanded = True
            dids, u = [], nA
            for ei in node.edges:
                E = P["edges"][ei]
                dids.append(_did(E, u))
                u = _other(E, u)
            o = poly.seq_of(P, node.edges, True)
            node.stats = poly.seq_stats(P, node.edges, o["len"], o["corners"])
            node.value = _seq_score(w, xe, dids, node.stats) if o["ok"] else 0.0
            return node.value
        acts = poly.legal(P, node.u, node.visited, node.raw)
        if not acts:
            node.blocked = node.expanded = True
            node.value = 0.0
            return 0.0
        desc = []
        for a in acts:
            E = P["edges"][a]
            v = _other(E, node.u)
            leg = (0.0, 0.0, 0.0) if node.edge is None else poly.leg_feat(P, node.u, node.edge, a, node.prev, v)
            desc.append((v, _did(E, node.u), leg))
        pri = _policy(w, h, xe, node.u, nB, desc)
        kids = []
        for a, p, (v, _xi, _leg) in zip(acts, pri, desc):
            c = _N(a, v)
            c.P = float(p)
            c.parent = node
            c.prev = node.u
            c.visited = set(node.visited)
            c.visited.add(v)
            c.edges = node.edges + (a,)
            raw = list(node.raw)
            poly.append_contrib(P, P["edges"][a], node.u, v, raw)
            c.raw = raw
            c.terminal = v == nB
            kids.append(c)
        node.kids = kids
        node.expanded = True
        node.value = _value(w, h, node.u, nB, node.stats)
        return node.value

    def alive(c):
        return not c.blocked and not (c.terminal and c.emitted)

    def select():
        node = root
        path = [node]
        while node.expanded and not node.terminal and not node.blocked:
            ch = [c for c in node.kids if alive(c)]
            if not ch:
                node.blocked = True
                return path, 0.0
            pn = max(node.N, 1)
            best, bk = ch[0], None
            for c in ch:
                q = (c.W / c.N) if c.N else 0.0
                k = (q + C_PUCT * c.P * math.sqrt(pn) / (1.0 + c.N), c.P, -c.edge)
                if bk is None or k > bk:
                    best, bk = c, k
            node = best
            path.append(node)
        return path, expand(node)

    def walk():
        # One spine: max visits, then prior, then smaller edge index. A dead end is
        # blocked so the next spine takes the sibling. Do not search the sibling
        # tree inside this walk.
        node = root
        guard = 0
        while node.u != nB:
            guard += 1
            if guard > P["nN"] + 2:
                node.blocked = True
                return None
            if not node.expanded:
                expand(node)
            ch = [c for c in node.kids if alive(c)]
            if not ch:
                node.blocked = True
                return None
            node = min(ch, key=lambda c: (-c.N, -c.P, c.edge))
        if not node.expanded:
            expand(node)
        node.emitted = True
        return node.edges

    # NOTE: 64 sims, then up to 16 spines, and 4 sim rounds with no new
    # proposal stop the pair. Yen fallback fills a short list. Upgrade: walk
    # until the root is blocked.
    out = []
    seen = set()
    dry = 0
    while len(out) < BUDGET and dry < 4 and not root.blocked:
        for _s in range(SIMS):
            path, val = select()
            for n in path:
                n.N += 1
                n.W += val
        placed = False
        for _spine in range(16):
            if root.blocked or len(out) >= BUDGET:
                break
            edges = walk()
            if not edges or edges in seen:
                continue
            seen.add(edges)
            o = poly.seq_of(P, edges, True)
            if not o["ok"]:
                continue
            out.append({"edges": tuple(int(e) for e in edges), "key": poly.dup_key(o["simp"])})
            placed = True
            break
        dry = 0 if placed else dry + 1
    return out


def agree(model, P):
    """Numpy heads must match torch on this pair, or the search is a different net."""
    w = np_weights(model)
    h = embed_np(model, P)
    u, acts = P["nA"], poly.legal(P, P["nA"], {P["nA"]}, [P["pA"], P["sA"]])
    if not acts:
        return
    desc = []
    for a in acts:
        E = P["edges"][a]
        v = _other(E, u)
        desc.append((v, _did(E, u), (0.0, 0.0, 0.0)))
    pn = _policy(w, h, P["xe"], u, P["nB"], desc)
    with torch.inference_mode():
        ht = torch.tensor(h, dtype=torch.float64)
        xe = torch.tensor(P["xe"], dtype=torch.float64)
        rows = [torch.cat([ht[u], ht[v], xe[xi], torch.zeros(LEG_F, dtype=torch.float64), ht[P["nB"]]]) for v, xi, _ in desc]
        logit = model.pol2(torch.relu(model.pol1(torch.stack(rows)))).squeeze(-1)
        logit = logit - logit.max()
        pt = torch.exp(logit)
        pt = (pt / pt.sum()).numpy()
    err = float(np.max(np.abs(pn - pt)))
    print("policy agree %.3e" % err, flush=True)
    if err > 1e-6:
        raise SystemExit("numpy policy diverges from torch")


def proposals_of(model, pairs):
    w = np_weights(model)
    out, t0 = [], time.time()
    for i, row in enumerate(pairs):
        h = embed_np(model, row["P"])
        seqs = mcts(row["P"], w, h)
        out.append({"scene": row["scene"], "pair": row["pair"], "seqs": seqs})
        if i == 0 or (i + 1) % 100 == 0:
            print("mcts %d/%d sec %.1f" % (i + 1, len(pairs), time.time() - t0), flush=True)
    print("mcts done %d sec %.1f" % (len(pairs), time.time() - t0), flush=True)
    return out


def write_props(path, props):
    lines = []
    for p in sorted(props, key=lambda r: (r["scene"], r["pair"])):
        seqs = [list(s["edges"]) for s in p["seqs"]]
        lines.append(json.dumps({"pair": p["pair"], "scene": p["scene"], "seqs": seqs}, sort_keys=True, separators=(",", ":")))
    data = ("\n".join(lines) + "\n").encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def kernel_eval(items, outdir):
    if os.path.exists(outdir):
        raise SystemExit("exists " + outdir)
    os.makedirs(os.path.dirname(outdir), exist_ok=True)
    ip = outdir + ".items.jsonl"
    with open(ip, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            poly.refuse(it["scene_path"], False)
            if "/train/" not in it["scene_path"].replace("\\", "/") and not it["scene_path"].replace("\\", "/").endswith("/train"):
                if "traynet/train" not in it["scene_path"].replace("\\", "/"):
                    raise SystemExit("refusing non-train scene " + it["scene_path"])
            f.write(json.dumps(it, separators=(",", ":")) + "\n")
    if not items:
        os.makedirs(outdir)
        open(os.path.join(outdir, "rows.jsonl"), "w", encoding="utf-8").close()
        return []
    print("eval items %d -> %s" % (len(items), outdir), flush=True)
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, os.path.join(REPO, "rl", "tn_eval.py"), "eval", ip, outdir, "--shards", "12"],
        cwd=REPO, text=True, encoding="utf-8", errors="replace", capture_output=True,
    )
    print(r.stdout[-400:] if r.stdout else "", flush=True)
    if r.returncode != 0:
        tail = ((r.stdout or "") + (r.stderr or ""))[-800:]
        raise SystemExit("tn_eval failed\n" + tail)
    print("eval sec %.1f" % (time.time() - t0), flush=True)
    return poly.load_jsonl(os.path.join(outdir, "rows.jsonl"), False)


def _submitted(seqs):
    seen_k, seen_e, out = set(), set(), []
    for i, s in enumerate(seqs):
        if s["key"] in seen_k or s["edges"] in seen_e:
            continue
        seen_k.add(s["key"])
        seen_e.add(s["edges"])
        out.append({"i": i, "edges": s["edges"], "key": s["key"]})
    return out


def _items(groups):
    items = []
    for scene, pair, seqs in groups:
        if not seqs:
            continue
        items.append({
            "scene_path": os.path.join(REPO, "build", "traynet", "train", scene),
            "pair": pair,
            "seqs": [list(e) for e in seqs],
        })
    return items


def _index_eval(rows):
    m = {}
    for r in rows:
        for s in r["seqs"]:
            m[(r["scene"], int(r["pair"]), tuple(int(e) for e in s["edges"]))] = s
    return m


def _src_of(s, known, evald, scene, pair):
    hit = known.get(s["edges"])
    if hit is not None:
        return hit
    k = evald.get((scene, pair, s["edges"]))
    if k is None:
        return None
    return {
        "edges": s["edges"],
        "key": s["key"],
        "out": k["out"],
        "S": None if "S" not in k else float(k["S"]),
        "i": 10**9,
        "len": float(k.get("len", 0)),
        "corners": int(k.get("corners", 0)),
        "stats": (0.0, 0.0, 0.0, 0.0, 0.0),
        "n_los0": 0.0,
        "n_hop": 0.0,
    }


def judge(pairs, props, outdir):
    """Two kernel batches. Returns plays aligned with pairs, new kernel seqs, seconds."""
    by = {(p["scene"], p["pair"]): p for p in props}
    plans = []
    b1 = []
    for row in pairs:
        prop = by[(row["scene"], row["pair"])]["seqs"]
        known = {s["edges"]: s for s in row["yen"] + row["extra"]}
        sub = _submitted(prop)
        plans.append((row, known, sub))
        unk = [s["edges"] for s in sub if s["i"] < 8 and s["edges"] not in known]
        if unk:
            b1.append((row["scene"], row["pair"], unk))
    t0 = time.time()
    ev = _index_eval(kernel_eval(_items(b1), os.path.join(outdir, "b1")))
    need2 = []
    for row, known, sub in plans:
        passed = False
        for s in sub:
            if s["i"] >= 8:
                break
            src = _src_of(s, known, ev, row["scene"], row["pair"])
            if src is not None and src["out"] == "solved":
                passed = True
                break
        if passed:
            continue
        unk = [s["edges"] for s in sub if s["i"] >= 8 and s["edges"] not in known]
        if unk:
            need2.append((row["scene"], row["pair"], unk))
    ev.update(_index_eval(kernel_eval(_items(need2), os.path.join(outdir, "b2"))))
    plays, fresh = [], []
    n_new = n_pass = 0
    for row, known, sub in plans:
        out, seen_k, seen_e, solved = [], set(), set(), False
        for s in sub:
            src = _src_of(s, known, ev, row["scene"], row["pair"])
            if src is None:
                if not solved:
                    raise SystemExit("missing outcome %s p%s" % (row["scene"], row["pair"]))
                break
            out.append(src)
            seen_k.add(src["key"])
            seen_e.add(src["edges"])
            if src["out"] == "solved":
                solved = True
                break
        if not solved:
            for y in row["yen"]:
                if y["key"] in seen_k or y["edges"] in seen_e:
                    continue
                seen_k.add(y["key"])
                seen_e.add(y["edges"])
                out.append(y)
                if y["out"] == "solved":
                    break
        plays.append(claim.play_subs(out))
        got = []
        for key, seq in ev.items():
            scene, pair, edges = key
            if scene == row["scene"] and pair == row["pair"] and edges not in known:
                got.append(seq)
                n_new += 1
                if seq["out"] == "solved":
                    n_pass += 1
        fresh.append(got)
    return plays, fresh, n_new, n_pass, time.time() - t0


def add_extra(row, kernel_seqs):
    have = {s["edges"] for s in row["yen"] + row["extra"]}
    use = []
    for s in kernel_seqs:
        edges = tuple(int(e) for e in s["edges"])
        if edges in have:
            continue
        have.add(edges)
        use.append(s)
    if not use:
        return
    ann = claim.annotate(row["P"], use)
    base = 100000 + len(row["extra"])
    for j, s in enumerate(ann):
        s["i"] = base + j
    row["extra"].extend(ann)


def metrics_of(pairs, plays):
    got = claim.recs(pairs, plays)
    return {"fit": claim.summarize(got, "fit"), "val": claim.summarize(got, "val")}


def slim(s):
    return {k: s[k] for k in ("pairs", "solved", "cohort", "att_mean", "delta", "gap", "boot", "vc_mean", "s_ratio", "rescue")}


def check_m(m, y):
    for part in ("fit", "val"):
        if m[part]["solved"] < y[part]["solved"]:
            raise SystemExit("stop 4: M solved %s %d < Y %d" % (part, m[part]["solved"], y[part]["solved"]))


def round_state(state):
    out = {}
    for k, v in state.items():
        a = v.detach().cpu().numpy().astype(np.float64, copy=True)
        flat = a.reshape(-1)
        for i in range(flat.shape[0]):
            flat[i] = float("%.17g" % float(flat[i]))
        out[k] = torch.tensor(np.array(a, dtype=np.float64, copy=True), dtype=torch.float64)
    return out


def model_id(state):
    buf = bytearray()
    for k in sorted(state):
        a = state[k].detach().cpu().contiguous().numpy().astype(np.float64)
        buf += a.tobytes()
    return "gn1-%016x" % fnv64(buf)


def load_state(model, state):
    model.load_state_dict(state)
    model.eval()


def run(rows_path, graphs_path, outdir, allow):
    poly.refuse(rows_path, allow)
    poly.refuse(graphs_path, allow)
    norm = outdir.replace("\\", "/")
    if "r3b2-" not in norm:
        raise SystemExit("output must be under build/rl/r3b2-*")
    if os.path.exists(outdir):
        raise SystemExit("exists " + outdir)
    os.makedirs(outdir)
    t_all = time.time()
    pairs, mismatched = claim.load_joined(rows_path, graphs_path, allow)
    print("joined %d yen_att_mismatch %d" % (len(pairs), mismatched), flush=True)
    for row in pairs:
        featurize(row["P"])
    if mismatched:
        raise SystemExit("Y attempt count disagrees with first_ok")
    y = metrics_of(pairs, [r["y"] for r in pairs])
    if not claim.y_ok(y["fit"], y["val"]):
        raise SystemExit("stop 3")
    h_name, h_table = claim.choose_h(pairs)
    h = metrics_of(pairs, claim.plays_for(pairs, lambda ann, n=h_name: claim.order_h(ann, n)))
    print("H", h_name, {k: round(v, 4) for k, v in h_table.items()}, flush=True)
    fit = [r for r in pairs if r["part"] == "fit"]
    val = [r for r in pairs if r["part"] == "val"]
    print("packing", flush=True)
    t0 = time.time()
    val_pack = pack(val, lambda r: r["yen"])
    print("pack val sec %.1f" % (time.time() - t0), flush=True)
    agree(Net().double(), val[0]["P"])  # untrained net, same code path
    rounds = []
    best = None
    prev_m = None
    ei_root = os.path.join(REPO, "build", "rl", "r3b2-ei")
    for rnd in range(4):
        print("round %d train" % rnd, flush=True)
        t0 = time.time()
        fit_pack = pack(fit, lambda r: r["yen"] + r["extra"])
        print("pack fit sec %.1f seqs %d" % (time.time() - t0, int(fit_pack["seq_y"].shape[0])), flush=True)
        model, info = train(fit, val, fit_pack, val_pack)
        state = round_state(model.state_dict())
        load_state(model, state)
        if rnd == 0:
            agree(model, val[0]["P"])
        rmet = metrics_of(pairs, r_plays(pairs, score_pairs(model, pack(pairs, lambda r: r["yen"]))))
        print("R fit %.4f val %.4f" % (rmet["fit"]["att_mean"], rmet["val"]["att_mean"]), flush=True)
        props = proposals_of(model, pairs)
        sub = os.path.join(ei_root, "r%d" % (rnd + 1))
        os.makedirs(sub)
        ph = write_props(os.path.join(sub, "proposals.jsonl"), props)
        plays, fresh, n_new, n_pass, sec = judge(pairs, props, sub)
        mmet = metrics_of(pairs, plays)
        check_m(mmet, y)
        print(
            "M fit %.4f (%d) val %.4f (%d) new %d pass %d sec %.1f"
            % (
                mmet["fit"]["att_mean"], mmet["fit"]["solved"],
                mmet["val"]["att_mean"], mmet["val"]["solved"],
                n_new, n_pass, sec,
            ),
            flush=True,
        )
        rec = {
            "round": rnd,
            "epoch": info["epoch"],
            "train_val_R": info["val_R"],
            "R": {k: slim(rmet[k]) for k in ("fit", "val")},
            "M": {k: slim(mmet[k]) for k in ("fit", "val")},
            "new": n_new,
            "new_pass": n_pass,
            "eval_sec": sec,
            "proposals_sha256": ph,
            "state": state,
            "model": model,
        }
        rounds.append(rec)
        if best is None or mmet["val"]["att_mean"] < best["M"]["val"]["att_mean"] - 1e-12:
            best = rec
        # labels for the next round: fit extras train, val extras only fill `known`
        for row, got in zip(pairs, fresh):
            if row["part"] == "fit":
                add_extra(row, got)
            else:
                add_extra(row, got)
        with open(os.path.join(sub, "rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for row, got in zip(pairs, fresh):
                if not got:
                    continue
                seqs = []
                for s in got:
                    seqs.append({
                        "corners": s.get("corners", 0),
                        "cost": s.get("cost", 0),
                        "edges": [int(e) for e in s["edges"]],
                        "i": s.get("i", 0),
                        "len": s.get("len", 0),
                        "out": s["out"],
                    })
                f.write(json.dumps({
                    "pair": row["pair"], "part": row["part"], "scene": row["scene"], "seqs": seqs,
                }, sort_keys=True) + "\n")
        if rnd == 3:
            break
        if prev_m is not None and prev_m - mmet["val"]["att_mean"] <= 0.02:
            print("ei stop round %d" % rnd, flush=True)
            break
        prev_m = mmet["val"]["att_mean"]
    # determinism on the best rounded weights, val only
    model = best["model"]
    load_state(model, best["state"])
    det_dir = os.path.join(outdir, "det")
    os.makedirs(det_dir)
    p1 = proposals_of(model, val)
    p2 = proposals_of(model, val)
    h1 = write_props(os.path.join(det_dir, "propose-1.jsonl"), p1)
    h2 = write_props(os.path.join(det_dir, "propose-2.jsonl"), p2)
    print("sha256", h1, h2, flush=True)
    if h1 != h2:
        raise SystemExit("stop 5")
    mid = model_id(best["state"])
    # reload check
    gn = os.path.join(REPO, "rl", "data", "tn1", "gn1")
    os.makedirs(gn, exist_ok=True)
    params = {k: best["state"][k].detach().cpu().numpy().tolist() for k in sorted(best["state"])}
    doc = {
        "feat_ver": FEAT_VER,
        "h_feat": h_name,
        "hyper": {
            "budget": BUDGET, "c_puct": C_PUCT, "epochs": EPOCHS, "every": EVERY,
            "layers": LAYERS, "lr": LR, "patience": PATIENCE, "seed": SEED,
            "sims": SIMS, "weight_decay": WD, "width": WIDTH,
        },
        "id": mid,
        "params": params,
        "round": best["round"],
    }
    mp = os.path.join(gn, "model.json")
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    loaded = json.load(open(mp, encoding="utf-8"))
    back = Net().double()
    sd = back.state_dict()
    for k, v in loaded["params"].items():
        sd[k].copy_(torch.tensor(v, dtype=torch.float64))
    back.load_state_dict(sd)
    mid2 = model_id(back.state_dict())
    if mid2 != mid:
        raise SystemExit("id changed on reload %s %s" % (mid, mid2))
    # metrics of the best round (already on these weights)
    val_doc = {
        "id": mid,
        "h_feat": h_name,
        "h_fit": h_table,
        "round": best["round"],
        "sha256": [h1, h2],
        "Y": {k: slim(y[k]) for k in ("fit", "val")},
        "H": {k: slim(h[k]) for k in ("fit", "val")},
        "R": best["R"],
        "M": best["M"],
        "ei": [{
            "M_fit": rec["M"]["fit"]["att_mean"],
            "M_val": rec["M"]["val"]["att_mean"],
            "epoch": rec["epoch"],
            "eval_sec": rec["eval_sec"],
            "new": rec["new"],
            "new_pass": rec["new_pass"],
            "round": rec["round"],
        } for rec in rounds],
    }
    with open(os.path.join(gn, "val.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(val_doc, f, indent=1, sort_keys=True)
        f.write("\n")
    summary = dict(val_doc)
    summary["sec"] = time.time() - t_all
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    print("id", mid, "sec %.0f" % summary["sec"], flush=True)


def main(argv):
    allow = "--allow-test" in argv
    args = [a for a in argv if a != "--allow-test"]
    if len(args) != 4 or args[0] != "run":
        raise SystemExit(__doc__)
    run(args[1], args[2], args[3], allow)


if __name__ == "__main__":
    main(sys.argv[1:])
