"""R-2 exit ranker (docs/rl-ranker-order.md): train, export, evaluate.

  python rl/ranker.py train  <env.jsonl> <out_dir>
  python rl/ranker.py export <model.json> <env.jsonl> <ranker_weights.h> <golden.json>
  python rl/ranker.py eval   <env.jsonl> <model.json> --split fit|val|train [--json out.json]
  python rl/ranker.py predict <env.jsonl> <model.json> --split train
  python rl/ranker.py zero   <model.json>

train and eval need numpy (the .deps/rl env, rl/environment.yml); export and zero are stdlib only.
train drops every split == "test" row before it reads a feature. It fits on train scenes with seed
0-14 and picks the model on train seeds 15-19 (docs/rl-order.md §11.3). eval on test takes
--allow-test, and the test split is read once.

A group is one solved pair. Its choices are the tries with features, less the copy of the default
solve (side 1, kind 0, index pick_b). The target spreads evenly over the verified choices that reach
the pair's best score. The policy keeps the committed run unless the top choice other than the
current one (feature 9) outscores it by tau; then it solves that choice and takes it when it is
verified and scores lower (docs/rl-order.md §12).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # one BLAS thread: the same sums in the same order on every run

import hashlib
import json
import struct
import sys

FEAT_VER = 1
FEAT_N = 32
F_CURRENT = 9
EPS = 1e-6
SEED = 20260925
VAL_SEEDS = range(15, 20)
FIRE_MAX = 0.35
# (hidden widths, l2). The first that is best on val wins.
GRID = [((16,), 1e-4), ((16,), 1e-3), ((16,), 1e-2), ((32, 16), 1e-4), ((32, 16), 1e-3), ((32, 16), 1e-2)]
EPOCHS = 1500
LR = 3e-3


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def scene_seed(r):
    return int(r["scene"].rsplit("_", 1)[1].split(".")[0])


def part(r):
    if r["split"] != "train":
        return r["split"]
    return "val" if scene_seed(r) in VAL_SEEDS else "fit"


def group(r):
    """(choices, best) of a solved row, or None. A choice is (feature list, verified S or None, try)."""
    if r.get("out") != "solved" or r.get("feat_ver") != FEAT_VER:
        return None
    ch = []
    for t in r["tries"]:
        if "f" not in t:
            continue
        if t["side"] == 1 and t["kind"] == 0 and t["i"] == r["pick_b"]:
            continue
        if len(t["f"]) != FEAT_N:
            raise SystemExit("feature count %d in %s" % (len(t["f"]), r["scene"]))
        ch.append((t["f"], t["S"] if t.get("out") == "solved" else None, t))
    if not ch:
        return None
    best = min([r["S"]] + [s for _, s, _ in ch if s is not None])
    return ch, best


def pattern(r):
    return "%s %s %s %s" % (r["kind"], r["a"], r["b"], r["spec"])


def fnv64(data):
    h = 1469598103934665603
    for c in data:
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


# ---- the frozen network: standardization folded into the first layer, summed like ranker.cpp ----

def folded(model):
    mean, std = model["mean"], model["std"]
    W = [[list(row) for row in layer] for layer in model["W"]]
    b = [list(layer) for layer in model["b"]]
    W0 = [[w / s for w, s in zip(row, std)] for row in W[0]]
    b0 = [bj - sum(w * m for w, m in zip(row, mean)) for bj, row in zip(b[0], W0)]
    W[0], b[0] = W0, b0
    return {"dims": model["dims"], "W": W, "b": b, "tau": model["tau"], "feat_ver": model["feat_ver"]}


def forward(net, f):
    a = list(f)
    L = len(net["W"])
    for l in range(L):
        out = []
        for row, bj in zip(net["W"][l], net["b"][l]):
            s = bj
            for w, x in zip(row, a):
                s += w * x
            out.append(max(s, 0.0) if l + 1 < L else s)
        a = out
    return a[0]


def net_id(net):
    by = bytearray()
    q = lambda x: by.extend(struct.pack("<Q", x & 0xFFFFFFFFFFFFFFFF))
    d = lambda x: by.extend(struct.pack("<d", x))
    q(net["feat_ver"])
    q(len(net["W"]))
    for n in net["dims"]:
        q(n)
    for layer in net["W"]:
        for row in layer:
            for w in row:
                d(w)
    for layer in net["b"]:
        for bj in layer:
            d(bj)
    d(net["tau"])
    return "rk1-%016x" % fnv64(bytes(by))


def g17(x):
    s = "%.17g" % x
    if s in ("inf", "-inf", "nan"):
        raise SystemExit("not finite: %s" % s)
    return s if any(c in s for c in ".en") else s + ".0"


# ---- policies over a group ----

def pick_index(r, ch):
    """The first choice in rl_enum order other than the default solve: index k=2 of env_report.py
    headroom (group() already dropped the side-B copy of the default)."""
    for i, (_, _, t) in enumerate(ch):
        if not (t["side"] == 0 and t["kind"] == 0 and t["i"] == r["pick_a"]):
            return i
    return None


def pick_ranked(ch, scores, tau):
    """(index of the top non-current choice or None, margin, fired)."""
    cur = [i for i, (f, _, _) in enumerate(ch) if f[F_CURRENT] == 1]
    top = None
    for i, (f, _, _) in enumerate(ch):
        if f[F_CURRENT] == 1:
            continue
        if top is None or scores[i] > scores[top]:
            top = i
    if top is None:
        return None, 0.0, False
    if not cur:  # nothing to beat: keep the committed run (solver.cpp does the same)
        return top, float("-inf"), False
    margin = scores[top] - scores[cur[0]]
    return top, margin, margin >= tau


def after(r_S, ch, i):
    """The committed score after the extra solve of choice i (None = no extra solve)."""
    if i is None:
        return r_S
    s = ch[i][1]
    return s if s is not None and s < r_S - EPS else r_S


# ---- train (numpy) ----

def build(rs):
    import numpy as np
    X, T, starts, meta = [], [], [], []
    for r in rs:
        g = group(r)
        if not g:
            continue
        ch, best = g
        pos = [s is not None and s <= best + EPS for _, s, _ in ch]
        if not any(pos):
            continue  # the committed run (the entry generator) beats every exit choice
        starts.append(len(X))
        k = float(sum(pos))
        for (f, _, _), p in zip(ch, pos):
            X.append(f)
            T.append(1.0 / k if p else 0.0)
        meta.append((r, ch, best))
    return np.array(X, dtype=np.float64), np.array(T, dtype=np.float64), np.array(starts, dtype=np.int64), meta


def init(dims, rng):
    import numpy as np
    W, b = [], []
    for i in range(len(dims) - 1):
        lim = (6.0 / dims[i]) ** 0.5
        W.append(rng.uniform(-lim, lim, size=(dims[i + 1], dims[i])))
        b.append(np.zeros(dims[i + 1]))
    return W, b


def mlp(W, b, X):
    import numpy as np
    acts = [X]
    a = X
    for l in range(len(W)):
        z = a @ W[l].T + b[l]
        a = np.maximum(z, 0.0) if l + 1 < len(W) else z
        acts.append(a)
    return acts


def loss_grad(W, b, X, T, starts, l2):
    import numpy as np
    acts = mlp(W, b, X)
    s = acts[-1][:, 0]
    G = len(starts)
    mx = np.maximum.reduceat(s, starts)
    cnt = np.diff(np.append(starts, len(s)))
    e = np.exp(s - np.repeat(mx, cnt))
    Z = np.add.reduceat(e, starts)
    lse = mx + np.log(Z)
    ce = float(np.sum(lse - np.add.reduceat(T * s, starts)) / G)
    reg = l2 * sum(float(np.sum(w * w)) for w in W)
    p = e / np.repeat(Z, cnt)
    d = ((p - T) / G)[:, None]
    gW, gb = [None] * len(W), [None] * len(W)
    for l in range(len(W) - 1, -1, -1):
        gW[l] = d.T @ acts[l] + 2.0 * l2 * W[l]
        gb[l] = d.sum(axis=0)
        if l:
            d = (d @ W[l]) * (acts[l] > 0)
    return ce + reg, ce, gW, gb


def fit_one(X, T, starts, hidden, l2):
    import numpy as np
    rng = np.random.default_rng(SEED)
    dims = [X.shape[1]] + list(hidden) + [1]
    W, b = init(dims, rng)
    mW = [np.zeros_like(w) for w in W]
    vW = [np.zeros_like(w) for w in W]
    mb = [np.zeros_like(x) for x in b]
    vb = [np.zeros_like(x) for x in b]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, EPOCHS + 1):
        _, _, gW, gb = loss_grad(W, b, X, T, starts, l2)
        for l in range(len(W)):
            mW[l] = b1 * mW[l] + (1 - b1) * gW[l]
            vW[l] = b2 * vW[l] + (1 - b2) * gW[l] * gW[l]
            mb[l] = b1 * mb[l] + (1 - b1) * gb[l]
            vb[l] = b2 * vb[l] + (1 - b2) * gb[l] * gb[l]
            W[l] = W[l] - LR * (mW[l] / (1 - b1 ** t)) / (np.sqrt(vW[l] / (1 - b2 ** t)) + eps)
            b[l] = b[l] - LR * (mb[l] / (1 - b1 ** t)) / (np.sqrt(vb[l] / (1 - b2 ** t)) + eps)
    return dims, W, b


def policy_left(meta_rows, score_fn, tau=None):
    """Summed regret left, extra solves, per pattern. tau None = always solve the top choice (k=2, as
    eval's "ranker"); otherwise only when it fires, which needs a current choice (as solver.cpp)."""
    left, fired, per = 0.0, 0, {}
    for r, ch, best in meta_rows:
        sc = score_fn(ch)
        i, margin, fire = pick_ranked(ch, sc, tau if tau is not None else float("-inf"))
        if tau is not None and not fire:
            i = None
        if i is not None:
            fired += 1
        d = after(r["S"], ch, i) - best
        left += d
        per[pattern(r)] = per.get(pattern(r), 0.0) + d
    return left, fired, per


def cmd_train(env, out_dir):
    import numpy as np
    allr = rows(env)
    refused = sum(1 for r in allr if r["split"] == "test")
    rs = [r for r in allr if r["split"] != "test"]  # nothing below sees a test row
    fit = [r for r in rs if part(r) == "fit"]
    val = [r for r in rs if part(r) == "val"]
    X, T, starts, _ = build(fit)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Xs = (X - mean) / std
    val_meta = [(r, *group(r)) for r in val if group(r)]
    fit_meta = [(r, *group(r)) for r in fit if group(r)]
    Xv, Tv, sv, _ = build(val)
    results = []
    best = None
    for hidden, l2 in GRID:
        dims, W, b = fit_one(Xs, T, starts, hidden, l2)

        def score(ch, W=W, b=b):
            F = (np.array([f for f, _, _ in ch], dtype=np.float64) - mean) / std
            return list(mlp(W, b, F)[-1][:, 0])

        vleft, vfired, _ = policy_left(val_meta, score)
        _, vce, _, _ = loss_grad(W, b, (Xv - mean) / std, Tv, sv, 0.0)
        fleft, _, _ = policy_left(fit_meta, score)
        res = {"hidden": list(hidden), "l2": l2, "val_left_k2": round(vleft, 6), "val_ce": round(vce, 9),
               "fit_left_k2": round(fleft, 6)}
        results.append(res)
        print("grid", json.dumps(res, sort_keys=True))
        key = (round(vleft, 6), round(vce, 9))
        if best is None or key < best[0]:
            best = (key, dims, W, b, res)
    _, dims, W, b, chosen = best
    model = {
        "feat_ver": FEAT_VER, "dims": dims, "tau": 0.0,
        "W": [w.tolist() for w in W], "b": [x.tolist() for x in b],
        "mean": mean.tolist(), "std": std.tolist(),
        "chosen": chosen, "grid": results,
        "n_rows": len(allr), "refused_test_rows": refused,
        "n_fit_groups": int(len(starts)), "n_val_groups": len(val_meta),
        "env_sha256": hashlib.sha256(open(env, "rb").read()).hexdigest(),
        "script_sha256": hashlib.sha256(open(__file__, "rb").read().replace(b"\r\n", b"\n")).hexdigest(),
        "seed": SEED, "epochs": EPOCHS, "lr": LR, "fire_max": FIRE_MAX,
        "numpy": np.__version__, "python": sys.version.split()[0],
    }
    # tau from the margins of the network that ships (folded, summed like ranker.cpp), not numpy's:
    # the two differ in the last digits, and val margins tie (the same geometry in scenes that differ
    # only by seed), so a tau taken from numpy can sit on a margin the kernel puts just below it.
    net = folded(model)
    margins = []
    for r, ch, _ in val_meta:
        _, m, _ = pick_ranked(ch, [forward(net, f) for f, _, _ in ch], float("-inf"))
        margins.append(m)
    margins.sort()
    tau = 0.0
    rate = sum(1 for m in margins if m >= tau) / len(margins) if margins else 0.0
    if rate > FIRE_MAX:
        # At most the top floor(FIRE_MAX * n) margins fire: tau goes halfway across the first gap wider
        # than 1e-9 at or above that rank, so no val margin lies near it.
        k = len(margins) - int(FIRE_MAX * len(margins))
        tau = 1e300  # no such gap: none fires
        for j in range(max(k, 1), len(margins)):
            if margins[j] - margins[j - 1] > 1e-9:
                tau = (margins[j - 1] + margins[j]) / 2.0
                break
    model["tau"] = tau
    net = folded(model)
    model["id"] = net_id(net)
    vleft, vfired, _ = policy_left(val_meta, lambda ch: [forward(net, f) for f, _, _ in ch], tau)
    model["val_gated"] = {"left": round(vleft, 6), "fired": vfired, "groups": len(val_meta)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "model.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(model, f, indent=1, sort_keys=True)
        f.write("\n")
    print("refused_test_rows", refused)
    print("chosen", json.dumps(chosen, sort_keys=True), "tau", g17(tau), "id", model["id"])
    print("val_gated", json.dumps(model["val_gated"], sort_keys=True))
    return 0


# ---- export (stdlib) ----

def cmd_export(model_json, env, header, golden):
    model = json.load(open(model_json, encoding="utf-8"))
    net = folded(model)
    nid = net_id(net)
    if model.get("id") and model["id"] != nid:
        raise SystemExit("model id %s != recomputed %s" % (model["id"], nid))
    L = len(net["W"])
    flatW = [w for layer in net["W"] for row in layer for w in row]
    flatb = [x for layer in net["b"] for x in layer]

    def arr(name, xs):
        body = ",\n".join("    " + ", ".join(g17(x) for x in xs[i:i + 4]) for i in range(0, len(xs), 4))
        return "inline constexpr double %s[] = {\n%s,\n};\n" % (name, body)

    text = (
        "// Generated by rl/ranker.py export. Do not edit: ranker_id_now() hashes these values and a\n"
        "// test holds it to kId (docs/rl-ranker-order.md).\n"
        "#pragma once\n\n"
        "namespace obrussa::rk {\n\n"
        "inline constexpr int kFeatVer = %d;\n"
        "inline constexpr int kLayers = %d;\n"
        "inline constexpr int kDims[kLayers + 1] = {%s};\n"
        "// Layer by layer, row major [out][in]; the first layer has the feature standardization in it.\n"
        "%s%s"
        "inline constexpr double kTau = %s;\n"
        "inline constexpr char kId[] = \"%s\";\n\n"
        "}  // namespace obrussa::rk\n"
    ) % (net["feat_ver"], L, ", ".join(str(n) for n in net["dims"]), arr("kW", flatW), arr("kB", flatb),
         g17(net["tau"]), nid)
    with open(header, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    # Golden vectors from train rows only: every choice of every 4th solved fit group, up to 64.
    vec = []
    if env:
        for r in rows(env):
            if r["split"] != "train" or part(r) != "fit":
                continue
            g = group(r)
            if not g or r["pair"] % 4:
                continue
            for f, _, _ in g[0]:
                if len(vec) < 64:
                    vec.append({"f": f, "s": forward(net, f)})
    with open(golden, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"id": nid, "tau": net["tau"], "rows": vec}, f, indent=1, sort_keys=True)
        f.write("\n")
    print("id", nid, "layers", L, "dims", net["dims"], "tau", g17(net["tau"]), "golden", len(vec))
    return 0


def cmd_zero(model_json):
    dims = [FEAT_N, 1]
    model = {"feat_ver": FEAT_VER, "dims": dims, "tau": 1e300, "W": [[[0.0] * FEAT_N]], "b": [[0.0]],
             "mean": [0.0] * FEAT_N, "std": [1.0] * FEAT_N, "chosen": "zero"}
    model["id"] = net_id(folded(model))
    with open(model_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(model, f, indent=1, sort_keys=True)
        f.write("\n")
    print("id", model["id"])
    return 0


# ---- eval ----

def boot_ci(pairs, n=10000, seed=0):
    """95% interval of sum(a - b) over scenes resampled with replacement. pairs: scene -> (a, b)."""
    import numpy as np
    keys = sorted(pairs)
    if not keys:
        return [0.0, 0.0]
    diff = np.array([pairs[k][0] - pairs[k][1] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    s = np.sort(diff[idx].sum(axis=1))
    return [round(float(s[int(0.025 * n)]), 4), round(float(s[int(0.975 * n) - 1]), 4)]


def heuristic(train_meta):
    """The single choice feature and sign whose score leaves the least train regret at k=2."""
    best = None
    for j in range(FEAT_N):
        if j == F_CURRENT:
            continue
        for sign in (1.0, -1.0):
            left, _, _ = policy_left(train_meta, lambda ch: [sign * f[j] for f, _, _ in ch])
            key = (round(left, 6), j, -sign)
            if best is None or key < best[0]:
                best = (key, j, sign)
    return best[1], best[2]


def cmd_eval(env, model_json, split, allow_test, out_json):
    if split == "test" and not allow_test:
        raise SystemExit("eval on test needs --allow-test; the test split is read once (docs/rl-order.md §11.3)")
    allr = rows(env)
    net = folded(json.load(open(model_json, encoding="utf-8")))
    meta = [(r, *group(r)) for r in allr if (part(r) == split or r["split"] == split) and group(r)]
    train_meta = [(r, *group(r)) for r in allr if r["split"] == "train" and group(r)]
    hj, hs = heuristic(train_meta)
    rk = lambda ch: [forward(net, f) for f, _, _ in ch]
    per_scene, per_scene_x = {}, {}
    tot = {"best": 0.0, "none": 0.0, "index": 0.0, "ranker": 0.0, "gated": 0.0, "heur": 0.0}
    tot_x = {k: 0.0 for k in tot if k != "best"}  # without the p_trap pairs (§12.10)
    tied_gain = {"ranker": 0.0, "gated": 0.0}  # gain where the pick had a twin: the order broke the tie
    fired = improvable = 0
    per = {}
    for r, ch, best in meta:
        i_idx = pick_index(r, ch)
        sc = rk(ch)
        i_rk, margin, fire = pick_ranked(ch, sc, net["tau"])
        hsc = [hs * f[hj] for f, _, _ in ch]
        i_h, _, _ = pick_ranked(ch, hsc, float("-inf"))
        v = {
            "none": r["S"] - best,
            "index": after(r["S"], ch, i_idx) - best,
            "ranker": after(r["S"], ch, i_rk) - best,
            "gated": after(r["S"], ch, i_rk if fire else None) - best,
            "heur": after(r["S"], ch, i_h) - best,
        }
        fired += fire
        improvable += v["none"] > EPS
        for k, x in v.items():
            tot[k] += x
        twin = i_rk is not None and any(j != i_rk and f[F_CURRENT] != 1 and f == ch[i_rk][0]
                                        for j, (f, _, _) in enumerate(ch))
        if twin:
            tied_gain["ranker"] += v["none"] - v["ranker"]
            tied_gain["gated"] += v["none"] - v["gated"]
        p = per.setdefault(pattern(r), {k: 0.0 for k in v} | {"n": 0})
        p["n"] += 1
        for k, x in v.items():
            p[k] += x
        sc_ = per_scene.setdefault(r["scene"], [0.0, 0.0])
        sc_[0] += v["index"]
        sc_[1] += v["ranker"]
        if r["a"] != "p_trap_a":
            for k, x in v.items():
                tot_x[k] += x
            sx = per_scene_x.setdefault(r["scene"], [0.0, 0.0])
            sx[0] += v["index"]
            sx[1] += v["ranker"]
    n = len(meta)
    res = {
        "split": split, "model": net_id(net), "tau": net["tau"], "solved": n, "improvable": improvable,
        "left": {k: round(x, 4) for k, x in tot.items() if k != "best"},
        "extra_solves": {"index": n, "ranker": n, "gated": fired, "heur": n},
        "gated_rate": round(fired / n, 4) if n else 0.0,
        "heuristic": {"feature": hj, "sign": hs},
        "ci95_index_minus_ranker": boot_ci(per_scene),
        "gain_in_tied_picks": {k: round(x, 4) for k, x in tied_gain.items()},
        "left_excl_p_trap": {k: round(x, 4) for k, x in tot_x.items()},
        "ci95_index_minus_ranker_excl_p_trap": boot_ci(per_scene_x),
        "patterns": {k: {kk: (round(vv, 4) if kk != "n" else vv) for kk, vv in v.items()}
                     for k, v in sorted(per.items()) if v["none"] > EPS},
    }
    print(json.dumps(res, indent=1, sort_keys=True))
    if out_json:
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


def choice_label(t):
    return "%s/%s/%d" % ("AB2"[t["side"]], ("off", "aim", "aim2")[t["kind"]], t["i"])


def cmd_predict(env, model_json, split, allow_test):
    """What the kernel's gated ranker should do on each pair of the bench trajectory, in the report's
    ranker block format (took_at: scene a b choice gain margin). The online bench agrees on every pair
    whose scene committed the same runs before it (docs/rl-order.md §12)."""
    if split in ("test", "all") and not allow_test:
        raise SystemExit("predict on test needs --allow-test; the test split is read once (docs/rl-order.md §11.3)")
    net = folded(json.load(open(model_json, encoding="utf-8")))
    groups = fired = 0
    alt, took_at, gain_sum = {}, [], 0.0
    tau_gap = float("inf")  # how near a margin comes to tau: below ~1e-9 the kernel may decide otherwise
    for r in rows(env):
        if split != "all" and r["split"] != split:
            continue
        g = group(r)
        if not g:
            continue
        ch, _ = g
        groups += 1
        sc = [forward(net, f) for f, _, _ in ch]
        i, margin, fire = pick_ranked(ch, sc, net["tau"])
        if margin != float("-inf"):
            tau_gap = min(tau_gap, abs(margin - net["tau"]))
        if not fire:
            continue
        fired += 1
        t = ch[i][2]
        # session.cpp's order: a line that does not score lower is worse; then the check (a try has S
        # only when its solve found a line, and its out names a failed solve or check as the bench does).
        if "S" in t and not (t["S"] < r["S"] - EPS):
            a = "worse"
        elif t.get("out") != "solved":
            a = t.get("out", "fail")
        else:
            a = "took"
            gain = r["S"] - t["S"]
            gain_sum += gain
            took_at.append("%s %s %s %s gain=%.4f margin=%.6f" % (r["scene"], r["a"], r["b"], choice_label(t), gain, margin))
        alt[a] = alt.get(a, 0) + 1
    res = {"id": net_id(net), "tau": net["tau"], "split": split, "groups": groups, "fired": fired,
           "alt": dict(sorted(alt.items())), "gain_sum": round(gain_sum, 4), "took_at": took_at,
           "tau_gap": tau_gap if tau_gap != float("inf") else None}
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


def main(argv):
    if len(argv) >= 4 and argv[0] == "predict":
        split = argv[argv.index("--split") + 1] if "--split" in argv else "train"
        return cmd_predict(argv[1], argv[2], split, "--allow-test" in argv)
    if len(argv) >= 3 and argv[0] == "train":
        return cmd_train(argv[1], argv[2])
    if len(argv) == 5 and argv[0] == "export":
        return cmd_export(argv[1], argv[2], argv[3], argv[4])
    if len(argv) == 2 and argv[0] == "zero":
        return cmd_zero(argv[1])
    if len(argv) >= 3 and argv[0] == "eval":
        split = argv[argv.index("--split") + 1] if "--split" in argv else "val"
        out = argv[argv.index("--json") + 1] if "--json" in argv else None
        return cmd_eval(argv[1], argv[2], split, "--allow-test" in argv, out)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
