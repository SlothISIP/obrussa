"""Three more candidate features for the potential of scripts/m3e_pot.py (docs/orders/m3e-potential-order.md section 5.5).
The five features of m3e_pot.py are unchanged; the weight vector now has eight entries, the last three being
    frag2  sum over u in conf(c) & L of 1 / (live candidates of u's run)^2     blocking a run's last live options counts far more
    exlen  length(c) - the shortest length among the candidates of c's run     how much longer than the run's best route c is (mm)
    fillb  sum over C-FILL rows of live outside candidates j that c appears in, of  area(c on the row) / cap(row)
                                                                       how much of the room the live outside candidates need c takes
(O, L and "live" are those of m3e_pot.py.) A feature whose weight is 0 is not computed, so a weight vector with zeros in the last three
places runs the sub-model of m3e_pot.py.

  python scripts/m3e_pot2.py scale <out.json>                    the feature scale of all eight features (design cells, no outcome used)
  python scripts/m3e_pot2.py eval <name> --out <dir> --w w1 .. w8 [--scale 4] [--T 40] [--seeds 1 2 3] [--cells design|screen] [--workers 5]
      like m3e_pot.py eval (the same file format, so m3e_pot.py cmp reads it)
Design and screen cells only."""
import concurrent.futures as cf
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import m3e_pot as P  # noqa: E402

EXTRA = ("frag2", "exlen", "fillb")
NAMES = P.NAMES + EXTRA
N_BASE = len(P.NAMES)
SCALE_CELLS = (("build/m3b", "f1-n500-s8"), ("build/m0b", "f3-n500-s9"), ("build/m3", "f5-n500-s10"), ("build/m3b", "f3-n500-s11"))
SCALE_CALLS = (5, 20, 50, 100)


def _live(inst, cur, free, fset):
    routed = {inst.run_of[c] for c in cur}
    outside = set()
    for r in inst.runs:
        if r not in routed and r not in free:
            outside.update(inst.by_run[r])
    live = {u for u in outside if inst.conf[u].isdisjoint(fset)}
    n_live = {}
    for u in live:
        r = inst.run_of[u]
        n_live[r] = n_live.get(r, 0) + 1
    return live, n_live


def extras(inst, prep, cur, free, cand, fset, need=(0, 1, 2)):
    """{c: (frag2, exlen, fillb)} for the candidates `cand` of the sub-solve of neighbourhood `free` at picks `cur`; the entries of the features
    that are not in `need` are 0.0 and not computed."""
    rows, rev = prep
    live, n_live = _live(inst, cur, free, fset) if (0 in need or 2 in need) else (set(), {})
    best = {}
    if 1 in need:
        best = {r: min(inst.length[x] for x in inst.by_run[r]) for r in {inst.run_of[c] for c in cand}}
    out = {}
    for c in cand:
        f2 = ex = fb = 0.0
        if 0 in need:
            f2 = sum(1.0 / n_live[inst.run_of[u]] ** 2 for u in inst.conf[c] & live)
        if 1 in need:
            ex = inst.length[c] - best[inst.run_of[c]]
        if 2 in need:
            for (j, ri) in rev.get(c, ()):
                if j in live:
                    _, terms, cap, closed = rows[j][ri]
                    if not closed:
                        fb += terms[c] / cap
        out[c] = (f2, ex, fb)
    return out


def make_sub(w, scale):
    """The sub-solver of m3e_pot.make_sub for eight weights: phi(c) = round(scale * w . (the five features, the three extra ones))."""
    if w is None or len(w) != len(NAMES):
        raise ValueError("eight weights are needed, got %r" % (w,))
    need = tuple(i for i in range(len(EXTRA)) if w[N_BASE + i] != 0)
    inner = P.make_sub(w, scale)

    def sub(inst, prep, cur, free, det_limit, wall_limit, seed):
        base = P.features

        def features8(inst_, cur_, free_, cand_, fset_):
            ft = base(inst_, cur_, free_, cand_, fset_)
            if not need:
                return {c: ft[c] + (0.0, 0.0, 0.0) for c in cand_}
            ex = extras(inst_, prep, cur_, free_, cand_, fset_, need)
            return {c: ft[c] + ex[c] for c in cand_}
        P.features = features8
        try:
            return inner(inst, prep, cur, free, det_limit, wall_limit, seed)
        finally:
            P.features = base
    return sub


def run_one(root, cell, w, scale, seed, T):
    return P.run_one(root, cell, w, scale, seed, T, make=make_sub)


# ---------------------------------------------------------------------------------------------------------------------------- scale
def probe_cell(root, cell, seed=1):
    """Sums of squares of the eight features over all candidates of the sub-solves at calls SCALE_CALLS (seed 1) of B2 on one cell."""
    import assign_lns2 as L2
    import m3b_run as B
    import m3d_run as R
    cfg, _ = R.load_frozen()
    inst, prep, start = P._cell(root, cell)
    acc = [0.0] * len(NAMES)
    n = [0, 0]

    def sub(inst_, prep_, cur, free, det, wall, sd):
        n[0] += 1
        if n[0] in SCALE_CALLS:
            fixed = [c for c in cur if inst_.run_of[c] not in free]
            fset = set(fixed)
            cand = [c for r in sorted(free) for c in inst_.by_run[r] if inst_.conf[c].isdisjoint(fset)]
            ft = P.features(inst_, cur, free, cand, fset)
            ex = extras(inst_, prep_, cur, free, cand, fset)
            for c in cand:
                for i, v in enumerate(ft[c] + ex[c]):
                    acc[i] += v * v
            n[1] += len(cand)
        return L2.fast_subsolve(inst_, prep_, cur, free, det, wall, sd)

    def on_iter(d):
        if n[0] >= max(SCALE_CALLS):
            raise P._Stop()
    try:
        L2.lns2(inst, float("inf"), cfg["k"], cfg["n_draw"], L2.Cover(inst), seed, start=start, sub_det=B.SUB_DET, sub_wall=B.SUB_WALL,
                prep=prep, sub=sub, on_iter=on_iter)
    except P._Stop:
        pass
    return acc, n[1]


def scale_of(sums, count, names=NAMES):
    """rms per feature and rel[i] = rms[frag] / rms[i] (so that raw w = z * rel and z = (0, 0, 1, 0, ...) is exactly the hand potential frag)."""
    rms = [math.sqrt(s / count) for s in sums]
    frag = rms[names.index("frag")]
    return rms, [frag / r if r > 0 else 1.0 for r in rms]


def cmd_scale(a):
    if len(a) != 1:
        sys.exit(__doc__)
    out = a[0]
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    import m3d_run as R
    spent = set(R.SPENT)
    sums, count, per = [0.0] * len(NAMES), 0, {}
    for root, cell in SCALE_CELLS:
        if (root, cell) not in spent:
            sys.exit("not a design cell: %s %s" % (root, cell))
        acc, n = probe_cell(root, cell)
        per[cell] = n
        count += n
        sums = [s + x for s, x in zip(sums, acc)]
        print("%s %s: %d candidates" % (root, cell, n), flush=True)
    rms, rel = scale_of(sums, count)
    with open(os.path.join(REPO, "rl", "data", "m3e", "feature-scale.json"), encoding="utf-8") as f:
        old = json.load(f)
    four = [float("%.4g" % x) for x in rel]                                         # four significant digits (exlen is of the order 1e-4)
    final = list(old["rel"]) + four[N_BASE:]                                        # the first five are those of the first search, to the digit
    res = {"names": list(NAMES), "rms": [round(x, 3) for x in rms], "rel": final, "rel_of_this_probe": four,
           "candidates": count, "per_cell": per, "rms_of_the_first_five_in_feature-scale.json": old["rms"],
           "rel_definition": "rel[i] = rms[frag] / rms[i]; raw weight w[i] = z[i] * rel[i]; the first five entries of rel are those of feature-scale.json",
           "source": "root-mean-square over all candidates of the sub-solves at B2 calls %s (seed 1) on %s (design cells; no outcome used)" % (
               list(SCALE_CALLS), [c for _, c in SCALE_CELLS])}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print("rms", res["rms"], "\nrel", res["rel"], "\nrel of this probe", res["rel_of_this_probe"], "\nfeature-scale.json rms", old["rms"])
    return 0


# ----------------------------------------------------------------------------------------------------------------------------- eval
def cmd_eval(a):
    if not a:
        sys.exit(__doc__)
    name, rest = a[0], list(a[1:])
    out = P.opt(rest, "--out", None, str)
    scale = P.opt(rest, "--scale", 4, float)
    T = P.opt(rest, "--T", 40.0, float)
    workers = P.opt(rest, "--workers", 5)
    which = P.opt(rest, "--cells", "design", str)
    w = None
    if "--w" in rest:
        i = rest.index("--w")
        w = [float(x) for x in rest[i + 1:i + 1 + len(NAMES)]]
        del rest[i:i + 1 + len(NAMES)]
    seeds = [1, 2, 3]
    if "--seeds" in rest:
        i = rest.index("--seeds")
        seeds = [int(x) for x in rest[i + 1:]]
        del rest[i:]
    if rest or out is None or w is None or len(w) != len(NAMES):
        sys.exit(__doc__)
    final = os.path.join(out, name + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    cells = P.cells_of(which)
    t0 = time.perf_counter()
    jobs = [(root, cell, w, scale, seed, T) for (root, cell) in cells for seed in seeds]
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(run_one, *zip(*jobs)))
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": name, "w": w, "scale": scale, "T": T, "seeds": seeds, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    print("%s: %.0f s wall; %s" % (name, time.perf_counter() - t0, P.summary(runs)), flush=True)
    return 0


def main(a):
    if a[:1] == ["scale"]:
        return cmd_scale(a[1:])
    if a[:1] == ["eval"]:
        return cmd_eval(a[1:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
