"""M-3b prototype (docs/m3b-prep.md; not an order, no test): a hand-made neighbourhood selector, the baseline a learned one must beat.

Plain LNS (rl/assign_lns.py) draws one random k-run neighbourhood and solves it. Here each iteration draws N of them, scores each
by its COVERAGE (the number of unrouted runs in it that have a candidate whose blocking picks all belong to runs in it, so the
candidate would fit if the freed picks were taken out; C-FILL ignored) and solves only the best. The score costs microseconds
(bit masks of the blocking runs are rebuilt only when the picks change), all of it is charged to the wall budget, and nothing is
solved for free: this is a method, not an oracle. Same start (min-kill), k, sub-solve limits and budget (0.1 s x runs) as M-3a.

  python scripts/m3b_sel.py OUT.jsonl ROOT:CELL [ROOT:CELL ...] --n 8,32 --k 60 --seeds 1,2,3,4 [--fast]
      --n 1 is plain LNS (the draws and the solves are the same as rl/assign_lns.lns up to the score)
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl"))
sys.path.insert(0, HERE)
import as1  # noqa: E402
import assign_lns as L  # noqa: E402
import assign_scale as S  # noqa: E402


class Cover:
    """Bit masks of the blocking runs of every candidate of every unrouted run, for the current picks."""

    def __init__(self, inst):
        self.inst = inst
        self.bit = {r: 1 << i for i, r in enumerate(inst.runs)}
        self.masks = {}

    def rebuild(self, cur):
        inst = self.inst
        cs = set(cur)
        pick_run = {c: inst.run_of[c] for c in cur}
        routed = set(pick_run.values())
        bit = self.bit
        self.masks = {}
        for u in inst.runs:
            if u in routed:
                continue
            ms = []
            for c in inst.by_run[u]:
                m = 0
                for b in inst.conf[c] & cs:
                    m |= bit[pick_run[b]]
                ms.append(m)
            self.masks[u] = ms

    def score(self, free):
        bit = self.bit
        fm = 0
        for r in free:
            fm |= bit[r]
        nf = ~fm
        cov = 0
        masks = self.masks
        for r in free:
            ms = masks.get(r)
            if ms:
                for m in ms:
                    if not (m & nf):
                        cov += 1
                        break
        return cov


def covsel_lns(inst, prep, budget, k, n_draw, seed, sub=None, sub_det=2.0, sub_wall=20.0):
    sub = sub or L.subsolve
    t0 = time.perf_counter()
    rng = random.Random(seed)
    start, _ = S.min_kill(inst, "mk")
    cur = list(inst.legalize(list(start)))
    n_start = len(cur)
    n_all = len(inst.runs)
    cov = Cover(inst)
    cov.rebuild(cur)
    it = 0
    n_gain = 0
    score_t = 0.0
    chosen_cov = 0
    while len(cur) < n_all:
        left = budget - (time.perf_counter() - t0)
        if left <= 0:
            break
        if n_draw <= 1:
            free = L.neighbourhood(inst, cur, "rand", k, rng, it)
        else:
            ts = time.perf_counter()
            best, free = -1, None
            for _ in range(n_draw):
                f = L.neighbourhood(inst, cur, "rand", k, rng, it)
                s = cov.score(f)
                if s > best:
                    best, free = s, f
            chosen_cov += best
            score_t += time.perf_counter() - ts
        new, name, ncand, det, cut = sub(inst, prep, cur, free, sub_det, min(sub_wall, max(0.3, left)), seed * 1000003 + it)
        it += 1
        if cut or new is None or len(new) < len(cur):
            continue
        if len(new) > len(cur):
            n_gain += 1
            cur = new
            cov.rebuild(cur)
        else:
            cur = new
    sol = inst.legalize(cur)
    return sol, {"start": n_start, "iters": it, "gain_iters": n_gain, "wall": round(time.perf_counter() - t0, 3),
                 "score_s": round(score_t, 3), "mean_cov": round(chosen_cov / max(1, it), 3)}


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    out, rest = a[0], a[1:]

    def opt(name, default):
        if name in rest:
            i = rest.index(name)
            v = rest[i + 1]
            del rest[i:i + 2]
            return v
        return default
    ns = [int(x) for x in opt("--n", "1,8").split(",")]
    k = int(opt("--k", "60"))
    seeds = [int(x) for x in opt("--seeds", "1").split(",")]
    per_run = float(opt("--budget-per-run", "0.1"))
    fast = "--fast" in rest
    if fast:
        rest.remove("--fast")
    sub = None
    if fast:
        import m3b_fast
        sub = m3b_fast.fast_subsolve
    cells = [x.rsplit(":", 1) for x in rest]
    if os.path.exists(out):
        sys.exit("exists: %s" % out)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for root, cell in cells:
            inst, pool, tab = as1.load_cell(root, cell)
            n = len(inst.runs)
            prep = L.prepare(inst)
            for seed in seeds:
                for nd in ns:
                    sol, info = covsel_lns(inst, prep, per_run * n, k, nd, seed, sub)
                    ev = inst.evaluate(sol)
                    line = dict(info, cell=cell, root=root, runs=n, n_draw=nd, k=k, seed=seed, fast=fast, budget_s=per_run * n,
                                routed=ev["routed"], valid=ev["valid"])
                    f.write(json.dumps(line, sort_keys=True) + "\n")
                    f.flush()
                    print("%-12s n %3d seed %d routed %4d (start %4d) iters %5d gain_iters %3d score %5.1f s" % (
                        cell, nd, seed, ev["routed"], info["start"], info["iters"], info["gain_iters"], info["score_s"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
