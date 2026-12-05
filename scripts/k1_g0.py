"""K-1 gate G0: the projected wall clock of a w1 candidate pool (docs/orders/k1-pool-order.md §3).
  python scripts/k1_g0.py <pool> <pairs> [--exact <exact-pairs>] [--runs N] [--scale S] [--limit-h H]
<pool>: build/er/pool.<pool>.json (CandidatePool, official parameters). <pairs>: the full ordered matrix of that
pool (PairwiseCandidates --all). <exact-pairs>: a PairwiseCandidates --exact table; its mean seconds per pair is
the cost a pair would have without the far and deep tiers (printed as information; the verdict does not use it).
The model, registered before the official numbers exist:
  n_c      = candidates per port pair the pool holds          (n_cands / port pairs solved)
  t_cand   = the pool's whole clock per candidate             ((t_graph + t_occ + t_solve + t_verify + t_fill) / n_cands)
  N_cand   = N_run * n_c                                      (N_run = 100 port pairs in w1)
  T_pool   = N_cand * t_cand * L_scale                        (L_scale = 3: a ship's runs are about 3x er1's in length)
  N_pairs  = N_cand^2 * (1 - 1/N_run)                         (ordered, different runs)
  T_pairs  = N_pairs * sum_t f_t * m_t                        (f_t, m_t: er1's tier mix and mean seconds per pair, tiers 0-4)
  T        = T_pool + T_pairs;   G0 holds when T <= limit (8 h).
The tier mix of a ship is at least as far-heavy as er1's (more of it is apart), so er1's mix is the conservative one."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ER = os.path.join(REPO, "build", "er")


def opt(rest, name, default, cast):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    pool_name, pairs_name, rest = a[0], a[1], a[2:]
    exact_name = opt(rest, "--exact", None, str)
    n_run = opt(rest, "--runs", 100, int)
    scale = opt(rest, "--scale", 3.0, float)
    limit_h = opt(rest, "--limit-h", 8.0, float)
    if rest:
        sys.exit(__doc__)
    with open(os.path.join(ER, "pool.%s.json" % pool_name), encoding="utf-8") as f:
        pool = json.load(f)
    with open(os.path.join(ER, "pairs.%s.json" % pairs_name), encoding="utf-8") as f:
        pairs = json.load(f)
    cost = pool["cost"]
    n_cand = len(pool["cands"])
    solved_ports = sum(1 for p in pool["pairs"] if "early" not in p)
    n_c = n_cand / solved_ports
    clock = sum(cost[k] for k in ("t_graph", "t_occ", "t_solve", "t_verify", "t_fill"))
    t_cand = clock / n_cand
    N_cand = n_run * n_c
    T_pool = N_cand * t_cand * scale
    N_pairs = N_cand * N_cand * (1 - 1.0 / n_run)
    n_t = [pairs["n_t%d" % t] for t in range(5)]
    s_t = [pairs["t_t%d" % t] for t in range(5)]
    total = sum(n_t)
    f = [x / total for x in n_t]
    m = [(s_t[t] / n_t[t]) if n_t[t] else 0.0 for t in range(5)]
    per_pair = sum(f[t] * m[t] for t in range(5))
    T_pairs = N_pairs * per_pair
    T = T_pool + T_pairs
    print("pool %s: %d candidates over %d port pairs, n_c %.2f, pool clock %.1f s, t_cand %.4f s"
          % (pool_name, n_cand, solved_ports, n_c, clock, t_cand))
    print("pairs %s: %d ordered pairs; tiers n %s" % (pairs_name, total, n_t))
    print("  f_t %s" % ["%.4f" % x for x in f])
    print("  m_t (s) %s" % ["%.3g" % x for x in m])
    print("w1: N_run %d, N_cand %.0f, L_scale %.1f, N_pairs %.3g" % (n_run, N_cand, scale, N_pairs))
    print("  T_pool  %.0f s = %.2f h" % (T_pool, T_pool / 3600))
    print("  T_pairs %.0f s = %.2f h  (%.3g s per pair)" % (T_pairs, T_pairs / 3600, per_pair))
    print("  T       %.0f s = %.2f h   limit %.1f h" % (T, T / 3600, limit_h))
    if exact_name:
        with open(os.path.join(ER, "pairs.%s.json" % exact_name), encoding="utf-8") as f2:
            ex = json.load(f2)
        n_ex = sum(ex["n_t%d" % t] for t in range(5))
        t_ex = sum(ex["t_t%d" % t] for t in range(5))
        mean_ex = t_ex / n_ex if n_ex else 0
        no_tiers = N_pairs * mean_ex
        print("  info: exact only (no tiers), %d sampled pairs, mean %.4f s -> %.1f h" % (n_ex, mean_ex, no_tiers / 3600))
        no_deep = N_pairs * ((f[3] + f[4]) * mean_ex + sum(f[t] * m[t] for t in range(3)))
        print("  info: far tiers only (no deep tier): %.1f h" % (no_deep / 3600))
    ok = T <= limit_h * 3600
    print("G0 %s" % ("HOLDS" if ok else "FAILS: stop, reduce the scope"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
