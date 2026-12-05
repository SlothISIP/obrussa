"""M-3g section 12 probe (post hoc, no tests): where do the 32-34 s of mk on the 1000-run cell go (2.1 s on the 500-run cell)?
Loads a cell, prints its size (candidates, conflict edges, edges the greedy touches), then times min_kill three ways:
  default  - the interpreter as the m0b runner has it (garbage collector on, the whole instance live)
  nogc     - gc.disable() around the call
  profile  - cProfile of one call (top 12 by own time)
Then (part 2) the same chosen list through the old Instance.legalize and through fast_legalize below, to see whether the greedy or the
legalize is the time (section 12.2 moved the incremental version into Instance.legalize: min_kill is now the fast one, "old" is the recheck loop). Reads only; the start solutions of the cells are not touched. Writes nothing.
  python scripts/m3h_probe_mk.py <root> <cell>"""
import cProfile
import gc
import io
import os
import pstats
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import as1
import assign_scale as S


def main(a):
    if len(a) != 2:
        sys.exit(__doc__)
    root, cell = a
    t0 = time.perf_counter()
    inst, _, _ = as1.load_cell(os.path.join(REPO, root) if not os.path.isabs(root) else root, cell)
    n = len(inst.ids)
    edges = sum(len(inst.conf[c]) for c in inst.ids)
    print("%s load %.1f s  runs %d  candidates %d  conflict entries %d (%.1f per candidate)  gc objects %d"
          % (cell, time.perf_counter() - t0, len(inst.runs), n, edges, edges / n, len(gc.get_objects())), flush=True)
    for label in ("default", "nogc"):
        if label == "nogc":
            gc.disable()
        t = time.perf_counter()
        sol, info = S.min_kill(inst, "mk")
        print("  mk %-8s %.2f s  routed %d  work %s" % (label, time.perf_counter() - t, len(sol), info.get("work")), flush=True)
        if label == "nogc":
            gc.enable()
    compare(inst)
    pr = cProfile.Profile()
    pr.enable()
    S.min_kill(inst, "mk")
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
    print(s.getvalue(), flush=True)


def compare(inst):
    """min_kill without its final legalize, then the old and the incremental legalize on the same chosen list."""
    got = {}
    inst.legalize = lambda ch: got.setdefault("chosen", list(ch))
    t = time.perf_counter()
    S.min_kill(inst, "mk")
    t_greedy = time.perf_counter() - t
    del inst.legalize
    chosen = got["chosen"]
    t = time.perf_counter()
    old = inst._legalize_by_recheck(chosen)                       # the recheck loop (Instance.legalize was this before section 12.2)
    t_old = time.perf_counter() - t
    t = time.perf_counter()
    new = fast_legalize(inst, chosen)
    t_new = time.perf_counter() - t
    t = time.perf_counter()
    ok = all(inst.recheck_ok(new).values())
    t_val = time.perf_counter() - t
    print("  greedy only %.2f s (chosen %d) | old legalize %.2f s -> %d | fast legalize %.3f s -> %d | same list %s, same set %s | recheck of fast result ok %s (%.2f s)"
          % (t_greedy, len(chosen), t_old, len(old), t_new, len(new), old == new, set(old) == set(new), ok, t_val), flush=True)


# -- section 12 part 2: the same legalize with the fill totals kept incrementally -------------------------------------
def fast_legalize(inst, final):
    """Instance.legalize with the same answer, without a whole-document recheck per dropped run.
    The old loop drops the failing run with the largest score and rechecks everything (O(n^2) per drop, 155 drops at 1000 runs).
    Here occ[(ds, entity)] = sum of the areas of the kept runs whose member list at ds holds the entity is kept and lowered when a run
    leaves; run j fails when some entry of its own list has (area_j + occ - area_j if j is itself a member) / A > limit_j + eps.
    Pair failures are not rechecked: the greedy only takes independent candidates, and the caller validates the result with the
    old recheck."""
    sur = inst.sur
    cands, eps = sur.cands, sur.eps
    final = list(final)
    area, ds, mem = {}, {}, {}
    for c in final:
        sp = sur.spec_of(c)
        area[c], ds[c] = sp["area"], sp["ds"]
        mem[c] = {k: frozenset(v) for k, v in cands[c]["fill"]["mem"].items()}
    occ = {}
    for c in final:
        for k, v in mem[c].items():
            for e in v:
                occ[(k, e)] = occ.get((k, e), 0.0) + area[c]

    def fails(j):
        sp = sur.spec_of(j)
        edge = sp["limit"] + eps
        for en in cands[j]["fill"]["own"]:
            if en["closed"]:
                return True
            total = area[j] + occ.get((ds[j], en["c"]), 0.0) - (area[j] if en["c"] in mem[j].get(ds[j], ()) else 0.0)
            if total / en["A"] > edge:
                return True
        return False

    while True:
        bad = [c for c in final if fails(c)]
        if not bad:
            return final
        bad.sort(key=lambda c: (-inst.score[c], c))
        x = bad[0]
        final.remove(x)
        for k, v in mem[x].items():
            for e in v:
                occ[(k, e)] -= area[x]


if __name__ == "__main__":
    main(sys.argv[1:])
