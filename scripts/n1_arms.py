"""N-1: what more slots in a pool are worth, measured without learning (docs/orders/n1-slots-order.md).
  python scripts/n1_arms.py stage <cell>
  python scripts/n1_arms.py check <cell> <u-pool> <u-table>
  python scripts/n1_arms.py ceil <cell> <u-pool> <u-table> [--tl 60] [--workers 8] [--seed 1] [--b-bk]
  python scripts/n1_arms.py tgen <cell> <u-pool> <u-table> [--tl 60] [--workers 8] [--det 30] [--rounds 6] [--seed 1]
  python scripts/n1_arms.py verify <cell> <u-pool> <u-table> [--random 4] [--seed 1]
  python scripts/n1_arms.py gate <u-pool> <cell> [<cell> ...]

A union pool (scripts/m0b_pool.py with --lanes 3 --layers 1 --pipe-lanes 1 and the M-0b pool's other options) holds, besides
the M-0b pool of its cell (pool.l2: k 4, lanes 2, called B), three kinds of new candidate: a cable lane at slot +-3 (W), a
cable lane a layer up or down (Z), a pipe route a height lane up or down (P). Every arm (B, L3 = B+W, Z = B+Z, P = B+P, their
unions, ALL) is a subset of it, and so are the sets a generator makes.

stage  copies a cell's scene files (.obrussa, its pair sidecar, groups, scene json) from the M-0b root to the N-1 root, so the
       kernel never opens a document of the M-0b cell; a document with pages left in its write-ahead log is refused.
check  says whether the union's B subset is the M-0b pool to the bit (per run, in its order: seq, slot, segs, fill, S, L, B, h)
       and whether the union table's rows between two B candidates fail where the M-0b table's rows fail and nowhere else
       (the first failing check's name is counted apart: a reference value). Exit 1 when either is not so.
ceil   the CP-SAT ceiling of every arm, each hinted with the best solution of the arms it holds (B: the cell's M-0b best known
       solution, m0b.m1.json), with the arm's cost (candidates, the pool's solve and verify seconds, near rows by tier and their
       kernel seconds) and the kinds of new candidate ALL's best solution uses. --b-bk: B's best (sol_b, where N-2's to
       N-4's generators start) is the M-0b best known solution itself unless the solve finds more, so it is a function of
       the cell's files and not of which optimum eight workers met first (N-7 §10.2); without it B's best is the solve's.
tgen   generation without learning, on the union table: from B, add the new candidates of every run a solution leaves
       unrouted (T1), or of those runs and the runs whose chosen candidates block them (T2), or of the unrouted runs with the
       children of the parents the solution blocks least first (T3), or of the unrouted runs with the layers and pipe height
       lanes before the wider lanes (T4), round robin over the runs, solve again, at most --rounds
       times (each solve one worker under a deterministic time limit, so a rule's path repeats); the oracle: the fewest new
       candidates a solution as good as ALL's best needs (b*); T1-T4 (the first b of what each made, in its order) at
       b = b*, 2 b*, 4 b*, 8 b* and three random sets of new candidates (seeds 1-3) at b = b* and 2 b*. Every solve says
       how many candidates of its solution legalize dropped (legalized: the order's D5), `legalized` is their sum.
verify the kernel's AssignCheck on ALL's best solution, B's best and --random random or surrogate-greedy assignments of the
       union pool, against the sparse surrogate (scripts/m0b_run.py verify; the kernel copy in $OBRUSSA_KERNEL_EXE).
gate   the order's gates G-N1 (the new slots' ceiling) and G-N2 (the room left over the best rule at 2 b*, what a generator
       could learn) per scale over the cells.
Works in $N1_ROOT/<cell>/ (default build/n1), reads the M-0b cell in $M0B_ROOT/<cell>/ (default build/m0b), never overwrites.
Prints one JSON line."""
import glob
import hashlib
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
import assign_sparse  # noqa: E402

N1 = os.environ.get("N1_ROOT") or os.path.join(REPO, "build", "n1")
M0B = os.environ.get("M0B_ROOT") or os.path.join(REPO, "build", "m0b")
SCENE = ("{c}.obrussa", "{c}.obrussa.pairs.json", "{c}.groups.json", "{c}.scene.json")
BASE_POOL, BASE_TABLE = "l2", "n1"
W, Z, P = 1, 2, 4                     # the kinds of new candidate, as bits
ARMS = (("B", 0), ("L3", W), ("Z", Z), ("P", P), ("L3Z", W | Z), ("L3P", W | P), ("ZP", Z | P), ("ALL", W | Z | P))
NOT_COMPARED = ("id", "t_solve", "t_verify", "layer")
BOOT, BOOT_SEED = 10000, 20261102
G_N1_MIN, G_N2_MIN = 0.05, 0.02


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_new(path, obj):
    if os.path.exists(path):
        sys.exit("exists: %s" % path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")


def pool_table(d, ptag, ttag):
    """(pool, table, fails {(new, other): check}) of a cell; a table of another pool than this one is refused."""
    pp = os.path.join(d, "pool.%s.json" % ptag)
    tab = load(os.path.join(d, "table.%s.json" % ttag))
    if str(tab.get("format")).split("-", 1)[-1] != "pairs-near":      # "<product>-pairs-near": the kind is compared, the product word is not
        sys.exit("not a near table: table.%s.json" % ttag)
    if sha16(pp) != tab["pool_sha"]:
        sys.exit("table.%s.json was made from another pool than pool.%s.json" % (ttag, ptag))
    return load(pp), tab, {(n, q): why for n, q, why in tab["fail"]}


def key(c):
    return c["pair"], c["seq"], c["slot"], c.get("layer", 0)


def kinds(pool, base_lanes):
    """Per candidate the bits of the new kinds it is (0: a candidate of B)."""
    out = []
    for c in pool["cands"]:
        k = W if abs(c["slot"]) > base_lanes else 0
        if c.get("layer", 0) != 0:
            k |= P if pool["pairs"][c["pair"]].get("kind") == "pipe" else Z
        out.append(k)
    return out


def sub_instance(pool, fails, keep):
    """A SparseInstance of the candidates `keep` (ids of pool) numbered 0.. in pool order, the old id of each new one,
    and the new id of each old one."""
    old = sorted(keep)
    new_of = {o: n for n, o in enumerate(old)}
    cands = []
    for o in old:
        c = dict(pool["cands"][o])
        c["id"] = new_of[o]
        cands.append(c)
    sub = {k: v for k, v in pool.items() if k != "cands"}
    sub["cands"] = cands
    f = {(new_of[n], new_of[q]): w for (n, q), w in fails.items() if n in new_of and q in new_of}
    return assign_sparse.SparseInstance(sub, f), old, new_of


def solve(inst, tl=60.0, workers=8, seed=1, hint=None, det=None, cap=None, fewest=None):
    """CP-SAT on inst, the model of rl/assign_scale.cpsat (one candidate per run, one clause per conflict, the C-FILL rows that
    can bind) under a wall limit tl, or under a deterministic limit det (with one worker a solve that repeats). cap (ids, b):
    at most b of ids chosen. fewest (ids, target): at least target runs routed and as few of ids chosen as can be.
    Returns (solution in inst's ids, legalized; info)."""
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    x = {c: m.NewBoolVar("x%d" % c) for c in inst.ids}
    for r in inst.runs:
        m.AddAtMostOne([x[c] for c in inst.by_run[r]])
    for a in inst.ids:
        for b in inst.conf[a]:
            if a < b:
                m.AddBoolOr([x[a].Not(), x[b].Not()])
    U = {}

    def load_var(r, tray, ds, cs):
        k = (r, tray, ds)
        if k not in U:
            u = m.NewBoolVar("u%d_%s_%s" % (r, tray[-6:], ds))
            m.Add(u == sum(x[i] for i in cs))
            U[k] = u
        return U[k]

    for (j, tray, own, terms, capa, closed) in inst.fill_rows:
        if closed:
            m.Add(x[j] == 0)
            continue
        ds = inst.sur.spec_of(j)["ds"]
        by = {}
        for i in terms:
            by.setdefault(inst.run_of[i], []).append(i)
        expr = [int(round(terms[cs[0]] * 1000)) * load_var(r, tray, ds, cs) for r, cs in by.items()]
        m.Add(int(round(own * 1000)) + sum(expr) <= int(capa * 1000 + 1e-6)).OnlyEnforceIf(x[j])
    routed = sum(x.values())
    if fewest is not None:
        ids, target = fewest
        m.Add(routed >= target)
        m.Minimize(sum(x[c] for c in ids))
    else:
        if cap is not None:
            ids, b = cap
            m.Add(sum(x[c] for c in ids) <= b)
        m.Maximize(routed)
    if hint:
        hs = set(hint)
        for c in inst.ids:
            m.AddHint(x[c], 1 if c in hs else 0)
    s = cp_model.CpSolver()
    if det is not None:
        s.parameters.max_deterministic_time = det
    else:
        s.parameters.max_time_in_seconds = tl
    s.parameters.num_workers = workers
    s.parameters.random_seed = seed
    t0 = time.perf_counter()
    st = s.Solve(m)
    wall = time.perf_counter() - t0
    found = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    sol = [c for c in inst.ids if s.Value(x[c])] if found else []
    leg = inst.legalize(sol)
    return leg, {"status": s.StatusName(st), "routed": len(leg), "bound": s.BestObjectiveBound() if found else None,
                 "wall": round(wall, 3), "legalized": len(sol) - len(leg)}


def bk_solution(cell, base, union):
    """The cell's M-0b best known solution in the union's ids (None when the cell has no m0b.m1.json), and its routed count."""
    p = os.path.join(M0B, cell, "m0b.m1.json")
    if not os.path.exists(p):
        return None, None
    res = load(p)
    sol = res["methods"][res["bk"]["method"]]["sol"]
    at = {key(c): c["id"] for c in union["cands"]}
    return [at[key(base["cands"][c])] for c in sol], res["bk"]


# -- stage ---------------------------------------------------------------------------------------------------------
def cmd_stage(cell):
    src, dst = os.path.join(M0B, cell), os.path.join(N1, cell)
    wal = os.path.join(src, "%s.obrussa-wal" % cell)
    if os.path.exists(wal) and os.path.getsize(wal) > 0:
        sys.exit("pages left in the write-ahead log, a copy of the document alone would lose them: %s" % wal)
    os.makedirs(dst, exist_ok=True)
    got = []
    for f in SCENE:
        name = f.format(c=cell)
        if os.path.exists(os.path.join(dst, name)):
            sys.exit("exists: %s" % os.path.join(dst, name))
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
        got.append([name, sha16(os.path.join(dst, name))])
    print(json.dumps({"cell": cell, "to": dst, "files": got}))
    return 0


# -- check ---------------------------------------------------------------------------------------------------------
def compared(c):
    return {k: v for k, v in c.items() if k not in NOT_COMPARED}


def cmd_check(cell, ptag, ttag):
    d, b = os.path.join(N1, cell), os.path.join(M0B, cell)
    union, utab, ufail = pool_table(d, ptag, ttag)
    base, btab, bfail = pool_table(b, BASE_POOL, BASE_TABLE)
    K = kinds(union, base["lanes"])
    # the pool: per run, the union's candidates of B are B's, in B's order
    was, now = defaultdict(list), defaultdict(list)
    for c in base["cands"]:
        was[c["pair"]].append(compared(c))
    for c in union["cands"]:
        if K[c["id"]] == 0:
            now[c["pair"]].append(compared(c))
    runs_differ = sorted(r for r in set(was) | set(now) if was[r] != now[r])
    seq_differ = [i for i, (p, q) in enumerate(zip(base["pairs"], union["pairs"])) if p["n_seq"] != q["n_seq"]
                  or any(p.get(k) != q.get(k) for k in ("a", "b", "spec", "seed", "kind"))]
    same_root = {k: base[k] == union.get(k) for k in ("specs", "trays", "k", "via_window_mm", "via_cell_mm", "grade_waste",
                                                      "pitch_mm", "eps", "tray_fill_max")}
    pool_same = not runs_differ and not seq_differ and len(base["pairs"]) == len(union["pairs"]) and all(same_root.values())
    # the table: the rows between two candidates of B
    to_base = {}
    at = {key(c): c["id"] for c in base["cands"]}
    for c in union["cands"]:
        if K[c["id"]] == 0 and key(c) in at:
            to_base[c["id"]] = at[key(c)]
    ub = {(to_base[n], to_base[q]): w for (n, q), w in ufail.items() if n in to_base and q in to_base}
    only_b = sorted(set(bfail) - set(ub))
    only_u = sorted(set(ub) - set(bfail))
    names = sum(1 for k in set(ub) & set(bfail) if ub[k] != bfail[k])
    table_same = not only_b and not only_u
    out = {"cell": cell, "pool": ptag, "table": ttag, "pool_same": pool_same, "table_same": table_same,
           "base_cands": len(base["cands"]), "union_cands": len(union["cands"]), "kinds": dict(sorted(Counter(K).items())),
           "runs_differ": runs_differ[:20], "n_runs_differ": len(runs_differ), "pairs_differ": seq_differ[:20],
           "root": same_root, "base_fail": len(bfail), "union_fail_bb": len(ub), "only_base": [list(x) for x in only_b[:20]],
           "n_only_base": len(only_b), "only_union": [list(x) for x in only_u[:20]], "n_only_union": len(only_u),
           "name_differs": names, "union_rows": utab["rows"], "base_rows": btab["rows"]}
    write_new(os.path.join(d, "n1.check.%s.json" % ptag), out)
    print(json.dumps(out, sort_keys=True))
    return 0 if pool_same and table_same else 1


# -- ceil ----------------------------------------------------------------------------------------------------------
def row_costs(d, ttag, K):
    """Per union of kinds (the bits of a row's two candidates) the near rows by tier and their kernel seconds."""
    by, secs = defaultdict(lambda: [0] * 5), defaultdict(float)
    shards = sorted(glob.glob(os.path.join(d, "pairs.%s.s*.json" % ttag)))
    if not shards:
        sys.exit("no shard files pairs.%s.s*.json" % ttag)
    for path in shards:
        for row in load(path)["rows"]:
            k = K[row[0]] | K[row[1]]
            by[k][row[3]] += 1
            secs[k] += row[5]
    return by, secs


def arm_of(allow, K, ids):
    return [c for c in ids if K[c] & ~allow == 0]


def cmd_ceil(cell, ptag, ttag, tl, workers, seed, b_bk=False):
    d = os.path.join(N1, cell)
    out_p = os.path.join(d, "n1.ceil.%s.json" % ptag)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    union, utab, ufail = pool_table(d, ptag, ttag)
    base = load(os.path.join(M0B, cell, "pool.%s.json" % BASE_POOL))
    K = kinds(union, base["lanes"])
    ids = [c["id"] for c in union["cands"]]
    pipe = [p.get("kind") == "pipe" for p in union["pairs"]]
    hint0, bk = bk_solution(cell, base, union)
    if b_bk and hint0 is None:
        sys.exit("--b-bk: %s has no M-0b best known solution" % cell)
    by, secs = row_costs(d, ttag, K)
    best, arms = {}, {}
    for name, allow in ARMS:
        keep = arm_of(allow, K, ids)
        inst, old, new_of = sub_instance(union, ufail, keep)
        held = [best[a] for a, al in ARMS if a in best and al & ~allow == 0]
        if name == "B" and hint0 is not None:
            held.append(hint0)
        h = max(held, key=len) if held else None
        sol, info = solve(inst, tl, workers, seed, hint=[new_of[c] for c in h] if h else None)
        sol = [old[c] for c in sol]
        if b_bk and name == "B":         # B's best is the frozen BK unless the solve beats it (docs/orders/n8-learn250-order.md)
            best[name] = sol if len(sol) > len(hint0) else hint0
        else:
            best[name] = sol if h is None or len(sol) >= len(h) else h
        rows = [sum(by[k][t] for k in by if k & ~allow == 0) for t in range(5)]
        arms[name] = {"cands": len(keep), "routed": len(best[name]), "status": info["status"], "bound": info["bound"],
                      "wall": info["wall"], "legalized": info["legalized"], "hint": len(h) if h else 0,
                      "routed_pipe": sum(1 for c in best[name] if pipe[union["cands"][c]["pair"]]),
                      "conflicts": inst.n_conflicts, "fill_rows": len(inst.fill_rows),
                      "pool_s": round(sum(union["cands"][c]["t_solve"] + union["cands"][c]["t_verify"] for c in keep), 1),
                      "rows": sum(rows), "tiers": rows,
                      "row_s": round(sum(secs[k] for k in secs if k & ~allow == 0), 1),
                      "uses": dict(sorted(Counter(K[c] for c in best[name]).items()))}
    out = {"cell": cell, "pool": ptag, "table": ttag, "runs": len(union["pairs"]),
           "runs_pipe": sum(pipe), "bk": bk, "arms": arms, "sol_all": sorted(best["ALL"]), "sol_b": sorted(best["B"]),
           "b_equals_bk": None if bk is None else (arms["B"]["routed"] == bk["routed"] and arms["B"]["status"] == "OPTIMAL"),
           "tl": tl, "workers": workers, "seed": seed}
    if b_bk:
        out["b_bk"] = True
        out["sol_b_is_bk"] = sorted(best["B"]) == sorted(hint0)
    write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("sol_all", "sol_b")}, sort_keys=True))
    return 0


# -- verify --------------------------------------------------------------------------------------------------------
def cmd_verify(cell, ptag, ttag, k, seed):
    """The kernel's AssignCheck on ALL's best solution, B's best and k random or surrogate-greedy assignments of the union
    pool (scripts/m0b_run.py verify), the kernel's verdicts against the sparse surrogate's."""
    sys.path.insert(0, HERE)
    import m0b_run
    import ship_run
    d = os.path.join(N1, cell)
    out_p = os.path.join(d, "n1.verify.%s.json" % ptag)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    union, utab, ufail = pool_table(d, ptag, ttag)
    ceil = load(os.path.join(d, "n1.ceil.%s.json" % ptag))
    if ceil["pool"] != ptag or ceil["table"] != ttag:
        sys.exit("n1.ceil.%s.json was made from table %s" % (ptag, ceil["table"]))
    base = load(os.path.join(M0B, cell, "pool.%s.json" % BASE_POOL))
    K = kinds(union, base["lanes"])
    inst = assign_sparse.SparseInstance(union, ufail)
    res = {"methods": {"all": {"sol": ceil["sol_all"]}, "b": {"sol": ceil["sol_b"]}},
           "bk": {"method": "all"}, "b_star": {"method": "b"}}
    was = ship_run.SHIP
    ship_run.SHIP = N1
    try:
        v = m0b_run.verify(cell, os.path.join(d, "pool.%s.json" % ptag), union, inst, res, k, seed)
    finally:
        ship_run.SHIP = was
    with open(os.path.join(d, v["files"][0]), encoding="utf-8") as f:
        sent = json.load(f)
    v.update({"cell": cell, "pool": ptag, "table": ttag, "k": k, "seed": seed, "names": ["all", "b"] + v["kinds"][2:],
              "items": [len(a) for a in sent], "new_items": [sum(1 for x in a if K[x["c"]]) for a in sent]})
    write_new(out_p, v)
    print(json.dumps({x: y for x, y in v.items() if x != "files"}, sort_keys=True))
    return 0


# -- tgen ----------------------------------------------------------------------------------------------------------
RULES = ("T1", "T2", "T3", "T4")
BUDGETS = ("b*", "2b*", "4b*", "8b*")       # the rules are read at these; the random sets at the first two


def adjacency(fails):
    """Per candidate the candidates it has a failing row with, either way round."""
    adj = defaultdict(set)
    for n, q in fails:
        adj[n].add(q)
        adj[q].add(n)
    return adj


def blockers(adj, mine, chosen, run_of):
    """The runs of the chosen candidates that have a failing row with one of `mine`."""
    return {run_of[q] for c in mine for q in adj.get(c, ()) if q in chosen}


def parents(union, K, base_lanes):
    """Per new candidate its parent: the candidate of B of its run and sequence at its slot clamped to B's lanes, layer 0
    (None when the pool has no such candidate)."""
    at = {key(c): c["id"] for c in union["cands"] if K[c["id"]] == 0}
    out = {}
    for c in union["cands"]:
        if K[c["id"]]:
            out[c["id"]] = at.get((c["pair"], c["seq"], max(-base_lanes, min(base_lanes, c["slot"])), 0))
    return out


def interleave(lists):
    """Round robin: the first of every list, then the second of every list, ..."""
    out = []
    for j in range(max((len(x) for x in lists), default=0)):
        out.extend(x[j] for x in lists if j < len(x))
    return out


def made_order(rule, targets, extras_of, S, sol, adj, parent, wide=frozenset()):
    """The new candidates one round of rule makes for the runs `targets`, in the order it makes them: round robin over the runs
    in run order, each run's own in the pool's order (T1, T2), or with those whose parent fails with the fewest chosen
    candidates first (T3; a new candidate without a parent last), or with those not in `wide` (the lanes beyond B's) first
    (T4: docs/rl-order.md §15.1 finds the crossings' height and the pipes' lanes worth more than more lanes)."""
    chosen = set(sol)
    lists = []
    for r in sorted(targets):
        xs = [c for c in extras_of.get(r, ()) if c not in S]
        if rule == "T3":
            def blocked(c):
                p = parent.get(c)
                return (1, 0) if p is None else (0, sum(1 for q in adj.get(p, ()) if q in chosen))
            xs.sort(key=lambda c: (blocked(c), c))
        elif rule == "T4":
            xs.sort(key=lambda c: (c in wide, c))
        lists.append(xs)
    return interleave(lists)


def run_rule(rule, union, ufail, base_ids, extras_of, det, rounds, seed, adj=None, parent=None, wide=frozenset()):
    """The path of rule T1, T2, T3 or T4: [{budget, routed, status, made, legalized}] after each solve, and the new
    candidates it made, in order. T1, T3 and T4 make the new candidates of the runs the last solution leaves unrouted, T2
    also those of the runs whose chosen candidates block them; T3 makes first the children of the parents the solution
    blocks least, T4 the candidates that are not in `wide` (a lane beyond B's)."""
    run_of = [c["pair"] for c in union["cands"]]
    runs = range(len(union["pairs"]))
    adj = adjacency(ufail) if adj is None else adj
    S, order, path = set(base_ids), [], []
    sol = None
    for k in range(rounds + 1):
        if k > 0:
            routed_runs = {run_of[c] for c in sol}
            un = [r for r in runs if r not in routed_runs]
            targets = set(un)
            if rule == "T2":
                mine = {c for c in S if run_of[c] in targets}
                targets |= blockers(adj, mine, set(sol), run_of)
            new = made_order(rule, targets, extras_of, S, sol, adj, parent or {}, wide)
            if not new:
                break
            S.update(new)
            order.extend(new)
        inst, old, new_of = sub_instance(union, ufail, S)
        s, info = solve(inst, workers=1, seed=seed, det=det, hint=[new_of[c] for c in sol] if sol else None)
        s = [old[c] for c in s]
        sol = s if sol is None or len(s) >= len(sol) else sol
        path.append({"budget": len(order), "routed": len(sol), "status": info["status"], "made": len(S) - len(base_ids),
                     "legalized": info["legalized"]})
    return path, order


def solve_set(union, ufail, keep, hint, tl, workers, seed):
    """CP-SAT on the candidates `keep` (union ids), hinted with `hint` (a solution inside keep): the better of the solve and
    the hint, in union ids, and the solve's info."""
    inst, old, new_of = sub_instance(union, ufail, keep)
    h = [new_of[c] for c in hint]
    s, info = solve(inst, tl, workers, seed, hint=h or None)
    return [old[c] for c in (s if len(s) >= len(h) else h)], info


def cmd_tgen(cell, ptag, ttag, tl, workers, det, rounds, seed):
    d = os.path.join(N1, cell)
    out_p = os.path.join(d, "n1.tgen.%s.json" % ptag)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    union, utab, ufail = pool_table(d, ptag, ttag)
    base = load(os.path.join(M0B, cell, "pool.%s.json" % BASE_POOL))
    ceil = load(os.path.join(d, "n1.ceil.%s.json" % ptag))
    if ceil["pool"] != ptag or ceil["table"] != ttag:
        sys.exit("n1.ceil.%s.json was made from table %s" % (ptag, ceil["table"]))
    K = kinds(union, base["lanes"])
    ids = [c["id"] for c in union["cands"]]
    base_ids = [c for c in ids if K[c] == 0]
    X = [c for c in ids if K[c] != 0]
    extras_of = defaultdict(list)
    for c in X:
        extras_of[union["cands"][c]["pair"]].append(c)
    best_all, sol_all, sol_b = ceil["arms"]["ALL"]["routed"], ceil["sol_all"], ceil["sol_b"]
    t0 = time.perf_counter()
    # the oracle: the fewest new candidates of a solution as good as ALL's best
    inst, old, new_of = sub_instance(union, ufail, ids)
    so, io = solve(inst, tl, workers, seed, hint=[new_of[c] for c in sol_all], fewest=([new_of[c] for c in X], best_all))
    so = [old[c] for c in so]
    xs = set(X)
    b_star = sum(1 for c in so if c in xs) if len(so) >= best_all else sum(1 for c in sol_all if c in xs)
    out = {"cell": cell, "pool": ptag, "table": ttag, "runs": len(union["pairs"]), "new": len(X), "base": len(base_ids),
           "B": ceil["arms"]["B"]["routed"], "all_best": best_all, "all_status": ceil["arms"]["ALL"]["status"],
           "b_star": b_star, "b_star_status": io["status"], "b_star_routed": len(so), "b_star_legalized": io["legalized"],
           "rules": {}}
    budgets = {"b*": b_star, "2b*": 2 * b_star, "4b*": 4 * b_star, "8b*": 8 * b_star}
    adj, parent = adjacency(ufail), parents(union, K, base["lanes"])
    wide = frozenset(c for c in X if K[c] & W)
    found = [best_all]
    for rule in RULES:
        path, order = run_rule(rule, union, ufail, base_ids, extras_of, det, rounds, seed, adj, parent, wide)
        at = {}
        for name, b in budgets.items():
            keep = base_ids + order[:b]
            s, info = solve_set(union, ufail, keep, sol_b, tl, workers, seed)
            at[name] = {"budget": len(keep) - len(base_ids), "routed": len(s), "status": info["status"],
                        "legalized": info["legalized"]}
            found.append(len(s))
        found.append(path[-1]["routed"])
        out["rules"][rule] = {"path": path, "made": len(order), "at": at}
    rnd = {}
    for name, b in list(budgets.items())[:2]:
        rows = []
        for sd in (1, 2, 3):
            pick = random.Random(sd).sample(X, min(b, len(X)))
            s, info = solve_set(union, ufail, base_ids + pick, sol_b, tl, workers, seed)
            rows.append({"seed": sd, "budget": len(pick), "routed": len(s), "status": info["status"],
                         "legalized": info["legalized"]})
            found.append(len(s))
        rnd[name] = rows
    out["rules"]["R"] = {"at": rnd}
    out["legalized"] = (io["legalized"] + sum(x["legalized"] for r in RULES for x in out["rules"][r]["path"])
                        + sum(x["legalized"] for r in RULES for x in out["rules"][r]["at"].values())
                        + sum(x["legalized"] for xs in rnd.values() for x in xs))
    # ALL*: the best solution of the union this cell has (ceil's ALL, or a solve of a subset of it here when ALL is not proved)
    out["all_known"] = max(found)
    out["all_improved"] = out["all_known"] > best_all
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    out.update({"tl": tl, "workers": workers, "det": det, "rounds": rounds, "seed": seed})
    write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0


# -- gate ----------------------------------------------------------------------------------------------------------
def scale_of(cell):
    return int(cell.split("-n")[1].split("-")[0])


def lower(gains, runs):
    """The 5th percentile of sum(gain)/sum(runs) over BOOT resamples of the cells (seed BOOT_SEED)."""
    rng = random.Random(BOOT_SEED)
    n = len(gains)
    vals = []
    for _ in range(BOOT):
        pick = [rng.randrange(n) for _ in range(n)]
        vals.append(sum(gains[i] for i in pick) / sum(runs[i] for i in pick))
    vals.sort()
    return vals[int(0.05 * BOOT)]


def cmd_gate(ptag, cells):
    by = defaultdict(list)
    for cell in cells:
        d = os.path.join(N1, cell)
        by[scale_of(cell)].append((cell, load(os.path.join(d, "n1.ceil.%s.json" % ptag)),
                                   load(os.path.join(d, "n1.tgen.%s.json" % ptag))))
    out = {"pool": ptag, "scales": {}}
    for n, rows in sorted(by.items()):
        runs = [c["runs"] for _, c, _ in rows]
        g1 = [t["all_known"] - c["arms"]["B"]["routed"] for _, c, t in rows]
        g2 = [t["all_known"] - max(t["rules"][r]["at"]["2b*"]["routed"] for r in RULES) for _, _, t in rows]
        s1, s2 = sum(g1) / sum(runs), sum(g2) / sum(runs)
        l1, l2 = lower(g1, runs), lower(g2, runs)
        arms = {a: sum(c["arms"][a]["routed"] for _, c, _ in rows) for a, _ in ARMS}
        arms["ALL*"] = sum(t["all_known"] for _, _, t in rows)
        out["scales"][str(n)] = {
            "cells": [c for c, _, _ in rows], "runs": sum(runs), "arms": arms,
            "G-N1": {"gain": sum(g1), "frac": round(s1, 4), "lower": round(l1, 4), "pass": s1 >= G_N1_MIN and l1 > 0},
            "G-N2": {"room": sum(g2), "frac": round(s2, 4), "lower": round(l2, 4), "pass": s2 >= G_N2_MIN and l2 > 0},
            "b_star": sum(t["b_star"] for _, _, t in rows), "new": sum(t["new"] for _, _, t in rows),
            "unproved": {"B": sum(c["arms"]["B"]["status"] != "OPTIMAL" for _, c, _ in rows),
                         "ALL": sum(c["arms"]["ALL"]["status"] != "OPTIMAL" for _, c, _ in rows),
                         "b*": sum(t["b_star_status"] != "OPTIMAL" for _, _, t in rows),
                         "at": sum(t["rules"][r]["at"][b]["status"] != "OPTIMAL" for _, _, t in rows for r in RULES
                                   for b in BUDGETS)},
            "improved": sum(bool(t["all_improved"]) for _, _, t in rows),
            "made": {r: sum(t["rules"][r]["made"] for _, _, t in rows) for r in RULES},
            "final": {r: sum(t["rules"][r]["path"][-1]["routed"] for _, _, t in rows) for r in RULES},
            "at": {b: {r: sum(t["rules"][r]["at"][b]["routed"] for _, _, t in rows) for r in RULES} for b in BUDGETS},
            "R_mean": {b: round(sum(sum(x["routed"] for x in t["rules"]["R"]["at"][b]) / 3 for _, _, t in rows), 2)
                       for b in ("b*", "2b*")}}
    print(json.dumps(out, sort_keys=True))
    return 0


def opt(rest, name, default, cast):
    if name not in rest:
        return default
    i = rest.index(name)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "stage" and len(rest) == 1:
        return cmd_stage(rest[0])
    if cmd == "check" and len(rest) == 3:
        return cmd_check(*rest)
    if cmd == "gate" and len(rest) >= 2:
        return cmd_gate(rest[0], rest[1:])
    if cmd == "verify" and len(rest) >= 3:
        cell, ptag, ttag, rest = rest[0], rest[1], rest[2], rest[3:]
        k = opt(rest, "--random", 4, int)
        seed = opt(rest, "--seed", 1, int)
        if rest:
            sys.exit(__doc__)
        return cmd_verify(cell, ptag, ttag, k, seed)
    if cmd in ("ceil", "tgen") and len(rest) >= 3:
        cell, ptag, ttag, rest = rest[0], rest[1], rest[2], rest[3:]
        tl = opt(rest, "--tl", 60.0, float)
        workers = opt(rest, "--workers", 8, int)
        seed = opt(rest, "--seed", 1, int)
        if cmd == "ceil":
            b_bk = "--b-bk" in rest
            if b_bk:
                rest.remove("--b-bk")
            if rest:
                sys.exit(__doc__)
            return cmd_ceil(cell, ptag, ttag, tl, workers, seed, b_bk)
        det = opt(rest, "--det", 30.0, float)
        rounds = opt(rest, "--rounds", 6, int)
        if rest:
            sys.exit(__doc__)
        return cmd_tgen(cell, ptag, ttag, tl, workers, det, rounds, seed)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
