"""Pre-measure the curvature lower bound (bend_bound) on the v1 corpus, without building anything.

Read-only: opens build/bench/*.obrussa with ?mode=ro and reads build/bench/*.pairs.json and a report.
It replicates, in Python:
  - instance_aabb                       (kernel/src/document.cpp)
  - clip_support_islands_compute        (kernel/src/solver.cpp) for box and z-cylinder bodies
  - clip_unsatisfiable                  (kernel/src/session.cpp) — the island BFS
  - the bend lower bound of docs/orders/c-clip-fit-order.md §2.6 (axis / euclid / lateral / behind)

usage:
  python scripts/bend_premeasure.py rows  [report.json]   # the C-CLIP illegal rows of a report
  python scripts/bend_premeasure.py all                   # every cable pair: short / unsat / eligible / reject
  python scripts/bend_premeasure.py unsat                 # clip_unsatisfiable over all 1000 pairs (= NO_SUPPORT)

The replication is checked by `unsat`: it must print total 261 on the HEAD 8a1d8b5 corpus, which is
report.solver.fail.NO_SUPPORT. The island test uses analytic box/cylinder distances where the kernel
uses the BRep; the corpus bodies are boxes and z-cylinders, so the two agree.
"""
import glob
import json
import math
import os
import sqlite3
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(REPO, "build", "bench")
PACKS = {}


def pack(pid):
    if pid not in PACKS:
        with open(os.path.join(REPO, "packs", pid + ".json"), encoding="utf-8") as f:
            PACKS[pid] = json.load(f)
    return PACKS[pid]


def load(scene):
    path = os.path.join(BENCH, scene).replace("\\", "/")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    doc = json.loads(con.execute("select v from meta where k='document'").fetchone()[0])
    con.close()
    return doc


def mat_apply(r, v):
    return [r[0] * v[0] + r[1] * v[1] + r[2] * v[2], r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
            r[6] * v[0] + r[7] * v[1] + r[8] * v[2]]


def mat_apply_T(r, v):
    return [r[0] * v[0] + r[3] * v[1] + r[6] * v[2], r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
            r[2] * v[0] + r[5] * v[1] + r[8] * v[2]]


def xf_apply(xf, v):
    w = mat_apply(xf["r"], v)
    return [w[i] + xf["t"][i] for i in range(3)]


def xf_inv(xf, v):
    return mat_apply_T(xf["r"], [v[i] - xf["t"][i] for i in range(3)])


def inst_aabb(bodies, inst):
    s = bodies[inst["body_id"]]["box_size"] if inst["body_id"] in bodies else [1, 1, 1]
    h = [x * 0.5 for x in s]
    mn, mx = [1e300] * 3, [-1e300] * 3
    for i in range(8):
        c = [h[0] if i & 1 else -h[0], h[1] if i & 2 else -h[1], h[2] if i & 4 else -h[2]]
        w = xf_apply(inst["xform"], c)
        for k in range(3):
            mn[k] = min(mn[k], w[k])
            mx[k] = max(mx[k], w[k])
    return mn, mx


def pt_box(p, box):
    mn, mx = box
    d2 = 0.0
    for k in range(3):
        v = min(max(p[k], mn[k]), mx[k])
        d2 += (p[k] - v) ** 2
    return math.sqrt(d2)


def solid_dist(bodies, inst, p):
    """0 inside, else distance to the solid (box, or z-cylinder when cyl_r > 0) in the local frame."""
    b = bodies[inst["body_id"]]
    q = xf_inv(inst["xform"], p)
    s = b["box_size"]
    if b.get("cyl_r", 0) > 0:
        r = b["cyl_r"]
        dr = max(0.0, math.hypot(q[0], q[1]) - r)
        dz = max(0.0, abs(q[2]) - s[2] * 0.5)
        return math.hypot(dr, dz)
    h = [x * 0.5 for x in s]
    return pt_box(q, ([-h[0], -h[1], -h[2]], h))


def prefer_set(doc):
    return set(c["solid_id"] for c in doc["corridors"] if c.get("prefer", True))


def equip_hits(doc, bodies, prefer_ids, p, rad, eps):
    """equip_hits_point (solver.cpp): AABB prefilter, then solid distance - rad < -eps."""
    for inst in doc["instances"]:
        if inst["id"] in prefer_ids or inst["body_id"] in prefer_ids:
            continue
        if pt_box(p, inst_aabb(bodies, inst)) - rad > eps:
            continue
        if solid_dist(bodies, inst, p) - rad < -eps:
            return True
    return False


def islands(doc, pk, spec):
    """clip_support_islands_compute: usable trays sliced every 10 mm along the long axis."""
    bodies = {b["id"]: b for b in doc["bodies"]}
    prefer_ids = prefer_set(doc)
    limit = spec["fill_max"] if spec.get("fill_max", 1.0) < 1.0 else pk.get("tray_fill_max", 0.4)
    need = math.pi * (spec["od_mm"] * 0.5) ** 2
    eps = pk["eps_mm"]
    rad = spec["od_mm"] * 0.5
    out = []
    for inst in doc["instances"]:
        if not (inst["id"] in prefer_ids or inst["body_id"] in prefer_ids):
            continue
        b = bodies.get(inst["body_id"])
        if not b:
            continue
        L = b["box_size"]
        A = math.pi * b["cyl_r"] ** 2 if b.get("cyl_r", 0) > 0 else (L[0] * L[1] * L[2]) / max(L)
        if A <= 0 or need / A > limit + eps:
            continue
        long_ax = 2
        if b.get("cyl_r", 0) <= 0:
            long_ax = 0
            if L[1] > L[long_ax]:
                long_ax = 1
            if L[2] > L[long_ax]:
                long_ax = 2
        L_long = L[long_ax]
        L_mid = max(L[(long_ax + 1) % 3], L[(long_ax + 2) % 3])
        if L_long < 3.0 * L_mid:
            out.append(inst_aabb(bodies, inst))  # corpus trays are all elongated; kept for completeness
            continue
        half = L_long * 0.5
        inset = min(20.0, L_long * 0.05)
        a1, a2 = (long_ax + 1) % 3, (long_ax + 2) % 3

        def slice_clear(t):
            h1, h2 = L[a1] * 0.5, L[a2] * 0.5
            for i in range(5):
                for j in range(5):
                    c = [0.0, 0.0, 0.0]
                    c[long_ax] = t
                    c[a1] = -h1 + 2 * h1 * i / 4.0
                    c[a2] = -h2 + 2 * h2 * j / 4.0
                    if not equip_hits(doc, bodies, prefer_ids, xf_apply(inst["xform"], c), rad, eps):
                        return True
            return False

        def refine(t_free, t_block):
            lo, hi = t_free, t_block
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if slice_clear(mid):
                    lo = mid
                else:
                    hi = mid
            return lo

        t_lo, t_hi = -half + inset, half - inset
        ts, fr = [], []
        t = t_lo
        while t <= t_hi + 1e-9:
            ts.append(t)
            fr.append(slice_clear(t))
            t += 10.0
        if not ts or t_hi - ts[-1] > 1e-6:
            ts.append(t_hi)
            fr.append(slice_clear(t_hi))
        n = len(ts)
        i = 0
        while i < n:
            if not fr[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and fr[j + 1]:
                j += 1
            lo, hi = ts[i], ts[j]
            if i == 0 and abs(ts[0] - t_lo) < 1e-9:
                lo = -half
            elif i > 0:
                lo = refine(ts[i], ts[i - 1])
            if j + 1 == n and abs(ts[-1] - t_hi) < 1e-9:
                hi = half
            elif j + 1 < n:
                hi = refine(ts[j], ts[j + 1])
            if hi >= lo:
                hh = [x * 0.5 for x in L]
                lo3, hi3 = [-hh[0], -hh[1], -hh[2]], list(hh)
                lo3[long_ax], hi3[long_ax] = lo, hi
                mn, mx = [1e300] * 3, [-1e300] * 3
                for k in range(8):
                    c = [hi3[0] if k & 1 else lo3[0], hi3[1] if k & 2 else lo3[1], hi3[2] if k & 4 else lo3[2]]
                    w = xf_apply(inst["xform"], c)
                    for m in range(3):
                        mn[m] = min(mn[m], w[m])
                        mx[m] = max(mx[m], w[m])
                out.append((mn, mx))
            i = j + 1
    return out


def aabb_sep(a, b):
    d = [max(0.0, max(a[0][k] - b[1][k], b[0][k] - a[1][k])) for k in range(3)]
    return math.sqrt(sum(x * x for x in d))


def unsatisfiable(isl, pa, pb, S, E):
    """clip_unsatisfiable (session.cpp): None if a legal path may exist, else the reason."""
    if math.dist(pa, pb) <= 2 * E + S:
        return None
    if not isl:
        return "no_usable_tray"
    st = [i for i, b in enumerate(isl) if pt_box(pa, b) <= S + E]
    go = [i for i, b in enumerate(isl) if pt_box(pb, b) <= S + E]
    if not st:
        return "a_port"
    if not go:
        return "b_port"
    seen, q = set(st), list(st)
    while q:
        i = q.pop()
        for j in range(len(isl)):
            if j not in seen and aabb_sep(isl[i], isl[j]) <= S:
                seen.add(j)
                q.append(j)
    return None if any(g in seen for g in go) else "tray_gap"


def seg_box_hit(p, q, box):
    """Slab test: entry parameter t in [0,1] of segment p->q into box, or None."""
    t0, t1 = 0.0, 1.0
    for k in range(3):
        d = q[k] - p[k]
        if abs(d) < 1e-15:
            if p[k] < box[0][k] or p[k] > box[1][k]:
                return None
            continue
        a = (box[0][k] - p[k]) / d
        b = (box[1][k] - p[k]) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return None
    return t0


def corners(box):
    return [[box[1][0] if i & 1 else box[0][0], box[1][1] if i & 2 else box[0][1],
             box[1][2] if i & 4 else box[0][2]] for i in range(8)]


def line_box_dist(p, a, box):
    """min over t in R of dist(p + t a, box). Convex in t -> golden section on a safe bracket."""
    ts = [sum((c[k] - p[k]) * a[k] for k in range(3)) for c in corners(box)]
    diag = math.dist(box[0], box[1])
    lo, hi = min(ts) - diag - 1, max(ts) + diag + 1
    f = lambda t: pt_box([p[k] + t * a[k] for k in range(3)], box)
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(200):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
    return min(f1, f2)


def bend_lb(p, a, R, l0, box):
    """Lower bound on the arc length from port p (unit axis a) to the box, for a path whose first
    l0 mm are straight along a and whose curvature never exceeds 1/R. See the order, §2.6."""
    q = [p[k] + l0 * a[k] for k in range(3)]
    t = seg_box_hit(p, q, box)
    if t is not None:
        return t * l0, "axis"
    e = pt_box(q, box)
    rho = line_box_dist(p, a, box)
    f = R * math.acos(max(-1.0, 1 - rho / R)) if rho <= R else rho + R * (math.pi / 2 - 1)
    xmax = max(sum((c[k] - p[k]) * a[k] for k in range(3)) for c in corners(box))
    h = math.pi * R + (l0 - xmax) if xmax < l0 else 0.0
    m = max(e, f, h)
    term = "euclid" if m == e else ("lateral" if m == f else "behind")
    return l0 + m, term


def bend_lb_min(p, a, R, l0, boxes):
    best = (1e300, "none", -1)
    for i, b in enumerate(boxes):
        lb, term = bend_lb(p, a, R, l0, b)
        if lb < best[0]:
            best = (lb, term, i)
    return best


def port_of(doc, pid):
    for p in doc["ports"]:
        if p["id"] == pid:
            assert not p["instance_id"], "instance-attached port not handled"
            a = p["axis_local"]
            n = math.sqrt(sum(x * x for x in a))
            return p["p_local"], [x / n for x in a]
    raise KeyError(pid)


def sample_step(pk, spec):
    """clip_sample_ds (verifier.cpp) = min(cell_mm_max, cell/2), cell = cell_size_mm(...)."""
    cmin = min(v for row in pk["segregation_mm"].values() for v in row.values() if v > 0)
    R, od = spec["r_min_mm"], spec["od_mm"]
    cell = min(max(min(cmin / 2, R / 4, od / 2), pk["cell_mm_min"]), pk["cell_mm_max"])
    return min(pk["cell_mm_max"], cell * 0.5)


def budgets(pk, spec):
    S, E, eps = pk["clip_span_mm"][spec["solver"]], pk["clip_end_mm"], pk["eps_mm"]
    ds = sample_step(pk, spec)
    return S + E + 2 * eps + ds, S + 2 * E + 3 * eps + ds  # (per-end budget, short threshold)


def cmd_rows(report):
    with open(report, encoding="utf-8") as f:
        rep = json.load(f)
    print(f"{'at':32} {'lbA':>8} {'termA':8} {'lbB':>8} {'termB':8} {'eucA':>7} {'eucB':>7} {'budget':>7}  verdict")
    for s in rep["solver"]["clip_at"]:
        scene, a, b, spec_id = s.split()[:4]
        doc = load(scene)
        pk = pack(doc["rule_pack_id"])
        spec = next(x for x in doc["specs"] if x["id"] == spec_id)
        R, od = spec["r_min_mm"], spec["od_mm"]
        budget, _ = budgets(pk, spec)
        isl = islands(doc, pk, spec)
        pa, axa = port_of(doc, a)
        pb, axb = port_of(doc, b)
        A = bend_lb_min(pa, axa, R, 2 * od, isl)
        B = bend_lb_min(pb, axb, R, 2 * od, isl)
        ea = min((pt_box(pa, x) for x in isl), default=1e300)
        eb = min((pt_box(pb, x) for x in isl), default=1e300)
        rej = A[0] > budget or B[0] > budget
        print(f"{scene + ' ' + a + ' ' + b:32} {A[0]:8.2f} {A[1]:8} {B[0]:8.2f} {B[1]:8} "
              f"{ea:7.1f} {eb:7.1f} {budget:7.1f}  {'REJECT' if rej else 'keep'}")


def scenes():
    for fp in sorted(glob.glob(os.path.join(BENCH, "*.obrussa"))):
        with open(fp + ".pairs.json", encoding="utf-8") as f:
            yield os.path.basename(fp), json.load(f)["pairs"]


def cmd_all():
    n_cable = n_short = n_unsat = n_elig = 0
    rej = []
    for scene, pairs in scenes():
        doc = pk = specs = None
        memo = {}
        for e in pairs:
            if doc is None:
                doc = load(scene)
                pk = pack(doc["rule_pack_id"])
                specs = {x["id"]: x for x in doc["specs"]}
            spec = specs[e["spec_id"]]
            if spec["solver"] != "cable":
                continue
            n_cable += 1
            R, od = spec["r_min_mm"], spec["od_mm"]
            S, E = pk["clip_span_mm"]["cable"], pk["clip_end_mm"]
            budget, short = budgets(pk, spec)
            pa, axa = port_of(doc, e["a"])
            pb, axb = port_of(doc, e["b"])
            if math.dist(pa, pb) <= short:
                n_short += 1
                continue
            if spec["id"] not in memo:
                memo[spec["id"]] = islands(doc, pk, spec)
            isl = memo[spec["id"]]
            if unsatisfiable(isl, pa, pb, S, E):
                n_unsat += 1
                continue
            n_elig += 1
            A = bend_lb_min(pa, axa, R, 2 * od, isl)
            B = bend_lb_min(pb, axb, R, 2 * od, isl)
            if A[0] > budget or B[0] > budget:
                rej.append(f"{scene} {e['a']} {e['b']} {spec['id']} lbA={A[0]:.2f}({A[1]}) "
                           f"lbB={B[0]:.2f}({B[1]}) budget={budget:.1f}")
    print(f"cable {n_cable}, short {n_short}, unsat {n_unsat}, eligible {n_elig}, would_reject {len(rej)}")
    for r in rej:
        print("  " + r)


def cmd_unsat():
    n = {"cable": 0, "pipe": 0}
    unsat = {"cable": 0, "pipe": 0}
    why = {}
    for scene, pairs in scenes():
        doc = load(scene)
        pk = pack(doc["rule_pack_id"])
        specs = {x["id"]: x for x in doc["specs"]}
        memo = {}
        for e in pairs:
            spec = specs[e["spec_id"]]
            kind = spec["solver"]
            n[kind] += 1
            pa, _ = port_of(doc, e["a"])
            pb, _ = port_of(doc, e["b"])
            S, E = pk["clip_span_mm"][kind], pk["clip_end_mm"]
            if math.dist(pa, pb) <= 2 * E + S:
                continue
            if spec["id"] not in memo:
                memo[spec["id"]] = islands(doc, pk, spec)
            w = unsatisfiable(memo[spec["id"]], pa, pb, S, E)
            if w:
                unsat[kind] += 1
                why[kind + "/" + w] = why.get(kind + "/" + w, 0) + 1
    print("pairs", n, "unsat", unsat, "total", sum(unsat.values()))
    print(dict(sorted(why.items())))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "rows"
    if mode == "rows":
        cmd_rows(sys.argv[2] if len(sys.argv) > 2 else os.path.join(BENCH, "report.head-8a1d8b5.json"))
    elif mode == "all":
        cmd_all()
    elif mode == "unsat":
        cmd_unsat()
    else:
        print(__doc__)
        sys.exit(2)
