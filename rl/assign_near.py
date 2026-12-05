"""The near pairs of a candidate pool: the only pairs whose verdict the pair table has to ask the kernel for
(docs/orders/m0b-scale-order.md). numpy and the standard library; no kernel, no file but the pool.

PairwiseCandidates (kernel/src/session.cpp) tiers a pair of candidates: tier 0 is the far-box pass, tier 1 the
per-segment-box pass, both of them a pass; a pair of the same redundancy group (C-SEP) and a waste-potable pair
(C-SEG's waste-over-potable rule reads the plan-view gap) skip those tiers and go to the verifier. This module finds,
without the kernel and without any miss, the pairs that tier 1 does not pass:

  near(n, q)   some segment box of n and some segment box of q have a Euclidean gap below
               far = clearance(sys n, sys q) + eps + 1 mm          (the kernel's own far, kPairFarMm = 1)
  group(n, q)  the two candidates carry the same redundancy group
  plan(n, q)   one is a waste run and the other a potable run, and their plan-view box gap is below
               clearance(waste, potable) + eps + 1 mm

Every segment box here contains the kernel's: the chord box of the segment grown by od/2 + the arc's sagitta + 0.5 mm
(the kernel grows the box of the arc's own pieces by od/2 + 0.01 mm, and every piece vertex lies on the arc, which
lies within one sagitta of its chord). A bigger box has a smaller gap, so a pair this module calls far is far for the
kernel too and is tier 0 or 1: a pass. The converse does not hold and does not need to: a pair this module keeps may
be a pass in the kernel, it is only asked. The kernel's table over the kept pairs and the dense table agree on every
kept row (it is the same code on the same pair); the omitted rows are the dense table's passes (G-S1 of the order)."""
import math
import time

import numpy as np

PAD_MM = 0.5          # over the kernel's piece sag (0.01 mm), for the boxes only
CELL_MM = 2000.0      # grid cell of the broad phase


def _arc_sag(a, b, c, radius):
    """Sagitta of the arc from a to b about centre c (mm). Whole radius when the arc is not under a half turn."""
    if radius <= 0:
        return 0.0
    va = (a[0] - c[0], a[1] - c[1], a[2] - c[2])
    vb = (b[0] - c[0], b[1] - c[1], b[2] - c[2])
    na = math.sqrt(va[0] ** 2 + va[1] ** 2 + va[2] ** 2)
    nb = math.sqrt(vb[0] ** 2 + vb[1] ** 2 + vb[2] ** 2)
    if na < 1e-9 or nb < 1e-9:
        return radius
    cosv = (va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2]) / (na * nb)
    cosv = max(-1.0, min(1.0, cosv))
    theta = math.acos(cosv)
    if theta >= math.pi - 1e-6:
        return max(na, nb, radius)
    return max(na, nb, radius) * (1.0 - math.cos(0.5 * theta))


def segment_boxes(pool, od_of_spec):
    """(mn (N,3), mx (N,3), cand (N,)) of every segment of every candidate of the pool, each grown by od/2 + sag + PAD."""
    mn, mx, cd = [], [], []
    pairs = pool["pairs"]
    for c in pool["cands"]:
        rad = 0.5 * od_of_spec[pairs[c["pair"]]["spec"]]
        for s in c["segs"]:
            a, b = s["a"], s["b"]
            sag = _arc_sag(a, b, s["arc_center"], s["radius"]) if s["kind"] == "arc" else 0.0
            m = rad + sag + PAD_MM
            mn.append((min(a[0], b[0]) - m, min(a[1], b[1]) - m, min(a[2], b[2]) - m))
            mx.append((max(a[0], b[0]) + m, max(a[1], b[1]) + m, max(a[2], b[2]) + m))
            cd.append(c["id"])
    return np.array(mn, float), np.array(mx, float), np.array(cd, np.int64)


def _grid_groups(mn, mx, margin, dims):
    """Entries (cell key, box index) of the broad phase, sorted by cell: every box registered in every cell its
    `margin`-grown box overlaps (dims 3: x y z, dims 2: x y)."""
    lo = np.floor((mn[:, :dims] - 0.5 * margin) / CELL_MM).astype(np.int64)
    hi = np.floor((mx[:, :dims] + 0.5 * margin) / CELL_MM).astype(np.int64)
    span = hi - lo + 1
    off = 1 << 20
    keys, idx = [], []
    n = mn.shape[0]
    count = np.prod(span, axis=1)
    rep = np.repeat(np.arange(n), count)
    # the k-th cell of box i, k in [0, count_i): mixed-radix digits of k over span_i
    start = np.cumsum(count) - count
    k = np.arange(rep.size) - np.repeat(start, count)
    cell = np.zeros(rep.size, np.int64)
    rest = k.copy()
    for d in range(dims):
        sp = span[rep, d]
        cell = cell * (1 << 21) + (lo[rep, d] + rest % sp + off)
        rest //= sp
    order = np.argsort(cell, kind="stable")
    return cell[order], rep[order]


def _box_gap(mn, mx, i, j, dims):
    """Euclidean gap of boxes i[k], j[k] over the first `dims` axes."""
    d = np.maximum(0.0, np.maximum(mn[i, :dims] - mx[j, :dims], mn[j, :dims] - mx[i, :dims]))
    return np.sqrt((d * d).sum(axis=1))


def _flag(mn, mx, cd, run_of_cand, far_of_boxes, dims, margin, subset=None, stats=None):
    """Candidate pairs (lo, hi) with a segment-box pair under its far. `far_of_boxes(i, j)` gives the far per box pair.
    `subset`: box indices to look at (default all)."""
    sel = np.arange(mn.shape[0]) if subset is None else subset
    cell, rep = _grid_groups(mn[sel], mx[sel], margin, dims)
    rep = sel[rep]
    out = []
    bounds = np.flatnonzero(np.diff(cell)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [cell.size]))
    n_test = 0
    for s, e in zip(starts, ends):
        m = e - s
        if m < 2:
            continue
        boxes = rep[s:e]
        step = max(1, 4_000_000 // m)
        for r0 in range(0, m, step):
            ia, ib = np.meshgrid(np.arange(r0, min(m, r0 + step)), np.arange(m), indexing="ij")
            ia, ib = ia.ravel(), ib.ravel()
            keep = ia < ib
            i, j = boxes[ia[keep]], boxes[ib[keep]]
            ci, cj = cd[i], cd[j]
            diff = run_of_cand[ci] != run_of_cand[cj]
            i, j, ci, cj = i[diff], j[diff], ci[diff], cj[diff]
            if i.size == 0:
                continue
            n_test += i.size
            near = _box_gap(mn, mx, i, j, dims) < far_of_boxes(i, j)
            if near.any():
                a, b = ci[near], cj[near]
                out.append(np.minimum(a, b) * (1 << 32) + np.maximum(a, b))
    if stats is not None:
        stats["tests"] = stats.get("tests", 0) + n_test
        stats["entries"] = stats.get("entries", 0) + int(cell.size)
    if not out:
        return np.zeros(0, np.int64)
    return np.unique(np.concatenate(out))


def near_pairs(pool, od_of_spec, sys_of_run, clearance, eps, group_of_cand=None, far_mm=1.0):
    """The unordered candidate pairs (lo, hi), lo < hi, of different runs that the pair table has to ask the kernel for.
    sys_of_run: run (pool pair index) -> system name. clearance[a][b]: the pack's segregation table (mm).
    group_of_cand: candidate id -> redundancy group (the `groups` payload of PairwiseCandidates), or None.
    Returns (array of [lo, hi] rows, stats)."""
    t0 = time.perf_counter()
    cands = pool["cands"]
    n_cand = len(cands)
    run_of_cand = np.array([c["pair"] for c in cands], np.int64)
    sysname = sorted({s for s in sys_of_run.values()})
    sidx = {s: k for k, s in enumerate(sysname)}
    far_tab = np.zeros((len(sysname), len(sysname)))
    for a in sysname:
        for b in sysname:
            far_tab[sidx[a], sidx[b]] = clearance.get(a, {}).get(b, 0.0) + eps + far_mm
    sys_of_cand = np.array([sidx[sys_of_run[c["pair"]]] for c in cands], np.int64)
    mn, mx, cd = segment_boxes(pool, od_of_spec)
    stats = {"cands": n_cand, "segs": int(mn.shape[0])}
    fmax = float(far_tab.max())

    def far3(i, j):
        return far_tab[sys_of_cand[cd[i]], sys_of_cand[cd[j]]]

    keys = [_flag(mn, mx, cd, run_of_cand, far3, 3, fmax, stats=stats)]
    stats["near"] = int(keys[0].size)
    if "water_waste" in sidx and "water_potable" in sidx:
        w, p = sidx["water_waste"], sidx["water_potable"]
        pw = float(far_tab[w, p])
        sub = np.flatnonzero(np.isin(sys_of_cand[cd], (w, p)))

        def far_plan(i, j):
            wp = ((sys_of_cand[cd[i]] == w) & (sys_of_cand[cd[j]] == p)) | ((sys_of_cand[cd[i]] == p) & (sys_of_cand[cd[j]] == w))
            return np.where(wp, pw, -1.0)

        keys.append(_flag(mn, mx, cd, run_of_cand, far_plan, 2, pw, subset=sub, stats=stats))
        stats["plan"] = int(keys[-1].size)
    if group_of_cand:
        by = {}
        for cid, g in group_of_cand.items():
            by.setdefault(g, []).append(int(cid))
        gk = []
        for g, ids in by.items():
            ids.sort()
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    if run_of_cand[ids[x]] != run_of_cand[ids[y]]:
                        gk.append(ids[x] * (1 << 32) + ids[y])
        keys.append(np.array(sorted(set(gk)), np.int64))
        stats["group"] = int(keys[-1].size)
    allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    out = np.stack([allk >> 32, allk & 0xFFFFFFFF], axis=1)
    stats["kept"] = int(out.shape[0])
    same = sum(int(v) * (int(v) - 1) // 2 for v in np.bincount(run_of_cand))
    stats["of"] = n_cand * (n_cand - 1) // 2 - same   # the cross-run unordered pairs the dense table has
    stats["wall"] = round(time.perf_counter() - t0, 2)
    return out, stats
