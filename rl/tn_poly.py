"""Python replica of traynet.cpp eval_poly, append_contrib, tn_seq_of.

  python rl/tn_poly.py ROWS.jsonl GRAPHS.jsonl

Every labeled sequence must come back ok, with the same corners and len/cost within 1e-6 mm.
Refuses testA/testB paths unless --allow-test (the held-out splits are read once, by rl/tn_test.py).
"""
import json
import math
import sys

PI = 3.14159265358979323846
_TEST = ("testA", "testB", "tn1-testA", "tn1-testB")


def refuse(path, allow=False):
    if allow:
        return
    parts = str(path).replace("\\", "/").split("/")
    if any(p in _TEST for p in parts):
        raise SystemExit("refusing test path: " + str(path))


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def len2(a):
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def length(a):
    return math.sqrt(len2(a))


def normed(a):
    L = length(a)
    if L > 0.0:
        return (a[0] / L, a[1] / L, a[2] / L)
    return (0.0, 0.0, 0.0)


def clampd(v, a, b):
    return a if v < a else (b if v > b else v)


def xyz(p):
    return (float(p[0]), float(p[1]), float(p[2]))


def eval_poly(raw, R, keep, complete):
    """Same control flow as traynet.cpp eval_poly. Returns ok, len, corners, simp."""
    pts = []
    for p in raw:
        if not pts or len2(sub(p, pts[-1])) > 1e-12:
            pts.append(p)
    if len(pts) < 2:
        return False, 0.0, 0, []
    simp = [pts[0]]
    last = len(pts) - 1
    i = 1
    while i < last:
        u = sub(pts[i], simp[-1])
        v = sub(pts[i + 1], pts[i])
        if len2(u) < 1e-16 or len2(v) < 1e-16:
            i += 1
            continue
        if math.acos(clampd(dot(normed(u), normed(v)), -1.0, 1.0)) < 0.02:
            i += 1
            continue
        simp.append(pts[i])
        i += 1
    simp.append(pts[-1])
    n = len(simp)
    T = [0.0] * n
    i = 1
    while i + 1 < n:
        u = normed(sub(simp[i], simp[i - 1]))
        v = normed(sub(simp[i + 1], simp[i]))
        ang = math.acos(clampd(dot(u, v), -1.0, 1.0))
        T[i] = 1e300 if ang >= PI - 1e-9 else R * math.tan(0.5 * ang)
        i += 1
    total = 0.0
    ok = True
    e = 0
    while e + 1 < n:
        L = length(sub(simp[e + 1], simp[e]))
        total += L
        room = 0.999 * L
        if e == 0 or (complete and e + 2 == n):
            room = min(room, L - keep)
        if T[e] + T[e + 1] > room:
            ok = False
        e += 1
    return ok, total, n - 2, simp


def dup_key(simp):
    return tuple((round(p[0], 6), round(p[1], 6), round(p[2], 6)) for p in simp)


def prepare(g):
    nA = int(g["n_island"])
    nB = nA + 1
    nN = nB + 1
    edges = [None] * len(g["edges"])
    for e in g["edges"]:
        edges[int(e["i"])] = {
            "i": int(e["i"]),
            "a": int(e["a"]),
            "b": int(e["b"]),
            "kind": e["kind"],
            "pa": xyz(e["pa"]),
            "pb": xyz(e["pb"]),
            "u_est": float(e["u_est"]),
            "los": int(e["los"]),
        }
    if any(e is None for e in edges):
        raise SystemExit("gap in edge index")
    adj = [[] for _ in range(nN)]
    for e in edges:
        adj[e["a"]].append(e["i"])
        adj[e["b"]].append(e["i"])
    legs = {}
    for v, e1, e2, los, ln in g["legs"]:
        e1, e2 = int(e1), int(e2)
        if e1 > e2:
            e1, e2 = e2, e1
        legs[(int(v), e1, e2)] = (int(los), float(ln))
    nodes = [None] * nN
    for n in g["nodes"]:
        nodes[int(n["i"])] = n
    pA = xyz(g["ports"]["a"]["p"])
    sA = xyz(g["ports"]["a"]["s"])
    pB = xyz(g["ports"]["b"]["p"])
    sB = xyz(g["ports"]["b"]["s"])
    return {
        "edges": edges,
        "adj": adj,
        "legs": legs,
        "nodes": nodes,
        "nA": nA,
        "nB": nB,
        "nN": nN,
        "pA": pA,
        "sA": sA,
        "pB": pB,
        "sB": sB,
        "R": float(g["R"]),
        "keep": float(g["keep"]),
        "bend": float(g["bend_extra"]),
        "span": float(g["span"]),
        "D": length(sub(pB, pA)),
        "scene": g["scene"],
        "pair": int(g["pair"]),
        "split": g["split"],
        "graph_fp": g["graph_fp"],
    }


def _other(E, u):
    return E["b"] if E["a"] == u else E["a"]


def append_contrib(P, E, u, v, raw):
    pu = E["pa"] if E["a"] == u else E["pb"]
    pv = E["pa"] if E["a"] == v else E["pb"]
    if u == P["nA"]:
        raw.append(pv)
        return
    raw.append(pu)
    if v == P["nB"]:
        raw.append(P["sB"])
        raw.append(P["pB"])
        return
    raw.append(pv)


def walk(P, edge_ids):
    """Simple path from port A. Returns (nodes, raw) or (None, why)."""
    nA, nB, nN = P["nA"], P["nB"], P["nN"]
    nE = len(P["edges"])
    if not edge_ids:
        return None, "PATH"
    seen = [0] * nN
    u = nA
    seen[u] = 1
    nodes = [u]
    for ei in edge_ids:
        ei = int(ei)
        if ei < 0 or ei >= nE:
            return None, "PATH"
        E = P["edges"][ei]
        if E["a"] != u and E["b"] != u:
            return None, "PATH"
        v = _other(E, u)
        if v < 0 or v >= nN or seen[v]:
            return None, "PATH"
        seen[v] = 1
        nodes.append(v)
        u = v
    raw = [P["pA"], P["sA"]]
    u = nA
    for ei in edge_ids:
        E = P["edges"][int(ei)]
        v = _other(E, u)
        append_contrib(P, E, u, v, raw)
        u = v
    return (nodes, raw), None


def seq_of(P, edge_ids, complete=True):
    """tn_seq_of when complete and the path ends at port B. Prefixes pass complete=False."""
    got, why = walk(P, edge_ids)
    if got is None:
        return {"ok": False, "why": why, "len": 0.0, "cost": 0.0, "corners": 0, "simp": (), "pts": ()}
    nodes, raw = got
    if complete and nodes[-1] != P["nB"]:
        return {"ok": False, "why": "PATH", "len": 0.0, "cost": 0.0, "corners": 0, "simp": (), "pts": ()}
    done = True if complete else nodes[-1] == P["nB"]
    ok, ln, corners, simp = eval_poly(raw, P["R"], P["keep"], done)
    return {
        "ok": ok,
        "why": "" if ok else "ROOM",
        "len": ln,
        "cost": ln + P["bend"] * corners,
        "corners": corners,
        "simp": simp,
        "pts": raw,
        "nodes": nodes,
    }


def travel_dir(P, E, u, v):
    if E["kind"] == "port" and E["b"] == P["nA"]:
        d = sub(E["pa"], P["sA"]) if u == P["nA"] else sub(P["sA"], E["pa"])
    elif E["kind"] == "port" and E["b"] == P["nB"]:
        d = sub(P["sB"], E["pa"]) if v == P["nB"] else sub(E["pa"], P["sB"])
    else:
        d = sub(E["pb"], E["pa"])
        if u != E["a"]:
            d = (-d[0], -d[1], -d[2])
    return normed(d)


def seq_stats(P, edge_ids, ln, corners):
    """corners, len/D, n_los0, n_hop, n_edge. n_los0 counts edges and legs whose los is 0."""
    D = P["D"] if P["D"] > 0.0 else 1.0
    n_hop = 0
    n_los0 = 0
    u = P["nA"]
    nodes = [u]
    for ei in edge_ids:
        ei = int(ei)
        E = P["edges"][ei]
        if E["los"] == 0:
            n_los0 += 1
        if E["kind"] == "hop":
            n_hop += 1
        u = _other(E, u)
        nodes.append(u)
    for i in range(len(edge_ids) - 1):
        v = nodes[i + 1]
        if v >= P["nA"]:
            continue
        e1, e2 = int(edge_ids[i]), int(edge_ids[i + 1])
        if e1 > e2:
            e1, e2 = e2, e1
        los, _ln = P["legs"][(v, e1, e2)]
        if los == 0:
            n_los0 += 1
    return (float(corners), ln / D, float(n_los0), float(n_hop), float(len(edge_ids)))


def leg_feat(P, u, e_in, e_out, u_prev, v_next):
    e1, e2 = (e_in, e_out) if e_in < e_out else (e_out, e_in)
    los, ln = P["legs"][(u, e1, e2)]
    d_in = travel_dir(P, P["edges"][e_in], u_prev, u)
    d_out = travel_dir(P, P["edges"][e_out], u, v_next)
    return (float(los), ln / P["R"], dot(d_in, d_out))


def legal(P, u, visited, raw):
    """Edges the mask allows: unvisited node, not back to port A, port-kind off port A, eval_poly."""
    out = []
    for ei in P["adj"][u]:
        E = P["edges"][ei]
        v = _other(E, u)
        if v in visited or v == P["nA"]:
            continue
        if u == P["nA"] and E["kind"] != "port":
            continue
        raw2 = list(raw)
        append_contrib(P, E, u, v, raw2)
        ok, _ln, _c, _s = eval_poly(raw2, P["R"], P["keep"], v == P["nB"])
        if ok:
            out.append(ei)
    out.sort()
    return out


def load_jsonl(path, allow=False):
    refuse(path, allow)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check(rows, graphs):
    by = {(g["scene"], int(g["pair"])): g for g in graphs}
    n = ok_n = corner_bad = 0
    max_diff = 0.0
    missing = 0
    for r in rows:
        g = by.get((r["scene"], int(r["pair"])))
        if g is None:
            missing += 1
            continue
        if r.get("graph_fp") != g["graph_fp"]:
            raise SystemExit("graph_fp mismatch %s %s" % (r["scene"], r["pair"]))
        P = prepare(g)
        for s in r["seqs"]:
            n += 1
            o = seq_of(P, s["edges"], True)
            if o["ok"]:
                ok_n += 1
            if o["corners"] != int(s["corners"]):
                corner_bad += 1
            max_diff = max(max_diff, abs(o["len"] - float(s["len"])), abs(o["cost"] - float(s["cost"])))
    return {"n": n, "ok": ok_n, "corner_bad": corner_bad, "max_diff": max_diff, "missing": missing, "rows": len(rows)}


def main(argv):
    allow = "--allow-test" in argv
    args = [a for a in argv if a != "--allow-test"]
    if len(args) != 2:
        raise SystemExit(__doc__)
    refuse(args[0], allow)
    refuse(args[1], allow)
    rep = check(load_jsonl(args[0], allow), load_jsonl(args[1], allow))
    print(
        "seqs %d ok %d corner_bad %d max_diff %.3e missing %d rows %d"
        % (rep["n"], rep["ok"], rep["corner_bad"], rep["max_diff"], rep["missing"], rep["rows"])
    )
    if rep["missing"] or rep["ok"] != rep["n"] or rep["corner_bad"] or rep["max_diff"] > 1e-6:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
