"""N-6: N-4's learned generator makes on demand (docs/orders/n6-demand-order.md). The generator is N-4's OM-L unchanged
(scripts/n4_learn.py: N-2's optimistic master gen_om with N-3's verdict, the frozen pair-verdict model pq-d246dac3f9fb9b33
for the q of a pair whose verdict it does not know); OM-G is N-3's (q off). What changes is where a made candidate comes
from. N-1 to N-5 built the union pool of every slot first (N-1's u1 beyond B: 21.4 h of kernel time a 100-run cell on
average, 7.0 to 36.8 h on the 22 opened cells) and the generator read what it made out of it. Here the kernel builds only
what the generator makes: CandidatePool with `slots` (the N-6 kernel option: the named [pair, seq, slot, layer] keys
only, each solved and verified alone as the full pool does) and PairwiseCandidates on the near pairs between what was
made and what is built.

A run is (mode, backend, arm), RUNS:
  mode u1     the slots are N-1's union pool's candidates (N-1 to N-5's information model: every slot's facts are known,
              and which slots have a candidate); the start is N-1's ceiling of B (sol_b); the budget 2 b*
  mode real   the slots are every slot the union pool's options enumerate (enum_keys); the generator does not know which
              of them have a candidate: a slot the backend builds none for is refused, costs an attempt (it is in the
              order), leaves the generator's slots and is never offered again; the start is M-0b's best known solution of
              B (BK, m0b.m1.json); the budget b_r = runs - BK's routed (it needs no union pool)
  backend u1     the candidates and the rows are N-1's union pool's and table's (a slot they lack: U1_ABSENT)
  backend kernel the kernel builds them, in shards by run; the rows of a batch are the near pairs (rl/assign_near.py) of the
                 built candidates with one of the batch at an end, both orders, through PairwiseCandidates (m0b_table)
  uL uG (u1, u1)  must be N-4's OM-L and N-3's OM-G, order and path, up to 2 b*            (G-E)
  sL sG (real, u1), rL rG (real, kernel)  rL must be sL, and what the kernel built N-1's union pool and table (G-K)
B, its rows and BK are M-0b's (pool l2, table n1): both paths have them. A made candidate's data is the backend's, with its
id the run's; a path the run has built already (B or made) is refused as DUP (on demand keeps the first; N-1's pools have
no duplicate). Nothing else of a slot is known until it is made (an unmade slot's entry holds its key only).

  python scripts/n6_demand.py stage <cell>
  python scripts/n6_demand.py make <cell> <run> [--shards 8]
  python scripts/n6_demand.py read <cell> <run|pub|pubG> [--tl 600] [--workers 8] [--seed 1]
  python scripts/n6_demand.py check <cell>
  python scripts/n6_demand.py gate
  python scripts/n6_demand.py verify <cell> <run>
  python scripts/n6_demand.py demo <cell> <run>
  python scripts/n6_demand.py decide

stage   the cell's scene files (the document, the sidecar, the groups, the scene) copied from <src>/m0b/<cell> into
        $N6_ROOT/<cell> (the kernel opens no document under a read-only root); a write-ahead log with pages is refused;
        each copy must be the bytes of <src>/n1/<cell>'s when that exists -> stage.json
make    -> n6.<run>.json (the order, its keys, accepted, refused and their codes, the made beyond the budget, the path,
        the digest, the batches, the kernel's cost), pool.<run>.json (B in M-0b's order, then every made candidate in make
        order; ids are positions) and table.<run>.json (a near table of that pool: B's rows and the rows of the made)
check   an opened cell's G-E (uL, uG against N-4's and N-3's make) and G-K (rL against sL and N-1's pool and table; rG
        against sG when both exist) -> n6.check.json; 0 only when both hold
read    CP-SAT on B and the accepted candidates of the order (the budget's attempts; --workers, wall limit --tl, --seed,
        hinted with the start; the better of the solve and the hint) -> n6.read.<run>.json and m0b.<run>.json (the
        solution and BK in the pool's ids, for z_demo_realize.py); pub and pubG read N-4's OM-L and N-3's OM-G orders cut
        at b_r on N-1's union pool (report only) -> n6.read.pub.json, n6.read.pubG.json
gate    G-E and G-K over the 22 opened cells, the report (each read at b_r, BK, ALL*, the attempts, the kernel's seconds
        against N-1's union pool's) -> gate.json
verify  the kernel's AssignCheck (m0b_run.verify) on the run's read solution and BK in the run's pool -> n6.verify.<run>.json
demo    the demo cell's steps (make, read, verify, realize, the saved file's check) gathered -> demo.<run>.json
decide  the decision row (ROWS: G-E over the 22 opened cells first, then G-K, then the demo cell's rL) -> decision.json;
        0 only for the row `demand`
Roots: <src> is SRC[cell] (build/n4 for N-4's ten fresh cells, build/n5 for N-5's twelve held-out cells, $N6_ROOT for the
demo cell); $N6_ROOT (default build/n6) for the outputs; $N6_REPO the repository (default the parent of this file's
folder). Never overwrites. Prints one JSON line."""
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("N6_REPO") or os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "rl"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)
import n5_heldout as H  # noqa: E402
import m0b_table as T  # noqa: E402
import ship_run  # noqa: E402
import assign_near  # noqa: E402

L = H.L
A, G, N3 = L.A, L.G, L.N3
N6 = os.environ.get("N6_ROOT") or os.path.join(REPO, "build", "n6")
DEMO = "f1-n100-s23"
OPENED = tuple(H.N4_FRESH) + tuple(H.HELDOUT)
SRC = dict([(c, os.path.join(REPO, "build", "n4")) for c in H.N4_FRESH]
           + [(c, os.path.join(REPO, "build", "n5")) for c in H.HELDOUT] + [(DEMO, N6)])
RUNS = {"uL": ("u1", "u1", "OM-L"), "uG": ("u1", "u1", "OM-G"), "sL": ("real", "u1", "OM-L"),
        "sG": ("real", "u1", "OM-G"), "rL": ("real", "kernel", "OM-L"), "rG": ("real", "kernel", "OM-G")}
PUB = {"pub": "OM-L", "pubG": "OM-G"}
POOL_ARGS = {"k": 4, "lanes": 3, "via_window_mm": 1500.0, "grade_waste": True, "layers": 1, "pipe_lanes": 1}   # N-1's u1
SHARDS = 8
NOT_HEADER = ("pairs", "cands", "cost", "slots")
NOT_DATA = ("id", "t_solve", "t_verify")
ABSENT = "U1_ABSENT"
DUP = "DUP"
TIMEOUTS = ("VERIFY_TIMEOUT", "EXTREMA_TIMEOUT")
ROWS = ("demand", "driver-fix", "kernel-fix", "demo-fail")


def nth(j):
    """The kernel's pool_nth: 0, 1, -1, 2, -2, ..."""
    return 0 if j == 0 else ((j + 1) // 2 if j % 2 else -(j // 2))


def enum_keys(base, lanes, layers, pipe_lanes):
    """Every slot of the union options in the kernel's build order (CandidatePool): per run, a cable's layers 0, +1, -1, ...,
    then its sequences (B's n_seq), then its slots 0, 1, -1, ...; a pipe's routes of B (its layer-0 sequences) at layer 0,
    then +1, then -1, .... A run B refused early has none. B's keys are in; a slot of B's options B has no candidate for
    (B's own failure) is not new and is left out."""
    bl = base["lanes"]
    bkeys = {A.key(c) for c in base["cands"]}
    seq0 = defaultdict(set)
    for c in base["cands"]:
        if c.get("layer", 0) == 0 and c["slot"] == 0:
            seq0[c["pair"]].add(c["seq"])
    out = []
    for pi, pr in enumerate(base["pairs"]):
        if "early" in pr:
            continue
        if pr.get("kind") == "pipe":
            for jl in range(2 * pipe_lanes + 1):
                out += [((pi, s, 0, nth(jl)), jl > 0) for s in sorted(seq0[pi])]
        else:
            for jl in range(2 * layers + 1):
                lay = nth(jl)
                for s in range(pr["n_seq"]):
                    out += [((pi, s, nth(j), lay), lay != 0 or abs(nth(j)) > bl) for j in range(2 * lanes + 1)]
    keys = [k for k, new in out if new or k in bkeys]
    if len(set(keys)) != len(keys) or bkeys - set(keys):
        sys.exit("the enumeration repeats a key or lacks a candidate of B")
    return keys


def data_of(c):
    return {k: v for k, v in c.items() if k not in NOT_DATA}


def header_of(pool):
    return {k: v for k, v in pool.items() if k not in NOT_HEADER}


def near_inputs(d, cell, pool):
    """m0b_table.ship_inputs on the files of d (the staged cell): (sys_of_run, od_of_spec, pack, groups {cand id: group})."""
    scene = A.load(os.path.join(d, cell + ".scene.json"))
    pack = A.load(os.path.join(N3.PACKS, scene["pack"] + ".json"))
    specs = {s["name"]: s for s in scene["specs"]}
    side = A.load(os.path.join(d, cell + ".obrussa.pairs.json"))["pairs"]
    sys_of_run = {i: specs[scene["cables"][i]["spec"]]["sys"] for i in range(len(side))}
    od_of_spec = {pr["spec_id"]: specs[scene["cables"][i]["spec"]]["od_mm"] for i, pr in enumerate(side)}
    tag_group = {t: g for g, tags in A.load(os.path.join(d, cell + ".groups.json"))["groups"].items() for t in tags}
    g_of_pair = {i: tag_group[p["tag"]] for i, p in enumerate(side) if p["tag"] in tag_group}
    groups = {c["id"]: g_of_pair[c["pair"]] for c in pool["cands"] if c["pair"] in g_of_pair}
    return sys_of_run, od_of_spec, pack, groups


# -- the backends ------------------------------------------------------------------------------------------------------
class U1Backend:
    """N-1's union pool and table: a slot's candidate is the pool's of its key (ABSENT when it has none), the rows of made
    candidates the table's."""
    name = "u1"

    def __init__(self, cell, union_dir=None):
        d = union_dir if union_dir is not None else os.path.join(SRC[cell], "n1", cell)
        self.files = {"u1": os.path.join(d, "pool.u1.json"), "v1": os.path.join(d, "table.v1.json")}
        self.pool, _tab, self.fail = A.pool_table(d, "u1", "v1")
        self.at = {A.key(c): c for c in self.pool["cands"]}
        self.adj = A.adjacency(self.fail)
        self.calls = {"build": 0, "rows": 0}

    def header(self):
        return header_of(self.pool)

    def keys(self):
        return [A.key(c) for c in self.pool["cands"]]

    def build(self, keys):
        self.calls["build"] += 1
        return {k: ("data", data_of(self.at[k])) if k in self.at else ("code", ABSENT) for k in keys}

    def rows(self, dc, acc):
        self.calls["rows"] += 1
        uid = {c: self.at[dc.keys[c]]["id"] for c in dc.built}
        back = {u: c for c, u in uid.items()}
        out = {}
        for c in acc:
            for ue in sorted(self.adj.get(uid[c], ())):
                e = back.get(ue)
                if e is None:
                    continue
                for a, b in ((c, e), (e, c)):
                    w = self.fail.get((uid[a], uid[b]))
                    if w is not None:
                        out[(a, b)] = w
        return out, {}

    def report(self):
        return {"calls": self.calls}


class KernelBackend:
    """The kernel: CandidatePool with slots (POOL_ARGS, the keys of a batch dealt to `shards` processes by run) and
    PairwiseCandidates on the near rows of a batch (m0b_table.deal and ask_kernel, `shards` at a time). Every kernel file
    stays in `work`."""
    name = "kernel"

    def __init__(self, cell, work, shards=SHARDS):
        self.cell, self.work, self.shards = cell, work, shards
        self.scene = os.path.join(N6, cell, cell + ".obrussa")
        self.files = {"exe": ship_run.EXE} if os.path.exists(ship_run.EXE) else {}
        self.n_pool = self.n_rows = 0
        self.cost = {}
        self.tiers, self.t_tier = [0] * 5, [0.0] * 5
        self.rows_asked = self.n_timeout = 0
        self.wall = {"pool": 0.0, "rows": 0.0}
        self.proc_s = 0.0
        self.peak_mb = 0.0
        self.near_s = 0.0

    def pool_call(self, out, slots):
        payload = dict({"path": ship_run.fwd(self.scene), "out": ship_run.fwd(out)}, **POOL_ARGS)
        payload["slots"] = [list(k) for k in slots]
        if len(json.dumps(payload)) > T.MAX_ARG:
            sys.exit("the payload is %d characters; more shards" % len(json.dumps(payload)))
        _ans, wall, peak = ship_run.kernel_retry("CandidatePool", payload)
        p = A.load(out)
        if [tuple(r["key"]) for r in p.get("slots", ())] != [tuple(k) for k in slots] or "slots" not in p:
            sys.exit("%s: the kernel's slots are not the ones asked" % out)
        return p, wall, peak

    def add_cost(self, cost):
        for k, v in cost.items():
            if isinstance(v, (int, float)):
                self.cost[k] = max(self.cost.get(k, 0), v) if k == "cells_max" else self.cost.get(k, 0) + v

    def header(self):
        p, wall, peak = self.pool_call(os.path.join(self.work, "header.json"), [])
        if p["cands"] or any(pr.get("early") != "skipped" for pr in p["pairs"]):
            sys.exit("a pool of no slot built something")
        self.proc_s += wall
        self.peak_mb = max(self.peak_mb, peak)
        return header_of(p)

    def build(self, keys):
        self.n_pool += 1
        by = defaultdict(list)
        for k in keys:
            by[k[0]].append(k)
        runs = sorted(by)
        n = min(self.shards, len(runs))
        part = [[k for r in runs[s::n] for k in by[r]] for s in range(n)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(lambda s: self.pool_call(os.path.join(self.work, "pool.b%03d.s%d.json" % (self.n_pool, s)),
                                                       part[s]), range(n)))
        self.wall["pool"] += time.perf_counter() - t0
        got = {}
        for p, wall, peak in res:
            self.proc_s += wall
            self.peak_mb = max(self.peak_mb, peak)
            self.add_cost(p["cost"])
            for r in p["slots"]:
                k = tuple(r["key"])
                if "id" in r:
                    c = p["cands"][r["id"]]
                    if A.key(c) != k:
                        sys.exit("the kernel's candidate %d is not of the key %s" % (r["id"], k))
                    got[k] = ("data", data_of(c))
                else:
                    got[k] = ("code", r["code"])
        return got

    def rows(self, dc, acc):
        self.n_rows += 1
        pool = {k: v for k, v in dc.union.items() if k != "cands"}
        pool["cands"] = [dict(dc.union["cands"][c], id=i) for i, c in enumerate(dc.built)]
        pos = {c: i for i, c in enumerate(dc.built)}
        sys_of_run, od_of_spec, pack, groups = near_inputs(dc.d, dc.cell, pool)
        t0 = time.perf_counter()
        kept, _st = assign_near.near_pairs(pool, od_of_spec, sys_of_run, pack["segregation_mm"], pack["eps_mm"], groups)
        self.near_s += time.perf_counter() - t0
        mine = {pos[c] for c in acc}
        ordered = []
        for lo, hi in kept.tolist():
            if lo in mine or hi in mine:
                ordered += [(lo, hi), (hi, lo)]
        n = max(1, min(self.shards, len(ordered)))
        sr, so = T.deal(ordered, groups, n, 1)
        scene_f = ship_run.fwd(self.scene)
        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            res = list(ex.map(lambda s: T.ask_kernel(scene_f, pool, sr[s], groups, so[s],
                                                     os.path.join(self.work, "near.r%03d.s%d.json" % (self.n_rows, s)),
                                                     os.path.join(self.work, "pairs.r%03d.s%d.json" % (self.n_rows, s))),
                              range(n)))
        self.wall["rows"] += time.perf_counter() - t1
        out, got = {}, 0
        for tab, wall, peak in res:
            self.proc_s += wall
            self.peak_mb = max(self.peak_mb, peak)
            self.n_timeout += tab["n_timeout"]
            for t in range(5):
                self.tiers[t] += tab["n_t%d" % t]
                self.t_tier[t] += tab["t_t%d" % t]
            for a, b, ok, _tier, why, _dt in tab["rows"]:
                got += 1
                if not ok:
                    out[(dc.built[a], dc.built[b])] = why
        if got != len(ordered):
            sys.exit("asked %d rows, got %d" % (len(ordered), got))
        self.rows_asked += len(ordered)
        return out, {"asked": len(ordered)}

    def report(self):
        return {"pool_calls": self.n_pool, "row_calls": self.n_rows, "shards": self.shards,
                "wall_s": {k: round(v, 1) for k, v in self.wall.items()}, "proc_s": round(self.proc_s, 1),
                "peak_mb": round(self.peak_mb), "near_s": round(self.near_s, 1), "rows_asked": self.rows_asked,
                "tiers": self.tiers, "t_tier": [round(x, 3) for x in self.t_tier], "n_timeout": self.n_timeout,
                "cost": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(self.cost.items())}}


# -- the cell on demand ------------------------------------------------------------------------------------------------
class DemandCell:
    """What n2_gen.Cell is to Known, KnownG, KnownL, Meta and Feat, on demand: the mode's slots (ids 0.. in the mode's
    order), B's data and rows from M-0b's pool and table, an unmade slot's key only; build(batch) makes."""

    def __init__(self, cell, mode, backend, base_dir=None):
        self.cell, self.mode, self.backend = cell, mode, backend
        src = SRC.get(cell)
        self.d = os.path.join(N6, cell)
        self.m0b = base_dir if base_dir is not None else os.path.join(src, "m0b", cell)
        self.files = {"base": os.path.join(self.m0b, "pool.l2.json"), "btab": os.path.join(self.m0b, "table.n1.json"),
                      "bk": os.path.join(self.m0b, "m0b.m1.json")}
        self.base, _btab, bfail = A.pool_table(self.m0b, "l2", "n1")
        if any(c["id"] != i for i, c in enumerate(self.base["cands"])):
            sys.exit("%s: M-0b's ids are not its order" % cell)
        hdr = backend.header()
        self.header = hdr
        if mode == "u1":
            keys = backend.keys()
            n1 = os.path.join(src, "n1", self.cell)
            self.files["ceil"] = os.path.join(n1, "n1.ceil.u1.json")
            self.files["tgen"] = os.path.join(n1, "n1.tgen.u1.json")
        elif mode == "real":
            keys = enum_keys(self.base, hdr["lanes"], hdr["layers"], hdr["pipe_lanes"])
        else:
            sys.exit("no mode %r" % mode)
        self.files.update(backend.files)
        self.keys = [tuple(k) for k in keys]
        self.id_of = {k: i for i, k in enumerate(self.keys)}
        if len(self.id_of) != len(self.keys):
            sys.exit("%s: a key twice" % cell)
        bat = {A.key(c): c for c in self.base["cands"]}
        cands = []
        for i, k in enumerate(self.keys):
            c = dict(bat[k]) if k in bat else {"pair": k[0], "seq": k[1], "slot": k[2], "layer": k[3]}
            c["id"] = i
            cands.append(c)
        self.union = dict(hdr)
        self.union["pairs"] = [dict(p) for p in self.base["pairs"]]
        self.union["cands"] = cands
        self.n = len(cands)
        self.K = A.kinds(self.union, self.base["lanes"])
        if {self.keys[c] for c in range(self.n) if self.K[c] == 0} != set(bat):
            sys.exit("%s: the slots of B's options are not B" % cell)
        self.run_of = [k[0] for k in self.keys]
        self.layer = [k[3] for k in self.keys]
        self.runs = list(range(len(self.union["pairs"])))
        self.base_ids = [c for c in range(self.n) if self.K[c] == 0]
        self.X = [c for c in range(self.n) if self.K[c] != 0]
        self.extras_of = defaultdict(list)
        for c in self.X:
            self.extras_of[self.run_of[c]].append(c)
        self.parent = A.parents(self.union, self.K, self.base["lanes"])
        self.P = [c if self.K[c] == 0 else self.parent.get(c) for c in range(self.n)]
        self.bid = {b["id"]: self.id_of[A.key(b)] for b in self.base["cands"]}
        self.ufail = {(self.bid[a], self.bid[b]): w for (a, b), w in sorted(bfail.items())}
        self.adj = A.adjacency(self.ufail)
        self.built = [self.bid[b["id"]] for b in self.base["cands"]]       # B in M-0b's order, then the made
        self.built_of = defaultdict(list)
        for c in self.built:
            self.built_of[self.run_of[c]].append(c)
        bk = A.load(self.files["bk"])
        self.bk = sorted(self.bid[c] for c in bk["methods"][bk["bk"]["method"]]["sol"])
        self.bk_routed = bk["bk"]["routed"]
        if len(self.bk) != self.bk_routed:
            sys.exit("%s: BK's solution is not its count" % cell)
        if mode == "u1":
            self.ceil, self.tgen = A.load(self.files["ceil"]), A.load(self.files["tgen"])
            if (self.ceil["pool"], self.ceil["table"], self.tgen["pool"], self.tgen["table"]) != ("u1", "v1") * 2:
                sys.exit("N-1's outputs of %s were made from another pool or table" % cell)
            self.budget, self.bname, self.start_from = 2 * self.tgen["b_star"], "2b*", "n1.ceil sol_b"
        else:
            self.ceil, self.tgen = {"sol_b": list(self.bk)}, None
            self.budget, self.bname, self.start_from = len(self.runs) - self.bk_routed, "b_r", "m0b bk"
        self.batches = []

    def build(self, batch):
        """Make the batch (ids of unmade slots): the backend's candidate of each, DUP for a path its run has built, then
        the rows between the accepted ones and every built candidate. {id: None (made) or its code}."""
        t0 = time.perf_counter()
        keys = [self.keys[c] for c in batch]
        got = self.backend.build(keys)
        res, acc = {}, []
        for c, k in zip(batch, keys):
            kind, v = got[k]
            if kind == "code":
                res[c] = v
                continue
            if A.key(v) != k:
                sys.exit("%s: the backend's candidate is not of the key %s" % (self.cell, k))
            r = self.run_of[c]
            if any(self.union["cands"][e]["segs"] == v["segs"] for e in self.built_of[r]):
                res[c] = DUP
                continue
            data = dict(v)
            data["id"] = c
            self.union["cands"][c] = data
            self.built.append(c)
            self.built_of[r].append(c)
            acc.append(c)
            res[c] = None
        t1 = time.perf_counter()
        rows, info = self.backend.rows(self, acc) if acc else ({}, {})
        for (a, b), w in rows.items():
            self.ufail[(a, b)] = w
            self.adj[a].add(b)
            self.adj[b].add(a)
        self.batches.append(dict({"batch": len(batch), "took": len(acc), "refused": len(batch) - len(acc),
                                  "fail_rows": len(rows), "build_s": round(t1 - t0, 1),
                                  "rows_s": round(time.perf_counter() - t1, 1)}, **info))
        return res

    def inputs(self):
        return {k: A.sha16(p) for k, p in sorted(self.files.items())}


class DemandKnown(L.KnownL):
    """N-4's KnownL on a DemandCell: make(c) queues c; the queue is built (DemandCell.build) before anything reads what is
    made, the order, the rows or the solve. A refused slot is in the order (an attempt), never made, and leaves the
    generator's slots (X, extras_of: its own copies)."""

    def __init__(self, cell, meta, qtab):
        self._queue, self._flushing = [], False
        super().__init__(cell, meta, qtab)
        self.X = list(cell.X)
        self.extras_of = defaultdict(list, {r: list(v) for r, v in cell.extras_of.items()})
        self.refused = {}

    @property
    def made(self):
        if self._queue and not self._flushing:
            self.flush()
        return self._made

    @made.setter
    def made(self, v):
        self._made = v

    @property
    def order(self):
        if self._queue and not self._flushing:
            self.flush()
        return self._order

    @order.setter
    def order(self, v):
        self._order = v

    def make(self, c):
        if c in self._made or c in self.refused or c in self._queue or not self.K[c]:
            raise ValueError("not an unmade new candidate: %r" % c)
        self._queue.append(c)

    def flush(self):
        batch, self._queue = self._queue, []
        if not batch:
            return
        self._flushing = True
        try:
            res = self._cell.build(batch)
            for c in batch:
                if res[c] is None:
                    G.Known.make(self, c)
                else:
                    self._order.append(c)
                    self.refused[c] = res[c]
                    self.X.remove(c)
                    self.extras_of[self.run_of[c]].remove(c)
        finally:
            self._flushing = False

    def conf(self, c):
        self.flush()
        return super().conf(c)

    def instance(self):
        self.flush()
        return super().instance()

    def solve(self, det, hint):
        self.flush()
        return super().solve(det, hint)


def run_demand(dc, meta, budget, qtab):
    """N-4's run_arm on demand: gen_om with N-2's arguments on a DemandKnown, q_learn for its prior."""
    k = DemandKnown(dc, meta, qtab)
    t0 = time.perf_counter()
    with L.learned():
        order, path = G.gen_om(k, budget, **G.OM_ARGS)
    full = list(k.order)
    return {"order": order, "made": len(full), "digest": G.digest(order), "path": path,
            "accepted": [c for c in order if c not in k.refused],
            "over": [c for c in full[len(order):] if c not in k.refused],
            "refused": [[c, k.refused[c]] for c in full if c in k.refused],
            "wall_s": round(time.perf_counter() - t0, 1), "asked": dict(sorted(k.geo.asked.items())),
            "pairs": dict(sorted(Counter(N3.vname(v) for v in k.geo.cache.values()).items())),
            "kinds": {G.NAME[kk]: n for kk, n in sorted(Counter(dc.K[x] for x in order).items())},
            "outside": k.outside, "looked": k.looked}


def model_files():
    """The frozen model and kind table (N-4's rl/data/n4), only when N-5's pins hold."""
    H.need_pinned()
    fz = L.frozen_files()
    return fz["model"], fz["kind"]


def q_table(dc, meta):
    """N-4's OM-L table over the cell's U: (qtab, its statistics, the model, Feat's numbers)."""
    mp, kp = model_files()
    model, kind = L.Model(mp), A.load(kp)
    L.model_cells_ok(dc.cell, model, kind)
    F = L.Feat(dc, meta)
    t0 = time.perf_counter()
    q = model.proba(F.X)
    pred_s = round(time.perf_counter() - t0, 1)
    tau = G.OM_ARGS["tau"]
    st = {"mean": round(float(q.mean()), 6) if len(q) else None,
          "ge_tau": round(float((q >= tau).mean()), 6) if len(q) else None}
    info = {"model": {"id": model.id, "sha256": model.sha256}, "kind_sha256": L.sha256(kp), "U": len(F.c),
            "bb": F.n_bb, "sides": F.n_side, "feat_s": F.wall_s, "pred_s": pred_s, "q": st,
            "files": {"model": mp, "kind": kp}}
    return dict(zip(F.keys(dc.n).tolist(), q.tolist())), info


# -- stage, make -------------------------------------------------------------------------------------------------------
def cmd_stage(cell):
    if cell not in SRC:
        sys.exit("%s is not a cell of this round" % cell)
    src, dst = os.path.join(SRC[cell], "m0b", cell), os.path.join(N6, cell)
    out_p = os.path.join(dst, "stage.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    wal = os.path.join(src, "%s.obrussa-wal" % cell)
    if os.path.exists(wal) and os.path.getsize(wal) > 0:
        sys.exit("pages left in the write-ahead log, a copy of the document alone would lose them: %s" % wal)
    names = [f.format(c=cell) for f in A.SCENE]
    for name in names:
        if os.path.exists(os.path.join(dst, name)):
            sys.exit("exists: %s" % os.path.join(dst, name))
    os.makedirs(dst, exist_ok=True)
    got = {}
    for name in names:
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
        got[name] = A.sha16(os.path.join(dst, name))
        if got[name] != A.sha16(os.path.join(src, name)):
            sys.exit("the copy of %s is not its bytes" % name)
    n1 = os.path.join(SRC[cell], "n1", cell)
    twin = {name: A.sha16(os.path.join(n1, name)) for name in names if os.path.exists(os.path.join(n1, name))}
    if any(got[x] != y for x, y in twin.items()):
        sys.exit("%s: the staged files are not N-1's copies" % cell)
    out = {"cell": cell, "from": src, "files": got, "n1_same": sorted(twin)}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0


def staged(cell):
    p = os.path.join(N6, cell, "stage.json")
    if not os.path.exists(p):
        sys.exit("%s is not staged" % cell)
    st = A.load(p)
    for name, h in st["files"].items():
        if name.endswith(".json") and A.sha16(os.path.join(N6, cell, name)) != h:
            sys.exit("%s: the staged %s changed" % (cell, name))
    return st


def write_pool_table(dc, run, out_dir):
    """pool.<run>.json (B in M-0b's order, then the made in make order; ids are positions) and table.<run>.json (a near
    table: the failing rows among them)."""
    pool_p, tab_p = (os.path.join(out_dir, "%s.%s.json" % (x, run)) for x in ("pool", "table"))
    pos = {c: i for i, c in enumerate(dc.built)}
    pool = dict(dc.header)
    pool["pairs"] = dc.union["pairs"]
    pool["cands"] = [dict(dc.union["cands"][c], id=i) for i, c in enumerate(dc.built)]
    A.write_new(pool_p, pool)
    fail = sorted([pos[a], pos[b], w] for (a, b), w in dc.ufail.items())
    nb = len(dc.base_ids)
    tab = {"format": "obrussa-pairs-near", "ver": 1, "ship": dc.cell, "pool": run, "pool_sha": A.sha16(pool_p),
           "n_cand": len(pool["cands"]), "fail": fail, "base": nb, "made": len(dc.built) - nb,
           "fail_bb": sum(1 for a, b, _ in fail if a < nb and b < nb), "dense": False, "audit": None}
    A.write_new(tab_p, tab)
    return pos, tab["pool_sha"]


def cmd_make(cell, run, shards=SHARDS):
    if run not in RUNS:
        sys.exit("no run %r" % run)
    mode, bname, arm = RUNS[run]
    d = os.path.join(N6, cell)
    outs = [os.path.join(d, "%s.%s.json" % (x, run)) for x in ("n6", "pool", "table")]
    for p in outs:
        if os.path.exists(p):
            sys.exit("exists: %s" % p)
    staged(cell)
    t0 = time.perf_counter()
    if bname == "u1":
        be = U1Backend(cell)
    else:
        work = os.path.join(d, run)
        if os.path.exists(work):
            sys.exit("exists: %s" % work)
        os.makedirs(work)
        be = KernelBackend(cell, work, shards)
    dc = DemandCell(cell, mode, be)
    meta = N3.Meta(dc)
    qtab, qinfo = (None, None)
    if arm == "OM-L":
        qtab, qinfo = q_table(dc, meta)
        dc.files.update(qinfo.pop("files"))
    r = run_demand(dc, meta, dc.budget, qtab)
    pos, pool_sha = write_pool_table(dc, run, d)
    keep = list(range(len(dc.base_ids))) + [pos[c] for c in r["accepted"]]
    out = {"cell": cell, "run": run, "mode": mode, "backend": bname, "arm": arm, "budget": dc.budget, "bname": dc.bname,
           "runs": len(dc.runs), "base": len(dc.base_ids), "slots": len(dc.X), "bk": dc.bk_routed,
           "b_star": dc.tgen["b_star"] if dc.tgen else None, "start": [pos[c] for c in dc.ceil["sol_b"]],
           "start_from": dc.start_from, "keys": {str(c): list(dc.keys[c]) for c in r["order"] + r["over"] +
                                                 [x for x, _ in r["refused"]]},
           "pos": dc.built, "keep": keep, "pool_sha": pool_sha, "batches": dc.batches, "backend_report": be.report(),
           "q": qinfo, "inputs": dc.inputs(), "args": {"OM": G.OM_ARGS, "pool": POOL_ARGS, "shards": shards}}
    out.update(r)                                   # wall_s: the generator's, as N-4's arm wall
    out["make_s"] = round(time.perf_counter() - t0, 1)   # the whole make: q table, generator, pool and table files
    A.write_new(outs[0], out)
    codes = Counter(w for _, w in r["refused"])
    print(json.dumps({"cell": cell, "run": run, "budget": dc.budget, "bname": dc.bname, "made": r["made"],
                      "accepted": len(r["accepted"]), "over": len(r["over"]), "refused": dict(sorted(codes.items())),
                      "digest": r["digest"], "batches": len(dc.batches), "outside": r["outside"],
                      "wall_s": r["wall_s"], "make_s": out["make_s"]}, sort_keys=True))
    return 1 if r["outside"] else 0


# -- read --------------------------------------------------------------------------------------------------------------
def solved(sol, info, keep, nb):
    return {"budget": len(keep) - nb, "routed": len(sol), "status": info["status"], "bound": info["bound"],
            "legalized": info["legalized"], "wall": info["wall"], "sol": sorted(sol)}


def cmd_read(cell, run, tl, workers, seed):
    d = os.path.join(N6, cell)
    out_p = os.path.join(d, "n6.read.%s.json" % run)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    if run in PUB:
        return read_pub(cell, run, out_p, tl, workers, seed)
    m0b_p = os.path.join(d, "m0b.%s.json" % run)
    if os.path.exists(m0b_p):
        sys.exit("exists: %s" % m0b_p)
    nr = A.load(os.path.join(d, "n6.%s.json" % run))
    pool, tab, fails = A.pool_table(d, run, run)
    if tab["pool_sha"] != nr["pool_sha"]:
        sys.exit("the pool of %s changed since make" % run)
    s, info = A.solve_set(pool, fails, nr["keep"], nr["start"], tl, workers, seed)
    K = A.kinds(pool, nr_base_lanes(cell))
    out = {"cell": cell, "run": run, "budget": nr["budget"], "bname": nr["bname"], "runs": nr["runs"], "bk": nr["bk"],
           "start": len(nr["start"]), "pool_sha": nr["pool_sha"], "make_digest": nr["digest"], "tl": tl, "workers": workers,
           "seed": seed, "uses": {G.NAME[k]: n for k, n in sorted(Counter(K[x] for x in s if K[x]).items())}}
    out.update(solved(s, info, nr["keep"], nr["base"]))
    A.write_new(out_p, out)
    name = "oml" if nr["arm"] == "OM-L" else "omg"
    A.write_new(m0b_p, {"cell": cell, "runs": nr["runs"], "pool_sha": nr["pool_sha"],
                        "methods": {name: {"sol": out["sol"]}, "bk": {"sol": bk_positions(cell)}},
                        "bk": {"method": "bk", "routed": nr["bk"]}, "b_star": {"method": name}})
    print(json.dumps({k: v for k, v in out.items() if k != "sol"}, sort_keys=True))
    return 0


def nr_base_lanes(cell):
    return A.load(os.path.join(SRC[cell], "m0b", cell, "pool.l2.json"))["lanes"]


def bk_positions(cell):
    """BK in a run's pool (B's positions there are M-0b's ids)."""
    bk = A.load(os.path.join(SRC[cell], "m0b", cell, "m0b.m1.json"))
    return sorted(bk["methods"][bk["bk"]["method"]]["sol"])


def b_r_of(cell):
    m1 = A.load(os.path.join(SRC[cell], "m0b", cell, "m0b.m1.json"))
    side = A.load(os.path.join(SRC[cell], "m0b", cell, "pool.l2.json"))["pairs"]
    return len(side) - m1["bk"]["routed"]


def pub_order(cell, run):
    src = SRC[cell]
    if run == "pub":
        return A.load(os.path.join(src, "n4", cell, "n4.make.u1.json"))["arms"]["OM-L"]
    return A.load(os.path.join(src, "n3", cell, "n3.make.u1.json"))["gens"]["OM-G"]


def read_pub(cell, run, out_p, tl, workers, seed):
    """N-4's OM-L (pub) or N-3's OM-G (pubG) order cut at b_r, read on N-1's union pool as N-4 reads (hint sol_b)."""
    b_r = b_r_of(cell)
    with H.n4_roots(SRC[cell]):
        c = G.Cell(cell)
        mk = pub_order(cell, run)
        if len(mk["order"]) < b_r and not (mk["path"] and mk["path"][-1].get("used") == 0):
            sys.exit("%s's order stops before b_r" % run)
        keep = c.base_ids + mk["order"][:b_r]
        s, info = A.solve_set(c.union, c.ufail, keep, c.ceil["sol_b"], tl, workers, seed)
        out = {"cell": cell, "run": run, "bname": "b_r", "runs": len(c.runs), "b_r": b_r, "make_digest": mk["digest"],
               "all_known": c.tgen["all_known"], "b_star": c.tgen["b_star"], "tl": tl, "workers": workers, "seed": seed,
               "uses": {G.NAME[k]: n for k, n in sorted(Counter(c.K[x] for x in s if c.K[x]).items())}}
        out.update(solved(s, info, keep, len(c.base_ids)))
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k != "sol"}, sort_keys=True))
    return 0


# -- check -------------------------------------------------------------------------------------------------------------
def same_prefix(r, order, path):
    """A run cut at its budget is the prefix of a published one: its order the published order's first budget, its path the
    published path's first entries, ending where the budget is reached or the master used nothing."""
    p = r["path"]
    return {"order": r["order"] == order[:r["budget"]], "path": p == path[:len(p)],
            "ends": bool(p) and (p[-1]["made"] >= r["budget"] or p[-1].get("used") == 0), "outside": r["outside"] == 0}


def check_e(cell):
    d = os.path.join(N6, cell)
    out = {}
    for run, pub in (("uL", "pub"), ("uG", "pubG")):
        p = os.path.join(d, "n6.%s.json" % run)
        if not os.path.exists(p):
            out[run] = None
            continue
        mk = pub_order(cell, pub)
        out[run] = same_prefix(A.load(p), mk["order"], mk["path"])
    return out


def check_k(cell, kr, sr):
    """G-K of kernel run kr against its u1 twin sr: the same run (order, path, made, the refused ids); the kernel's header
    N-1's pool's; every made candidate N-1's of its key; every refused key absent from N-1's pool, none timed out; the
    failing rows among what was built N-1's table's (the names counted apart)."""
    d = os.path.join(N6, cell)
    a, b = (A.load(os.path.join(d, "n6.%s.json" % x)) for x in (kr, sr))
    u1 = U1Backend(cell)
    pool, _tab, fails = A.pool_table(d, kr, kr)
    ukey = [A.key(c) for c in u1.pool["cands"]]
    pkey = [A.key(c) for c in pool["cands"]]
    nb = a["base"]
    made_diff = [i for i in range(nb, len(pkey)) if pkey[i] not in u1.at or data_of(pool["cands"][i]) != data_of(u1.at[pkey[i]])]
    refused_in_u1 = [c for c, _ in a["refused"] if tuple(a["keys"][str(c)]) in u1.at]
    codes = Counter(w for _, w in a["refused"])
    mine = {}
    for (x, y), w in fails.items():
        mine[(pkey[x], pkey[y])] = w
    have = set(pkey)
    newk = set(pkey[nb:])
    theirs = {}
    for (x, y), w in u1.fail.items():
        kx, ky = ukey[x], ukey[y]
        if kx in have and ky in have:
            theirs[(kx, ky)] = w
    only_k = sorted(set(mine) - set(theirs))
    only_u = sorted(set(theirs) - set(mine))
    names = sum(1 for x in set(mine) & set(theirs) if mine[x] != theirs[x])
    rep = a["backend_report"]
    out = {"same_run": (a["order"], a["path"], a["made"], [c for c, _ in a["refused"]], a["accepted"], a["over"]) ==
           (b["order"], b["path"], b["made"], [c for c, _ in b["refused"]], b["accepted"], b["over"]),
           "header": header_of(pool) == header_of(u1.pool), "made": len(pkey) - nb, "made_diff": len(made_diff),
           "refused": len(a["refused"]), "refused_in_u1": len(refused_in_u1), "codes": dict(sorted(codes.items())),
           "timeouts": rep.get("n_timeout", 0) + sum(n for w, n in codes.items() if any(t in w for t in TIMEOUTS)),
           "rows_new": sum(1 for x in mine if x[0] in newk or x[1] in newk), "only_kernel": len(only_k),
           "only_u1": len(only_u), "names_differ": names, "examples": [list(map(list, x)) for x in (only_k + only_u)[:4]]}
    out["holds"] = k_holds(out)
    return out


def k_holds(k):
    """G-K of one run: the same run as its u1 twin, N-1's header, nothing made unlike N-1's, nothing refused N-1 has, no
    timeout, no failing row either way (the first failing check's name is a reference value, not a gate)."""
    return bool(k["same_run"] and k["header"] and not (k["made_diff"] or k["refused_in_u1"] or k["timeouts"]
                                                       or k["only_kernel"] or k["only_u1"]))


def cmd_check(cell):
    if cell not in OPENED:
        sys.exit("%s is not an opened cell: G-E and G-K need N-4's makes and N-1's union pool" % cell)
    d = os.path.join(N6, cell)
    out_p = os.path.join(d, "n6.check.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    e = check_e(cell)
    k = {}
    for kr, sr in (("rL", "sL"), ("rG", "sG")):
        if all(os.path.exists(os.path.join(d, "n6.%s.json" % x)) for x in (kr, sr)):
            k[kr] = check_k(cell, kr, sr)
    ge = [all(v.values()) for v in e.values() if v is not None]
    out = {"cell": cell, "G-E": e, "G-K": k, "e_holds": bool(ge) and all(ge) and None not in e.values(),
           "k_holds": "rL" in k and all(v["holds"] for v in k.values())}
    A.write_new(out_p, out)
    print(json.dumps({"cell": cell, "e_holds": out["e_holds"], "k_holds": out["k_holds"],
                      "k": {x: {y: v[y] for y in ("same_run", "made", "refused", "only_kernel", "only_u1", "names_differ")}
                            for x, v in k.items()}}, sort_keys=True))
    return 0 if (out["e_holds"] and out["k_holds"]) else 1


# -- gate, verify, demo ------------------------------------------------------------------------------------------------
def full_cost(cell):
    """N-1's union pool beyond B: its kernel seconds (the cost block's t_* of u1 less l2's) and its table's (t_tier of v1
    less n1's)."""
    src = SRC[cell]
    u1 = A.load(os.path.join(src, "n1", cell, "pool.u1.json"))["cost"]
    l2 = A.load(os.path.join(src, "m0b", cell, "pool.l2.json"))["cost"]
    v1 = A.load(os.path.join(src, "n1", cell, "table.v1.json"))
    n1 = A.load(os.path.join(src, "m0b", cell, "table.n1.json"))
    secs = lambda c: sum(v for k, v in c.items() if k.startswith("t_"))  # noqa: E731
    return {"pool_s": round(secs(u1) - secs(l2), 1), "row_s": round(sum(v1["t_tier"]) - sum(n1["t_tier"]), 1),
            "rows": v1["rows"] - n1["rows"]}


def demand_cost(nr):
    rep = nr["backend_report"]
    secs = sum(v for k, v in rep["cost"].items() if k.startswith("t_"))
    return {"pool_s": round(secs, 1), "row_s": round(sum(rep["t_tier"]), 1), "rows": rep["rows_asked"],
            "proc_s": rep["proc_s"], "wall_s": round(sum(rep["wall_s"].values()), 1)}


def cell_report(cell):
    d = os.path.join(N6, cell)
    rd = {x: A.load(os.path.join(d, "n6.read.%s.json" % x)) for x in ("rL", "sL", "sG", "pub", "pubG")}
    mk = {x: A.load(os.path.join(d, "n6.%s.json" % x)) for x in ("rL", "sG")}
    tg = A.load(os.path.join(SRC[cell], "n1", cell, "n1.tgen.u1.json"))
    rl = mk["rL"]
    return {"cell": cell, "runs": rl["runs"], "bk": rl["bk"], "b_r": rl["budget"], "all": tg["all_known"],
            "b_star": tg["b_star"], "routed": {x: v["routed"] for x, v in rd.items()},
            "status": {x: v["status"] for x, v in rd.items()},
            "legalized": sum(v["legalized"] for v in rd.values()),
            "attempts": {x: {"made": v["made"], "accepted": len(v["accepted"]), "refused": len(v["refused"]),
                             "over": len(v["over"])} for x, v in mk.items()},
            "codes": dict(sorted(Counter(w for _, w in rl["refused"]).items())),
            "cost": {"demand": demand_cost(rl), "full": full_cost(cell)}}


def cmd_gate():
    out_p = os.path.join(N6, "gate.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    checks = {c: A.load(os.path.join(N6, c, "n6.check.json")) for c in OPENED}
    rows = [cell_report(c) for c in OPENED]
    tot = lambda f: sum(f(r) for r in rows)  # noqa: E731
    out = {"cells": list(OPENED), "e_pass": sum(1 for v in checks.values() if v["e_holds"]),
           "k_pass": sum(1 for v in checks.values() if v["k_holds"]),
           "e_fail": sorted(c for c, v in checks.items() if not v["e_holds"]),
           "k_fail": sorted(c for c, v in checks.items() if not v["k_holds"]), "rows": rows,
           "sum": {"runs": tot(lambda r: r["runs"]), "bk": tot(lambda r: r["bk"]), "b_r": tot(lambda r: r["b_r"]),
                   "all": tot(lambda r: r["all"]),
                   "routed": {x: tot(lambda r, x=x: r["routed"][x]) for x in ("rL", "sL", "sG", "pub", "pubG")},
                   "attempts": {x: {y: tot(lambda r, x=x, y=y: r["attempts"][x][y]) for y in ("made", "accepted", "refused",
                                                                                           "over")} for x in ("rL", "sG")},
                   "demand": {y: round(tot(lambda r, y=y: r["cost"]["demand"][y]), 1) for y in ("pool_s", "row_s", "rows",
                                                                                              "proc_s", "wall_s")},
                   "full": {y: round(tot(lambda r, y=y: r["cost"]["full"][y]), 1) for y in ("pool_s", "row_s", "rows")}},
           "unproved": sorted("%s@%s" % (r["cell"], x) for r in rows for x, s in r["status"].items() if s != "OPTIMAL"),
           "legalized": tot(lambda r: r["legalized"])}
    out["holds"] = out["e_pass"] == len(OPENED) and out["k_pass"] == len(OPENED)
    A.write_new(out_p, out)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, sort_keys=True))
    return 0 if out["holds"] else 1


def cmd_verify(cell, run):
    import assign_sparse
    import m0b_run
    d = os.path.join(N6, cell)
    out_p = os.path.join(d, "n6.verify.%s.json" % run)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    nr = A.load(os.path.join(d, "n6.%s.json" % run))
    rd = A.load(os.path.join(d, "n6.read.%s.json" % run))
    pool, _tab, fails = A.pool_table(d, run, run)
    if rd["pool_sha"] != nr["pool_sha"] or A.sha16(os.path.join(d, "pool.%s.json" % run)) != nr["pool_sha"]:
        sys.exit("the pool of %s changed since make" % run)
    inst = assign_sparse.SparseInstance(pool, fails)
    bk = bk_positions(cell)
    res = {"methods": {"run": {"sol": rd["sol"]}, "bk": {"sol": bk}}, "bk": {"method": "run"}, "b_star": {"method": "bk"}}
    was = ship_run.SHIP
    ship_run.SHIP = N6
    try:
        v = m0b_run.verify(cell, os.path.join(d, "pool.%s.json" % run), pool, inst, res, 0, 1)
    finally:
        ship_run.SHIP = was
    v.update({"cell": cell, "run": run, "names": [run, "BK"], "routed": [len(rd["sol"]), len(bk)],
              "items": len(rd["sol"]) + len(bk), "pool_sha": nr["pool_sha"]})
    A.write_new(out_p, v)
    print(json.dumps({x: y for x, y in v.items() if x != "files"}, sort_keys=True))
    return 0 if all(v["kernel_clean"]) and not v["disagreements"] else 1


def cmd_demo(cell, run):
    """The demo cell's steps for run, gathered: make (no timeout), read (proved, nothing legalized), verify (every item
    accepted, recheck clean, no disagreement), realize (nothing refused, every run rechecked) and the saved file's check
    (every run verified) -> demo.<run>.json with `clean`."""
    d = os.path.join(N6, cell)
    out_p = os.path.join(d, "demo.%s.json" % run)
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    nr = A.load(os.path.join(d, "n6.%s.json" % run))
    rd = A.load(os.path.join(d, "n6.read.%s.json" % run))
    vf = A.load(os.path.join(d, "n6.verify.%s.json" % run))
    obrussa = os.path.join(N6, "demo", "%s.%s.obrussa" % (cell, run))
    rz = A.load(obrussa + ".json")
    ck = A.load(obrussa + ".check.json")
    rep = nr["backend_report"]
    codes = Counter(w for _, w in nr["refused"])
    steps = {"make": rep.get("n_timeout", 0) == 0 and not any(any(t in w for t in TIMEOUTS) for w in codes),
             "read": rd["status"] == "OPTIMAL" and rd["legalized"] == 0,
             "verify": all(vf["kernel_clean"]) and not vf["disagreements"],
             "realize": not rz["refused"] and rz["recheck"] and not rz["recheck_failed"]
             and rz["pool_sha"] == nr["pool_sha"] and rz["accepted"] == rd["routed"],
             "check": ck.get("failed") == [] and ck.get("runs") == rd["routed"]}
    out = {"cell": cell, "run": run, "steps": steps, "clean": all(steps.values()), "routed": rd["routed"], "bk": nr["bk"],
           "b_r": nr["budget"], "made": nr["made"], "accepted": len(nr["accepted"]), "refused": dict(sorted(codes.items())),
           "cost": demand_cost(nr), "verify": {"items": vf["items"], "disagreements": vf["disagreements"],
                                               "wall_s": vf["wall_s"]},
           "realize": {x: rz.get(x) for x in ("accepted", "run_status", "length_mm", "bends", "wall_s")},
           "check": {x: ck.get(x) for x in ("runs", "run_status", "failed", "wall_s")}}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if out["clean"] else 1


def row_of(gate, demo):
    """The order's decision table: the driver reproduces N-4 and N-3 on every opened cell (G-E), then the kernel's build on
    demand is N-1's union pool there (G-K), then the demo cell's steps are clean."""
    if gate["e_pass"] != len(OPENED):
        return "driver-fix"
    if gate["k_pass"] != len(OPENED):
        return "kernel-fix"
    return "demand" if demo["clean"] else "demo-fail"


def cmd_decide():
    out_p = os.path.join(N6, "decision.json")
    if os.path.exists(out_p):
        sys.exit("exists: %s" % out_p)
    gate = A.load(os.path.join(N6, "gate.json"))
    if gate["cells"] != list(OPENED):
        sys.exit("the gate is not of the opened cells")
    demo = A.load(os.path.join(N6, DEMO, "demo.rL.json"))
    if (demo["cell"], demo["run"]) != (DEMO, "rL"):
        sys.exit("the demo is not the demo cell's rL")
    row = row_of(gate, demo)
    out = {"row": row, "cells": len(OPENED), "e_pass": gate["e_pass"], "k_pass": gate["k_pass"], "e_fail": gate["e_fail"],
           "k_fail": gate["k_fail"], "demo": {"cell": DEMO, "clean": demo["clean"], "steps": demo["steps"],
                                              "routed": demo["routed"], "bk": demo["bk"]}}
    A.write_new(out_p, out)
    print(json.dumps(out, sort_keys=True))
    return 0 if row == "demand" else 1


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    cmd, rest = a[0], a[1:]
    if cmd == "stage" and len(rest) == 1:
        return cmd_stage(rest[0])
    if cmd == "make" and len(rest) >= 2:
        r = rest[2:]
        shards = A.opt(r, "--shards", SHARDS, int)
        if r or shards < 1:
            sys.exit(__doc__)
        return cmd_make(rest[0], rest[1], shards)
    if cmd == "read" and len(rest) >= 2:
        r = rest[2:]
        tl = A.opt(r, "--tl", 600.0, float)
        workers = A.opt(r, "--workers", 8, int)
        seed = A.opt(r, "--seed", 1, int)
        if r:
            sys.exit(__doc__)
        return cmd_read(rest[0], rest[1], tl, workers, seed)
    if cmd == "check" and len(rest) == 1:
        return cmd_check(rest[0])
    if cmd == "gate" and not rest:
        return cmd_gate()
    if cmd == "verify" and len(rest) == 2:
        return cmd_verify(rest[0], rest[1])
    if cmd == "demo" and len(rest) == 2:
        return cmd_demo(rest[0], rest[1])
    if cmd == "decide" and not rest:
        return cmd_decide()
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
