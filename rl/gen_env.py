"""RJ: slot-generation research environment. Observations never expose the U1 oracle.

The frozen U1 replay is a training backend, not a claim of kernel equivalence:
some aliases absent from U1 can succeed in an actual on-demand kernel call.
All state is branch-local. Policy callers receive arrays, never the backend.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import copy
from pathlib import Path
import math
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import n6_demand as D
import assign_lns as LN
import assign_lns2 as LN2

A, G, L = D.A, D.G, D.L
FEATURES = ("seq", "slot", "layer", "P", "W", "Z", "parent", "pipe", "score", "length", "bends",
            "parent_degree", "own_slack_min", "own_slack_mean", "reverse_slack", "selected", "run_selected",
            "known_blockers", "attempted", "refused", "run_attempts", "run_refused", "run_generated",
            "budget_left", "gain", "chosen_seq", "chosen_slot", "chosen_layer", "parent_proxy", "known_degree")


@dataclass(frozen=True)
class State:
    attempted: tuple
    accepted: tuple
    refused: tuple
    sol: tuple
    stopped: bool = False


def resource_slack(pool, data, candidate, chosen):
    """Owner-dependent C-FILL in both directions; no common-capacity approximation."""
    pairs, specs, eps = pool["pairs"], pool["specs"], pool["eps"]
    c = data[candidate]
    spec = specs[pairs[c["pair"]]["spec"]]
    others = [data[e] for e in chosen if data[e]["pair"] != c["pair"]]
    own = []
    for row in c["fill"]["own"]:
        load = spec["area"] + sum(specs[pairs[e["pair"]]["spec"]]["area"] for e in others
                                  if row["c"] in e["fill"]["mem"].get(spec["ds"], ()))
        own.append(-1.0 if row["closed"] else (spec["limit"] + eps) - load / row["A"])
    reverse = []
    for e in others:
        es = specs[pairs[e["pair"]]["spec"]]
        for row in e["fill"]["own"]:
            if row["c"] not in c["fill"]["mem"].get(es["ds"], ()):
                continue
            load = es["area"] + spec["area"]
            for other in others:
                if other is not e and row["c"] in other["fill"]["mem"].get(es["ds"], ()):
                    load += specs[pairs[other["pair"]]["spec"]]["area"]
            reverse.append((es["limit"] + eps) - load / row["A"])
    return min(own, default=1.), sum(own) / max(1, len(own)), min(reverse, default=1.)


class Environment:
    """Immutable snapshots and lazy, private replay. One attempt includes an exact local repair.

The repair frees the new run and up to 11 most relevant neighbouring runs; all
other picks are fixed. A final full-pool CP-SAT read is shared by every arm.
"""
    def __init__(self, cell, dc=None, repair_det=.05, final_det=3.):
        self.cell = cell
        self.dc = dc or D.DemandCell(cell, "real", D.U1Backend(cell, str(ROOT / "build/n7/n1" / cell)),
                                    base_dir=str(ROOT / "build/m0b" / cell))
        self.dc.d = self.dc.m0b
        self.backend = self.dc.backend
        self.repair_det, self.final_det = repair_det, final_det
        self.budget = self.dc.budget
        self.base = tuple(self.dc.base_ids)
        self.base_set = frozenset(self.base)
        self.slots = tuple(self.dc.X)
        self.run_of = np.asarray(self.dc.run_of, np.int64)
        self._data = {c: self.dc.union["cands"][c] for c in self.base}
        self._base_fail = dict(self.dc.ufail)
        self._base_adj = A.adjacency(self._base_fail)
        self.work = Counter()
        self.initial = State((), (), (), tuple(self.dc.bk))
        self._static = self._static_features()
        self._resource_ids = {}
        self._resource_cache = {}
        for c in self.base:
            self._resources(c)
        self._transition_cache = {}
        self.assert_valid(self.initial)

    def _resources(self, c):
        if c in self._resource_cache:
            return self._resource_cache[c]
        def rid(ds, tray):
            return self._resource_ids.setdefault((ds, tray), len(self._resource_ids))
        data = self._data[c]
        spec = self.dc.union["specs"][self.dc.union["pairs"][data["pair"]]["spec"]]
        mem = np.asarray(sorted({rid(ds, tray) for ds, trays in data["fill"]["mem"].items() for tray in trays}), np.int64)
        rows = data["fill"]["own"]
        own = np.asarray([rid(spec["ds"], row["c"]) for row in rows], np.int64)
        ar = np.asarray([row["A"] for row in rows], np.float64)
        cap = np.asarray([-5. if row["closed"] else spec["limit"] + self.dc.union["eps"] for row in rows])
        value = mem, own, ar, cap, spec["area"]
        self._resource_cache[c] = value
        return value

    def _slacks(self, state):
        sources = sorted(self.base_set | set(state.accepted))
        resource = {c: self._resources(c) for c in sources}
        nr = len(self._resource_ids)
        selected_load = np.zeros((len(self.dc.runs), nr), np.float64)
        for c in state.sol:
            mem, _, _, _, area = resource[c]
            selected_load[self.dc.run_of[c], mem] = area
        occ = selected_load.sum(0)
        ids = np.asarray(sources, np.int64)
        runs = self.run_of[ids]
        areas = np.asarray([resource[c][4] for c in sources])
        own_c = np.concatenate([np.full(len(resource[c][1]), i, np.int64) for i, c in enumerate(sources)])
        own_r = np.concatenate([resource[c][1] for c in sources])
        own_a = np.concatenate([resource[c][2] for c in sources])
        own_cap = np.concatenate([resource[c][3] for c in sources])
        vals = own_cap - (occ[own_r] + areas[own_c] - selected_load[runs[own_c], own_r]) / own_a
        mn = np.full(len(ids), np.inf)
        np.minimum.at(mn, own_c, vals)
        mn[~np.isfinite(mn)] = 1
        mean = np.bincount(own_c, weights=vals, minlength=len(ids)) / np.maximum(1, np.bincount(own_c, minlength=len(ids)))
        mem_c = np.concatenate([np.full(len(resource[c][0]), i, np.int64) for i, c in enumerate(sources)])
        mem_r = np.concatenate([resource[c][0] for c in sources])
        order = np.argsort(mem_r, kind="stable")
        mem_c, mem_r = mem_c[order], mem_r[order]
        reverse = np.ones(len(ids))
        for c in state.sol:
            mem, own, ar, cap, area = resource[c]
            for t, a, edge in zip(own, ar, cap):
                p = mem_c[np.searchsorted(mem_r, t):np.searchsorted(mem_r, t, side="right")]
                p = p[runs[p] != self.dc.run_of[c]]
                load = occ[t] + (0 if t in mem else area)
                v = edge - (load + areas[p] - selected_load[runs[p], t]) / a
                np.minimum.at(reverse, p, v)
        result = np.ones((self.dc.n, 3), np.float32)
        result[ids] = np.stack((mn, mean, reverse), axis=1)
        return result

    def _static_features(self):
        x = np.zeros((self.dc.n, len(FEATURES)), np.float32)
        for i, key in enumerate(self.dc.keys):
            r, seq, slot, layer = key
            p = self.dc.P[i]
            c = self._data.get(p)
            k = self.dc.K[i]
            x[i, :8] = [seq / 4, slot / 3, layer, bool(k & A.P), bool(k & A.W), bool(k & A.Z),
                        p is not None, self.dc.union["pairs"][r].get("kind") == "pipe"]
            if c is not None:
                x[i, 8:12] = [math.log1p(c["S"]) / 12, math.log1p(c["L"]) / 12,
                              c["B"] / 16, len(self._base_adj.get(p, ())) / 100]
        return x

    def visible(self, state):
        return self.base_set | frozenset(state.accepted)

    def rows(self, state):
        # The backend is only queried for rows with BOTH ends explicitly revealed.
        view = self.visible(state)
        rows = dict(self._base_fail)
        if state.accepted:
            from types import SimpleNamespace
            temp = SimpleNamespace(keys=self.dc.keys, built=sorted(view))
            extra, _ = self.backend.rows(temp, list(state.accepted))
            rows.update(extra)
        return rows

    def public_pool(self, state):
        visible = self.visible(state)
        out = dict(self.dc.union)
        # A sibling's cached data must NEVER replace another branch's stub.
        out["cands"] = [self._data[c] if c in visible else
                        dict(id=c, pair=k[0], seq=k[1], slot=k[2], layer=k[3])
                        for c, k in enumerate(self.dc.keys)]
        return out

    def terminal(self, state):
        return state.stopped or len(state.attempted) >= self.budget or len(state.attempted) == len(self.slots)

    def observation(self, state):
        t0 = time.perf_counter()
        x = self._static.copy()
        visible = self.visible(state)
        rows = self.rows(state)
        adj = A.adjacency(rows)
        chosen = set(state.sol)
        picked = {self.dc.run_of[c]: c for c in state.sol}
        attempts = Counter(self.dc.run_of[c] for c in state.attempted)
        refused = Counter(self.dc.run_of[c] for c in state.refused)
        generated = Counter(self.dc.run_of[c] for c in state.accepted)
        slack = self._slacks(state)
        tried, failures = set(state.attempted), set(state.refused)
        for i in range(self.dc.n):
            r = self.dc.run_of[i]
            p = i if i in visible else self.dc.P[i]
            if i in visible:
                c = self._data[i]
                x[i, 8:11] = math.log1p(c["S"]) / 12, math.log1p(c["L"]) / 12, c["B"] / 16
            if p is not None:
                x[i, 12:15] = slack[p]
                x[i, 17] = len(adj.get(p, set()) & (chosen - {picked.get(r)})) / 10
                x[i, 29] = len(adj.get(p, ())) / 100
            x[i, 15:17] = i in chosen, r in picked
            x[i, 18:25] = [i in tried, i in failures, attempts[r] / 10, refused[r] / 10,
                           generated[r] / 10, (self.budget - len(tried)) / max(1, self.budget),
                           (len(chosen) - len(self.initial.sol)) / max(1, self.budget)]
            if r in picked:
                ck = self.dc.keys[picked[r]]
                x[i, 25:28] = ck[1] / 4, ck[2] / 3, ck[3]
            x[i, 28] = i not in visible
        nr = len(self.dc.runs)
        graph = np.eye(nr, dtype=np.float32)
        for a, b in rows:
            ra, rb = self.dc.run_of[a], self.dc.run_of[b]
            if ra != rb:
                graph[ra, rb] = graph[rb, ra] = 1
        graph /= graph.sum(axis=1, keepdims=True)
        mask = np.zeros(self.dc.n, bool)
        if not self.terminal(state):
            mask[list(set(self.slots) - tried)] = True
        self.work["observation_s"] += time.perf_counter() - t0
        return {"x": np.clip(x, -5, 5), "run": self.run_of.copy(), "adj": graph, "mask": mask}

    def _repair(self, state, action):
        pool, rows = self.public_pool(state), self.rows(state)
        adj = A.adjacency(rows)
        cur = set(state.sol)
        target = self.dc.run_of[action]
        rank = Counter({target: 1000000})
        for e in adj.get(action, set()) & cur:
            rank[self.dc.run_of[e]] += 1000
        routed = {self.dc.run_of[e] for e in cur}
        # Also expose the easiest unrouted runs to a joint repair.
        for r in self.dc.runs:
            if r not in routed:
                opts = [c for c in self.base if self.dc.run_of[c] == r]
                if opts:
                    n = min(len(adj.get(c, set()) & cur) for c in opts)
                    rank[r] += 20 / (1 + n)
        free = set(sorted(rank, key=lambda r: (-rank[r], r))[:12])
        keep = [c for c in self.visible(state) if self.dc.run_of[c] in free or c in cur]
        inst, old, new = A.sub_instance(pool, rows, keep)
        h = [new[c] for c in state.sol]
        sol, status, nc, det, cut = LN2.fast_subsolve(inst, LN.prepare(inst), h, free, self.repair_det, 20., 1)
        self.work["repair_calls"] += 1
        self.work["repair_det"] += det
        self.work["repair_wall_cuts"] += int(cut)
        if cut:
            raise RuntimeError("repair hit safety wall limit; deterministic experiment stopped")
        if sol is not None:
            clean = inst.legalize(sorted(sol))
            if len(clean) != len(sol):
                raise RuntimeError("repair failed surrogate legality")
            if len(clean) >= len(h):
                return tuple(sorted(old[c] for c in clean))
        return state.sol

    def step(self, state, action):
        if self.terminal(state):
            raise ValueError("terminal state")
        if action == -1:
            return State(state.attempted, state.accepted, state.refused, state.sol, True)
        if action not in self.slots or action in state.attempted:
            raise ValueError("invalid or repeated slot")
        self.work["attempts"] += 1
        cache_key = state, action
        if cache_key in self._transition_cache:
            self.work["transition_cache_hits"] += 1
            return self._transition_cache[cache_key]
        t0 = time.perf_counter()
        key = self.dc.keys[action]
        kind, value = self.backend.build([key])[key]
        self.work["backend_queries"] += 1
        refused = kind != "data"
        if not refused:
            if A.key(value) != key:
                raise RuntimeError("backend returned another slot")
            refused = any(self._data[c]["segs"] == value["segs"] for c in self.visible(state)
                          if self.dc.run_of[c] == self.dc.run_of[action])
        if refused:
            nxt = State(state.attempted + (action,), state.accepted, state.refused + (action,), state.sol)
        else:
            self._data[action] = dict(value, id=action)
            nxt = State(state.attempted + (action,), state.accepted + (action,), state.refused, state.sol)
            nxt = State(nxt.attempted, nxt.accepted, nxt.refused, self._repair(nxt, action))
        self.work["transition_s"] += time.perf_counter() - t0
        self._transition_cache[cache_key] = nxt
        return nxt

    def assert_valid(self, state):
        if not set(state.sol) <= self.visible(state):
            raise AssertionError("unrevealed solution")
        inst, old, new = A.sub_instance(self.public_pool(state), self.rows(state), state.sol)
        if len(inst.legalize(list(range(len(old))))) != len(state.sol):
            raise AssertionError("invalid assignment")

    def finish(self, state):
        t0 = time.perf_counter()
        inst, old, new = A.sub_instance(self.public_pool(state), self.rows(state), self.visible(state))
        sol, info = A.solve(inst, workers=1, seed=1, det=self.final_det, hint=[new[c] for c in state.sol])
        if info["legalized"]:
            raise RuntimeError("final solve failed surrogate legality")
        answer = tuple(sorted(old[c] for c in sol)) if len(sol) > len(state.sol) else state.sol
        final = State(state.attempted, state.accepted, state.refused, answer, True)
        self.assert_valid(final)
        seconds = time.perf_counter() - t0
        self.work["final_solve_calls"] += 1
        self.work["final_solve_s"] += seconds
        return final, dict(info, total_s=seconds)


def heuristic(obs):
    """Public-only initial policy, deliberately simple; not called the strongest baseline."""
    x = obs["x"]
    return (2. * (1 - x[:, 16]) + .6 * x[:, 3] - .25 * x[:, 4] - x[:, 17]
            + .2 * np.minimum(x[:, 12], x[:, 14]) - .3 * x[:, 20] - .2 * x[:, 21]
            - .05 * np.abs(x[:, 1]) - .03 * x[:, 0]).astype(np.float32)


def select(obs, scores):
    live = np.flatnonzero(obs["mask"])
    return int(live[np.argmax(scores[live])]) if len(live) else -1


class BudgetDone(Exception):
    pass


class Known(L.KnownL):
    """Existing strong generators, sharing the same paid transitions as the student."""
    def __init__(self, env, meta, qtab):
        self.env, self.state = env, env.initial
        self.dc_view = copy.copy(env.dc)
        self.dc_view.union = env.public_pool(env.initial)
        self.dc_view.ufail = env.rows(env.initial)
        self.dc_view.adj = A.adjacency(self.dc_view.ufail)
        super().__init__(self.dc_view, meta, qtab)
        self.X = list(self.X)
        self.extras_of = defaultdict(list, {r: list(v) for r, v in self.extras_of.items()})
        self.refused = {}

    def make(self, c):
        if self.env.terminal(self.state):
            raise BudgetDone()
        nxt = self.env.step(self.state, c)
        self.state = nxt
        self.order.append(c)
        if c in nxt.refused:
            self.refused[c] = D.ABSENT
            self.X.remove(c)
            self.extras_of[self.run_of[c]].remove(c)
            return
        self.dc_view.union = self.env.public_pool(nxt)
        self.dc_view.ufail = self.env.rows(nxt)
        self.dc_view.adj = A.adjacency(self.dc_view.ufail)
        self.made.add(c)
        self._rows = self.dc_view.ufail
        self._conf = {a: {b for b in self.dc_view.adj.get(a, ()) if self.run_of[b] != self.run_of[a]}
                      for a in self.made}

    def solve(self, det, hint):
        # All arms receive exactly the environment's fixed repair after a successful make.
        return list(self.state.sol), {"status": "RJ_COMMON_REPAIR", "legalized": 0}


def baseline(env, arm, meta, qtab=None):
    k = Known(env, meta, qtab)
    try:
        if arm in ("OM-G", "OM-L"):
            with L.learned():
                G.gen_om(k, env.budget, tau=.75, det=30., sdet=.05)
        elif arm in ("PF-G", "CG-G"):
            with D.N3.geometric():
                fn, args = G.GEN[arm[:2]]
                fn(k, env.budget, **args)
        elif arm == "T4":
            while not env.terminal(k.state):
                un = set(k.runs) - {k.run_of[c] for c in k.state.sol}
                order = A.made_order("T4", un, k.extras_of, set(k.order) | k.made, k.state.sol,
                                     k._cell.adj, k._cell.parent, frozenset(c for c in k.X if k.K[c] & A.W))
                if not order:
                    break
                # Preserve the round-robin batch; rebuilding it after one action
                # repeatedly selects the first still-unrouted run.
                for c in order:
                    if env.terminal(k.state):
                        break
                    k.make(c)
        else:
            raise ValueError(arm)
    except BudgetDone:
        pass
    return k.state
