"""The exact surrogate of the verifier for an assignment of pool candidates (docs/orders/k1-pool-order.md).
Standard library only.

A pool (CandidatePool) holds candidates, each verified alone. A pair table (PairwiseCandidates) holds the
verdict of `new` checked against `other`. Given both, the verifier's verdict on any ordered assignment is a
function of them, with no solver and no geometry:

  accept(j | S)  (sequential acceptance, what IngestCandidate does; S = the runs accepted before j)
      = pair(j, i) ok for every i in S
      and C-FILL: for every corridor c that j enters (fill.own, not closed):
            (area_j + sum of area_i over i in S with c in i's members at j's sample step) / A_c <= limit_j + eps
      (a corridor with closed = true fails j alone; the pool never holds such a candidate)
  recheck(r | F)  (whole-document recheck, what verify_run says of run r once F is the document)
      = the same with S = F minus r.

Two runs of the same port pair never coexist in an assignment: the second is a different run of the same
ports, and the driver never builds one.
Summation order follows the assignment's order, not the document's ULID order. That can differ in the last
bit of the ratio; the pool's own numbers show no ratio within 1e-9 of its limit (G2 reports the closest)."""
import json


class Surrogate:
    def __init__(self, pool, pairs):
        """pool: parsed CandidatePool file. pairs: dict (new, other) -> (ok, tier, check)."""
        self.pool = pool
        self.eps = pool["eps"]
        self.cands = pool["cands"]
        self.ports = pool["pairs"]
        self.specs = pool["specs"]
        self.pairs = pairs
        self.closest = 1e300  # |ratio - (limit + eps)| smallest seen: how near a C-FILL verdict came to its edge

    def spec_of(self, c):
        return self.specs[self.ports[self.cands[c]["pair"]]["spec"]]

    def fill_ok(self, j, others):
        cj = self.cands[j]
        sj = self.spec_of(j)
        for en in cj["fill"]["own"]:
            if en["closed"]:
                return False, "C-FILL"
            total = sj["area"]
            for i in others:
                if en["c"] in self.cands[i]["fill"]["mem"][sj["ds"]]:
                    total += self.spec_of(i)["area"]
            ratio = total / en["A"]
            edge = sj["limit"] + self.eps
            self.closest = min(self.closest, abs(ratio - edge))
            if ratio > edge:
                return False, "C-FILL"
        return True, ""

    def check(self, j, others):
        """(ok, first failing check) of run j against the runs `others`."""
        for i in others:
            ok, _tier, why = self.pairs[(j, i)]
            if not ok:
                return False, why
        return self.fill_ok(j, others)

    def sequential(self, order):
        """order: list of candidate ids. Returns a list of (cand, accepted, check) and the accepted list."""
        acc = []
        rows = []
        for j in order:
            ok, why = self.check(j, acc)
            rows.append((j, ok, why))
            if ok:
                acc.append(j)
        return rows, acc

    def recheck(self, final):
        """Each run of `final` against all the others of it. Returns {cand: (ok, check)}."""
        return {j: self.check(j, [i for i in final if i != j]) for j in final}

    def pairs_clean(self, final):
        """True when no run of `final` fails a pair row against another run of it, so a recheck of it rests on C-FILL alone."""
        return all(self.pairs[(j, i)][0] for j in final for i in final if i != j)

    def fill_ledger(self, final):
        """A FillLedger of `final`, or None when `final` has a repeated candidate or a pair failure (the caller then rechecks
        the whole document)."""
        if len(set(final)) != len(final) or not self.pairs_clean(final):
            return None
        return FillLedger(self, final)


class FillLedger:
    """The C-FILL verdicts of a kept set as running sums. occ[(ds, tray)] is the area of the kept runs whose member list at ds
    holds the tray; a run's total on one of its trays is its own area plus occ less its own area when it is a member itself,
    which is what Surrogate.fill_ok adds up over the other runs. A run leaving lowers the sums by its member lists, where a
    recheck of the document costs a pass over every run. A total within TOL of its edge is decided by fill_ok itself, so the
    other order of the float sums cannot move a verdict. Unlike fill_ok it does not update Surrogate.closest."""
    TOL = 1e-9

    def __init__(self, sur, final):
        self.sur = sur
        self.kept = list(final)
        self.area, self.ds, self.mem = {}, {}, {}
        self.occ = {}
        for c in self.kept:
            sp = sur.spec_of(c)
            self.area[c], self.ds[c] = sp["area"], sp["ds"]
            self.mem[c] = {k: frozenset(v) for k, v in sur.cands[c]["fill"]["mem"].items()}
            for k, v in self.mem[c].items():
                for t in v:
                    self.occ[(k, t)] = self.occ.get((k, t), 0.0) + self.area[c]

    def fails(self, j):
        """True when run j fails C-FILL against the other kept runs."""
        sp = self.sur.spec_of(j)
        edge = sp["limit"] + self.sur.eps
        for en in self.sur.cands[j]["fill"]["own"]:
            if en["closed"]:
                return True
            total = self.area[j] + self.occ.get((self.ds[j], en["c"]), 0.0)
            if en["c"] in self.mem[j].get(self.ds[j], ()):
                total -= self.area[j]
            ratio = total / en["A"]
            if abs(ratio - edge) <= self.TOL:
                return not self.sur.fill_ok(j, [i for i in self.kept if i != j])[0]
            if ratio > edge:
                return True
        return False

    def drop(self, x):
        """Run x leaves the kept set."""
        self.kept.remove(x)
        for k, v in self.mem[x].items():
            for t in v:
                self.occ[(k, t)] -= self.area[x]


def load_pool(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_pairs(path):
    """PairwiseCandidates file -> ({(new, other): (ok, tier, check)}, header without rows)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    table = {(r[0], r[1]): (bool(r[2]), r[3], r[4]) for r in d["rows"]}
    head = {k: v for k, v in d.items() if k != "rows"}
    return table, head
