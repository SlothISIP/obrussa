"""The assignment instance of a ship pool whose pair table holds only the near pairs (docs/orders/m0b-scale-order.md).
Standard library only (the near-pair prefilter, rl/assign_near.py, is the one module that needs numpy).

A dense instance (assign_methods.Instance) reads a pair table that has a row for every ordered pair of candidates of
different runs: n_cand^2 rows, which at 1000 runs is out of reach. A sparse instance reads the rows of the near pairs
only. The pairs left out are the pairs the kernel itself answers with its far tiers (a pass), see rl/assign_near.py, so
a pair with no row is a pass and a pair with a row is what the row says. Everything else is the dense surrogate's
code path: the failing rows are all a sparse instance keeps (a passing row carries nothing), the C-FILL sums are the
same sums, the verdicts are the same verdicts.

  SparseSurrogate   the exact surrogate (assign_surrogate.Surrogate) over failing rows only
  SparseInstance    assign_methods.Instance with the conflict graph and the C-FILL rows built from the rows
                    that exist, in time and memory linear in them; every method of assign_methods and
                    assign_scale runs on it unchanged."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assign_methods import Instance  # noqa: E402
from assign_surrogate import Surrogate  # noqa: E402


def fail_rows(table):
    """{(new, other): check} of the failing rows of a pair table ({(new, other): (ok, tier, check)})."""
    return {k: v[2] for k, v in table.items() if not v[0]}


class SparseSurrogate(Surrogate):
    def __init__(self, pool, fails):
        """pool: parsed CandidatePool file. fails: {(new, other): check name}, the failing rows of the table; a pair
        that is not in it passes."""
        super().__init__(pool, None)
        self.fail_by_new = {}
        for (n, q), why in fails.items():
            self.fail_by_new.setdefault(n, {})[q] = why

    def check(self, j, others):
        fj = self.fail_by_new.get(j)
        if fj:
            for i in others:
                why = fj.get(i)
                if why is not None:
                    return False, why
        return self.fill_ok(j, others)

    def pairs_clean(self, final):
        kept = set(final)
        return not any(i != j and i in kept for j in final for i in self.fail_by_new.get(j, ()))

    def accepts(self, j, accepted):
        """ok of check(j, accepted) for `accepted` a set; the quick form of the same verdict."""
        fj = self.fail_by_new.get(j)
        if fj and not fj.keys().isdisjoint(accepted):
            return False
        return self.fill_ok(j, accepted)[0]


class SparseInstance(Instance):
    def __init__(self, pool, fails, subset=None):
        """pool: parsed pool. fails: the failing rows of the sparse table ({(new, other): check}). subset: run indices."""
        self.pool = pool
        self.pairs = None
        self.sur = SparseSurrogate(pool, fails)
        cands = pool["cands"]
        keep = None if subset is None else set(subset)
        self.ids = [c["id"] for c in cands if keep is None or c["pair"] in keep]
        self.run_of = {c["id"]: c["pair"] for c in cands}
        self.score = {c["id"]: c["S"] for c in cands}
        self.length = {c["id"]: c["L"] for c in cands}
        self.bends = {c["id"]: c["B"] for c in cands}
        self.runs = sorted({self.run_of[i] for i in self.ids})
        self.by_run = {r: [] for r in self.runs}
        for i in self.ids:
            self.by_run[self.run_of[i]].append(i)
        for r in self.runs:
            self.by_run[r].sort(key=lambda c: (self.score[c], c))
        idset = set(self.ids)
        self.conf = {i: set() for i in self.ids}
        for (n, q) in fails:
            if n in idset and q in idset and self.run_of[n] != self.run_of[q]:
                self.conf[n].add(q)
                self.conf[q].add(n)
        self.n_conflicts = sum(len(v) for v in self.conf.values()) // 2
        self.fill_rows = self._fill_rows(idset)

    def _fill_rows(self, idset):
        """The same rows as Instance._fill_rows (one per candidate j and tray t of j that can bind, with its terms),
        found from per-(step, tray) totals instead of a pass over every holder for every candidate."""
        sur = self.sur
        holders = {}   # (ds, tray) -> [(candidate, area)]
        for i in self.ids:
            area = sur.spec_of(i)["area"]
            for ds, mem in sur.cands[i]["fill"]["mem"].items():
                for tray in mem:
                    holders.setdefault((ds, tray), []).append((i, area))
        per_run_max = {}
        for key, hs in holders.items():
            m = {}
            for i, a in hs:
                r = self.run_of[i]
                if a > m.get(r, 0.0):
                    m[r] = a
            per_run_max[key] = (m, sum(m.values()))
        rows = []
        for j in self.ids:
            sj = sur.spec_of(j)
            edge = sj["limit"] + sur.eps
            for en in sur.cands[j]["fill"]["own"]:
                cap = edge * en["A"]
                key = (sj["ds"], en["c"])
                m, total = per_run_max.get(key, ({}, 0.0))
                worst = sj["area"] + (total - m.get(self.run_of[j], 0.0))
                if not en["closed"] and abs(worst - cap) < 1e-6 * max(1.0, cap):
                    worst = sj["area"] + sum(a for r, a in m.items() if r != self.run_of[j])   # the dense sum, order and all
                if en["closed"] or worst > cap:
                    terms = {i: a for i, a in holders.get(key, []) if self.run_of[i] != self.run_of[j]}
                    rows.append((j, en["c"], sj["area"], terms, cap, bool(en["closed"])))
        return rows


def load_near(pool_path, table_path, subset=None):
    """A SparseInstance from a pool file and the near table of scripts/m0b_table.py (its failing rows). The table says which
    pool it was made from (the first 16 hex of the pool file's sha256); a table of another pool is refused."""
    import hashlib
    import json
    with open(pool_path, encoding="utf-8") as f:
        pool = json.load(f)
    with open(table_path, encoding="utf-8") as f:
        tab = json.load(f)
    if str(tab.get("format")).split("-", 1)[-1] != "pairs-near":      # "<product>-pairs-near": the kind is compared, the product word is not
        raise ValueError("not a near table: %s" % table_path)
    h = hashlib.sha256()
    with open(pool_path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    if h.hexdigest()[:16] != tab["pool_sha"]:
        raise ValueError("the table %s was made from another pool than %s" % (table_path, pool_path))
    fails = {(n, q): why for n, q, why in tab["fail"]}
    return SparseInstance(pool, fails, subset), pool, tab
