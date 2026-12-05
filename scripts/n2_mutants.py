"""The mutation table of scripts/n2_gen.py (docs/orders/n2-rivals-order.md): each mutant is one textual change; the test file
tests/test_n2_gen.py runs against the mutated copy (N2_SCRIPTS) and a mutant is caught when it fails. Standard library.
  python scripts/n2_mutants.py [--jobs 6] [--only M01,M02]
Prints one line per mutant and a JSON summary; exits 1 when a mutant that is not marked equivalent survives."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "n2_gen.py")
TEST = os.path.join(REPO, "tests", "test_n2_gen.py")

# (id, what it breaks, old text, new text, equivalent?)
MUTANTS = [
    ("M01", "PF reads an unmade candidate's own score",
     "cc = (k.score(p) / s0) * (1.0 + hist[p])", 'cc = (k._cell.union["cands"][c]["S"] / s0) * (1.0 + hist[p])', False),
    ("M02", "PF reads an unmade candidate's rows",
     "                    _, ek = exp_block(k, c, obp)",
     "                    ek = float(sum(1 for e in k._cell.adj.get(c, ()) if e in others))", False),
    ("M03", "CG reads an unmade candidate's rows",
     "load += sigma[i] * sum(q_of(k, c, e) for e in others) / len(others)",
     "load += sigma[i] * sum(e in k._cell.adj.get(c, ()) for e in others) / len(others)", False),
    ("M04", "OM reads an unmade candidate's rows",
     "                if q_of(k, c, e) >= tau:", "                if e in k._cell.adj.get(c, ()):", False),
    ("M05", "make shows a row on one side only", "                    self._conf[e].add(c)", "                    pass", False),
    ("M06", "a made candidate is made again", "        if c in self.made or not self.K[c]:", "        if not self.K[c]:", False),
    ("M07", "the rows of an unmade candidate read as none",
     '            raise KeyError("the rows of an unmade candidate: %d" % c)', "            return set()", False),
    ("M08", "q ignores the layer", "k.layer[c] == k.layer[e]), 1.0)", "False), 1.0)", False),
    ("M09", "q of a key never seen is 0", "k.layer[c] == k.layer[e]), 1.0)", "k.layer[c] == k.layer[e]), 0.0)", False),
    ("M10", "the prior counts candidates of c's own run",
     "                if c.run_of[e] == c.run_of[x]:\n                    continue\n                v = st[",
     "                v = st[", False),
    ("M11", "a broken row is one whose parents fail",
     "                 and c.P[b] not in c.adj.get(c.P[a], ()))", "                 and c.P[b] in c.adj.get(c.P[a], ()))", False),
    ("M12", "the frozen prior is not the counts", "('P', 'B', False): (10457, 10202)", "('P', 'B', False): (10457, 10201)",
     False),
    ("M13", "`prior` says the counts are the frozen ones",
     '    out["same_as_frozen"] = out["prior"] == out["frozen"]', '    out["same_as_frozen"] = True', False),
    ("M14", "PF breaks a tie to the larger id", "                    if cc < cu - 1e-12:",
     "                    if cc <= cu + 1e-12:", False),
    ("M15", "PF pays no premium for making", " * (1.0 + pf * ek) * (1.0 + mu)", " * (1.0 + pf * ek)", False),
    ("M16", "PF keeps no history", "            hist[c] += hist_gain * n", "            hist[c] += 0.0 * n", False),
    ("M17", "PF makes past L", "            if opts and len(k.order) < L:", "            if opts:", False),
    ("M18", "PF prices a made candidate without its conflicts",
     "(1.0 + hist[c]) * (1.0 + pf * len(k.conf(c) & others))", "(1.0 + hist[c]) * (1.0 + pf)", False),
    ("M19", "PF starts from nothing instead of B's best", "    pick = {k.run_of[c]: c for c in k.sol_b}", "    pick = {}",
     False),
    ("M20", "CG's LP bounds every x (the run rows lose their duals)", "bounds=(0, None)", "bounds=(0, 1)", False),
    ("M21", "CG makes the worst priced first", "        price.sort()", "        price.sort(reverse=True)", False),
    ("M22", "CG makes what does not price in", "            if rc > eps:", "            if rc > -1.0:", False),
    ("M23", "the clique cover holds pairs only", "            cand = cand & k.conf(v)", "            cand = set()", False),
    ("M24", "CG's LP drops the C-FILL rows", "    for (j, _tray, own, terms, capa, closed) in inst.fill_rows:",
     "    for (j, _tray, own, terms, capa, closed) in []:", False),
    ("M25", "CG does not cover the conflicts of what it made",
     "            k.make(c)\n            cliques.extend(cover_star(k, c, covered))", "            k.make(c)", False),
    ("M26", "OM's run weight does not outweigh the prices (the old 10 (unmade + 1))",
     "    big = 1 + sum(top.values())", "    big = 10 * (len(unmade) + 1)", False),
    ("M27", "OM keeps every row of the parents whatever q", "                if q_of(k, c, e) >= tau:", "                if True:",
     False),
    ("M28", "OM drops the rows of the made candidates",
     "                m.AddBoolOr([x[a].Not(), x[b].Not()])\n                clauses += 1", "                clauses += 1", False),
    ("M29", "OM makes what its master uses in id order",
     "        uy.sort(key=lambda c: (-exp_block(k, c, cbp)[0], c))", "        uy.sort()", False),
    ("M30", "OM's master drops the C-FILL rows", "    for (j, tray, own, terms, capa, closed) in inst.fill_rows:",
     "    for (j, tray, own, terms, capa, closed) in []:", False),
    ("M31", "OM keeps a worse solve of the made set", "        if len(s) >= len(sol):\n            sol = s",
     "        sol = s", False),
    ("M32", "B's best is not known", '        self.sol_b = sorted(cell.ceil["sol_b"])', "        self.sol_b = []", False),
    ("M33", "make stops at 4 b*", "    L = 8 * b", "    L = 4 * b", False),
    ("M34", "make takes any T4 path for N-1's", 'None if n1 is None else path == n1["path"]}',
     "None if n1 is None else True}", False),
    ("M35", "read and repeat take inputs that changed", '    if mk["inputs"] != c.inputs():', "    if False:", False),
    ("M36", "read takes one candidate more than the budget", "            keep = c.base_ids + order[:b]",
     "            keep = c.base_ids + order[:b + 1]", False),
    ("M37", "read takes any T4 reading for N-1's", 'all(gens[REF]["at"][x]["routed"] == n1["at"][x]["routed"]',
     "all(True", False),
    ("M38", "the costs count the rows of a candidate made at b", "            if r < b:", "            if r <= b:", False),
    ("M39", "the pool seconds count one candidate more", "for x in order[:b]), 1),", "for x in order[:b + 1]), 1),",
     False),
    ("M40", "the gate reads N-1's rules only", "            best = [max(o, w) for o, w in zip(old, new)]",
     "            best = list(old)", False),
    ("M41", "the gate needs more than 2 %", '"pass": s3 >= G_N3_MIN and l3 > 0}', '"pass": s3 > G_N3_MIN and l3 > 0}',
     False),
    ("M42", "the gate ignores its lower bound", '"pass": s3 >= G_N3_MIN and l3 > 0}', '"pass": s3 >= G_N3_MIN}', False),
    ("M43", "repeat calls every order the same", '"same": {g: got[g]["digest"] == mk["gens"][g]["digest"] for g in GENS},',
     '"same": {g: True for g in GENS},', False),
    ("M44", "the gate names the best of the new ones only",
     '                    names = [r for r in A.RULES if tg["rules"][r]["at"][b]["routed"] == x]',
     "                    names = []", False),
    ("M45", "the made order is not what is returned", "    return k.order[:L], path\n\n\n# -- CG",
     "    return sorted(k.order[:L]), path\n\n\n# -- CG", False),
    ("M46", "the no-P room counts a cell whose best is above L3Z as negative",
     "room_z = [max(0, nop[cell] - x) for", "room_z = [(nop[cell] - x) for", False),
    ("M47", "the no-P room reads the ceiling with the pipe height lanes", '["arms"]["L3Z"]["routed"]',
     '["arms"]["ALL"]["routed"]', False),
    ("M48", "G-N3z ignores its lower bound", '"pass": sz >= G_N3_MIN and lz > 0}', '"pass": sz >= G_N3_MIN}', False),
    ("M49", "G-N3z reads the whole room", "sz, lz = sum(room_z) / sum(runs), A.lower(room_z, runs)",
     "sz, lz = sum(room) / sum(runs), A.lower(room, runs)", False),
    ("M50", "the room above L3Z is the whole room", 'tg["all_known"] - max(x, nop[cell]) for', 'tg["all_known"] - x for',
     False),
    ("M51", "a reading drops its bound", '"bound": info["bound"], "legalized"', '"bound": None, "legalized"', False),
    ("M52", "CG's LP is handed no iteration limit", 'opts = {} if maxiter is None else {"maxiter": int(maxiter)}',
     "opts = {}", False),
    ("M53", "an LP stopped at the iteration limit fails CG", "    if lp.status == 1 and maxiter is not None:\n        return None\n",
     "", False),
    ("M54", "CG's path does not say an LP stopped at the iteration limit",
     '"best_rc": None,\n                         "stopped": "lp_maxiter"})', '"best_rc": None})', False),
    ("M55", "CG's iteration limit is not 500,000", '"lp_maxiter": 500000}', '"lp_maxiter": 50000}', False),
]


def run(m, src):
    mid, what, old, new, equiv = m
    n = src.count(old)
    if n != 1:
        return mid, what, equiv, "bad (%d matches)" % n, ""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "n2_gen.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src.replace(old, new))
        shutil.copy(os.path.join(HERE, "n1_arms.py"), os.path.join(tmp, "n1_arms.py"))
        env = dict(os.environ, N2_SCRIPTS=tmp, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, TEST], env=env, capture_output=True, text=True, timeout=1800)
        tail = (r.stderr or "").strip().splitlines()
        last = tail[-1] if tail else ""
        return mid, what, equiv, "red" if r.returncode else "green", last


def main():
    a = sys.argv[1:]
    jobs, only = 6, None
    if "--jobs" in a:
        jobs = int(a[a.index("--jobs") + 1])
    if "--only" in a:
        only = set(a[a.index("--only") + 1].split(","))
    with open(SRC, encoding="utf-8") as f:
        src = f.read()
    ms = [m for m in MUTANTS if only is None or m[0] in only]
    with ThreadPoolExecutor(jobs) as ex:
        rows = list(ex.map(lambda m: run(m, src), ms))
    bad = []
    for mid, what, equiv, verdict, last in rows:
        print("%s %-5s %s%s  [%s]" % (mid, verdict, what, " (equivalent)" if equiv else "", last), flush=True)
        if verdict != "red" and not equiv:
            bad.append(mid)
    out = {"mutants": len(rows), "red": sum(v == "red" for _, _, _, v, _ in rows),
           "green": [mid for mid, _, _, v, _ in rows if v == "green"],
           "bad": [mid for mid, _, _, v, _ in rows if v.startswith("bad")], "survived": bad}
    print(json.dumps(out, sort_keys=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
