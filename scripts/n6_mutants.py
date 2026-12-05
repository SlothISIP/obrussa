"""The mutation table of scripts/n6_demand.py (docs/orders/n6-demand-order.md): each mutant is one textual change of the
file; the file is copied to a temporary folder and mutated, and tests/test_n6_demand.py runs against the copy (N6_SCRIPTS,
N6_REPO the repository; N-1's to N-5's tools from the repository's scripts/) with failfast. A mutant is caught when the
run fails or does not end within the timeout. One thread for numpy, OpenBLAS and MKL (the toys' CP-SAT has two workers).
Standard library.
  python scripts/n6_mutants.py [--jobs 1] [--only D001,D002] [--check]
--check counts each old text in the file and runs nothing. Prints one line per mutant and a JSON summary; exits 1 when a
mutant that is not marked equivalent survives or a text does not occur exactly once.
Not in the table: main (the command line), the read's hint (a toy's read is proved whatever the hint) and the sanity
exits that no input of the tools' own reaches (M-0b's ids not its order, BK not its count, B's options not B)."""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FILES = {"D": "n6_demand.py"}
TEST = os.path.join(REPO, "tests", "test_n6_demand.py")
TIMEOUT = 600          # the whole file takes about 60 s

FLUSH_MADE = "        if self._queue and not self._flushing:\n            self.flush()\n        return self._made\n"
FLUSH_ORDER = "        if self._queue and not self._flushing:\n            self.flush()\n        return self._order\n"
KHOLD = 'return bool(k["same_run"] and k["header"] and not ('
KTAIL = 'or k["only_kernel"] or k["only_u1"]))'
GATE = 'out["holds"] = out["e_pass"] == len(OPENED) and out["k_pass"] == len(OPENED)'
READ = '"read": rd["status"] == "OPTIMAL" and rd["legalized"] == 0,'
RZ = 'and rz["pool_sha"] == nr["pool_sha"] and rz["accepted"] == rd["routed"],'
PUBK = 'keep = c.base_ids + mk["order"][:b_r]'

MUTANTS = [
    # the constants
    ("D001", "the demo cell another", "D", 'DEMO = "f1-n100-s23"', 'DEMO = "f1-n100-s24"', False),
    ("D002", "the pool's pipe lanes 0", "D", '"layers": 1, "pipe_lanes": 1}', '"layers": 1, "pipe_lanes": 0}', False),
    ("D003", "four shards", "D", "SHARDS = 8", "SHARDS = 4", False),
    ("D004", "rL on the u1 backend", "D", '"rL": ("real", "kernel", "OM-L")', '"rL": ("real", "u1", "OM-L")', False),
    ("D005", "the held-out cells' source build/n4", "D", '[(c, os.path.join(REPO, "build", "n5")) for c in H.HELDOUT]',
     '[(c, os.path.join(REPO, "build", "n4")) for c in H.HELDOUT]', False),
    ("D006", "U1_ABSENT a kernel code", "D", 'ABSENT = "U1_ABSENT"', 'ABSENT = "C-STRAIGHT"', False),
    ("D007", "TIMEOUTS without EXTREMA_TIMEOUT", "D", 'TIMEOUTS = ("VERIFY_TIMEOUT", "EXTREMA_TIMEOUT")',
     'TIMEOUTS = ("VERIFY_TIMEOUT",)', False),
    ("D008", "a candidate's data keeps t_verify", "D", 'NOT_DATA = ("id", "t_solve", "t_verify")', 'NOT_DATA = ("id", "t_solve")',
     False),
    ("D009", "the header keeps the slots", "D", 'NOT_HEADER = ("pairs", "cands", "cost", "slots")',
     'NOT_HEADER = ("pairs", "cands", "cost")', False),
    # enum_keys
    ("D010", "nth's signs flipped", "D", "return 0 if j == 0 else ((j + 1) // 2 if j % 2 else -(j // 2))",
     "return 0 if j == 0 else (-((j + 1) // 2) if j % 2 else j // 2)", False),
    ("D011", "a pipe's layer +1 not new", "D", "out += [((pi, s, 0, nth(jl)), jl > 0) for s in sorted(seq0[pi])]",
     "out += [((pi, s, 0, nth(jl)), jl > 1) for s in sorted(seq0[pi])]", False),
    ("D012", "a lane one beyond B's not new", "D", "lay != 0 or abs(nth(j)) > bl)", "lay != 0 or abs(nth(j)) > bl + 1)", False),
    ("D013", "an early run enumerated", "D", '        if "early" in pr:\n            continue\n',
     '        if "early" in pr:\n            pass\n', False),
    ("D014", "B's candidates need not be enumerated", "D", "if len(set(keys)) != len(keys) or bkeys - set(keys):",
     "if len(set(keys)) != len(keys):", False),
    ("D015", "B's own failures enumerated", "D", "keys = [k for k, new in out if new or k in bkeys]",
     "keys = [k for k, new in out]", False),
    ("D016", "a pipe's routes every sequence", "D", "for s in sorted(seq0[pi])]", 'for s in range(pr["n_seq"])]', False),
    # near_inputs
    ("D017", "a run's od one more", "D", '["od_mm"] for i, pr in enumerate(side)}', '["od_mm"] + 1 for i, pr in enumerate(side)}',
     False),
    ("D018", "no group", "D", 'groups = {c["id"]: g_of_pair[c["pair"]] for c in pool["cands"] if c["pair"] in g_of_pair}',
     "groups = {}", False),
    # the u1 backend
    ("D019", "the u1 backend's absent DUP", "D", 'else ("code", ABSENT) for k in keys}', 'else ("code", DUP) for k in keys}',
     False),
    ("D020", "the u1 backend's rows one way", "D", "for a, b in ((c, e), (e, c)):", "for a, b in ((c, e),):", False),
    ("D021", "the u1 backend's rows among the made only", "D", 'uid = {c: self.at[dc.keys[c]]["id"] for c in dc.built}',
     'uid = {c: self.at[dc.keys[c]]["id"] for c in acc}', False),
    # the kernel backend
    ("D022", "the kernel's slots unchecked", "D",
     'if [tuple(r["key"]) for r in p.get("slots", ())] != [tuple(k) for k in slots] or "slots" not in p:', "if False:", False),
    ("D023", "a header that built a pair taken", "D",
     'if p["cands"] or any(pr.get("early") != "skipped" for pr in p["pairs"]):', 'if p["cands"]:', False),
    ("D024", "one shard", "D", "n = min(self.shards, len(runs))", "n = min(1, len(runs))", False),
    ("D025", "a run split across shards", "D", "part = [[k for r in runs[s::n] for k in by[r]] for s in range(n)]",
     "part = [keys[s::n] for s in range(n)]", False),
    ("D026", "the kernel's candidate of another key taken (equivalent: DemandCell.build refuses it in the same words)",
     "D", '                    if A.key(c) != k:\n                        sys.exit("the kernel\'s candidate %d is not of the key '
     '%s" % (r["id"], k))\n', "", True),
    ("D027", "the kernel's code taken as U1_ABSENT", "D", 'got[k] = ("code", r["code"])', 'got[k] = ("code", ABSENT)', False),
    ("D028", "cells_max summed", "D",
     'self.cost[k] = max(self.cost.get(k, 0), v) if k == "cells_max" else self.cost.get(k, 0) + v',
     "self.cost[k] = self.cost.get(k, 0) + v", False),
    ("D029", "every near row asked", "D", "            if lo in mine or hi in mine:\n", "            if True:\n", False),
    ("D030", "a near pair asked one way", "D", "ordered += [(lo, hi), (hi, lo)]", "ordered += [(lo, hi)]", False),
    ("D031", "a short table taken", "D", "if got != len(ordered):", "if False:", False),
    ("D032", "the near pairs without the groups", "D", 'pack["segregation_mm"], pack["eps_mm"], groups)',
     'pack["segregation_mm"], pack["eps_mm"], {})', False),
    ("D033", "a passing row taken as failing", "D", "                if not ok:\n                    out[(dc.built[a]",
     "                if ok:\n                    out[(dc.built[a]", False),
    ("D034", "the rows asked not counted", "D", "self.rows_asked += len(ordered)", "self.rows_asked += 0", False),
    ("D035", "a batch's rows in one process", "D", "n = max(1, min(self.shards, len(ordered)))", "n = 1", False),
    ("D036", "a table's timeouts not counted", "D", 'self.n_timeout += tab["n_timeout"]', "self.n_timeout += 0", False),
    # the cell on demand
    ("D037", "the real mode's slots the backend's", "D",
     '            keys = enum_keys(self.base, hdr["lanes"], hdr["layers"], hdr["pipe_lanes"])\n',
     "            keys = backend.keys()\n", False),
    ("D038", "the real mode's lanes B's", "D", 'enum_keys(self.base, hdr["lanes"], hdr["layers"]',
     'enum_keys(self.base, self.base["lanes"], hdr["layers"]', False),
    ("D039", "an unmade slot carries its parent's data", "D",
     'c = dict(bat[k]) if k in bat else {"pair": k[0], "seq": k[1], "slot": k[2], "layer": k[3]}',
     "c = dict(bat[k]) if k in bat else dict(bat.get((k[0], k[1], 0, 0), {}), pair=k[0], seq=k[1], slot=k[2], layer=k[3])",
     False),
    ("D040", "the real mode starts at BK less one", "D", 'self.ceil, self.tgen = {"sol_b": list(self.bk)}, None',
     'self.ceil, self.tgen = {"sol_b": list(self.bk)[1:]}, None', False),
    ("D041", "b_r one more", "D", 'len(self.runs) - self.bk_routed, "b_r", "m0b bk"',
     'len(self.runs) - self.bk_routed + 1, "b_r", "m0b bk"', False),
    ("D042", "the u1 budget b*", "D", '2 * self.tgen["b_star"], "2b*", "n1.ceil sol_b"',
     'self.tgen["b_star"], "2b*", "n1.ceil sol_b"', False),
    ("D043", "N-1's outputs of another pool taken", "D",
     'if (self.ceil["pool"], self.ceil["table"], self.tgen["pool"], self.tgen["table"]) != ("u1", "v1") * 2:', "if False:",
     False),
    ("D044", "DUP unchecked", "D", 'if any(self.union["cands"][e]["segs"] == v["segs"] for e in self.built_of[r]):',
     "if False:", False),
    ("D045", "a made candidate without its id", "D", '            data["id"] = c\n', "", False),
    ("D046", "a new row's adjacency one way", "D", "            self.adj[b].add(a)\n", "", False),
    ("D047", "a batch's refusals not counted", "D", '"refused": len(batch) - len(acc)', '"refused": 0', False),
    # DemandKnown
    ("D048", "a refused slot stays in the generator's slots", "D", "                    self.X.remove(c)\n", "", False),
    ("D049", "a refused slot stays in its run's extras", "D", "                    self.extras_of[self.run_of[c]].remove(c)\n",
     "", False),
    ("D050", "a refused slot no attempt", "D", "                    self._order.append(c)\n", "", False),
    ("D051", "made read before the queue is built", "D", FLUSH_MADE, "        return self._made\n", False),
    ("D052", "the order read before the queue is built", "D", FLUSH_ORDER, "        return self._order\n", False),
    ("D053", "conf before the queue is built (equivalent: Known.conf reads made, which builds it, first)", "D",
     "    def conf(self, c):\n        self.flush()\n", "    def conf(self, c):\n", True),
    ("D054", "the instance before the queue is built (equivalent: Known.instance passes made to sub_instance, and reading "
     "it builds the queue, which changes the rows and the union's candidates in place, the objects already passed)", "D",
     "    def instance(self):\n        self.flush()\n", "    def instance(self):\n", True),
    ("D055", "the solve before the queue is built (equivalent: Known.solve calls instance, which builds it)", "D",
     "    def solve(self, det, hint):\n        self.flush()\n", "    def solve(self, det, hint):\n", True),
    # run_demand, q_table
    ("D056", "tau 0.5", "D", "order, path = G.gen_om(k, budget, **G.OM_ARGS)",
     "order, path = G.gen_om(k, budget, **dict(G.OM_ARGS, tau=0.5))", False),
    ("D057", "the learned q off", "D", "    with L.learned():\n        order, path", "    if True:\n        order, path", False),
    ("D058", "the over hold the refused", "D", '"over": [c for c in full[len(order):] if c not in k.refused],',
     '"over": full[len(order):],', False),
    ("D059", "the accepted hold the refused", "D", '"accepted": [c for c in order if c not in k.refused],',
     '"accepted": list(order),', False),
    ("D060", "the refused of the order only", "D", '"refused": [[c, k.refused[c]] for c in full if c in k.refused],',
     '"refused": [[c, k.refused[c]] for c in order if c in k.refused],', False),
    ("D061", "a model of the cell taken", "D", "    L.model_cells_ok(dc.cell, model, kind)\n", "", False),
    # stage
    ("D062", "a second stage not refused at its record (equivalent: the four copies exist before stage.json and are "
     "refused first)", "D", '    if os.path.exists(out_p):\n        sys.exit("exists: %s" % out_p)\n    wal = ', "    wal = ", True),
    ("D063", "a log with pages copied", "D", "if os.path.exists(wal) and os.path.getsize(wal) > 0:", "if False:", False),
    ("D064", "copies unlike N-1's taken", "D", "if any(got[x] != y for x, y in twin.items()):", "if False:", False),
    ("D065", "staged sees nothing", "D",
     '        if name.endswith(".json") and A.sha16(os.path.join(N6, cell, name)) != h:\n', "        if False:\n", False),
    ("D066", "a cell of another round staged", "D", '    if cell not in SRC:\n        sys.exit("%s is not a cell of this round" % cell)\n',
     "", False),
    # write_pool_table, make
    ("D067", "the pool's positions sorted", "D", "    pos = {c: i for i, c in enumerate(dc.built)}\n    pool = dict(dc.header)\n",
     "    pos = {c: i for i, c in enumerate(sorted(dc.built))}\n    pool = dict(dc.header)\n", False),
    ("D068", "fail_bb counts a row with one end in B", "D", "sum(1 for a, b, _ in fail if a < nb and b < nb)",
     "sum(1 for a, b, _ in fail if a < nb or b < nb)", False),
    ("D069", "the keep without B", "D", 'keep = list(range(len(dc.base_ids))) + [pos[c] for c in r["accepted"]]',
     'keep = [pos[c] for c in r["accepted"]]', False),
    ("D070", "the start in the run's slot ids", "D", '"start": [pos[c] for c in dc.ceil["sol_b"]],',
     '"start": list(dc.ceil["sol_b"]),', False),
    # read
    ("D071", "a read of a pool changed since make", "D",
     '    if tab["pool_sha"] != nr["pool_sha"]:\n        sys.exit("the pool of %s changed since make" % run)\n', "", False),
    ("D072", "the m0b file's BK the run's solution", "D", '"bk": {"sol": bk_positions(cell)}}', '"bk": {"sol": out["sol"]}}',
     False),
    ("D073", "the m0b file's b_star BK", "D", '"b_star": {"method": name}})', '"b_star": {"method": "bk"}})', False),
    ("D074", "pub reads N-3's OM-G", "D", '    if run == "pub":\n', '    if run == "pubG":\n', False),
    ("D075", "pub's keep without B", "D", PUBK, 'keep = mk["order"][:b_r]', False),
    ("D076", "pub cut at 2 b*", "D", PUBK, 'keep = c.base_ids + mk["order"][:2 * c.tgen["b_star"]]', False),
    ("D077", "a published order short of b_r read", "D",
     'if len(mk["order"]) < b_r and not (mk["path"] and mk["path"][-1].get("used") == 0):', "if False:", False),
    # check
    ("D078", "G-E's end without the master's stop", "D", '(p[-1]["made"] >= r["budget"] or p[-1].get("used") == 0)',
     '(p[-1]["made"] >= r["budget"])', False),
    ("D079", "G-E's path unchecked", "D", '"path": p == path[:len(p)],', '"path": True,', False),
    ("D080", "uG against N-4's OM-L", "D", '(("uL", "pub"), ("uG", "pubG"))', '(("uL", "pub"), ("uG", "pub"))', False),
    ("D081", "G-K's header unchecked", "D", '"header": header_of(pool) == header_of(u1.pool),', '"header": True,', False),
    ("D082", "G-K's made candidates unchecked", "D",
     'made_diff = [i for i in range(nb, len(pkey)) if pkey[i] not in u1.at or data_of(pool["cands"][i]) != '
     'data_of(u1.at[pkey[i]])]', "made_diff = []", False),
    ("D083", "G-K's refusals unchecked", "D",
     'refused_in_u1 = [c for c, _ in a["refused"] if tuple(a["keys"][str(c)]) in u1.at]', "refused_in_u1 = []", False),
    ("D084", "G-K's table timeouts dropped", "D", '"timeouts": rep.get("n_timeout", 0) + sum(', '"timeouts": 0 + sum(', False),
    ("D085", "G-K's refused timeouts dropped", "D", "+ sum(n for w, n in codes.items() if any(t in w for t in TIMEOUTS)),",
     "+ 0,", False),
    ("D086", "G-K without the same run", "D", KHOLD, 'return bool(k["header"] and not (', False),
    ("D087", "G-K without the header", "D", KHOLD, 'return bool(k["same_run"] and not (', False),
    ("D088", "G-K without made_diff", "D", 'not (k["made_diff"] or k["refused_in_u1"]', 'not (k["refused_in_u1"]', False),
    ("D089", "G-K without refused_in_u1", "D", 'k["made_diff"] or k["refused_in_u1"] or k["timeouts"]',
     'k["made_diff"] or k["timeouts"]', False),
    ("D090", "G-K without the timeouts", "D", 'or k["refused_in_u1"] or k["timeouts"]\n', 'or k["refused_in_u1"]\n', False),
    ("D091", "G-K without only_kernel", "D", KTAIL, 'or k["only_u1"]))', False),
    ("D092", "G-K without only_u1", "D", KTAIL, 'or k["only_kernel"]))', False),
    ("D093", "G-K with the check names", "D", KTAIL, 'or k["only_kernel"] or k["only_u1"] or k["names_differ"]))', False),
    ("D094", "G-K holds without rL", "D", '"k_holds": "rL" in k and all(', '"k_holds": all(', False),
    ("D095", "a cell not opened checked", "D", "    if cell not in OPENED:\n", "    if False:\n", False),
    ("D096", "G-E holds with one u1 run", "D", '"e_holds": bool(ge) and all(ge) and None not in e.values(),',
     '"e_holds": bool(ge) and all(ge),', False),
    # gate, costs
    ("D097", "the gate without G-E", "D", GATE, 'out["holds"] = out["k_pass"] == len(OPENED)', False),
    ("D098", "the gate without G-K", "D", GATE, 'out["holds"] = out["e_pass"] == len(OPENED)', False),
    ("D099", "nothing unproved", "D",
     '"unproved": sorted("%s@%s" % (r["cell"], x) for r in rows for x, s in r["status"].items() if s != "OPTIMAL"),',
     '"unproved": [],', False),
    ("D100", "the full pool's seconds with B's", "D", '"pool_s": round(secs(u1) - secs(l2), 1)', '"pool_s": round(secs(u1), 1)',
     False),
    ("D101", "the full table's seconds with B's", "D", 'round(sum(v1["t_tier"]) - sum(n1["t_tier"]), 1)',
     'round(sum(v1["t_tier"]), 1)', False),
    ("D102", "the demand's seconds with its counts", "D",
     '    secs = sum(v for k, v in rep["cost"].items() if k.startswith("t_"))\n',
     '    secs = sum(v for k, v in rep["cost"].items() if k != "cells_max")\n', False),
    # verify
    ("D103", "verify checks BK twice", "D", '"bk": {"method": "run"}, "b_star": {"method": "bk"}}',
     '"bk": {"method": "bk"}, "b_star": {"method": "bk"}}', False),
    ("D104", "verify under the repository's root", "D", "    ship_run.SHIP = N6\n", "", False),
    ("D105", "verify leaves the root N6", "D", "        ship_run.SHIP = was\n", "        pass\n", False),
    ("D106", "verify asks for two random assignments", "D", "pool, inst, res, 0, 1)", "pool, inst, res, 2, 1)", False),
    ("D107", "verify ignores a disagreement", "D", 'return 0 if all(v["kernel_clean"]) and not v["disagreements"] else 1',
     'return 0 if all(v["kernel_clean"]) else 1', False),
    ("D108", "verify of a read of another pool", "D",
     'if rd["pool_sha"] != nr["pool_sha"] or A.sha16(os.path.join(d, "pool.%s.json" % run)) != nr["pool_sha"]:',
     "if False:", False),
    # demo
    ("D109", "the demo's make ignores the table timeouts", "D", '"make": rep.get("n_timeout", 0) == 0 and not any(',
     '"make": not any(', False),
    ("D110", "the demo's make ignores a refused timeout", "D", " and not any(any(t in w for t in TIMEOUTS) for w in codes),",
     ",", False),
    ("D111", "the demo's read ignores legalized", "D", READ, '"read": rd["status"] == "OPTIMAL",', False),
    ("D112", "the demo's read ignores the status", "D", READ, '"read": rd["legalized"] == 0,', False),
    ("D113", "the demo's verify ignores kernel_clean", "D", '"verify": all(vf["kernel_clean"]) and not vf["disagreements"],',
     '"verify": not vf["disagreements"],', False),
    ("D114", "the demo's realize ignores a refusal", "D",
     '"realize": not rz["refused"] and rz["recheck"] and not rz["recheck_failed"]',
     '"realize": rz["recheck"] and not rz["recheck_failed"]', False),
    ("D115", "the demo's realize without the recheck", "D", 'and rz["recheck"] and not rz["recheck_failed"]',
     'and not rz["recheck_failed"]', False),
    ("D116", "the demo's realize ignores a failed recheck", "D", 'rz["recheck"] and not rz["recheck_failed"]\n',
     'rz["recheck"]\n', False),
    ("D117", "the demo's realize of another pool", "D", RZ, 'and rz["accepted"] == rd["routed"],', False),
    ("D118", "the demo's realize of fewer runs", "D", RZ, 'and rz["pool_sha"] == nr["pool_sha"],', False),
    ("D119", "the demo's check ignores the runs", "D", '"check": ck.get("failed") == [] and ck.get("runs") == rd["routed"]}',
     '"check": ck.get("failed") == []}', False),
    # decide
    ("D120", "decide without G-E", "D", '    if gate["e_pass"] != len(OPENED):\n        return "driver-fix"\n', "", False),
    ("D121", "decide without G-K", "D", '    if gate["k_pass"] != len(OPENED):\n        return "kernel-fix"\n', "", False),
    ("D122", "decide G-K before G-E", "D",
     '    if gate["e_pass"] != len(OPENED):\n        return "driver-fix"\n    if gate["k_pass"] != len(OPENED):\n'
     '        return "kernel-fix"\n',
     '    if gate["k_pass"] != len(OPENED):\n        return "kernel-fix"\n    if gate["e_pass"] != len(OPENED):\n'
     '        return "driver-fix"\n', False),
    ("D123", "decide ignores the demo", "D", '    return "demand" if demo["clean"] else "demo-fail"\n',
     '    return "demand"\n', False),
    ("D124", "decide of a gate of other cells", "D", '    if gate["cells"] != list(OPENED):\n', "    if False:\n", False),
    ("D125", "decide of another demo", "D", '    if (demo["cell"], demo["run"]) != (DEMO, "rL"):\n', "    if False:\n",
     False),
    ("D126", "decide exits 0 on every row", "D", '    return 0 if row == "demand" else 1\n', "    return 0\n", False),
    ("D127", "decide overwrites", "D",
     '    out_p = os.path.join(N6, "decision.json")\n    if os.path.exists(out_p):\n        sys.exit("exists: %s" % out_p)\n',
     '    out_p = os.path.join(N6, "decision.json")\n    if os.path.exists(out_p):\n        os.remove(out_p)\n', False),
]


def run(m, src):
    mid, what, fk, old, new, equiv = m
    n = src[fk].count(old)
    if n != 1:
        return mid, what, equiv, "bad (%d matches)" % n, "", 0.0
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        for k, name in FILES.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(src[k].replace(old, new) if k == fk else src[k])
        env = dict(os.environ, N6_SCRIPTS=tmp, N6_REPO=REPO, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        env.pop("N6_ROOT", None)
        env.pop("ANTHROPIC_API_KEY", None)
        try:
            r = subprocess.run([sys.executable, TEST, "-f"], env=env, capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return mid, what, equiv, "red", "timeout %d s" % TIMEOUT, time.perf_counter() - t0
        tail = (r.stderr or "").strip().splitlines()
        last = tail[-1] if tail else ""
        return mid, what, equiv, "red" if r.returncode else "green", last, time.perf_counter() - t0


def main():
    a = sys.argv[1:]
    jobs, only = 1, None
    if "--jobs" in a:
        jobs = int(a[a.index("--jobs") + 1])
    if "--only" in a:
        only = set(a[a.index("--only") + 1].split(","))
    src = {}
    for k, name in FILES.items():
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            src[k] = f.read()
    ids = [m[0] for m in MUTANTS]
    if len(set(ids)) != len(ids):
        sys.exit("two mutants of one id")
    ms = [m for m in MUTANTS if only is None or m[0] in only]
    if "--check" in a:
        bad = [(m[0], src[m[2]].count(m[3])) for m in ms if src[m[2]].count(m[3]) != 1 or m[3] == m[4]]
        print(json.dumps({"mutants": len(ms), "equivalent": sum(m[5] for m in ms), "bad": bad}, sort_keys=True))
        return 1 if bad else 0
    with ThreadPoolExecutor(jobs) as ex:
        rows = []
        for row in ex.map(lambda m: run(m, src), ms):
            mid, what, equiv, verdict, last, wall = row
            print("%s %-5s %6.1f s  %s%s  [%s]" % (mid, verdict, wall, what, " (equivalent)" if equiv else "", last),
                  flush=True)
            rows.append(row)
    bad = [mid for mid, _, equiv, v, _, _ in rows if v != "red" and not equiv]
    out = {"mutants": len(rows), "red": sum(v == "red" for _, _, _, v, _, _ in rows),
           "equivalent": [mid for mid, _, e, _, _, _ in rows if e],
           "green": [mid for mid, _, _, v, _, _ in rows if v == "green"],
           "bad": [mid for mid, _, _, v, _, _ in rows if v.startswith("bad")], "survived": bad,
           "wall_s": round(sum(w for _, _, _, _, _, w in rows), 1)}
    print(json.dumps(out, sort_keys=True))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
