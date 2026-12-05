"""TrayNetEnum rows (docs/orders/rl-traynet-order.md). Standard library only.

  python rl/traynet_report.py merge DIR         shard.*.jsonl -> rows.jsonl (sorted) + manifest.json
  python rl/traynet_report.py same A B [--subset] [--allow-slow] [--replay]
                                                equal rows once the wall-clock fields are dropped
                                                (--subset: B may hold more pairs than A;
                                                --allow-slow: a row slow in A or B may differ;
                                                --replay: also drop tn_kshortest counters)
  python rl/traynet_report.py gate ROWS [JSON]  by split and family: early refusals, pass@k, gate A
                                                (the cheapest sequence fails and one of the first 16
                                                passes), none (nothing passes), the plain solver

A row is one pair: its portal graph (n_island, n_edge, graph_fp), `seqs`, the k cheapest portal
sequences, each via-solved and verified on a copy of the document (out), and `base`, the plain
RecommendRun on the same pair. Wall-clock fields (t_* on a row and a sequence, t on base) are the only
ones that are not a function of the corpus and the binary. A sequence's A* leg can still stop on its
wall clock (timeout) and base can take a wall-clock cut (time_cut): merge counts those rows as slow.
"""
import hashlib
import json
import os
import sqlite3
import sys

ROW_CLOCK = ("t_graph", "t_occ")
SEQ_CLOCK = ("t_solve", "t_verify")
BASE_CLOCK = ("t",)
STAT = ("pops", "pushed", "cut_fit", "dup", "cap")
KS = (1, 2, 4, 8, 16, 32)


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(r):
    return (r["scene"], r["pair"])


def strip(r):
    r = {k: v for k, v in r.items() if k not in ROW_CLOCK}
    if "seqs" in r:
        r["seqs"] = [{k: v for k, v in q.items() if k not in SEQ_CLOCK} for q in r["seqs"]]
    if "base" in r:
        r["base"] = {k: v for k, v in r["base"].items() if k not in BASE_CLOCK}
    return r


def canon(r, replay=False):
    r = strip(r)
    if replay:
        r = {k: v for k, v in r.items() if k not in STAT}
    return json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fnv64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def corpus_sha256(d):
    """What the loader reads (meta.document) and the pairs file, per scene (rl/env_report.py's)."""
    h = hashlib.sha256()
    for n in sorted(x for x in os.listdir(d) if x.endswith(".obrussa")):
        f = os.path.join(d, n)
        db = sqlite3.connect("file:%s?mode=ro" % f.replace("\\", "/"), uri=True)
        try:
            meta = db.execute("SELECT v FROM meta WHERE k='document'").fetchone()
        finally:
            db.close()
        doc = hashlib.sha256((meta[0] if meta else "").encode("utf-8")).hexdigest()
        pp = f + ".pairs.json"
        pairs = hashlib.sha256(open(pp, "rb").read()).hexdigest() if os.path.exists(pp) else None
        h.update(("%s\t%s\t%s\n" % (n[: -len(".obrussa")], doc, pairs)).encode())
    return h.hexdigest()


def slow(r):
    return any(q.get("timeout") for q in r.get("seqs", [])) or bool(r.get("base", {}).get("time_cut"))


def merge(d):
    names = sorted(n for n in os.listdir(d) if n.startswith("shard.") and n.endswith(".jsonl"))
    allr = []
    for n in names:
        allr += rows(os.path.join(d, n))
    allr.sort(key=key)
    keys = [key(r) for r in allr]
    if len(set(keys)) != len(keys):
        sys.exit("duplicate pair rows")
    body = "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in allr)
    with open(os.path.join(d, "rows.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    canon_bytes = "".join(canon(r) + "\n" for r in allr).encode("utf-8")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    state = {}
    sp = os.path.join(d, "state.json")
    if os.path.exists(sp):
        state = json.load(open(sp, encoding="utf-8-sig"))
    man = {
        "head": state.get("head"),
        "dirty": state.get("dirty"),
        "exe_sha256": state.get("exe_sha256"),
        "dir": state.get("dir"),
        "k": state.get("k"),
        "base": state.get("base"),
        "max_pair": state.get("max_pair"),
        "scene_filter": state.get("scenes") or [],
        "corpus_sha256": corpus_sha256(os.path.join(repo, state["dir"])) if state.get("dir") else None,
        "rows": len(allr),
        "scenes": len({r["scene"] for r in allr}),
        "seqs": sum(len(r.get("seqs", [])) for r in allr),
        "slow": sum(1 for r in allr if slow(r)),
        "shards": names,
        "canon_fnv": fnv64(canon_bytes),
        "canon_sha256": hashlib.sha256(canon_bytes).hexdigest(),
    }
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(man, sort_keys=True))


def same(a, b, subset=False, allow_slow=False, replay=False):
    ra = {key(r): r for r in rows(a)}
    rb = {key(r): r for r in rows(b)}
    if subset:
        rb = {k: v for k, v in rb.items() if k in ra}
    only_a = sorted(set(ra) - set(rb))
    only_b = sorted(set(rb) - set(ra))
    diff = sorted(k for k in set(ra) & set(rb) if canon(ra[k], replay) != canon(rb[k], replay))
    # A row that met a wall clock (an A* leg's timeout, base's time cut) in either run is load's.
    diff_slow = [k for k in diff if slow(ra[k]) or slow(rb[k])]
    print(json.dumps({"rows_a": len(ra), "rows_b": len(rb), "only_a": len(only_a), "only_b": len(only_b),
                      "diff": len(diff), "diff_slow": len(diff_slow),
                      "first": [" ".join(map(str, k)) for k in (only_a + only_b + diff)[:10]]}))
    return not (only_a or only_b or (len(diff) > len(diff_slow) if allow_slow else diff))


def summary(rs):
    live = [r for r in rs if "early" not in r]
    n = len(rs)
    s = {
        "pairs": n,
        "early": len(rs) - len(live),
        "pass_at": {str(k): sum(1 for r in live if 0 <= r["first_ok"] < k) for k in KS},
        "gate_a": sum(1 for r in live if 0 < r["first_ok"] < 16),
        "none": sum(1 for r in rs if "early" in r or r["first_ok"] < 0),
        "first_ok": {},
        "base_solved": sum(1 for r in rs if r.get("base", {}).get("out") == "solved"),
        "base_rows": sum(1 for r in rs if "base" in r),
    }
    for r in live:
        f = str(r["first_ok"])
        s["first_ok"][f] = s["first_ok"].get(f, 0) + 1
    s["first_ok"] = dict(sorted(s["first_ok"].items(), key=lambda kv: int(kv[0])))
    s["gate_a_frac"] = round(s["gate_a"] / n, 4) if n else 0
    s["none_frac"] = round(s["none"] / n, 4) if n else 0
    return s


def gate(path, out=None):
    rs = rows(path)
    rep = {"all": summary(rs), "split": {}, "family": {}}
    for sp in sorted({r["split"] for r in rs}):
        rep["split"][sp] = summary([r for r in rs if r["split"] == sp])
    for fam in sorted({r["family"] for r in rs}):
        rep["family"]["F%d" % fam] = summary([r for r in rs if r["family"] == fam])
    tr = rep["split"].get("train")
    if tr:
        rep["train_gate"] = {"gate_a_frac": tr["gate_a_frac"], "none_frac": tr["none_frac"],
                             "pass": tr["gate_a_frac"] >= 0.30 and tr["none_frac"] <= 0.20}
    text = json.dumps(rep, indent=1, sort_keys=True)
    if out:
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "merge":
        merge(sys.argv[2])
    elif cmd == "same":
        ok = same(sys.argv[2], sys.argv[3], "--subset" in sys.argv[4:], "--allow-slow" in sys.argv[4:],
                  "--replay" in sys.argv[4:])
        sys.exit(0 if ok else 1)
    elif cmd == "gate":
        gate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        sys.exit(__doc__)
