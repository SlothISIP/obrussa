"""The RlEnum environment's rows (docs/orders/rl-env-order.md). Standard library only.

  python rl/env_report.py merge DIR            shard.*.jsonl -> env.jsonl (sorted) + manifest.json
  python rl/env_report.py check ENV REPORT [--subset]
                                               each pair's RecommendRun against the bench report, and
                                               against the try with the same exits
                                               (--subset: the rows may cover only some scenes)
  python rl/env_report.py same ENV_A ENV_B [--no-feat] [--subset]
                                               equal rows once the wall-clock fields are dropped
                                               (--no-feat: the R-2 features too, feat_ver and f;
                                               --subset: ENV_B may hold more scenes than ENV_A)
  python rl/env_report.py headroom ENV [JSON]  what a better exit choice could buy, by split and source

A row is one pair: the bench's RecommendRun result (out, L, B, S, h) and `tries`, one entry per exit
choice solved and verified on a copy of the document before that RecommendRun. Wall-clock fields
(`t` on a try, `time_cut` on a row) are the only ones that are not a function of the corpus and the
binary.
"""
import hashlib
import json
import os
import sqlite3
import sys

ROW_CLOCK = ("time_cut",)
TRY_CLOCK = ("t",)
ROW_FEAT = ("feat_ver",)
TRY_FEAT = ("f",)
KINDS = {0: "offset", 1: "aim", 2: "aim2"}


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(r):
    return (r["scene"], r["pair"])


def strip(r, feat=True):
    drop_r = ROW_CLOCK if feat else ROW_CLOCK + ROW_FEAT
    drop_t = TRY_CLOCK if feat else TRY_CLOCK + TRY_FEAT
    r = {k: v for k, v in r.items() if k not in drop_r}
    r["tries"] = [{k: v for k, v in t.items() if k not in drop_t} for t in r["tries"]]
    return r


def canon(r, feat=True):
    return json.dumps(strip(r, feat), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fnv64(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def corpus_sha256(bench):
    """scripts/corpus_manifest.py's corpus_sha256: what the loader reads (meta.document) and the pairs file."""
    h = hashlib.sha256()
    for n in sorted(x for x in os.listdir(bench) if x.endswith(".obrussa")):
        f = os.path.join(bench, n)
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
    with open(os.path.join(d, "env.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    canon_bytes = "".join(canon(r) + "\n" for r in allr).encode("utf-8")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    state = {}
    sp = os.path.join(d, "state.json")
    if os.path.exists(sp):
        state = json.load(open(sp, encoding="utf-8-sig"))
    with open(os.path.join(repo, "bench", "split.v1.json"), "rb") as f:
        split_fnv = fnv64(f.read().replace(b"\r", b""))
    bench = os.path.join(repo, state.get("dir", "build/bench"))
    man = {
        "head": state.get("head"),
        "dirty": state.get("dirty"),
        "exe_sha256": state.get("exe_sha256"),
        "dir": state.get("dir"),
        "scene_filter": state.get("scenes") or [],
        "corpus_sha256": corpus_sha256(bench),
        "split_fnv": split_fnv,
        "rows": len(allr),
        "scenes": len({r["scene"] for r in allr}),
        "tries": sum(1 for r in allr for t in r["tries"] if "st" not in t),
        "shards": names,
        "canon_fnv": fnv64(canon_bytes),
        "canon_sha256": hashlib.sha256(canon_bytes).hexdigest(),
    }
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(man, sort_keys=True))


def find(r, side, kind, i):
    ts = [t for t in r["tries"] if t["side"] == side and t["kind"] == kind and t["i"] == i]
    return ts[0] if len(ts) == 1 else None


def self_try(r):
    """The try that is the solve RecommendRun committed: the both-aimed pair after the aimed retry, else
    the default exits. None for a construct run (the entry generator is not an exit choice)."""
    o = r.get("origin", "")
    if o == "construct":
        return None, None
    if o.startswith("aimed:"):
        return find(r, 2, 2, 0), o[len("aimed:"):]
    return find(r, 0, 0, r.get("pick_a", -1)), o


def check(env, report, subset=False):
    """Each row's RecommendRun against the bench report's pair_outcome and pair_hash. Without subset
    the rows must cover every pair of the report. Then each solved row against its own tries: the try
    with RecommendRun's exits must be the committed run (same origin, outcome, score and hash)."""
    rep = json.load(open(report, encoding="utf-8"))["solver"]
    po = dict(p.rsplit(" ", 1) for p in rep["pair_outcome"])
    ph = dict(p.rsplit(" ", 1) for p in rep["pair_hash"])
    bad, sbad = [], []
    n = 0
    seen = {"default": 0, "aimed": 0, "construct": 0}
    for r in rows(env):
        k = "%s %s %s" % (r["scene"], r["a"], r["b"])
        n += 1
        if po.get(k) != r["out"] or ph.get(k) != r["h"]:
            bad.append((k, po.get(k), r["out"], ph.get(k), r["h"]))
        if r["out"] != "solved":
            continue
        t, origin = self_try(r)
        if origin is None:
            seen["construct"] += 1
            continue
        seen["aimed" if r["origin"].startswith("aimed:") else "default"] += 1
        if not t or (t.get("origin"), t.get("out"), t.get("S"), t.get("h")) != (origin, "solved", r["S"], r["h"]):
            sbad.append((k, r["origin"], t and t.get("origin"), t and t.get("h"), r["h"]))
    for b in bad:
        print("DIFF", *b)
    for b in sbad:
        print("SELF", *b)
    print("pairs", n, "report", len(po), "match", n - len(bad), "diff", len(bad))
    print("self default", seen["default"], "aimed", seen["aimed"], "construct", seen["construct"], "diff", len(sbad))
    return 0 if not bad and not sbad and (subset or n == len(po)) else 1


def same(a, b, feat=True, subset=False):
    ra = {key(r): canon(r, feat) for r in rows(a)}
    rb = {key(r): canon(r, feat) for r in rows(b)}
    common = sorted(set(ra) & set(rb))
    diff = [k for k in common if ra[k] != rb[k]]
    for k in diff[:20]:
        print("DIFF", *k)
    print("rows", len(ra), len(rb), "common", len(common), "diff", len(diff))
    whole = len(ra) == len(common) and (subset or len(rb) == len(common))
    return 0 if not diff and whole else 1


def tried(r):
    return [t for t in r["tries"] if "st" not in t]


def headroom(env, out_json=None):
    allr = rows(env)
    groups = {}
    for r in allr:
        for g in ("all", r["split"]):
            groups.setdefault(g, []).append(r)
    res = {}
    for g in sorted(groups):
        rs = groups[g]
        reach = [r for r in rs if "pick_a" in r and r["pick_a"] >= 0]
        solved = [r for r in rs if r["out"] == "solved"]
        oracle = [r for r in rs if r["out"] == "solved" or any(t["out"] == "solved" for t in tried(r))]
        rescued = [r for r in rs if r["out"] != "solved" and any(t["out"] == "solved" for t in tried(r))]
        regret, src, better, by_kind = [], {}, 0, {}
        k_regret = {1: [], 2: [], 4: [], 8: []}
        n_try = n_ok = 0
        for r in solved:
            ts = tried(r)
            n_try += len(ts)
            ok = [t for t in ts if t["out"] == "solved"]
            n_ok += len(ok)
            best = min([r["S"]] + [t["S"] for t in ok])
            d = r["S"] - best
            regret.append(d)
            if d > 1e-6:
                better += 1
                # every kind of choice that reaches the best score, so a tie is not credited to one side
                s = "+".join(sorted({"%s/%s" % ("AB2"[t["side"]], KINDS[t["kind"]]) for t in ok if t["S"] <= best + 1e-9}))
                src[s] = src.get(s, 0) + 1
                kb = by_kind.setdefault(r["kind"], [0, 0.0])
                kb[0] += 1
                kb[1] += d
            # k solves in index order: the committed run, then the other tries as rl_enum lists them.
            # What is left is the score above the best try the k solves did not reach.
            order = [t for t in ts if not (t["kind"] == 0 and t["i"] == (r["pick_a"] if t["side"] == 0 else r["pick_b"]))]
            for k in k_regret:
                cand = [t["S"] for t in order[: k - 1] if t["out"] == "solved"]
                k_regret[k].append(min([r["S"]] + cand) - best)
        regret.sort()
        n = len(regret)
        res[g] = {
            "n_pair": len(rs),
            "reach": len(reach),
            "solved": len(solved),
            "oracle_solved": len(oracle),
            "rescued": len(rescued),
            "improvable": better,
            "regret_sum": round(sum(regret), 4),
            "regret_mean": round(sum(regret) / n, 4) if n else 0,
            "regret_p90": round(regret[int(0.9 * (n - 1))], 4) if n else 0,
            "regret_max": round(regret[-1], 4) if n else 0,
            "best_source": dict(sorted(src.items())),
            "regret_by_kind": {k: [v[0], round(v[1], 4)] for k, v in sorted(by_kind.items())},
            "index_regret_left": {str(k): round(sum(v), 4) for k, v in k_regret.items()},
            "tries_per_solved": round(n_try / len(solved), 3) if solved else 0,
            "verified_per_solved": round(n_ok / len(solved), 3) if solved else 0,
        }
        print(g, json.dumps(res[g], sort_keys=True))
    slow = sum(1 for r in allr for t in tried(r) if t.get("t", 0) > 1.0)
    tout = sum(1 for r in allr for t in tried(r) if t["out"] == "fail:TIMEOUT")
    print("tries", sum(len(tried(r)) for r in allr), "slow>1s", slow, "timeout", tout)
    if out_json:
        with open(out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


def main(argv):
    if len(argv) >= 2 and argv[0] == "merge":
        merge(argv[1])
        return 0
    if len(argv) >= 3 and argv[0] == "check":
        return check(argv[1], argv[2], "--subset" in argv[3:])
    if len(argv) >= 3 and argv[0] == "same":
        return same(argv[1], argv[2], "--no-feat" not in argv[3:], "--subset" in argv[3:])
    if len(argv) >= 2 and argv[0] == "headroom":
        return headroom(argv[1], argv[2] if len(argv) > 2 else None)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
