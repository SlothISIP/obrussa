"""TrayNetEval and TrayNetGraph shards (docs/orders/rl-gnn-kernel-order.md). Standard library only.

  python rl/tn_eval.py eval ITEMS.jsonl OUTDIR [--shards 12] [--base]
  python rl/tn_eval.py replay ROWS.jsonl OUTDIR [--scenes a,b] [--shards 12] [--base]
  python rl/tn_eval.py graphs CORPUS OUTDIR [--scenes a,b] [--shards 12]

eval groups {scene_path, pair, seqs} by scene and runs --oneshot TrayNetEval, at most --shards
processes. replay builds those items from seqs[].edges (corpus dir from the rows' manifest).
graphs runs TrayNetGraph. Rows land in OUTDIR/rows.jsonl or OUTDIR/graphs.jsonl, sorted by
(scene, pair).
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")
OCCT = os.path.join(REPO, ".deps", "occt", "Library", "bin")


def slash(p):
    return os.path.abspath(p).replace("\\", "/")


def env():
    e = dict(os.environ)
    key = next((k for k in e if k.lower() == "path"), "PATH")
    e[key] = OCCT + os.pathsep + e.get(key, "")
    return e


ENV = env()


def opt(argv, name):
    if name not in argv:
        return None
    i = argv.index(name)
    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
        return argv[i + 1]
    return ""


def names(arg):
    if not arg:
        return None
    out = [p.strip() for p in arg.split(",") if p.strip()]
    return out or None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def oneshot(cmd, payload):
    text = json.dumps(payload, separators=(",", ":"))
    if len(text) > 30000:
        sys.exit("payload too long for the command line (%d)" % len(text))
    r = subprocess.run([EXE, "--oneshot", cmd, text], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=ENV)
    tail = ((r.stdout or "") + (r.stderr or ""))[-800:]
    if r.returncode != 0:
        raise RuntimeError("%s failed %s\n%s" % (cmd, r.returncode, tail))
    line = [ln for ln in (r.stdout or "").splitlines() if ln.strip()]
    try:
        resp = json.loads(line[-1])
    except (IndexError, ValueError):
        raise RuntimeError("%s: no json\n%s" % (cmd, tail))
    if not resp.get("ok", False):
        raise RuntimeError("%s: %s %s" % (cmd, resp.get("code"), resp.get("error")))


def write_sorted(path, rs):
    rs.sort(key=lambda r: (r["scene"], r["pair"]))
    keys = [(r["scene"], r["pair"]) for r in rs]
    if len(set(keys)) != len(keys):
        sys.exit("duplicate pair rows")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rs:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return rs


def shard_run(jobs, shards, worker):
    n = max(1, min(shards, len(jobs)))
    groups = [[] for _ in range(n)]
    for i, job in enumerate(jobs):
        groups[i % n].append(job)
    got = []
    with cf.ThreadPoolExecutor(n) as ex:
        futs = [ex.submit(worker, i, g) for i, g in enumerate(groups)]
        for f in futs:
            got.extend(f.result())
    return got


def eval_jobs(jobs, outdir, shards, base):
    def worker(i, group):
        acc = []
        for j, (scene, items) in enumerate(group):
            part = os.path.join(outdir, "eval.%d.%d.jsonl" % (i, j))
            payload = {
                "path": slash(scene),
                "out": slash(part),
                "base": base,
                "items": [{"pair": int(it["pair"]), "seqs": it["seqs"]} for it in items],
            }
            oneshot("TrayNetEval", payload)
            acc.extend(read_jsonl(part))
        return acc

    return shard_run(jobs, shards, worker)


def group_items(items):
    by = {}
    order = []
    for it in items:
        scene = os.path.abspath(it["scene_path"])
        if scene not in by:
            by[scene] = []
            order.append(scene)
        by[scene].append(it)
    return [(s, by[s]) for s in order]


def corpus_dir(rows_path):
    d = os.path.dirname(os.path.abspath(rows_path))
    for name in ("manifest.json", "state.json"):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            continue
        meta = json.load(open(p, encoding="utf-8-sig"))
        rel = meta.get("dir")
        if not rel:
            continue
        return rel if os.path.isabs(rel) else os.path.join(REPO, rel)
    sys.exit("no corpus dir next to %s" % rows_path)


def prepare(outdir):
    if os.path.exists(outdir):
        sys.exit("already exists: %s" % outdir)
    if not os.path.exists(EXE):
        sys.exit("missing " + EXE)
    os.makedirs(outdir)


def cmd_eval(items_path, outdir, rest):
    prepare(outdir)
    shards = int(opt(rest, "--shards") or 12)
    base = "--base" in rest
    t0 = time.time()
    rs = write_sorted(os.path.join(outdir, "rows.jsonl"),
                      eval_jobs(group_items(read_jsonl(items_path)), outdir, shards, base))
    print("rows %d sec %.1f" % (len(rs), time.time() - t0))


def cmd_replay(rows_path, outdir, rest):
    want = names(opt(rest, "--scenes"))
    src = read_jsonl(rows_path)
    if want:
        have = {r["scene"] for r in src}
        missing = [s for s in want if s not in have]
        if missing:
            sys.exit("scenes not in rows: %s" % ",".join(missing))
        src = [r for r in src if r["scene"] in set(want)]
    root = corpus_dir(rows_path)
    items = []
    for r in src:
        items.append({
            "scene_path": os.path.join(root, r["scene"]),
            "pair": r["pair"],
            "seqs": [q["edges"] for q in r.get("seqs", [])],
        })
    prepare(outdir)
    shards = int(opt(rest, "--shards") or 12)
    base = "--base" in rest
    t0 = time.time()
    rs = write_sorted(os.path.join(outdir, "rows.jsonl"),
                      eval_jobs(group_items(items), outdir, shards, base))
    print("rows %d sec %.1f" % (len(rs), time.time() - t0))


def cmd_graphs(corpus, outdir, rest):
    corpus = corpus if os.path.isdir(corpus) else os.path.join(REPO, corpus)
    if not os.path.isdir(corpus):
        sys.exit("no dir " + corpus)
    want = names(opt(rest, "--scenes"))
    files = sorted(n for n in os.listdir(corpus) if n.endswith(".obrussa"))
    if want:
        missing = [s for s in want if s not in set(files)]
        if missing:
            sys.exit("scenes not in corpus: %s" % ",".join(missing))
        files = [n for n in files if n in set(want)]
    if not files:
        sys.exit("no scenes")
    prepare(outdir)
    shards = int(opt(rest, "--shards") or 12)

    def worker(i, group):
        acc = []
        for j, name in enumerate(group):
            part = os.path.join(outdir, "graph.%d.%d.jsonl" % (i, j))
            oneshot("TrayNetGraph", {"path": slash(os.path.join(corpus, name)), "out": slash(part)})
            acc.extend(read_jsonl(part))
        return acc

    t0 = time.time()
    rs = write_sorted(os.path.join(outdir, "graphs.jsonl"), shard_run(files, shards, worker))
    print("rows %d sec %.1f" % (len(rs), time.time() - t0))


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    cmd, a, b, rest = argv[0], argv[1], argv[2], argv[3:]
    if cmd == "eval":
        cmd_eval(a, b, rest)
    elif cmd == "replay":
        cmd_replay(a, b, rest)
    elif cmd == "graphs":
        cmd_graphs(a, b, rest)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except RuntimeError as e:
        sys.exit(str(e))
