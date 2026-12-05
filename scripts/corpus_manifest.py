# Corpus manifest: per scene, the hash of what the loader reads (meta.document) and of the pairs file.
# ULIDs come from time + randomness, so a regenerated corpus can never reproduce these hashes.
#   python corpus_manifest.py <bench_dir> <out.json>
import hashlib, json, pathlib, sqlite3, sys

#   python corpus_manifest.py <bench_dir> --check <manifest.json>   (exit 0 = same corpus, 1 = different)
check = len(sys.argv) == 4 and sys.argv[2] == "--check"
if len(sys.argv) != 3 and not check or not pathlib.Path(sys.argv[1]).is_dir():
    sys.exit("usage: corpus_manifest.py <bench_dir> <out.json> | <bench_dir> --check <manifest.json>")
bench = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[3] if check else sys.argv[2])
rows = []
for f in sorted(bench.glob("*.obrussa")):
    db = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)
    try:
        meta = db.execute("SELECT v FROM meta WHERE k='document'").fetchone()
        ent = db.execute("SELECT json FROM entities WHERE id='document'").fetchone()
    finally:
        db.close()
    pairs = pathlib.Path(str(f) + ".pairs.json")
    rows.append({
        "scene": f.stem,
        "doc_sha256": hashlib.sha256((meta[0] if meta else "").encode("utf-8")).hexdigest(),
        "ent_sha256": hashlib.sha256((ent[0] if ent else "").encode("utf-8")).hexdigest(),
        "pairs_sha256": hashlib.sha256(pairs.read_bytes()).hexdigest() if pairs.exists() else None,
    })
h = hashlib.sha256()
for r in rows:
    h.update(f"{r['scene']}\t{r['doc_sha256']}\t{r['pairs_sha256']}\n".encode())
man = {"n_scene": len(rows), "corpus_sha256": h.hexdigest(), "scenes": rows}
if check:
    want = json.loads(out.read_text(encoding="utf-8"))
    same = want.get("corpus_sha256") == man["corpus_sha256"] and want.get("n_scene") == man["n_scene"]
    print(("SAME" if same else "DIFFER") + f" n_scene={len(rows)} corpus_sha256={man['corpus_sha256']}")
    sys.exit(0 if same else 1)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
print(f"n_scene={len(rows)} corpus_sha256={man['corpus_sha256']}")
print("missing pairs:", sum(1 for r in rows if r["pairs_sha256"] is None),
      "meta!=ent:", sum(1 for r in rows if r["doc_sha256"] != r["ent_sha256"]))
