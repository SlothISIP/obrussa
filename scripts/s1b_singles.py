"""Every candidate of a ship pool alone, through the kernel's own ingest and recheck (docs/orders/s1b-w1-order.md).
  python scripts/s1b_singles.py <ship> <pool-tag> <out-tag>
One AssignCheck call whose assignments are the candidates one at a time, each into a fresh document: IngestCandidate runs the
verifier on it, then the recheck verifies the run again against the document. A candidate that is not accepted and rechecked ok
is a failure; the pool only keeps candidates that verified alone, so this is the same verdict reached by the other road (the
ingest path an assignment uses) and the number to quote for "every candidate of this system is signed alone".
Prints, per system (read from the tag of the run pair), how many candidates there are and how many were signed.
Works in build/ship/<ship>/ (or $SHIP_ROOT/<ship>/) and never overwrites: the kernel answers EXISTS.
Exit 1 if any candidate is not signed."""
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
import s1b_g2w as g2w  # noqa: E402
import ship_run  # noqa: E402


def main():
    a = sys.argv[1:]
    if len(a) != 3:
        sys.exit(__doc__)
    ship, pool_tag, tag = a
    d = os.path.join(ship_run.SHIP, ship)
    fwd = ship_run.fwd
    pool_f = os.path.join(d, "pool.%s.json" % pool_tag)
    with open(pool_f, encoding="utf-8") as f:
        pool = json.load(f)
    sidecar = ship_run.load_sidecar(ship)
    cands = pool["cands"]
    af = os.path.join(d, "assigns.%s.json" % tag)
    with open(af, "w", encoding="utf-8") as f:
        json.dump([[{"c": c["id"]}] for c in cands], f)
    out = os.path.join(d, "assign.%s.jsonl" % tag)
    t0 = time.perf_counter()
    ship_run.kernel("AssignCheck", {"path": fwd(os.path.join(d, ship + ".obrussa")), "pool": fwd(pool_f), "out": fwd(out),
                                    "assigns_file": fwd(af)})
    print("AssignCheck: %d single-candidate assignments in %.1f s" % (len(cands), time.perf_counter() - t0))
    with open(out, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    have, signed, bad = Counter(), Counter(), []
    for c, r in zip(cands, rows):
        sysname = g2w.SYS_OF_TAG[g2w.tag_parts(sidecar[c["pair"]]["tag"])[0]]
        have[sysname] += 1
        ok = len(r["items"]) == 1 and r["items"][0]["ok"] and len(r["recheck"]) == 1 and r["recheck"][0]["ok"]
        signed[sysname] += ok
        if not ok:
            bad.append((c["id"], sidecar[c["pair"]]["tag"], r["items"], r["recheck"]))
    for s in sorted(have):
        print("  %-8s candidates %3d  signed alone %3d" % (s, have[s], signed[s]))
    long_tags = [t for t in (sidecar[c["pair"]]["tag"] for c in cands) if t[:2] in g2w.LONG]
    print("long runs: %d candidates, signed %d" % (len(long_tags), sum(
        1 for c, r in zip(cands, rows) if sidecar[c["pair"]]["tag"][:2] in g2w.LONG and r["items"][0]["ok"]
        and r["recheck"][0]["ok"])))
    for b in bad[:10]:
        print("  NOT SIGNED", b)
    print("RESULT %s: %d of %d candidates signed alone" % ("OK" if not bad else "FAIL", len(cands) - len(bad), len(cands)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
