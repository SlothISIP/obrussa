"""Probe (not pre-registered, no tests): does a phase-dependent potential have room above frag on the design cells?
B2's plain objective until SW CPU seconds of the run, the frag potential after. Same harness and units as scripts/m3e_pot.py eval
(design cells, seeds 1 2 3, T 40). Writes build/m3f-es/<name>.json; compare with build/m3e-es/p-frag.json and b2.json.
  python scripts/m3f_probe_phase.py <SW> [--workers 5]"""
import concurrent.futures as cf
import functools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m3e_pot as P

FRAG = (0.0, 0.0, 1.0, 0.0, 0.0)


def make_phase(sw, w, scale):
    t0 = time.process_time()
    plain = P.make_sub(None, scale)
    frag = P.make_sub(w, scale)

    def sub(*a, **k):
        return (plain if time.process_time() - t0 < sw else frag)(*a, **k)
    return sub


def main(argv):
    sw = float(argv[0])
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 5
    out = os.path.join(P.REPO, "build", "m3f-es")
    name = "phase-%g" % sw
    final = os.path.join(out, name + ".json")
    if os.path.exists(final):
        sys.exit("exists: %s" % final)
    make = functools.partial(make_phase, sw)
    jobs = [(root, cell, FRAG, 4.0, seed, 40.0, make) for (root, cell) in P.cells_of("design") for seed in (1, 2, 3)]
    t0 = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(P.run_one, *zip(*jobs)))
    os.makedirs(out, exist_ok=True)
    with open(final, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"name": name, "w": list(FRAG), "scale": 4.0, "T": 40.0, "seeds": [1, 2, 3], "sw": sw, "runs": runs}, f, sort_keys=True)
        f.write("\n")
    print("%s: %.0f s wall; %s" % (name, time.perf_counter() - t0, P.summary(runs)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
