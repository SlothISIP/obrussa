"""S-1a driver: a generated ship (bench/ship/ship_gen.py) through BuildScene and CandidatePool (docs/orders/s1a-ship-order.md).
  python scripts/ship_run.py gen <name> [--zones N] [--loads N] [--seed S] [--waste N] [--long] [--family F [--runs N]] [--open-heldout]
        generate -> build/ship/<name>/<name>.scene.json + .groups.json, BuildScene -> <name>.obrussa (+ .pairs.json)
        --open-heldout: a sealed held-out seed (bench/ship/families.json) is refused without it; only a split that opens them says it (M-1b)
  python scripts/ship_run.py pool <name> <tag> [--k N] [--lanes N] [--window MM] [--cell MM] [--fill-max F] [--pairs i,j,...] [--grade-waste]
        CandidatePool -> build/ship/<name>/pool.<tag>.json, and a summary: wall, peak working set, cost block, pairs
        with a candidate, candidates per system. --window 0 (default) is the pool as it always was; --grade-waste
        lets the waste pipes be graded (P-1d), and without it a waste pair gets PN_WASTE.
  python scripts/ship_run.py groups <name>
        the redundancy groups as the PairwiseCandidates `groups` payload: candidate index -> group, from a pool file
        (--pool <tag>), or, with no pool, run-pair index -> group.
Works in build/ship/<name>/ (or $SHIP_ROOT/<name>/) and never overwrites: gen refuses an existing directory, the kernel refuses an existing pool.
er_run.py and k1_run.py are the er1 drivers and stay untouched."""
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import time
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
EXE = os.environ.get("OBRUSSA_KERNEL_EXE") or os.path.join(REPO, "build", "kernel", "obrussa-kernel.exe")  # a copy lets a build go on
SHIP = os.environ.get("SHIP_ROOT") or os.path.join(REPO, "build", "ship")   # SHIP_ROOT=build puts w1 in build/w1


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def fwd(p):
    return p.replace(chr(92), "/")


def kernel(cmd, payload):
    """One kernel call: (answer, wall seconds, peak working set in MB). Exits on a failed answer."""
    env = dict(os.environ)
    # Without the OCCT DLLs first on PATH the kernel dies with 0xC0000135 and prints nothing.
    env["PATH"] = os.path.join(REPO, ".deps", "occt", "Library", "bin") + os.pathsep + env.get("PATH", "")
    t0 = time.perf_counter()
    p = subprocess.Popen([EXE, "--oneshot", cmd, json.dumps(payload)], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    handle = wt.HANDLE(int(p._handle))
    peak = 0
    # The peak is read before the process is reaped; poll while it runs and read once more after.
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    out_err = [None]
    import threading

    def comm():
        out_err[0] = p.communicate()

    th = threading.Thread(target=comm)
    th.start()
    while th.is_alive():
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            peak = max(peak, pmc.PeakWorkingSetSize)
        th.join(0.5)
    wall = time.perf_counter() - t0
    out, err = out_err[0]
    try:
        ans = json.loads(out)
    except ValueError:
        sys.exit("%s: no answer (exit %s) %s" % (cmd, p.returncode, (err or "")[:300]))
    if not ans.get("ok"):
        sys.exit("%s: %s %s" % (cmd, ans.get("code"), ans.get("error")))
    return ans, wall, peak / 2 ** 20


def kernel_retry(cmd, payload, tries=4):
    """kernel(), again when the answer is LOAD: processes that open one scene file at once (the shards of a pool or a table)
    can lose a race on its SQLite file. LOAD is answered before the kernel creates its output, so the retry is clean."""
    for k in range(tries):
        try:
            return kernel(cmd, payload)
        except SystemExit as e:
            if "LOAD" not in str(e.code) or k == tries - 1:
                raise
            time.sleep(2.0 + 2.0 * k)


def opt(rest, name, default, cast=int):
    if name not in rest:
        return default
    i = rest.index(name)
    if i + 1 >= len(rest):
        sys.exit(__doc__)
    v = cast(rest[i + 1])
    del rest[i:i + 2]
    return v


def cmd_gen(name, rest):
    import ship_gen
    zones = opt(rest, "--zones", 3)
    loads = opt(rest, "--loads", 11)
    seed = opt(rest, "--seed", 1)
    waste = opt(rest, "--waste", 0)
    long = "--long" in rest
    if long:
        rest.remove("--long")
    family = opt(rest, "--family", None, str)
    runs = opt(rest, "--runs", 0)
    open_heldout = "--open-heldout" in rest
    if open_heldout:
        rest.remove("--open-heldout")
    if rest or (runs and not family):
        sys.exit(__doc__)
    fam = None
    if family:
        import families
        families.guard(seed, open_heldout=open_heldout)
        fam = families.family(family)
        if runs:                  # a cell of the ladder (bench/ship/families.json) in place of --zones --loads --waste --long
            c = families.plan_cell(fam, runs)
            zones, loads, waste, long = c["zones"], c["loads"], c["waste"], c["long"]
    d = os.path.join(SHIP, name)
    if os.path.exists(d):
        sys.exit("%s exists" % d)
    os.makedirs(d)
    sh = ship_gen.build(zones, loads, seed, waste, long, fam)
    if sh.warn:
        for w in sh.warn:
            print("WARN", w)
        sys.exit("generator self-check failed: %d warning(s)" % len(sh.warn))
    scene = ship_gen.scene_of(sh, name)
    sp = os.path.join(d, name + ".scene.json")
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f, indent=1, ensure_ascii=True)
        f.write("\n")
    with open(os.path.join(d, name + ".groups.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"groups": sh.groups}, f, indent=1, sort_keys=True)
        f.write("\n")
    ans, wall, peak = kernel("BuildScene", {"scene": fwd(sp), "out": fwd(os.path.join(d, name + ".obrussa"))})
    by_sys = Counter(sh.specs[pr["spec"]]["sys"] for pr in sh.pairs)
    print("ship %s: zones %d loads %d seed %d waste %d long %d  boxes %d  ports %d  runs %d %s  groups %d" % (
        name, zones, loads, seed, waste, int(long), len(sh.boxes), len(sh.ports), len(sh.pairs), dict(sorted(by_sys.items())),
        len(sh.groups)))
    print("BuildScene %.1f s, peak %.0f MB, %s" % (wall, peak, json.dumps(ans.get("extra", {}), sort_keys=True)[:400]))
    return 0


def load_sidecar(name):
    with open(os.path.join(SHIP, name, name + ".obrussa.pairs.json"), encoding="utf-8") as f:
        return json.load(f)["pairs"]


def load_groups(name):
    with open(os.path.join(SHIP, name, name + ".groups.json"), encoding="utf-8") as f:
        return json.load(f)["groups"]


def pair_groups(name):
    """Run-pair index (the sidecar's order) -> redundancy group, for the tags the generator put in a group."""
    tag_group = {t: g for g, tags in load_groups(name).items() for t in tags}
    return {i: tag_group[p["tag"]] for i, p in enumerate(load_sidecar(name)) if p["tag"] in tag_group}


def cmd_pool(name, tag, rest):
    k = opt(rest, "--k", 2)
    lanes = opt(rest, "--lanes", 0)
    window = opt(rest, "--window", 0, float)
    cell = opt(rest, "--cell", 0, float)
    fill_max = opt(rest, "--fill-max", None, float)
    pairs = opt(rest, "--pairs", None, lambda s: [int(x) for x in s.split(",")])
    grade = "--grade-waste" in rest
    if grade:
        rest.remove("--grade-waste")
    if rest:
        sys.exit(__doc__)
    d = os.path.join(SHIP, name)
    out = os.path.join(d, "pool.%s.json" % tag)
    payload = {"path": fwd(os.path.join(d, name + ".obrussa")), "out": fwd(out), "k": k, "lanes": lanes}
    if window > 0:
        payload["via_window_mm"] = window
    if cell > 0:
        payload["via_cell_mm"] = cell
    if fill_max is not None:
        payload["fill_max"] = fill_max
    if pairs is not None:
        payload["pairs"] = pairs
    if grade:
        payload["grade_waste"] = True
    ans, wall, peak = kernel("CandidatePool", payload)
    with open(out, encoding="utf-8") as f:
        pool = json.load(f)
    sidecar = load_sidecar(name)
    n_pairs = len(pairs) if pairs is not None else len(sidecar)
    have = Counter(c["pair"] for c in pool["cands"])
    asked = sorted(pairs) if pairs is not None else list(range(len(sidecar)))
    dead = [sidecar[i]["tag"] for i in asked if have.get(i, 0) == 0]
    print("pool %s/%s: k %d lanes %d window %s cell %s grade_waste %s"
          % (name, tag, k, lanes, window or "off", cell or "pack", "on" if grade else "off"))
    print("wall %.2f s, peak %.0f MB" % (wall, peak))
    print("cost %s" % json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in
                                  sorted(pool["cost"].items())}))
    print("pairs with a candidate %d of %d, candidates %d" % (n_pairs - len(dead), n_pairs, len(pool["cands"])))
    if dead:
        print("pairs without a candidate:", " ".join(dead))
    fails = Counter()
    for pr in pool["pairs"]:
        for code, n in pr.get("fail", {}).items():
            fails[code] += n
    print("failure codes", dict(sorted(fails.items())))
    waste = [(sidecar[e["pair"]]["tag"], e.get("n_ok", 0), e.get("n_seq", 0), e.get("fail", {}))
             for e in pool["pairs"] if sidecar[e["pair"]]["tag"].startswith("WW")]
    if waste:
        print("waste pairs %d: with a candidate %d, candidates %d, soft misses %s" % (
            len(waste), sum(1 for w in waste if w[1] > 0), sum(w[1] for w in waste),
            {k2: v2 for k2, v2 in sorted(pool["cost"].items()) if k2 in ("n_soft", "n_search")}))
        for t, ok, seq, fl in waste:
            print("  %s n_ok %d n_seq %d fail %s" % (t, ok, seq, fl))
    return 0


def cmd_groups(name, rest):
    pool_tag = opt(rest, "--pool", None, str)
    if rest:
        sys.exit(__doc__)
    g = pair_groups(name)
    if pool_tag is None:
        print(json.dumps({str(i): v for i, v in sorted(g.items())}))
        return 0
    with open(os.path.join(SHIP, name, "pool.%s.json" % pool_tag), encoding="utf-8") as f:
        pool = json.load(f)
    print(json.dumps({str(c["id"]): g[c["pair"]] for c in pool["cands"] if c["pair"] in g}))
    return 0


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "gen":
        return cmd_gen(a[1], a[2:])
    if len(a) >= 3 and a[0] == "pool":
        return cmd_pool(a[1], a[2], a[3:])
    if len(a) >= 2 and a[0] == "groups":
        return cmd_groups(a[1], a[2:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
