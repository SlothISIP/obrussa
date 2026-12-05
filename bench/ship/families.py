"""M-1a ship families (docs/orders/m1a-family-order.md): the registry file, the families it names, and the (zones, loads) of a
ship of about n runs.
  python bench/ship/families.py list                 families, roles, seeds, registry sha256
  python bench/ship/families.py cell <family> <n>    the zones, loads and run count of the cell of about n runs
  python bench/ship/families.py gen <family> <n> <seed> <name> [--out DIR]     a scene and its groups, as ship_gen.py writes them
A family is a set of knobs on ship_gen.py (ship_gen.Family); f1 has none and is the ship of S-1a and S-1b. The registry
(families.json) names five training families and three held-out ones; the held-out ones are sealed until a split opens them.
A cell grows the ship by zones at the nominal load density (the S-1a rule: a run costs about the same on a small ship and a
large one), so a cell of 1000 runs is a ship of about thirty zones, a virtual ship that is not a vessel."""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ship_gen  # noqa: E402

PATH = os.path.join(HERE, "families.json")
LONG_RUNS = 4          # a signal cable, a power cable, a potable water pipe and a fuel pipe between the end zones


def registry(path=PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256(path=PATH):
    """Of the registry's canonical JSON, so that a checkout with other line endings has the same one."""
    text = json.dumps(registry(path), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def family(name, reg=None):
    reg = reg or registry()
    return ship_gen.Family(name, **reg["families"][name]["knobs"])


def names(role, reg=None):
    reg = reg or registry()
    return sorted(n for n, v in reg["families"].items() if v["role"] == role)


def every(loads, n):
    """How many of `loads` loads have a run that every n-th load has (n = 0: none)."""
    return -(-loads // n) if n else 0


def run_count(fam, zones, loads, waste, long):
    """The runs of a ship, without building it: a feeder per load, and per zone its signal, redundancy, water and fuel runs and
    its waste runs, a link between the control cabinets of neighbouring zones, and the long runs when asked."""
    g = fam.get
    per_zone = loads + every(loads, g("sig_every")) + every(loads, g("red_every")) + every(loads, g("wat_every")) \
        + every(loads, g("fuel_every")) + waste
    return zones * per_zone + (zones - 1) + (LONG_RUNS if long and zones > 1 else 0)


def loads_cap(fam):
    """The most loads a zone takes without a side of a deck running out of cable terminal slots (70 % of them)."""
    g = fam.get
    slots = len(ship_gen.slots_for(g("bay"), g("bay") // 2))
    per_side = g("n_lev") * g("zone_bays") * slots
    terminals = 2 + 2.0 * (1 / g("sig_every") if g("sig_every") else 0) + 2.0 * (1 / g("red_every") if g("red_every") else 0)
    return int(0.7 * 2 * per_side / terminals)


def plan_cell(fam, n, reg=None):
    """The (zones, loads, waste, long) of the ship of about n runs: within the tolerance, the load density nearest the nominal
    one, then the fewest zones. Returns a dict with the run count the ship will have."""
    reg = reg or registry()
    lad = reg["ladder"]
    lo, hi = lad["loads_range"]
    hi = min(hi, loads_cap(fam))
    if hi < lo:
        raise ValueError("family %s takes %d loads a zone, under the %d the ladder needs" % (fam.name, hi, lo))
    waste, nominal = lad["waste_per_zone"], lad["loads_nominal"]
    tol = max(2, math.ceil(lad["tolerance"] * n))
    best = None
    for zones in range(1, 400):
        if run_count(fam, zones, lo, waste, zones > 1) > n + tol:
            break
        for loads in range(lo, hi + 1):
            runs = run_count(fam, zones, loads, waste, zones > 1)
            key = (abs(runs - n) > tol, abs(loads - nominal), zones, abs(runs - n))
            if best is None or key < best[0]:
                best = (key, {"zones": zones, "loads": loads, "waste": waste, "long": zones > 1, "runs": runs})
    return best[1]


def guard(seed, reg=None, open_heldout=False):
    """The held-out seeds are sealed: nothing builds a ship with one until a split opens them (open_heldout)."""
    reg = reg or registry()
    if seed in reg["seeds"]["heldout"] and not open_heldout:
        raise PermissionError("seed %d is a sealed held-out seed (bench/ship/families.json); a split opens it once" % seed)


def build(name, n, seed, reg=None, open_heldout=False):
    """The generator's ship of family `name` at the cell of about n runs."""
    reg = reg or registry()
    guard(seed, reg, open_heldout)
    fam = family(name, reg)
    c = plan_cell(fam, n, reg)
    return ship_gen.build(c["zones"], c["loads"], seed, c["waste"], c["long"], fam), c


def main():
    a = sys.argv[1:]
    if a[:1] == ["list"]:
        reg = registry()
        print("registry %s sha256 %s" % (os.path.relpath(PATH, os.getcwd()), sha256()))
        for nm, v in reg["families"].items():
            print("  %-3s %-8s %s %s" % (nm, v["role"], v["knobs"], v["label"]))
        print("seeds", reg["seeds"], "ladder", reg["ladder"])
        return 0
    if len(a) == 3 and a[0] == "cell":
        fam = family(a[1])
        print(json.dumps(plan_cell(fam, int(a[2]))))
        return 0
    if len(a) >= 5 and a[0] == "gen":
        out = os.path.join(HERE, "out")
        if "--out" in a:
            i = a.index("--out")
            out = a[i + 1]
            del a[i:i + 2]
        sh, c = build(a[1], int(a[2]), int(a[3]))
        for w in sh.warn:
            print("WARN", w)
        os.makedirs(out, exist_ok=True)
        scene = ship_gen.scene_of(sh, a[4])
        with open(os.path.join(out, a[4] + ".scene.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(scene, f, indent=1, ensure_ascii=True)
            f.write("\n")
        with open(os.path.join(out, a[4] + ".groups.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump({"groups": sh.groups}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("ship %s: family %s %s, runs %d, WARN %d" % (a[4], a[1], c, len(sh.pairs), len(sh.warn)))
        return 1 if sh.warn else 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
