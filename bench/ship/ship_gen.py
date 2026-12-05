"""S-1a virtual ship generator (docs/orders/s1a-ship-order.md). Writes <name>.scene.json and <name>.groups.json.
x aft->fwd, y stbd->port (y < 0 is starboard), z tank top->deckhead, mm. A box is `at` (min corner) + `size` in the file.
Virtual: a ship made of zones, each three bays long (24 m) and three decks high, repeated along x. The scale knob is the
number of zones, so a run costs about the same on a small ship and a large one: the sources sit in the zone they feed.
Every zone has the same layout: on each side a power tray, a signal tray, a water rack and a fuel rack run the length of the
ship on every deck (y = +-7000, 6300, 4300, 5300; z = deck + 3000, 2400, 1700, 1700), cut through at the zone bulkheads
by composed openings (a bulkhead is boxes around an opening: the scene has no hole object), and joined between decks by
vertical trunks in shafts through the deck plates (the plates are boxes around the shaft). Terminals are small boxes with
one port each; a cable terminal gets a drop tray and a branch tray (the er1 pattern, without which a port is refused
NO_SUPPORT), a pipe terminal sits under its rack. The coordinates are design input, not paths: nothing computes a path
here, and the kernel's BuildScene turns the scene file into a .obrussa.
The bend radius of every cable spec is the pack's bend factor times its OD (decision C3 of docs/orders/vs-waste-order.md):
the kernel reads r_min_mm and never reads bend_k, so the generator is where the pack's number gets used.
S-1b adds the waste system when asked (--waste N runs per zone; off by default, and a ship without it is as it was). A waste
pipe falls, so it cannot ride the shared tiers: each deck has a collector rack on each side outboard of the power tray (|y| 8300,
700 mm deep, zone-long, so a 22 m run's fall of 0.022 * 22000 + 40 = 524 mm fits), a stack rack through a widened hole of the
shaft plates joins the decks, a drain gully hangs under each deck plate with its port facing down, and a holding tank on the
tank top has its port facing up. The hull is 1500 mm wider for it. The tank is below the gully, so every waste pair has its
port A the higher one. A zone's waste runs have a random stream of their own, so the cable and pipe runs of a ship do not change.
--long adds four runs from the first zone (the engine room end) to the last (the bridge end): a signal cable, a power cable,
a potable water pipe and a fuel pipe, from a terminal in the first zone to one in the last.
Usage: python bench/ship/ship_gen.py <name> [--zones N] [--loads N] [--seed S] [--waste N] [--long] [--family F] [--out DIR]
A run must print no WARN line."""
import argparse
import json
import math
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACK = "marine.dnv.v1"

BAY, ZONE_BAYS, LV_H, PLATE, N_LEV, HALF_B = 8000, 3, 3600, 100, 3, 8000
ZONE_L = BAY * ZONE_BAYS
TH, RACK_D, TW = 100, 200, 300           # cable tray depth, pipe rack depth, tray width
GLAND = 50                               # port offset from the face
Z_TIER = {"pow": 3000, "sig": 2400, "wat": 1700, "fuel": 1700}       # tray / rack centre above the deck
Y_TIER = {"pow": 7000, "sig": 6300, "wat": 4300, "fuel": 5300}       # |y| of the tray / rack
Y_EQ = 2500                              # |y| of a cable terminal box
BOX = (500, 600, 1000)                   # a terminal box: x, y, z
SLOT_X = [700, 1400, 2100, 2800, 5600, 6300, 7000]   # in a bay; the shaft at 4000 keeps 900 clear on both sides
SHAFT_BAYS = (0, 2)
SHAFT_X = 4000
OPEN_Y = (3900, 7300)                    # |y| span of a bulkhead opening and of a shaft hole
OPEN_Z = (600, 3300)                     # z of a bulkhead opening above the deck
SEP_MM = 400                             # trays and racks of two systems keep at least this
SYS_OF = {"pow": "lv_power", "sig": "lv_signal", "wat": "water_potable", "fuel": "fuel", "waste": "water_waste"}
WASTE_Y, WASTE_Z, WASTE_D = 8300, 2200, 700   # |y| of a waste collector and its stack; centre above the deck; rack depth
WASTE_HALF_B = 9500                      # the half beam of a ship with waste (the others keep HALF_B)
WASTE_HOLE_Y = 8700                      # a shaft's plates are open out to this |y| when the ship has waste
WASTE_EDGE = 500                         # a collector ends this far short of a bulkhead
GULLY = (500, 600, 600)                  # a drain gully under a deck plate: x, y, z
WASTE_OD, WASTE_SLOPE = 90.0, 0.02       # DN80 soil pipe; the fall the verifier asks of a waste pipe

# Catalogue ODs (er1's sources: Prysmian/Draka NEK 606 RFOU for the power cables, RFOU(c) for the signal pair).
CABLES = {  # name: (od, shielded, net, solver sys)
    "P16": (22.5, False, "pow"), "P6": (17.5, False, "pow"), "P2": (14.5, False, "pow"), "S": (13.0, True, "sig"),
}
PIPES = {"PW": (50.0, "wat"), "FU": (40.0, "fuel")}


# M-1a: a ship family is a set of knobs on the same generator. The default family is the ship as it always was.
FAMILY_DEFAULTS = {
    "bay": BAY, "zone_bays": ZONE_BAYS, "lv_h": LV_H, "n_lev": N_LEV,      # geometry: bay length, bays per zone, deck height, decks
    "red_every": 4, "wat_every": 3, "fuel_every": 5, "sig_every": 1,       # run mix: every n-th load has the run (0 = never)
    "cab_mix": ("P16", "P6", "P6", "P2", "P2"),                            # the power cable specs a load draws from
    "level_pool": None, "bay_pool": None,                                  # decks and bays a load may sit on (None = all)
    "shaft_bays": None,                                                    # bays with a shaft through the deck plates (None = first and last)
}


class Family:
    """A name and the knobs that differ from FAMILY_DEFAULTS. Resolved when a ship is built, not when the module loads."""

    def __init__(self, name="f1", **knobs):
        unknown = sorted(set(knobs) - set(FAMILY_DEFAULTS))
        if unknown:
            raise ValueError("unknown family knobs %s" % unknown)
        self.name = name
        self.knobs = {}
        for k, v in knobs.items():
            v = tuple(v) if isinstance(v, list) else v
            if v != FAMILY_DEFAULTS[k]:
                self.knobs[k] = v

    @property
    def is_default(self):
        return not self.knobs

    def get(self, key):
        return self.knobs[key] if key in self.knobs else FAMILY_DEFAULTS[key]

    def as_params(self):
        """What a scene file records of a family that is not the default one: its name and the knobs that differ."""
        return dict({"name": self.name}, **{k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(self.knobs.items())})


def slots_for(bay, shaft_x):
    """x of the terminal slots in a bay, 700 mm apart: the left ones keep 1200 mm clear of the shaft, the right ones start
    1600 mm past it and keep 1000 mm from the bay end (for a bay of 8000 with its shaft at 4000 these are SLOT_X)."""
    left, x = [], 700
    while x <= shaft_x - 1200:
        left.append(x)
        x += 700
    right, x = [], shaft_x + 1600
    while x <= bay - 1000:
        right.append(x)
        x += 700
    return left + right


def pack_bend_k():
    with open(os.path.join(REPO, "packs", PACK + ".json"), encoding="utf-8") as f:
        return json.load(f)["bend_k"]


def specs(bend_k, waste=False):
    out = []
    for n, (od, shielded, net) in CABLES.items():
        # IEC 60092-352 Table 4 as the pack tags it: unshielded 4D up to 25 mm OD and 6D above, shielded 5D.
        k = bend_k["shielded"] if shielded else (bend_k["unshielded"] if od <= 25 else 6)
        out.append({"name": n, "od_mm": od, "r_min_mm": round(k * od, 1), "sys": SYS_OF[net], "solver": "cable"})
    for n, (od, net) in PIPES.items():
        out.append({"name": n, "od_mm": od, "r_min_mm": round(1.5 * od, 1), "sys": SYS_OF[net], "solver": "pipe"})
    if waste:
        out.append({"name": "WW", "od_mm": WASTE_OD, "r_min_mm": round(1.5 * WASTE_OD, 1), "sys": SYS_OF["waste"],
                    "solver": "pipe", "slope_min": WASTE_SLOPE})
    return out


class Ship:
    def __init__(self, zones, loads, seed, waste=0, long=False, family=None):
        self.zones, self.loads, self.rnd = zones, loads, random.Random(seed)
        self.waste, self.long = waste, long
        self.fam = family or Family()
        f = self.fam.get
        self.bay, self.zone_bays, self.lv_h, self.n_lev = f("bay"), f("zone_bays"), f("lv_h"), f("n_lev")
        self.zone_l = self.bay * self.zone_bays
        self.shaft_x = self.bay // 2
        self.shaft_bays = f("shaft_bays") or ((0, self.zone_bays - 1) if self.zone_bays >= 3 else (0,))
        self.slots = slots_for(self.bay, self.shaft_x)
        self.wrnd = random.Random(seed * 1000003 + 77)
        self.half_b = WASTE_HALF_B if waste else HALF_B
        self.shaft_y1 = WASTE_HOLE_Y if waste else OPEN_Y[1]
        self.L = zones * self.zone_l
        self.boxes = []          # dicts with name, at, size, kind, net
        self.ports, self.pairs, self.groups = [], [], {}
        self.used = {}           # (zone, level, bay, side, row) -> slots taken
        self.specs = {s["name"]: s for s in specs(pack_bend_k(), waste > 0)}
        self.warn = []

    # ---- boxes
    def add(self, name, mn, size, kind, net=None):
        self.boxes.append({"name": name, "at": [float(v) for v in mn], "size": [float(v) for v in size],
                           "kind": kind, "net": net})

    def structure(self):
        L = self.L
        top = self.n_lev * self.lv_h
        hb = self.half_b
        self.add("SHELL_S", (-PLATE, -hb - PLATE, -PLATE), (L + 2 * PLATE, PLATE, top + PLATE), "hull")
        self.add("SHELL_P", (-PLATE, hb, -PLATE), (L + 2 * PLATE, PLATE, top + PLATE), "hull")
        for z in range(self.zones):
            for b in range(self.zone_bays):
                x0 = z * self.zone_l + b * self.bay
                shaft = b in self.shaft_bays
                for k in range(self.n_lev + 1):
                    zk = k * self.lv_h
                    nm = "DECK%d_Z%d_B%d" % (k, z, b)
                    if shaft and 1 <= k <= self.n_lev - 1:
                        xs = x0 + self.shaft_x
                        xa, xb = xs - 400, xs + 400
                        self.add(nm + "_A", (x0, -hb, zk - PLATE), (xa - x0, 2 * hb, PLATE), "hull")
                        self.add(nm + "_B", (xb, -hb, zk - PLATE), (x0 + self.bay - xb, 2 * hb, PLATE), "hull")
                        self.add(nm + "_M", (xa, -OPEN_Y[0], zk - PLATE), (xb - xa, 2 * OPEN_Y[0], PLATE), "hull")
                        for s, tag in ((-1, "S"), (1, "P")):
                            lo, hi = (self.shaft_y1, hb) if s > 0 else (-hb, -self.shaft_y1)
                            self.add(nm + "_" + tag, (xa, lo, zk - PLATE), (xb - xa, hi - lo, PLATE), "hull")
                    else:
                        self.add(nm, (x0, -hb, zk - PLATE), (self.bay, 2 * hb, PLATE), "hull")
        # transverse bulkheads: end bulkheads solid, the ones between zones cut by an opening per side per deck
        for i in range(self.zones + 1):
            x = i * self.zone_l
            end = i == 0 or i == self.zones
            xm = -PLATE if i == 0 else (L if i == self.zones else x)
            for k in range(self.n_lev):
                zk = k * self.lv_h
                h = self.lv_h - PLATE
                nm = "BHD%d_L%d" % (i, k)
                if end:
                    self.add(nm, (xm, -hb, zk), (PLATE, 2 * hb, h), "hull")
                    continue
                self.add(nm + "_C", (xm, -OPEN_Y[0], zk), (PLATE, 2 * OPEN_Y[0], h), "hull")
                for s, tag in ((-1, "S"), (1, "P")):
                    lo, hi = (OPEN_Y[1], hb) if s > 0 else (-hb, -OPEN_Y[1])
                    self.add(nm + "_" + tag + "O", (xm, lo, zk), (PLATE, hi - lo, h), "hull")
                    ylo, yhi = (OPEN_Y[0], OPEN_Y[1]) if s > 0 else (-OPEN_Y[1], -OPEN_Y[0])
                    self.add(nm + "_" + tag + "L", (xm, ylo, zk), (PLATE, yhi - ylo, OPEN_Z[0]), "hull")
                    self.add(nm + "_" + tag + "H", (xm, ylo, zk + OPEN_Z[1]), (PLATE, yhi - ylo, h - OPEN_Z[1]), "hull")

    def trunks(self):
        L = self.L
        for k in range(self.n_lev):
            zk = k * self.lv_h
            for s, tag in ((-1, "S"), (1, "P")):
                for net, ytier in Y_TIER.items():
                    d = RACK_D if net in ("wat", "fuel") else TH
                    z0 = zk + Z_TIER[net] - d / 2
                    self.add("TR_%s_L%d_%s" % (net, k, tag), (1000, s * ytier - TW / 2, z0), (L - 2000, TW, d),
                             "tray", net)
        # cross trays in the middle bay join the two sides' power trays and the two sides' signal trays: a feeder from
        # the other switchboard (the second feed of a critical load) has to get across
        cb = self.zone_bays // 2
        for z in range(self.zones):
            xc = z * self.zone_l + cb * self.bay + self.bay // 2
            for k in range(self.n_lev):
                for net in ("pow", "sig"):
                    ym = Y_TIER[net]
                    self.add("XT_%s_Z%d_L%d" % (net, z, k), (xc - TW / 2, -ym - TW / 2, k * self.lv_h + Z_TIER[net] - TH / 2),
                             (TW, 2 * ym + TW, TH), "tray", net)
        for z in range(self.zones):
            for b in self.shaft_bays:
                xs = z * self.zone_l + b * self.bay + self.shaft_x
                for k in range(self.n_lev - 1):
                    zk = k * self.lv_h
                    for s, tag in ((-1, "S"), (1, "P")):
                        for net, ytier in Y_TIER.items():
                            d = RACK_D if net in ("wat", "fuel") else TH
                            self.add("RS_%s_Z%d_B%d_L%d_%s" % (net, z, b, k, tag),
                                     (xs - TW / 2, s * ytier - TW / 2, zk + Z_TIER[net] - d / 2), (TW, TW, self.lv_h),
                                     "tray", net)

    def waste_racks(self):
        """A collector per deck and side, zone-long and clear of the bulkheads, and a stack through each shaft."""
        for z in range(self.zones):
            x0 = z * self.zone_l + WASTE_EDGE
            for k in range(self.n_lev):
                z0 = k * self.lv_h + WASTE_Z - WASTE_D / 2
                for s, tag in ((-1, "S"), (1, "P")):
                    self.add("WC_Z%d_L%d_%s" % (z, k, tag), (x0, s * WASTE_Y - TW / 2, z0),
                             (self.zone_l - 2 * WASTE_EDGE, TW, WASTE_D), "tray", "waste")
            for b in self.shaft_bays:
                xs = z * self.zone_l + b * self.bay + self.shaft_x
                for k in range(self.n_lev - 1):
                    for s, tag in ((-1, "S"), (1, "P")):
                        self.add("WK_Z%d_B%d_L%d_%s" % (z, b, k, tag),
                                 (xs - TW / 2, s * WASTE_Y - TW / 2, k * self.lv_h + WASTE_Z - WASTE_D / 2),
                                 (TW, TW, self.lv_h), "tray", "waste")

    # ---- terminals
    def alloc(self, zone, level, bay, side, row):
        # The asked deck's bays first, in order; a deck that is full spills to the next deck of the zone, so a zone
        # of random loads never fails on a crowded side. A layout that fitted its decks keeps its terminals.
        for dlev in range(self.n_lev):
            lev = (level + dlev) % self.n_lev
            for dbay in range(self.zone_bays):
                b = (bay + dbay) % self.zone_bays
                key = (zone, lev, b, side, row)
                n = self.used.get(key, 0)
                if n < len(self.slots):
                    self.used[key] = n + 1
                    return lev, b, zone * self.zone_l + b * self.bay + self.slots[n]
        raise RuntimeError("zone %d side %d row %s is full" % (zone, side, row))

    def cable_terminal(self, pname, spec, zone, level, bay, side):
        od, _, net = CABLES[spec]
        sp = self.specs[spec]
        level, b, x = self.alloc(zone, level, bay, side, "cab")
        zf = level * self.lv_h
        self.add("T_" + pname, (x - BOX[0] / 2, side * Y_EQ - BOX[1] / 2, zf), BOX, "equip")
        p = [x, side * (Y_EQ + BOX[1] / 2 + GLAND), zf + 600]
        ax = [0, side, 0]
        need = sp["r_min_mm"] + 2 * od + 50
        d_att = max(300.0, need)
        if d_att > 550 + sp["r_min_mm"]:
            self.warn.append("%s: d_att %.0f > clip reach %.0f" % (pname, d_att, 550 + sp["r_min_mm"]))
        cy = p[1] + side * d_att
        tier_bottom = zf + Z_TIER[net] - TH / 2
        zb = zf + 400
        self.add("D_" + pname, (x - TW / 2, cy - TW / 2, zb), (TW, TW, tier_bottom - zb), "tray", net)
        ym = side * Y_TIER[net]
        lo, hi = min(ym, cy) - TW / 2, max(ym, cy) + TW / 2
        self.add("B_" + pname, (x - TW / 2, lo, tier_bottom), (TW, hi - lo, TH), "tray", net)
        self.ports.append({"name": pname, "spec": spec, "p": p, "ax": ax})

    def pipe_terminal(self, pname, spec, zone, level, bay, side):
        _, net = PIPES[spec]
        level, b, x = self.alloc(zone, level, bay, side, net)
        zf = level * self.lv_h
        y = side * Y_TIER[net]
        self.add("T_" + pname, (x - BOX[0] / 2, y - BOX[1] / 2, zf), BOX, "equip")
        self.ports.append({"name": pname, "spec": spec, "p": [x, y, zf + BOX[2] + GLAND], "ax": [0, 0, 1]})

    def gully(self, pname, zone, level, bay, side):
        """A drain gully hung under the deck plate above its level; its port is on the underside and faces down."""
        level, b, x = self.alloc(zone, level, bay, side, "waste")
        top = (level + 1) * self.lv_h - PLATE
        y = side * WASTE_Y
        self.add("T_" + pname, (x - GULLY[0] / 2, y - GULLY[1] / 2, top - GULLY[2]), GULLY, "equip")
        self.ports.append({"name": pname, "spec": "WW", "p": [x, y, top - GULLY[2] - GLAND], "ax": [0, 0, -1]})

    def tank(self, pname, zone, bay, side):
        """A holding tank on the tank top; its port is on top and faces up."""
        level, b, x = self.alloc(zone, 0, bay, side, "tank")
        if level != 0:
            raise RuntimeError("zone %d side %d has no room for a tank on the tank top" % (zone, side))
        y = side * WASTE_Y
        self.add("T_" + pname, (x - BOX[0] / 2, y - BOX[1] / 2, 0), BOX, "equip")
        self.ports.append({"name": pname, "spec": "WW", "p": [x, y, BOX[2] + GLAND], "ax": [0, 0, 1]})

    def pair(self, tag, spec, a_kind, a_where, b_kind, b_where, group=None):
        term = self.cable_terminal if a_kind == "cab" else self.pipe_terminal
        term(tag + ".A", spec, *a_where)
        (self.cable_terminal if b_kind == "cab" else self.pipe_terminal)(tag + ".B", spec, *b_where)
        self.pairs.append({"tag": tag, "a": tag + ".A", "b": tag + ".B", "spec": spec})
        if group:
            self.groups.setdefault(group, []).append(tag)

    def layout(self):
        """The runs. Loads sit on random decks, bays and sides of their zone; feeders, tanks and the zone control
        cabinet sit in the machinery bay (bay 0, deck 0) and the control bay (bay 1, deck 1)."""
        r = self.rnd
        f = self.fam.get
        red, wat, fuel, sig = f("red_every"), f("wat_every"), f("fuel_every"), f("sig_every")
        mix, level_pool, bay_pool = f("cab_mix"), f("level_pool"), f("bay_pool")
        for z in range(self.zones):
            for i in range(self.loads):
                lev = r.randrange(self.n_lev) if level_pool is None else r.choice(level_pool)
                bay = r.randrange(self.zone_bays) if bay_pool is None else r.choice(bay_pool)
                side = r.choice((-1, 1))
                spec = r.choice(mix)
                load = (z, lev, bay, side)
                feed = (z, 0, 0, side)
                self.pair("PW_Z%dL%02d" % (z, i), spec, "cab", feed, "cab", load)
                if red and i % red == 0:   # a critical load has a second feeder from the other side's switchboard
                    self.pair("PX_Z%dL%02d" % (z, i), spec, "cab", (z, 0, 0, -side), "cab", load,
                              group="RED_Z%dL%02d" % (z, i))
                    self.groups["RED_Z%dL%02d" % (z, i)].insert(0, "PW_Z%dL%02d" % (z, i))
                if sig and i % sig == 0:
                    self.pair("SG_Z%dL%02d" % (z, i), "S", "cab", load, "cab", (z, 1, 1, side))
                if wat and i % wat == 0:
                    self.pair("WA_Z%dL%02d" % (z, i), "PW", "pipe", (z, 0, 0, side), "pipe", load)
                if fuel and i % fuel == 0:
                    self.pair("FO_Z%dL%02d" % (z, i), "FU", "pipe", (z, 0, 1, side), "pipe", load)
            if z + 1 < self.zones:   # the control cabinets of neighbouring zones talk across the bulkhead
                self.pair("LK_Z%d" % z, "S", "cab", (z, 1, 1, 1), "cab", (z + 1, 1, 1, 1))
        w = self.wrnd
        for z in range(self.zones):
            for i in range(self.waste):
                tag, side = "WW_Z%dL%02d" % (z, i), w.choice((-1, 1))
                self.gully(tag + ".A", z, w.randrange(self.n_lev), w.randrange(self.zone_bays), side)
                self.tank(tag + ".B", z, w.randrange(self.zone_bays), side)
                self.pairs.append({"tag": tag, "a": tag + ".A", "b": tag + ".B", "spec": "WW"})
        if self.long and self.zones > 1:
            f0, e = 0, self.zones - 1
            top, last = self.n_lev - 1, self.zone_bays - 1
            sfx = "Z%d_Z%d" % (f0, e)
            self.pair("LS_" + sfx, "S", "cab", (e, top, 1, 1), "cab", (f0, 1, 1, 1))
            self.pair("LP_" + sfx, "P6", "cab", (f0, 0, 0, -1), "cab", (e, top, 0, -1))
            self.pair("LW_" + sfx, "PW", "pipe", (f0, 0, 0, 1), "pipe", (e, top, last, 1))
            self.pair("LF_" + sfx, "FU", "pipe", (f0, 0, 1, -1), "pipe", (e, 0, 1, -1))

    # ---- self-checks
    @staticmethod
    def dist(a, b):
        d = 0.0
        for i in range(3):
            lo = max(a["at"][i], b["at"][i])
            hi = min(a["at"][i] + a["size"][i], b["at"][i] + b["size"][i])
            d += max(0.0, lo - hi) ** 2
        return math.sqrt(d)

    def near_pairs(self, boxes, reach):
        """Pairs of boxes whose x spans come within reach, found by bucketing along x."""
        bucket = {}
        for i, b in enumerate(boxes):
            for c in range(int((b["at"][0] - reach) // 2000), int((b["at"][0] + b["size"][0] + reach) // 2000) + 1):
                bucket.setdefault(c, []).append(i)
        seen = set()
        for lst in bucket.values():
            for ii, i in enumerate(lst):
                for j in lst[ii + 1:]:
                    if (i, j) not in seen:
                        seen.add((i, j))
                        yield boxes[i], boxes[j]

    def checks(self):
        w = self.warn
        trays = [b for b in self.boxes if b["kind"] == "tray"]
        for b in trays:
            lng, mid = max(b["size"]), sorted(b["size"])[1]
            if lng < 3 * mid:
                w.append("tray %s: long %.0f < 3 x mid %.0f (no axis)" % (b["name"], lng, mid))
        solid = [b for b in self.boxes if b["kind"] != "tray"]
        for a, b in self.near_pairs(self.boxes, 0):
            if a["kind"] == "tray" and b["kind"] == "tray":
                if a["net"] != b["net"] and self.dist(a, b) < SEP_MM:
                    w.append("trays %s ~ %s of two systems %.0f apart" % (a["name"], b["name"], self.dist(a, b)))
                continue
            if self.dist(a, b) <= 0.0 and not (a["kind"] == "hull" and b["kind"] == "hull"):
                # a box that touches is no overlap: the loop above is distance 0, so look at the open interiors
                if all(a["at"][i] < b["at"][i] + b["size"][i] - 0.5 and b["at"][i] < a["at"][i] + a["size"][i] - 0.5
                       for i in range(3)):
                    w.append("%s overlaps %s" % (a["name"], b["name"]))
        hulls = [b for b in self.boxes if b["kind"] == "hull"]
        for a, b in self.near_pairs(hulls, 0):
            if all(a["at"][i] < b["at"][i] + b["size"][i] - 0.5 and b["at"][i] < a["at"][i] + a["size"][i] - 0.5
                   for i in range(3)):
                w.append("hull boxes %s and %s overlap" % (a["name"], b["name"]))
        by_name = {b["name"]: b for b in self.boxes}
        for p in self.ports:
            pt = {"at": p["p"], "size": [0, 0, 0]}
            for b in solid:
                if abs(b["at"][0] - p["p"][0]) > 3000 and abs(b["at"][0] + b["size"][0] - p["p"][0]) > 3000:
                    continue
                if self.dist(pt, b) < 1:
                    w.append("port %s inside %s" % (p["name"], b["name"]))
        cab = {p["name"]: p for p in self.ports}
        for pr in self.pairs:
            for e in (pr["a"], pr["b"]):
                if cab[e]["spec"] != pr["spec"]:
                    w.append("pair %s: port %s spec %s" % (pr["tag"], e, cab[e]["spec"]))
        for g, tags in self.groups.items():
            if len(tags) < 2:
                w.append("group %s has %d member" % (g, len(tags)))
        for pr in self.pairs:
            if self.specs[pr["spec"]]["sys"] != SYS_OF["waste"]:
                continue
            a, b = cab[pr["a"]], cab[pr["b"]]
            if not a["p"][2] > b["p"][2]:
                w.append("waste pair %s: port A (z %.0f) is not above port B (z %.0f)" % (pr["tag"], a["p"][2], b["p"][2]))
            if a["ax"][2] != -1 or b["ax"][2] != 1:
                w.append("waste pair %s: port A must face down and port B up" % pr["tag"])
        if self.waste and WASTE_D - 40 < WASTE_SLOPE * 1.1 * (self.zone_l - 2 * WASTE_EDGE):
            w.append("a collector %d mm deep is too shallow for a fall of its whole length" % WASTE_D)
        return w


def build(zones, loads, seed, waste=0, long=False, family=None):
    sh = Ship(zones, loads, seed, waste, long, family)
    sh.structure()
    sh.trunks()
    if waste:
        sh.waste_racks()
    sh.layout()
    sh.checks()
    return sh


def scene_of(sh, name):
    return {
        "format": "obrussa-scene", "version": 1, "kind": "ship", "virtual": True, "units": "mm", "pack": PACK,
        "frame": "x aft->fwd, y stbd->port, z tank top->deckhead; box = min corner 'at' + 'size'",
        "params": dict({"name": name, "zones": sh.zones, "loads": sh.loads}, **({"waste": sh.waste} if sh.waste else {}),
                       **({"long": True} if sh.long else {}), **({} if sh.fam.is_default else {"family": sh.fam.as_params()})),
        "assumptions": [
            ("Virtual ship of %d zones, each 24 m x 16 m x 3 decks of 3.6 m. Not a real ship." % sh.zones) if sh.fam.is_default else
            ("Virtual ship of %d zones of family %s, each %.1f m x 16 m x %d decks of %.1f m. Not a real ship."
             % (sh.zones, sh.fam.name, sh.zone_l / 1000, sh.n_lev, sh.lv_h / 1000)),
            "Layout, terminal positions and the run list are the author's. Cable ODs are catalogue values (RFOU / RFOU(c)).",
            "Bend radius is the pack's bend_k times the OD (4D unshielded up to 25 mm OD, 6D above, 5D shielded).",
            "Pipe elbow radius is 1.5 x OD. Pipes and cables share the decks, with trays of the two kinds apart.",
        ] + (["Waste: DN80 soil pipes (OD 90) fall at least 2 %% in zone-long collector racks 700 mm deep outboard of the "
              "power trays, joined between decks by stack racks; %d runs per zone, a gully under a deck plate to a tank on the "
              "tank top. The hull is 19 m wide." % sh.waste] if sh.waste else [])
        + (["Four long runs join the first zone and the last: a signal cable, a power cable, a potable water pipe and a fuel pipe. "
            "Zones are alike; the first stands for the engine room end and the last for the bridge end."] if sh.long else []),
        "boxes": [dict(name=b["name"], at=[round(v, 1) for v in b["at"]], size=[round(v, 1) for v in b["size"]],
                       **({"tray": True, "net": b["net"]} if b["kind"] == "tray" else {"role": b["kind"]}))
                  for b in sh.boxes],
        "specs": list(sh.specs.values()),
        "ports": [dict(name=p["name"], spec=p["spec"], p=[round(v, 1) for v in p["p"]], ax=p["ax"]) for p in sh.ports],
        "cables": sh.pairs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name")
    ap.add_argument("--zones", type=int, default=3)
    ap.add_argument("--loads", type=int, default=11)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--waste", type=int, default=0)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--family", default=None, help="a family of bench/ship/families.json (default: the S-1 ship)")
    ap.add_argument("--open-heldout", action="store_true", help="build with a sealed held-out seed (only a split that opens them says so)")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    fam = None
    if a.family:
        import families
        families.guard(a.seed, open_heldout=a.open_heldout)
        fam = families.family(a.family)
    sh = build(a.zones, a.loads, a.seed, a.waste, a.long, fam)
    by_sys = {}
    for pr in sh.pairs:
        s = sh.specs[pr["spec"]]["sys"]
        by_sys[s] = by_sys.get(s, 0) + 1
    print("ship %s: zones %d boxes %d (trays %d) ports %d runs %d %s groups %d"
          % (a.name, sh.zones, len(sh.boxes), sum(1 for b in sh.boxes if b["kind"] == "tray"), len(sh.ports),
             len(sh.pairs), dict(sorted(by_sys.items())), len(sh.groups)))
    for w in sh.warn:
        print("WARN", w)
    scene = scene_of(sh, a.name)
    os.makedirs(a.out, exist_ok=True)
    sp = os.path.join(a.out, a.name + ".scene.json")
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f, indent=1, ensure_ascii=True)
        f.write("\n")
    with open(os.path.join(a.out, a.name + ".groups.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"groups": sh.groups}, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", sp)
    return 1 if sh.warn else 0


if __name__ == "__main__":
    sys.exit(main())
