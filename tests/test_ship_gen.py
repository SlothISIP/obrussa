"""S-1a/S-1b: the ship generator's self-check, audited from the scene file, and a mutation table
(docs/orders/s1a-ship-order.md, docs/orders/s1b-w1-order.md).
  python tests/test_ship_gen.py
The audit reads the scene dict and the groups, not the generator's objects, so it can disagree with the generator's own
checks(); each mutation of the generator must make at least one audit line appear. A clean run ends with `OK`."""
import copy
import hashlib
import json
import os
import re
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
import ship_gen  # noqa: E402

NET_OF = {"lv_power": "pow", "lv_signal": "sig", "water_potable": "wat", "fuel": "fuel", "water_waste": "waste"}
CABLE_SPAN = 400                                   # the pack's clip_span for a cable
CABLE_REACH, PIPE_REACH = 400 + 150, 1500 + 150   # clip_span + clip_end (refuse_early's NO_SUPPORT budget)
SCENE_SHA = {"z1": "2d2eed5b3d38d36c",            # sha256 prefix of the 1-zone, 11-load, seed-1 scene as written
             "z1w": "cd2a8805f8eb9d20"}                    # the same with 4 waste runs per zone


def box_dist(a, b):
    d = 0.0
    for i in range(3):
        lo = max(a["at"][i], b["at"][i])
        hi = min(a["at"][i] + a["size"][i], b["at"][i] + b["size"][i])
        d += max(0.0, lo - hi) ** 2
    return d ** 0.5


def interiors_overlap(a, b):
    return all(a["at"][i] < b["at"][i] + b["size"][i] - 0.5 and b["at"][i] < a["at"][i] + a["size"][i] - 0.5
               for i in range(3))


def touching_pairs(boxes, reach):
    """Index pairs whose x spans come within reach, by bucketing along x."""
    bucket = {}
    for i, b in enumerate(boxes):
        lo, hi = b["at"][0] - reach, b["at"][0] + b["size"][0] + reach
        for c in range(int(lo // 2000), int(hi // 2000) + 1):
            bucket.setdefault(c, []).append(i)
    seen = set()
    for lst in bucket.values():
        for ii, i in enumerate(lst):
            for j in lst[ii + 1:]:
                if (i, j) not in seen:
                    seen.add((i, j))
                    yield i, j


def audit(scene, groups, zones, loads, fam=None):
    """Every way the scene breaks what the kernel needs of it, one line each. `fam` is the ship's family (M-1a); none is the S-1 ship."""
    fam = fam or ship_gen.Family()
    zone_l = fam.get("zone_bays") * fam.get("bay")
    out = []
    boxes = scene["boxes"]
    trays = [b for b in boxes if b.get("tray")]
    hulls = [b for b in boxes if b.get("role") == "hull"]
    specs = {s["name"]: s for s in scene["specs"]}
    for b in trays:
        if max(b["size"]) < 3 * sorted(b["size"])[1]:
            out.append("tray %s has no long axis" % b["name"])
    # trays of two systems keep their distance; a tray clears every hull box (so a tray through a bulkhead goes
    # through its opening, and an opening is at least as wide and as high as the tray)
    for i, j in touching_pairs(trays, 0):
        a, b = trays[i], trays[j]
        if a["net"] != b["net"] and box_dist(a, b) < ship_gen.SEP_MM:
            out.append("trays %s and %s of two systems %.0f apart" % (a["name"], b["name"], box_dist(a, b)))
    for t in trays:
        for h in hulls:
            if interiors_overlap(t, h):
                out.append("tray %s crosses %s" % (t["name"], h["name"]))
    # every port is within the clip budget of a tray of its system, and a branch tray of a terminal joins a trunk
    by_net = {}
    for t in trays:
        by_net.setdefault(t["net"], []).append(t)
    for p in scene["ports"]:
        sp = specs[p["spec"]]
        net = NET_OF[sp["sys"]]
        pt = {"at": p["p"], "size": [0, 0, 0]}
        reach = PIPE_REACH if sp["solver"] == "pipe" else CABLE_REACH
        if not any(box_dist(pt, t) <= reach for t in by_net.get(net, [])):
            out.append("port %s has no %s tray within %d mm" % (p["name"], net, reach))
    parent = list(range(len(trays)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # the kernel joins two islands by contact or by a hop of at most the pack's clip span (traynet.cpp, tn_island_graph)
    for i, j in touching_pairs(trays, CABLE_SPAN):
        if trays[i]["net"] == trays[j]["net"] and box_dist(trays[i], trays[j]) <= CABLE_SPAN:
            parent[find(i)] = find(j)
    trunk_roots = {find(i) for i, t in enumerate(trays) if t["name"].startswith("TR_")}
    for i, t in enumerate(trays):
        if t["name"].startswith(("D_", "B_")) and find(i) not in trunk_roots:
            out.append("tray %s does not join a trunk" % t["name"])
    # redundancy: a group of two or more runs, whose first two sources stand on opposite sides of the centreline
    red = fam.get("red_every")
    n_critical = zones * (-(-loads // red) if red else 0)
    if len(groups) != n_critical:
        out.append("%d redundancy groups, wanted %d" % (len(groups), n_critical))
    ports = {p["name"]: p for p in scene["ports"]}
    cab = {c["tag"]: c for c in scene["cables"]}
    for g, tags in groups.items():
        if len(tags) < 2 or any(t not in cab for t in tags):
            out.append("group %s: members %s" % (g, tags))
            continue
        ys = [ports[cab[t]["a"]]["p"][1] for t in tags[:2]]
        if ys[0] * ys[1] >= 0:
            out.append("group %s: both sources on one side (y %s)" % (g, ys))
    # the bend radius is the pack's factor times the OD
    bend_k = ship_gen.pack_bend_k()
    for n, s in specs.items():
        if s["solver"] != "cable":
            continue
        _, shielded, _ = ship_gen.CABLES[n]
        k = bend_k["shielded"] if shielded else (bend_k["unshielded"] if s["od_mm"] <= 25 else 6)
        if s["r_min_mm"] + 1e-6 < k * s["od_mm"]:
            out.append("spec %s: r_min %.1f under %g x OD" % (n, s["r_min_mm"], k))
    # waste (S-1b): the pipe falls, so port A is the high one and faces down, port B the low one and faces up; the spec asks
    # for a fall; a collector is deep enough for the fall of its whole length; the waste racks of a zone and side are one island
    for c in scene["cables"]:
        if specs[c["spec"]]["sys"] != "water_waste":
            continue
        a, b = ports[c["a"]], ports[c["b"]]
        if not a["p"][2] > b["p"][2]:
            out.append("waste pair %s: A (z %.0f) is not above B (z %.0f)" % (c["tag"], a["p"][2], b["p"][2]))
        if a["ax"] != [0, 0, -1] or b["ax"] != [0, 0, 1]:
            out.append("waste pair %s: A must face down and B up" % c["tag"])
    for n, s in specs.items():
        if s["sys"] == "water_waste" and not s.get("slope_min", 0) > 0:
            out.append("spec %s: a waste spec without slope_min" % n)
    waste_trays = [t for t in trays if t["net"] == "waste"]
    for t in waste_trays:
        need = 0.02 * 1.1 * t["size"][0] + 40
        if t["name"].startswith("WC_") and t["size"][2] < need:
            out.append("collector %s is %.0f deep, a fall of its length needs %.0f" % (t["name"], t["size"][2], need))
    if waste_trays:
        wp = list(range(len(waste_trays)))

        def wf(i):
            while wp[i] != i:
                wp[i] = wp[wp[i]]
                i = wp[i]
            return i

        for i, j in touching_pairs(waste_trays, CABLE_SPAN):
            if box_dist(waste_trays[i], waste_trays[j]) <= CABLE_SPAN:
                wp[wf(i)] = wf(j)
        islands = len({wf(i) for i in range(len(waste_trays))})
        if islands != 2 * zones:
            out.append("waste racks are %d islands, wanted %d (one per zone and side)" % (islands, 2 * zones))
    # long runs (S-1b): between the first zone and the last, as long as the ship is between its end zones
    for c in scene["cables"]:
        if re.match(r"L[SPWF]_Z\d+_Z\d+$", c["tag"]):
            za, zb = (int(ports[c[e]]["p"][0] // zone_l) for e in ("a", "b"))
            if sorted((za, zb)) != [0, zones - 1]:
                out.append("long run %s joins zones %d and %d, wanted 0 and %d" % (c["tag"], za, zb, zones - 1))
    names = [p["name"] for p in scene["ports"]]
    if len(set(names)) != len(names):
        out.append("duplicate port names")
    for c in scene["cables"]:
        for e in (c["a"], c["b"]):
            if e not in ports or ports[e]["spec"] != c["spec"]:
                out.append("pair %s: port %s" % (c["tag"], e))
    return out


def make(zones, loads, seed=1, waste=0, long=False):
    sh = ship_gen.build(zones, loads, seed, waste, long)
    return sh, ship_gen.scene_of(sh, "t")


class Clean(unittest.TestCase):
    def test_ships_audit_clean_and_the_generator_agrees(self):
        for zones, loads in [(1, 5), (1, 11), (2, 7), (3, 11)]:
            sh, scene = make(zones, loads)
            self.assertEqual(sh.warn, [], (zones, loads))
            self.assertEqual(audit(scene, sh.groups, zones, loads), [], (zones, loads))

    def test_deterministic_and_pinned(self):
        def text():
            scene = ship_gen.scene_of(ship_gen.build(1, 11, 1), "s1a-z1")
            return json.dumps(scene, indent=1, ensure_ascii=True) + "\n"
        a, b = text(), text()
        self.assertEqual(a, b)
        self.assertEqual(hashlib.sha256(a.encode()).hexdigest()[:16], SCENE_SHA["z1"])

    def test_a_waste_ship_audits_clean_and_the_generator_agrees(self):
        for zones, loads, waste in [(1, 5, 3), (1, 7, 4), (2, 7, 4), (3, 10, 4), (3, 11, 12)]:
            sh, scene = make(zones, loads, 1, waste)
            self.assertEqual(sh.warn, [], (zones, loads, waste))
            self.assertEqual(audit(scene, sh.groups, zones, loads), [], (zones, loads, waste))

    def test_waste_is_pinned_and_changes_nothing_else(self):
        def text():
            scene = ship_gen.scene_of(ship_gen.build(1, 11, 1, 4), "s1a-z1")
            return json.dumps(scene, indent=1, ensure_ascii=True) + "\n"
        a, b = text(), text()
        self.assertEqual(a, b)
        self.assertEqual(hashlib.sha256(a.encode()).hexdigest()[:16], SCENE_SHA["z1w"])
        # the runs of a ship without waste come first and are the same runs: only the waste ones are new
        plain, with_waste = make(2, 7)[0], make(2, 7, 1, 4)[0]
        self.assertEqual(with_waste.pairs[:len(plain.pairs)], plain.pairs)
        self.assertEqual([p["tag"][:2] for p in with_waste.pairs[len(plain.pairs):]], ["WW"] * 8)
        keep = {p["name"]: p for p in plain.ports}
        self.assertEqual([keep[p["name"]] for p in with_waste.ports if p["name"] in keep], plain.ports)
        self.assertEqual(with_waste.groups, plain.groups)
        self.assertEqual(plain.half_b, ship_gen.HALF_B)
        self.assertEqual(with_waste.half_b, ship_gen.WASTE_HALF_B)

    def test_five_systems_with_waste_and_potable_in_every_zone(self):
        sh, scene = make(3, 10, 1, 4)
        sys_of = {s["name"]: s["sys"] for s in scene["specs"]}
        have = [sys_of[c["spec"]] for c in scene["cables"]]
        self.assertEqual(sorted(set(have)), ["fuel", "lv_power", "lv_signal", "water_potable", "water_waste"])
        self.assertEqual(len(scene["cables"]), 101)
        self.assertEqual(have.count("water_waste"), 12)
        for z in range(3):
            self.assertTrue(any(p["tag"].startswith("WA_Z%d" % z) for p in scene["cables"]))
            self.assertEqual(sum(1 for p in scene["cables"] if p["tag"].startswith("WW_Z%d" % z)), 4)

    def test_long_runs_join_the_end_zones_and_change_nothing_else(self):
        for zones, loads, waste in [(2, 7, 0), (3, 10, 4), (4, 11, 4)]:
            sh, scene = make(zones, loads, 1, waste, True)
            self.assertEqual(sh.warn, [], (zones, loads, waste))
            self.assertEqual(audit(scene, sh.groups, zones, loads), [], (zones, loads, waste))
            base = make(zones, loads, 1, waste)[0]
            self.assertEqual(sh.pairs[:len(base.pairs)], base.pairs)
            tail = sh.pairs[len(base.pairs):]
            self.assertEqual([p["tag"] for p in tail],
                             ["LS_Z0_Z%d" % (zones - 1), "LP_Z0_Z%d" % (zones - 1), "LW_Z0_Z%d" % (zones - 1),
                              "LF_Z0_Z%d" % (zones - 1)])
            self.assertEqual(sh.groups, base.groups)
        # one zone has no far end
        self.assertEqual(len(make(1, 5, 1, 0, True)[0].pairs), len(make(1, 5)[0].pairs))
        sh = make(3, 10, 1, 4, True)[0]
        self.assertEqual(len(sh.pairs), 105)

    def test_a_crowded_deck_spills_and_stays_clean(self):
        # eight zones of random loads: a side of a deck fills, and the terminal goes to the next deck of the zone
        sh, scene = make(8, 11)
        self.assertEqual(sh.warn, [])
        self.assertEqual(audit(scene, sh.groups, 8, 11), [])
        self.assertEqual(len(sh.pairs), 263)

    def test_the_run_count_grows_with_zones_not_with_the_hull(self):
        counts = [len(make(z, 7)[0].pairs) for z in (1, 2, 3, 4)]
        self.assertEqual(counts, [21, 43, 65, 87])

    def test_four_systems_and_redundancy(self):
        sh, scene = make(1, 11)
        sys_of = {s["name"]: s["sys"] for s in scene["specs"]}
        self.assertEqual({sys_of[c["spec"]] for c in scene["cables"]},
                         {"lv_power", "lv_signal", "water_potable", "fuel"})
        self.assertEqual(sorted(len(t) for t in sh.groups.values()), [2, 2, 2])


class Mutations(unittest.TestCase):
    """Each change to the generator has to show in the audit."""

    def run_mutation(self, mutate, zones=1, loads=11, waste=0, long=False):
        saved = {k: copy.deepcopy(getattr(ship_gen, k)) for k in
                 ("OPEN_Y", "Y_TIER", "Z_TIER", "SEP_MM", "pack_bend_k", "WASTE_D", "WASTE_HOLE_Y", "WASTE_EDGE", "specs")}
        saved_pair, saved_add = ship_gen.Ship.pair, ship_gen.Ship.add
        saved_waste = {n: getattr(ship_gen.Ship, n) for n in ("gully", "tank", "waste_racks")}
        try:
            mutate()
            try:
                sh, scene = make(zones, loads, 1, waste, long)
            except RuntimeError as e:
                return ["generator refused: %s" % e]
            return audit(scene, sh.groups, zones, loads)
        finally:
            for k, v in saved.items():
                setattr(ship_gen, k, v)
            ship_gen.Ship.pair, ship_gen.Ship.add = saved_pair, saved_add
            for n, f in saved_waste.items():
                setattr(ship_gen.Ship, n, f)

    def test_a_shrunk_opening_makes_a_tray_cross_the_bulkhead(self):
        def m():
            ship_gen.OPEN_Y = (3900, 6900)
        found = self.run_mutation(m, zones=2, loads=7)
        self.assertTrue(any("crosses" in x for x in found), found)

    def test_two_systems_on_one_tier_break_the_separation(self):
        def m():
            ship_gen.Y_TIER["sig"] = ship_gen.Y_TIER["pow"]
            ship_gen.Z_TIER["sig"] = ship_gen.Z_TIER["pow"] + 100
        found = self.run_mutation(m)
        self.assertTrue(any("two systems" in x for x in found), found)

    def test_a_short_drop_box_leaves_the_branch_off_the_trunk(self):
        orig = ship_gen.Ship.add

        def m():
            def add(self, name, mn, size, kind, net=None):
                if name.startswith("D_"):
                    size = (size[0], size[1], size[2] - 2000)
                return orig(self, name, mn, size, kind, net)
            ship_gen.Ship.add = add
        found = self.run_mutation(m)
        self.assertTrue(any("does not join a trunk" in x for x in found), found)

    def test_a_deleted_group_label_leaves_no_redundancy(self):
        sh, scene = make(1, 11)
        sh.groups.pop(sorted(sh.groups)[0])
        found = audit(scene, sh.groups, 1, 11)
        self.assertTrue(any("redundancy groups" in x for x in found), found)

    def test_a_group_with_both_feeds_on_one_side(self):
        orig = ship_gen.Ship.pair

        def m():
            def pair(self, tag, spec, a_kind, a_where, b_kind, b_where, group=None):
                if tag.startswith("PX_"):   # the second feed from the same switchboard as the first
                    a_where = (a_where[0], a_where[1], a_where[2], -a_where[3])
                return orig(self, tag, spec, a_kind, a_where, b_kind, b_where, group)
            ship_gen.Ship.pair = pair
        found = self.run_mutation(m)
        self.assertTrue(any("one side" in x for x in found), found)

    def test_a_shallow_collector_cannot_hold_the_fall(self):
        def m():
            ship_gen.WASTE_D = 300
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("a fall of its length needs" in x for x in found), found)

    def test_a_gully_that_faces_up_is_named(self):
        orig = ship_gen.Ship.gully

        def m():
            def gully(self, *a):
                orig(self, *a)
                self.ports[-1]["ax"] = [0, 0, 1]
            ship_gen.Ship.gully = gully
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("A must face down and B up" in x for x in found), found)

    def test_a_tank_above_its_gully_is_named(self):
        orig = ship_gen.Ship.tank

        def m():
            def tank(self, *a):
                orig(self, *a)
                self.ports[-1]["p"][2] += 8000
            ship_gen.Ship.tank = tank
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("is not above B" in x for x in found), found)

    def test_a_stack_through_a_narrow_hole_crosses_the_deck_plate(self):
        def m():
            ship_gen.WASTE_HOLE_Y = 8000
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("crosses" in x for x in found), found)

    def test_a_collector_through_a_bulkhead_crosses_it(self):
        def m():
            ship_gen.WASTE_EDGE = -500
        found = self.run_mutation(m, zones=2, loads=7, waste=4)
        self.assertTrue(any("crosses" in x for x in found), found)

    def test_a_ship_without_stacks_has_more_islands(self):
        orig = ship_gen.Ship.waste_racks

        def m():
            def racks(self):
                orig(self)
                self.boxes = [b for b in self.boxes if not b["name"].startswith("WK_")]
            ship_gen.Ship.waste_racks = racks
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("islands" in x for x in found), found)

    def test_a_waste_spec_without_its_fall_is_named(self):
        orig = ship_gen.specs

        def m():
            def specs(bend_k, waste=False):
                out = orig(bend_k, waste)
                for s in out:
                    s.pop("slope_min", None)
                return out
            ship_gen.specs = specs
        found = self.run_mutation(m, waste=4)
        self.assertTrue(any("without slope_min" in x for x in found), found)

    def test_a_long_run_that_stays_in_one_zone_is_named(self):
        orig = ship_gen.Ship.pair

        def m():
            def pair(self, tag, spec, a_kind, a_where, b_kind, b_where, group=None):
                if tag.startswith("LS_"):
                    b_where = (a_where[0],) + tuple(b_where[1:])
                return orig(self, tag, spec, a_kind, a_where, b_kind, b_where, group)
            ship_gen.Ship.pair = pair
        found = self.run_mutation(m, zones=3, loads=7, waste=0, long=True)
        self.assertTrue(any("long run LS_" in x and "wanted 0 and 2" in x for x in found), found)

    def test_a_weaker_bend_factor_shows_in_the_radius(self):
        # the generator writes the radius, the audit reads the pack's own factor
        real = ship_gen.pack_bend_k
        ship_gen.pack_bend_k = lambda: {"unshielded": 2, "shielded": 2, "bundle": 2, "ethernet": 2, "hv": 2}
        try:
            sh, scene = make(1, 5)
        finally:
            ship_gen.pack_bend_k = real
        found = audit(scene, sh.groups, 1, 5)
        self.assertTrue(any("under" in x for x in found), found)


if __name__ == "__main__":
    unittest.main(verbosity=2)
