"""M-1a: the ship families (docs/orders/m1a-family-order.md): the registry, the default family as the ship always was, every family
at the cells of the ladder audited from the scene file, the cell planner against the ships it plans, the sealed seeds, and a
mutation table over the family code.
  python tests/test_ship_family.py
Uses the S-1 audit (tests/test_ship_gen.py) with the family given, so a family's ship has to satisfy everything the kernel needs of
a ship. A clean run ends with `OK`."""
import copy
import hashlib
import json
import os
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "bench", "ship"))
sys.path.insert(0, os.path.join(REPO, "tests"))
import families  # noqa: E402
import ship_gen  # noqa: E402
import test_ship_gen as T  # noqa: E402

REG = families.registry()
TRAIN, HELD = families.names("train", REG), families.names("heldout", REG)
CELLS = (25, 100, 250)
DEV_SEED = REG["seeds"]["dev"][0]                    # held-out families are only ever built with this seed here
# sha256 prefixes of the scene and the groups file as S-1a and S-1b froze them (docs/orders/s1b-w1-order.md section 10).
# The scene's are of the text as it is written since Round NM: the product word of its format tag changed and nothing
# else did (docs/orders/nm-name-order.md section 10 lists each value before and after).
FROZEN = [  # name, zones, loads, waste, long, scene, groups
    ("s1a-z1", 1, 11, 0, False, "2d2eed5b3d38d36c", "2040523b311c9faa"),
    ("s1a-o021", 1, 7, 0, False, "08d7f672f74eaa56", "abe60093167b78aa"),
    ("s1a-o098", 3, 11, 0, False, "76c8266c652c0653", "7451eac85feac6e9"),
    ("s1a-o263", 8, 11, 0, False, "ff05994788514582", "8ae2234ac4329af2"),
    ("w1", 3, 10, 4, True, "87f05978e837685d", "7451eac85feac6e9"),
]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def files_of(sh, name):
    """The two files `ship_run.py gen` writes, as text."""
    scene = json.dumps(ship_gen.scene_of(sh, name), indent=1, ensure_ascii=True) + "\n"
    groups = json.dumps({"groups": sh.groups}, indent=1, sort_keys=True) + "\n"
    return scene, groups


def geometry_sha(scene):
    return sha(json.dumps([scene["boxes"], scene["ports"], scene["cables"]], sort_keys=True))


class Knobs:
    """A family read straight from the registry file, so the audit does not go through the code under test (Family.get)."""

    def __init__(self, name):
        self.name = name

    def get(self, key):
        v = REG["families"][self.name]["knobs"].get(key, ship_gen.FAMILY_DEFAULTS[key])
        return tuple(v) if isinstance(v, list) else v


def built(name, n, seed=DEV_SEED):
    sh, cell = families.build(name, n, seed, REG)
    return sh, ship_gen.scene_of(sh, "t"), cell, Knobs(name)


def audit_of(sh, scene, cell, fam):
    return T.audit(scene, sh.groups, cell["zones"], cell["loads"], fam)


def requested_loads(name, n):
    """The (deck, bay) the layout asked for each load of the ship, taken from the pair() calls (the slot allocator may move a
    terminal to a neighbouring bay or deck when its slots are full, so the scene alone does not say what was asked)."""
    asked, orig = [], ship_gen.Ship.pair

    def pair(self, tag, spec, a_kind, a_where, b_kind, b_where, group=None):
        if tag.startswith("PW_"):
            asked.append((b_where[1], b_where[2]))
        return orig(self, tag, spec, a_kind, a_where, b_kind, b_where, group)
    ship_gen.Ship.pair = pair
    try:
        families.build(name, n, DEV_SEED, REG)
    finally:
        ship_gen.Ship.pair = orig
    return asked


def family_failures():
    """Every way the family code breaks a promise the registry makes, one line each; empty when it keeps them all."""
    out = []
    geo = {}
    for name in REG["families"]:
        for n in (25, 100):
            sh, scene, cell, fam = built(name, n)
            if sh.warn:
                out.append("%s n=%d: generator WARN %s" % (name, n, sh.warn[0]))
            for line in audit_of(sh, scene, cell, fam)[:2]:
                out.append("%s n=%d: audit %s" % (name, n, line))
            if len(sh.pairs) != cell["runs"]:
                out.append("%s n=%d: %d runs built, %d planned" % (name, n, len(sh.pairs), cell["runs"]))
            geo[(name, n)] = geometry_sha(scene)
    if len(set(v for k, v in geo.items() if k[1] == 100)) != len(REG["families"]):
        out.append("two families have the same geometry at 100 runs")
    for name in ("f2", "f8"):                          # a pool of decks (and of bays) is kept by the loads the layout draws
        fam = Knobs(name)
        for lv, bay in set(requested_loads(name, 100)):
            if lv not in (fam.get("level_pool") or range(fam.get("n_lev"))):
                out.append("%s: a load asked for deck %d, outside its pool" % (name, lv))
            if bay not in (fam.get("bay_pool") or range(fam.get("zone_bays"))):
                out.append("%s: a load asked for bay %d, outside its pool" % (name, bay))
    return out


class Identity(unittest.TestCase):
    def test_the_default_family_writes_the_frozen_files(self):
        for name, zones, loads, waste, long, scene_sha, groups_sha in FROZEN:
            for fam in (None, ship_gen.Family(), families.family("f1", REG)):
                sh = ship_gen.build(zones, loads, 1, waste, long, fam)
                scene, groups = files_of(sh, name)
                self.assertEqual((sha(scene), sha(groups)), (scene_sha, groups_sha), (name, fam and fam.name))

    def test_the_slot_rule_gives_the_old_slots_for_the_old_bay(self):
        self.assertEqual(ship_gen.slots_for(8000, 4000), ship_gen.SLOT_X)

    def test_a_default_scene_does_not_mention_a_family_and_another_one_does(self):
        self.assertNotIn("family", ship_gen.scene_of(ship_gen.build(1, 5, 1), "t")["params"])
        sh, scene, cell, fam = built("f3", 25)
        self.assertEqual(scene["params"]["family"], {"name": "f3", "n_lev": 4, "red_every": 3})


REGISTRY_SHA = "43a4d35211828d6e9029698c9ea69aa4451cd63b2c5f10525f1d9b36bd676ca9"   # sha256 of the registry's canonical JSON


class Registry(unittest.TestCase):
    def test_the_registry_is_the_one_the_order_registered(self):
        self.assertEqual(families.sha256(), REGISTRY_SHA)

    def test_eight_families_five_to_train_and_three_held_out(self):
        self.assertEqual(sorted(REG["families"]), ["f%d" % i for i in range(1, 9)])
        self.assertEqual((TRAIN, HELD), (["f1", "f2", "f3", "f4", "f5"], ["f6", "f7", "f8"]))

    def test_f1_is_the_ship_of_the_earlier_rounds_and_no_two_families_agree(self):
        self.assertTrue(families.family("f1", REG).is_default)
        knobs = [json.dumps(ship_gen.Family(n, **v["knobs"]).as_params(), sort_keys=True) for n, v in REG["families"].items()]
        self.assertEqual(len(set(k.split(",", 1)[1] if "," in k else "" for k in knobs)), 8)
        for n in REG["families"]:
            if n != "f1":
                self.assertFalse(families.family(n, REG).is_default, n)

    def test_every_knob_is_one_the_generator_knows(self):
        for n, v in REG["families"].items():
            self.assertLessEqual(set(v["knobs"]), set(ship_gen.FAMILY_DEFAULTS), n)
        with self.assertRaises(ValueError):
            ship_gen.Family("x", bays=3)

    def test_each_held_out_family_has_a_knob_value_no_training_family_has(self):
        seen = {(k, json.dumps(v)) for n in TRAIN for k, v in families.family(n, REG).knobs.items()}
        for n in HELD:
            own = {(k, json.dumps(v)) for k, v in families.family(n, REG).knobs.items()}
            self.assertTrue(own - seen, n)

    def test_the_seed_sets_are_disjoint_and_the_ladder_is_the_one_the_user_set(self):
        s = REG["seeds"]
        flat = [x for k in ("fit", "val", "dev", "heldout") for x in s[k]]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual((len(s["fit"]), len(s["val"]), len(s["dev"]), len(s["heldout"])), (6, 2, 4, 6))
        self.assertEqual(REG["ladder"]["runs"], [25, 100, 250, 500, 1000])


class Families(unittest.TestCase):
    def test_every_family_at_the_small_cells_is_clean_and_has_the_runs_it_was_planned_for(self):
        for name in REG["families"]:
            for n in CELLS:
                for seed in (REG["seeds"]["fit"][0], DEV_SEED) if name in TRAIN else (DEV_SEED,):
                    sh, scene, cell, fam = built(name, n, seed)
                    self.assertEqual(sh.warn, [], (name, n, seed))
                    self.assertEqual(audit_of(sh, scene, cell, fam), [], (name, n, seed))
                    self.assertEqual(len(sh.pairs), cell["runs"], (name, n, seed))

    def test_a_zone_filled_to_the_cap_is_clean(self):
        for name in REG["families"]:
            fam = families.family(name, REG)
            loads = min(REG["ladder"]["loads_range"][1], families.loads_cap(fam))
            sh = ship_gen.build(2, loads, DEV_SEED, 4, True, fam)
            scene = ship_gen.scene_of(sh, "t")
            self.assertEqual(sh.warn, [], name)
            self.assertEqual(T.audit(scene, sh.groups, 2, loads, fam), [], name)

    def test_the_families_differ_in_geometry_and_each_one_is_deterministic(self):
        geo = {n: geometry_sha(built(n, 100)[1]) for n in REG["families"]}
        self.assertEqual(len(set(geo.values())), 8, geo)
        for n in ("f2", "f6"):
            self.assertEqual(files_of(built(n, 100)[0], "t"), files_of(built(n, 100)[0], "t"))
        self.assertNotEqual(files_of(built("f2", 100, 8)[0], "t"), files_of(built("f2", 100, 9)[0], "t"))

    def test_the_pools_of_decks_and_bays_are_kept_by_the_draw_and_a_full_row_may_spill_over(self):
        lv2 = {lv for lv, _ in requested_loads("f2", 100)}
        self.assertEqual(lv2, {0, 1})
        bays8 = {b for _, b in requested_loads("f8", 100)}
        self.assertEqual(bays8, {0, 1})

    def test_the_family_failures_are_empty_for_the_real_code(self):
        self.assertEqual(family_failures(), [])


class Plan(unittest.TestCase):
    def test_a_cell_is_within_five_percent_of_its_size_and_nominal_where_it_can_be(self):
        for name in REG["families"]:
            fam = families.family(name, REG)
            for n in REG["ladder"]["runs"]:
                c = families.plan_cell(fam, n, REG)
                self.assertLessEqual(abs(c["runs"] - n), max(2, 0.05 * n + 1), (name, n, c))
                self.assertEqual(c["long"], c["zones"] > 1, (name, n))
                if n >= 250:
                    self.assertEqual(c["loads"], REG["ladder"]["loads_nominal"], (name, n, c))

    def test_the_cells_at_the_top_of_the_ladder_are_built_the_way_they_are_planned(self):
        for name in ("f1", "f4", "f6"):
            for n in (500, 1000):
                sh, cell = families.build(name, n, DEV_SEED, REG)
                self.assertEqual(len(sh.pairs), cell["runs"], (name, n))
                self.assertEqual(sh.warn, [], (name, n))

    def test_the_planner_counts_the_runs_of_a_ship_it_does_not_build(self):
        for name in REG["families"]:
            fam = families.family(name, REG)
            for zones, loads, waste, long in ((1, 7, 4, False), (2, 9, 3, True), (5, 13, 4, True)):
                sh = ship_gen.build(zones, loads, DEV_SEED, waste, long, fam)
                self.assertEqual(len(sh.pairs), families.run_count(fam, zones, loads, waste, long), (name, zones, loads))


class Sealed(unittest.TestCase):
    def test_a_sealed_seed_is_refused_until_it_is_opened(self):
        for seed in REG["seeds"]["heldout"]:
            for name in ("f6", "f1"):
                with self.assertRaises(PermissionError):
                    families.build(name, 25, seed, REG)
        families.guard(REG["seeds"]["heldout"][0], REG, open_heldout=True)    # opening it is a flag; the test builds nothing with it
        families.guard(DEV_SEED, REG)

    def test_a_dev_seed_builds_a_held_out_family_for_its_validity_alone(self):
        sh, _ = families.build("f7", 25, DEV_SEED, REG)
        self.assertEqual(sh.warn, [])


class Mutations(unittest.TestCase):
    """Each change to the family code has to show in `family_failures()` (or in the plan test)."""

    def run_mutation(self, mutate):
        saved = (ship_gen.Family.get, ship_gen.slots_for, families.run_count, ship_gen.Ship.layout)
        try:
            mutate()
            try:
                return family_failures()
            except (RuntimeError, ValueError, KeyError, IndexError) as e:
                return ["generator refused: %s" % e]
        finally:
            ship_gen.Family.get, ship_gen.slots_for, families.run_count, ship_gen.Ship.layout = saved

    def test_knobs_that_do_nothing_leave_every_family_the_same(self):
        def m():
            ship_gen.Family.get = lambda self, key: ship_gen.FAMILY_DEFAULTS[key]
        found = self.run_mutation(m)
        self.assertTrue(any("same geometry" in x for x in found), found)

    def test_a_slot_rule_that_ignores_the_bay_puts_a_terminal_in_the_bulkhead(self):
        def m():
            ship_gen.slots_for = lambda bay, shaft_x: list(ship_gen.SLOT_X)
        found = self.run_mutation(m)
        self.assertTrue(found and any(x.startswith(("f2", "f6", "f7", "f5", "generator")) for x in found), found)

    def test_a_red_every_that_is_ignored_leaves_the_wrong_number_of_groups(self):
        orig = ship_gen.Family.get

        def m():
            ship_gen.Family.get = lambda self, key: 4 if key == "red_every" else orig(self, key)
        found = self.run_mutation(m)
        self.assertTrue(any("redundancy groups" in x for x in found), found)

    def test_a_planner_that_forgets_a_run_kind_plans_the_wrong_runs(self):
        orig = families.run_count

        def m():
            families.run_count = lambda fam, zones, loads, waste, long: orig(fam, zones, loads, waste, long) - zones * (
                1 if fam.get("sig_every") == 2 else 0)
        found = self.run_mutation(m)
        self.assertTrue(any("runs built" in x for x in found), found)

    def test_a_deck_pool_that_is_ignored_puts_a_load_where_it_may_not_be(self):
        orig = ship_gen.Family.get

        def m():
            ship_gen.Family.get = lambda self, key: None if key == "level_pool" else orig(self, key)
        found = self.run_mutation(m)
        self.assertTrue(any("outside its pool" in x for x in found), found)

    def test_a_bay_pool_that_is_ignored_puts_a_load_where_it_may_not_be(self):
        orig = ship_gen.Family.get

        def m():
            ship_gen.Family.get = lambda self, key: None if key == "bay_pool" else orig(self, key)
        found = self.run_mutation(m)
        self.assertTrue(any("outside its pool" in x for x in found), found)


if __name__ == "__main__":
    unittest.main()
