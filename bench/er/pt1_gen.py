"""P-1c pipe test scene pt1. Writes pt1.scene.json next to this file.
x aft->fwd, y stbd->port, z deck->deckhead, mm. A box is centre + size here and `at` (min corner) + size in the file.
Virtual and small: a 20 m block with four risers under four consoles (underside z 11400), one main rack and one
side rack at z 2000, four pumps under the main rack (top z 1400) and two cabinets (top z 1800). It is the P-1b
twin block (tests/test_pipenet.cpp, `Twin`) widened to four pipe pairs and one cable pair, so that a pool of it
holds pipes of three systems and a cable.
The coordinates are design input, not paths. Nothing computes them at run time; the kernel's BuildScene
command turns the scene file into a .obrussa and never produces a path.
Usage: python bench/er/pt1_gen.py [out.json]"""
import json
import os
import sys

L = 20000


def box(name, centre, size, tray=False):
    b = {"name": name, "at": [centre[i] - size[i] / 2 for i in range(3)], "size": list(size)}
    if tray:
        b["tray"] = True
    return b


def main():
    boxes = []
    xs = [1500, 2500, 3500, 4500]
    for i, x in enumerate(xs, 1):
        boxes.append(box("RISER%d" % i, [x, 0, 6250], [300, 300, 9500], True))
    boxes.append(box("MAIN", [(L + 1000) / 2, 200, 2000], [L - 1000, 300, 200], True))
    boxes.append(box("SIDE", [(L + 1000) / 2, -600, 2000], [L - 1000, 300, 200], True))
    for i, x in enumerate(xs, 1):
        boxes.append(box("CONSOLE%d" % i, [x, 0, 11700], [800, 1000, 600]))
    for name, x in [("PUMP1", 18500), ("PUMP2", 17000), ("PUMP3", 15500), ("PUMP4", 14000)]:
        boxes.append(box(name, [x, 200, 1000], [800, 1000, 800]))
    boxes.append(box("CAB1", [16250, 200, 1500], [500, 600, 600]))  # top z 1800, 100 mm under the main rack
    boxes.append(box("CAB2", [7250, 200, 1500], [500, 600, 600]))

    specs = [
        {"name": "PW", "od_mm": 50, "r_min_mm": 75, "sys": "water_potable", "solver": "pipe"},
        {"name": "FU", "od_mm": 40, "r_min_mm": 60, "sys": "fuel", "solver": "pipe"},
        {"name": "WW", "od_mm": 60, "r_min_mm": 90, "sys": "water_waste", "solver": "pipe", "slope_min": 0.02},
        {"name": "C1", "od_mm": 20, "r_min_mm": 60, "sys": "lv_power", "solver": "cable"},
    ]
    ports, cables = [], []

    def pair(tag, spec, pa, ax_a, pb, ax_b):
        ports.append({"name": tag + ".A", "spec": spec, "p": pa, "ax": ax_a})
        ports.append({"name": tag + ".B", "spec": spec, "p": pb, "ax": ax_b})
        cables.append({"tag": tag, "a": tag + ".A", "b": tag + ".B", "spec": spec})

    down, up = [0, 0, -1], [0, 0, 1]
    for tag, spec, xa, xb in [("PW1", "PW", 1500, 18500), ("PW2", "PW", 2500, 17000),
                              ("FU1", "FU", 3500, 15500), ("WW1", "WW", 4500, 14000)]:
        pair(tag, spec, [xa, 0, 11370], down, [xb, 200, 1430], up)  # 30 mm off the console / the pump
    pair("EC1", "C1", [7250, 200, 1830], up, [16250, 200, 1830], up)  # both 70 mm under the main rack

    scene = {"format": "obrussa-scene", "version": 1, "kind": "pt1", "virtual": True, "units": "mm",
             "pack": "marine.v1", "boxes": boxes, "specs": specs, "ports": ports, "cables": cables}
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "pt1.scene.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f, indent=1, ensure_ascii=True)
        f.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
