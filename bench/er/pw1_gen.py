"""P-1d waste test scene pw1. Writes pw1.scene.json next to this file.
x aft->fwd, y stbd->port, z deck->deckhead, mm. A box is centre + size here and `at` (min corner) + size in the file.
Virtual and small: pt1's 20 m block (bench/er/pt1_gen.py) with the main and the side rack 500 mm high instead of 200
(a waste pipe falls 2 % along its rack: 17 m is 374 mm, and a rack holds a fall of its height less 40 mm), five risers
under five consoles (underside z 11400), five pumps under the main rack (top z 1400), and five pipe pairs: one
potable, one fuel and three waste, whose runs along the rack are 17000, 14500 and 12000 mm. Every pair is a pipe, so
a pool of it asks the planner for each. The waste pairs come last, so that a pool without the grading flag has the
same candidates for the first two pairs as a pool with it.
The coordinates are design input, not paths. Nothing computes them at run time; the kernel's BuildScene
command turns the scene file into a .obrussa and never produces a path.
Usage: python bench/er/pw1_gen.py [out.json]"""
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
    xs = [1500, 2500, 3500, 4500, 5500]
    for i, x in enumerate(xs, 1):
        boxes.append(box("RISER%d" % i, [x, 0, 6250], [300, 300, 9500], True))
    boxes.append(box("MAIN", [(L + 1000) / 2, 200, 2000], [L - 1000, 300, 500], True))
    boxes.append(box("SIDE", [(L + 1000) / 2, -600, 2000], [L - 1000, 300, 500], True))
    for i, x in enumerate(xs, 1):
        boxes.append(box("CONSOLE%d" % i, [x, 0, 11700], [800, 1000, 600]))
    for name, x in [("PUMP1", 18500), ("PUMP2", 17000), ("PUMP3", 15500), ("PUMP4", 14000), ("PUMP5", 12500)]:
        boxes.append(box(name, [x, 200, 1000], [800, 1000, 800]))

    specs = [
        {"name": "PW", "od_mm": 50, "r_min_mm": 75, "sys": "water_potable", "solver": "pipe"},
        {"name": "FU", "od_mm": 40, "r_min_mm": 60, "sys": "fuel", "solver": "pipe"},
        {"name": "WW", "od_mm": 60, "r_min_mm": 90, "sys": "water_waste", "solver": "pipe", "slope_min": 0.02},
    ]
    ports, cables = [], []

    def pair(tag, spec, pa, ax_a, pb, ax_b):
        ports.append({"name": tag + ".A", "spec": spec, "p": pa, "ax": ax_a})
        ports.append({"name": tag + ".B", "spec": spec, "p": pb, "ax": ax_b})
        cables.append({"tag": tag, "a": tag + ".A", "b": tag + ".B", "spec": spec})

    down, up = [0, 0, -1], [0, 0, 1]
    for tag, spec, xa, xb in [("PW1", "PW", 4500, 14000), ("FU1", "FU", 5500, 12500),
                              ("WW1", "WW", 1500, 18500), ("WW2", "WW", 2500, 17000), ("WW3", "WW", 3500, 15500)]:
        pair(tag, spec, [xa, 0, 11370], down, [xb, 200, 1430], up)  # 30 mm off the console / the pump

    scene = {"format": "obrussa-scene", "version": 1, "kind": "pw1", "virtual": True, "units": "mm",
             "pack": "marine.v1", "boxes": boxes, "specs": specs, "ports": ports, "cables": cables}
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "pw1.scene.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(scene, f, indent=1, ensure_ascii=True)
        f.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
