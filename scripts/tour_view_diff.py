"""Counts the 3D view's pixels that a tour step changed (Round IM, docs/orders/im-move-order.md).

    python scripts/tour_view_diff.py build/im/<take> [ref]

Compares the last frame before the step named by ref (default "mv") with the last frame before the next
select_run step, or with the take's last frame when the take stopped there. Only the "view" region of the
timeline counts, so the status bar, the dock and the model tree do not.
"""
import json
import sys

import numpy as np
from PIL import Image


def main():
    take = sys.argv[1]
    ref = sys.argv[2] if len(sys.argv) > 2 else "mv"
    t = json.load(open(take + "/timeline.json", encoding="utf-8"))
    ev = [e for e in t["events"] if "i" in e]
    fr = t["frames"]
    step = next(e for e in ev if e.get("ref") == ref)
    nxt = next((e for e in ev if e["i"] > step["i"] and e["op"] == "select_run"), None)
    x, y, w, h = ev[0]["regions"]["view"]
    dpr = t.get("dpr", 1)
    before = [f for f in fr if f["t"] <= step["t"] + 1e-9][-1]
    after = [f for f in fr if nxt is None or f["t"] < nxt["t"] - 1e-9][-1]

    def crop(f):
        im = np.asarray(Image.open(take + "/frames/" + f["file"]).convert("RGB")).astype(int)
        return im[int(y * dpr):int((y + h) * dpr), int(x * dpr):int((x + w) * dpr)]

    diff = np.abs(crop(before) - crop(after)).max(axis=2) > 0
    print("view", [x, y, w, h], "before", before["file"], "after", after["file"])
    line = "changed %d of %d" % (int(diff.sum()), diff.size)
    if diff.any():
        ys, xs = np.nonzero(diff)
        line += " bbox x %d..%d y %d..%d" % (xs.min() / dpr + x, xs.max() / dpr + x, ys.min() / dpr + y,
                                              ys.max() / dpr + y)
    print(line)


if __name__ == "__main__":
    main()
