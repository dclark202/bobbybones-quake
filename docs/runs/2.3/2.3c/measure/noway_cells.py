"""2.3c M2: the stuck seconds with NO WAY to his target (the route field has none from where he stands), by 128-unit cell; and the
z levels of every stuck second by map.  python docs/runs/2.3/2.3c/measure/noway_cells.py <out folder> [maps]"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
out = sys.argv[1]
maps = sys.argv[2].split(",") if len(sys.argv) > 2 else None
by = defaultdict(list)
for f in glob.glob(os.path.join(out, "raw", "*.json")):
    d = json.load(open(f)); by[d["map"]].append(d)
for m, ds in sorted(by.items()):
    if maps and m not in maps:
        continue
    C = defaultdict(lambda: 0)
    I = ds[0]["intents"]
    for d in ds:
        for k, v in d["st_cells"].items():
            v = np.array(v); C[k] = C[k] + v
    rows = []
    for k, v in C.items():
        nw = v[4:].sum() - v[0] - v[1]
        if nw > 0.5:
            c = [int(x) * 128 + 64 for x in k.split(",")]
            rows.append((nw, c, I[int(np.argmax(v[4:]))], v[2] / max(1e-9, v[4:].sum())))
    rows.sort(key=lambda r: -r[0])
    tot = sum(r[0] for r in rows)
    print("{}: no-way stuck seconds {:.1f}; top cells: {}".format(m, tot, "; ".join("{} {} {} ({:.1f} s, {}, speed {:.0f})".format(*r[1], r[0], r[2], r[3]) for r in rows[:6])))
    z = defaultdict(float)
    for k, v in C.items():
        z[int(k.split(",")[2]) * 128 + 64] += v[4:].sum()
    print("   stuck seconds (all kinds) by z: " + ", ".join("{}: {:.0f}".format(a, b) for a, b in sorted(z.items())))
