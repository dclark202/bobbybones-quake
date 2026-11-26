"""2.3c nav23: the M2 stuck numbers of several nav23 runs side by side, per map and for named cells (the simulator's STUCK_LOG counters, as
docs/runs/2.3/2.3c/measure/analyze_m23c.py reads them): player-minutes, stuck on the way, at the target, with no way (seconds a
player-minute), and per cell the seconds per 100 player-minutes on the way and of all stuck time (on the way, at the target, no way); and from nav23_hook's samples (every 4th frame alive, by
intention) the share of the time with an item intention and no way to it.
    python compare_runs.py <map> "label=<out folder>" [...] --cells "x,y,z;x,y,z" """
import argparse
import glob
import json
import os

import numpy as np

INT = ("none", "MH", "RA", "RL", "RG", "LG", "YA", "YA2", "EN")


def load(out, mp):
    S, cells, dt, nw = None, {}, 0.025, None
    for f in glob.glob(os.path.join(out, "raw", "{}_*_?.json".format(mp))):
        d = json.load(open(f))
        st = np.array(d["st_stuck"], np.float64)
        S = st if S is None else S + st
        dt = d["dt"]
        for c, v in d["st_cells"].items():
            cells[c] = cells.get(c, 0) + np.array(v)
    for f in glob.glob(os.path.join(out, "raw", "{}_*_stuck.npz".format(mp))):
        z = np.load(f)
        if "nw" in z.files:
            nw = z["nw"] if nw is None else nw + z["nw"]
    return S, cells, dt, nw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cells", default="")
    a = ap.parse_args()
    cells = [tuple(int(v) for v in c.split(",")) for c in a.cells.split(";") if c.strip()]
    print("| run | games' player-min | stuck on the way s/min | at the target s/min | of stuck: no way s/min | " +
          " | ".join("cell {} {} {}: s/100 pm on the way / all stuck".format(*c) for c in cells) + " | no way to his target (share of his time alive with a target) |")
    print("|" + "---|" * (6 + len(cells)))
    for r in a.runs:
        lab, out = r.split("=", 1)
        S, cl, dt, nw = load(out, a.map)
        if S is None:
            print("| {} | (no files) |".format(lab))
            continue
        pm = S[0] * dt / 60.0
        row = [lab, "{:.0f}".format(pm), "{:.2f}".format(S[2] * dt / pm), "{:.2f}".format(S[3] * dt / pm), "{:.2f}".format(S[7] * dt / pm)]
        for c in cells:
            k = "{},{},{}".format(*[int(np.floor(v / 128.0)) for v in c])
            v = cl.get(k)
            row.append("{:.1f} / {:.1f}".format(100.0 * v[0] / pm, 100.0 * v[4:].sum() / pm) if v is not None else "0.0 / 0.0")
        if nw is not None and nw[:, 0].sum() > 0:
            by = ", ".join("{} {:.1%}".format(INT[i] if i < len(INT) else "place{}".format(i - len(INT) + 1), nw[i, 1] / nw[:, 0].sum()) for i in range(len(nw)) if nw[i, 1] > 0)
            row.append("{:.1%} ({})".format(nw[1:8, 1].sum() / nw[:, 0].sum(), by or "none"))
        else:
            row.append("-")
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
