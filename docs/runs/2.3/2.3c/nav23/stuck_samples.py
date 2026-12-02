"""2.3c nav23: the stuck samples of nav23_hook (raw/<map>_<seed>_<swap>_stuck.npz) in a 128-unit cell: where exactly, how fast, on the
floor, his legs, his keys, the way's next point; and the per-cell stuck seconds of the m23c json files (on the way, at the target, no way).
    python stuck_samples.py <out folder> <map> "x,y,z" [more cells...]"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

INT = ("none", "MH", "RA", "RL", "RG", "LG", "YA", "YA2", "EN")


def cells_table(out, mp):
    tot, pm = {}, 0.0
    for f in glob.glob(os.path.join(out, "raw", "{}_*_?.json".format(mp))):
        d = json.load(open(f))
        st = np.array(d["st_stuck"], np.float64)
        pm += st[0] * d["dt"] / 60.0                          # player-minutes in games (S[0]: seat-frames in games; as analyze_m23c.py)
        for c, v in d["st_cells"].items():
            v = np.array(v)
            r = tot.setdefault(c, np.zeros(len(v)))
            r += v
    return tot, pm


def main():
    out, mp = sys.argv[1], sys.argv[2]
    cells = [tuple(int(x) for x in c.split(",")) for c in sys.argv[3:]]
    tot, pm = cells_table(out, mp)
    rows, cols = [], None
    for f in glob.glob(os.path.join(out, "raw", "{}_*_stuck.npz".format(mp))):
        z = np.load(f)
        cols = list(z["cols"])
        if len(z["rows"]):
            rows.append(z["rows"])
    R = np.concatenate(rows) if rows else np.zeros((0, len(cols or [])))
    C = {c: i for i, c in enumerate(cols or [])}
    allst = sum(v[0] + v[1] for v in tot.values())
    nowy = None
    print("{}: player-minutes {:.1f}; stuck (on the way + at target) {:.1f} s".format(mp, pm, allst))
    for cell in cells:
        k = "{},{},{}".format(*[int(np.floor(c / 128.0)) for c in cell])
        v = tot.get(k, np.zeros(4))
        print("\n== cell centre {} (index {}): on the way {:.1f} s, at target {:.1f} s, {:.2f} s per 100 player-min (on the way)".format(
            cell, k, v[0], v[1], 100.0 * v[0] / max(pm, 1e-9)))
        if not len(R):
            continue
        ci = np.floor(R[:, [C["x"], C["y"], C["z"]]] / 128.0).astype(int)
        m = (ci == np.array([int(np.floor(c / 128.0)) for c in cell])).all(1)
        S = R[m]
        if not len(S):
            print("   no samples")
            continue
        sp = np.hypot(S[:, C["vx"]], S[:, C["vy"]])
        print("   samples {} (every 4th frame); speed median {:.0f}, share under 50: {:.2f}; on floor {:.2f}; legs on {:.2f}, legs moved him {:.2f}; no way {:.2f}".format(
            len(S), np.median(sp), (sp < 50).mean(), S[:, C["ground"]].mean(), S[:, C["legs"]].mean(), S[:, C["legs_on"]].mean(), (S[:, C["T"]] >= 1e8).mean()))
        print("   intents", Counter(INT[int(i)] if 0 <= i < len(INT) else str(int(i)) for i in S[:, C["intent"]]).most_common())
        print("   positions: x {:.0f}..{:.0f} (median {:.0f}), y {:.0f}..{:.0f} ({:.0f}), z {:.0f}..{:.0f} ({:.0f})".format(
            *[q for a in ("x", "y", "z") for q in (np.percentile(S[:, C[a]], 5), np.percentile(S[:, C[a]], 95), np.median(S[:, C[a]]))]))
        xy = Counter((int(round(a / 16.0) * 16), int(round(b / 16.0) * 16), int(round(c / 8.0) * 8)) for a, b, c in S[:, [C["x"], C["y"], C["z"]]])
        print("   most common 16-unit spots (x, y, z/8):", xy.most_common(8))
        print("   node -> next (count):", Counter((int(a), int(b)) for a, b in S[:, [C["node"], C["next"]]]).most_common(8))
        nxp = Counter(tuple(int(q) for q in r) for r in S[:, [C["nx"], C["ny"], C["nz"]]] if not np.isnan(r[0]))
        print("   next points:", nxp.most_common(6))
        print("   keys (fwd, side, up, turn) after the legs:", Counter(tuple(int(q) for q in r) for r in S[:, [C["k0"], C["k1"], C["k2"], C["k3"]]]).most_common(6))
        d = S[:, [C["nx"], C["ny"]]] - S[:, [C["x"], C["y"]]]
        print("   way's next point from him: median dx {:.0f} dy {:.0f} dz {:.0f}, dist median {:.0f}".format(
            np.nanmedian(d[:, 0]), np.nanmedian(d[:, 1]), np.nanmedian(S[:, C["nz"]] - S[:, C["z"]]), np.nanmedian(np.hypot(d[:, 0], d[:, 1]))))


if __name__ == "__main__":
    main()
