"""2.3c nav23: the stuck spells of nav23_hook's samples in a 128-unit cell, longest first: seconds, the jump key's share, forward's share,
the heights he stood at, intention, legs; and the jump key frame by frame ('J' held, 'c' crouch, '.' none) for the longest.
    python spells.py <raw folder> <map> x,y,z [top]"""
import glob
import os
import sys

import numpy as np

raw, mp, cell = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
top = int(sys.argv[4]) if len(sys.argv) > 4 else 6
ci = [int(np.floor(c / 128.0)) for c in cell]
spells = []
C = None
for f in sorted(glob.glob(os.path.join(raw, "{}_*_stuck.npz".format(mp)))):
    z = np.load(f)
    C = {c: i for i, c in enumerate(z["cols"])}
    R = z["rows"]
    if not len(R):
        continue
    m = (np.floor(R[:, [C["x"], C["y"], C["z"]]] / 128.0).astype(int) == ci).all(1)
    S = R[m]
    for seat in np.unique(S[:, C["seat"]]):
        Q = S[S[:, C["seat"]] == seat]
        br = np.nonzero(np.diff(Q[:, C["t"]]) > 4)[0] + 1
        for q in np.split(Q, br):
            spells.append((len(q) * 4 * 0.025, os.path.basename(f), int(seat), q))
spells.sort(key=lambda s: -s[0])
tot = sum(s[0] for s in spells)
allq = np.concatenate([s[3] for s in spells]) if spells else None
print("{} cell {}: {} spells, {:.1f} s sampled".format(mp, cell, len(spells), tot))
if allq is not None:
    held = allq[:, C["k2"]] == 1
    print("   all samples: jump key held {:.2f}, forward {:.2f}, legs on {:.2f}; spells of 10 s or more: {} ({:.1f} s), their jump key held {:.2f}".format(
        held.mean(), (allq[:, C["k0"]] == 2).mean(), allq[:, C["legs"]].mean(),
        sum(1 for s in spells if s[0] >= 10), sum(s[0] for s in spells if s[0] >= 10),
        np.concatenate([s[3][:, C["k2"]] == 1 for s in spells if s[0] >= 10]).mean() if any(s[0] >= 10 for s in spells) else float("nan")))
for d, f, seat, q in spells[:top]:
    up = q[:, C["k2"]]
    print("   {:.1f} s {} seat {}: jump held {:.2f}, forward {:.2f}, z {}, intent {}, legs {:.2f}".format(
        d, f, seat, (up == 1).mean(), (q[:, C["k0"]] == 2).mean(), np.unique(q[:, C["z"]].round()).tolist()[:6],
        np.unique(q[:, C["intent"]]).astype(int).tolist(), q[:, C["legs"]].mean()))
    print("      " + "".join("J" if u == 1 else ("c" if u == 2 else ".") for u in up[:100]))
