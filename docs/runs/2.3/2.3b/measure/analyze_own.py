"""2.3b test b: read run_games.py --mode own results (his seats: 2.3a's travel-time change on; the opponent: off).

    python docs/runs/2.3/2.3b/measure/analyze_own.py <folder>
"""
import glob
import json
import os
import sys

import numpy as np

fo = sys.argv[1]
W = L = D = 0
shares, rows = [], {}
for f in sorted(glob.glob(os.path.join(fo, "eval_*.json"))):
    if f.endswith(".log"):
        continue
    d = json.load(open(f))
    for mp, v in d["maps"].items():
        W, L = W + v["won"], L + v["lost"]
        D += v.get("drawn", 0)
        shares.append(v["frag_share"])
        rows[mp] = "{}-{} ({:.0%} of frags)".format(v["won"], v["lost"], v["frag_share"])
nr, ni = np.zeros(2), np.zeros(2)
fr, fi = [], []
for f in glob.glob(os.path.join(fo, "*.npz")):
    z = np.load(f)
    nr += z["n_route"]
    ni += z["n_int"]
    fr.append(z["f_route"])
    fi.append(z["f_int"])
fr, fi = np.concatenate(fr), np.concatenate(fi)
q = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 25, 50, 75, 95])] if len(x) else None  # noqa: E731
out = dict(record_on_side="{}-{}".format(W, L), drawn=D, games=W + L + D, win_rate=round(W / max(1, W + L), 4),
           frag_share_mean_of_maps=round(float(np.mean(shares)), 4) if shares else None, by_map=rows,
           route_inputs=dict(values=int(nr[0]), changed=int(nr[1]), share_changed=round(float(nr[1] / max(1, nr[0])), 4),
                             factor_pct_5_25_50_75_95=q(fr), mean_factor_changed=round(float(fr.mean()), 4) if len(fr) else None),
           chosen_target_travel_time=dict(values=int(ni[0]), changed=int(ni[1]), share_changed=round(float(ni[1] / max(1, ni[0])), 4),
                                          factor_pct_5_25_50_75_95=q(fi), mean_factor_changed=round(float(fi.mean()), 4) if len(fi) else None))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(fo, "summary.json"), "w"), indent=1)
