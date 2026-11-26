"""2.3b, item 2: do the hands read his own speed, the direction of his velocity against his view, and ground contact?
Reads the start (2.2e's end) as the checks load it (sim/test_suite.Policy) and the checkpoint's own input list. Read only.

    python docs/runs/2.3/2.3b/measure/inputs_check.py [checkpoint]
"""
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim"))

CK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
WANT = ("velocity: forward", "velocity: left", "velocity: up", "on the ground", "his speed over the ground",
        "the way he moves against his view: sin", "the way he moves against his view: cos", "speed gained in the last 100 ms",
        "jump / crouch held", "thumb (jump) free")

ck = torch.load(CK, map_location="cpu", weights_only=False)
print("checkpoint", CK)
print("top keys:", sorted(k for k in ck.keys())[:200])
names = None
for k in ("input_names", "inputs", "obs_names", "names", "input_list"):
    if k in ck:
        names = ck[k]
        print("input list key:", k, type(names), len(names))
        break
rows = [(int(r["index"]), r["group"], r["input"]) for r in csv.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8"))]
import test_suite as T  # noqa: E402
P = T.Policy(CK)
print("mean len", len(P.mean), "hands encoder reads", P.w0.shape[1], "columns")
print("rule fade g", getattr(P, "rfg", None), "cols", len(getattr(P, "rf_cols", [])))
rf = getattr(P, "rf", None)
if rf is not None:
    print("rf keys", list(rf.keys()), "more", {k: (v if k != "cols" else len(v)) for k, v in (rf.get("more") or {}).items()})
cols = set(int(c) for c in getattr(P, "rf_cols", []))
more = set(int(c) for c in ((rf or {}).get("more") or {}).get("cols", [])) if rf else set()
mg = float(((rf or {}).get("more") or {}).get("g", 0.0)) if rf else 0.0
lst = names if names is not None else [(g, i) for _, g, i in rows]
for w in WANT:
    hits = [j for j, nm in enumerate(lst) if (nm[1] if isinstance(nm, (tuple, list)) else str(nm)).strip() == w and
            (not isinstance(nm, (tuple, list)) or nm[0] in ("self", "his movement", "own hands"))]
    for j in hits:
        print("{:48s} col {:4d}  read by the hands' encoder: {}  rule-faded: {} (g {})  second group: {} (g {})  mean {:.3f} sd {:.3f}".format(
            w, j, j < P.w0.shape[1], j in cols, getattr(P, "rfg", 0), j in more, mg, float(P.mean[j]), float(np.sqrt(P.var[j]))))
        # the encoder's weight on this column (its size against the median column's)
        if j < P.w0.shape[1]:
            wn = np.linalg.norm(P.w0, axis=0)
            print("      encoder weight norm {:.3f} (median over columns {:.3f}, rank {} of {})".format(
                float(wn[j]), float(np.median(wn)), int((wn > wn[j]).sum()) + 1, len(wn)))
