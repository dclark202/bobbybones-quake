"""P1's comparison (W-045): two probe folders (probe.py's files), quantity by quantity.

    python compare.py <probe folder A> <probe folder B> [--out <summary.json>]

For each rollout: every array of its buffers (the inputs, actions, log-probabilities, values, pay, done flags, ...); for each update:
every scalar of every learning step (the loss and its terms), the gradient's size (whole and by parameter); after each update: every
parameter and buffer of every network, and the main optimiser's state. Prints, per quantity, whether it is equal to the bit and the
largest absolute difference; exit 0 when everything is equal, 1 otherwise."""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def diff(x, y):
    """(equal to the bit, largest absolute difference) of two arrays (NaN where both are NaN counts as equal)"""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return False, "shape {} vs {}".format(x.shape, y.shape)
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        xf, yf = x.astype(np.float64), y.astype(np.float64)
        both = np.isnan(xf) & np.isnan(yf)
        d = np.where(both, 0.0, np.abs(xf - yf))
        eq = bool(np.array_equal(x, y, equal_nan=True))
        return eq, float(np.nanmax(d)) if d.size else 0.0
    eq = bool(np.array_equal(x, y))
    return eq, float(np.abs(x.astype(np.int64) - y.astype(np.int64)).max()) if (x.size and not eq) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    rep, bad = {}, 0
    for fa in sorted(glob.glob(os.path.join(o.a, "*.pkl"))):
        nm = os.path.basename(fa)
        fb = os.path.join(o.b, nm)
        if not os.path.exists(fb):
            rep[nm] = "missing in B"
            bad += 1
            continue
        A, B = load(fa), load(fb)
        r = {}
        if nm.startswith("roll_"):
            for k in sorted(set(A["arrays"]) | set(B["arrays"])):
                if k not in A["arrays"] or k not in B["arrays"]:
                    r[k] = "only in " + ("A" if k in A["arrays"] else "B")
                    continue
                r[k] = diff(A["arrays"][k], B["arrays"][k])
        elif nm.startswith("loss_"):
            if len(A) != len(B):
                r["steps"] = "{} vs {}".format(len(A), len(B))
            names = sorted(set().union(*[set(x) for x in A]) | set().union(*[set(x) for x in B]))
            for k in names:
                if k == "_grad_by":
                    continue
                va = [x.get(k) for x in A]
                vb = [x.get(k) for x in B]
                if [v is None for v in va] != [v is None for v in vb]:
                    r[k] = "in different steps: A {} B {}".format(sum(v is not None for v in va), sum(v is not None for v in vb))
                    continue
                r[k] = diff(np.array([v for v in va if v is not None], np.float64), np.array([v for v in vb if v is not None], np.float64))
            ga = [x.get("_grad_by", {}) for x in A]
            gb = [x.get("_grad_by", {}) for x in B]
            ws, eq = 0.0, True
            for x, y in zip(ga, gb):
                for k in set(x) | set(y):
                    if k not in x or k not in y:
                        eq = False
                        continue
                    ws = max(ws, abs(x[k] - y[k]))
                    eq = eq and x[k] == y[k]
            r["_grad_by_parameter"] = (eq, ws)
        elif nm.startswith("params_"):
            for net in sorted(set(A["nets"]) | set(B["nets"])):
                if net not in A["nets"] or net not in B["nets"]:
                    r[net] = "only in " + ("A" if net in A["nets"] else "B")
                    continue
                sa, sb = A["nets"][net], B["nets"][net]
                eq, worst, wk = True, 0.0, None
                for k in set(sa) | set(sb):
                    if k not in sa or k not in sb:
                        eq, wk = False, "missing " + k
                        continue
                    e, d = diff(sa[k], sb[k])
                    eq = eq and e
                    if isinstance(d, str) or d > worst:
                        worst, wk = (d if not isinstance(d, str) else float("inf")), k
                r[net] = (eq, worst, wk)
            if A.get("opt") is not None or B.get("opt") is not None:
                oa, ob = A.get("opt") or {}, B.get("opt") or {}
                eq, worst = set(oa) == set(ob), 0.0
                for i in set(oa) & set(ob):
                    for k in set(oa[i]) | set(ob[i]):
                        if k in oa[i] and k in ob[i]:
                            e, d = diff(oa[i][k], ob[i][k])
                            eq = eq and e
                            worst = max(worst, d if not isinstance(d, str) else float("inf"))
                r["opt"] = (eq, worst, None)
        rep[nm] = r
        for k, v in r.items():
            ok = isinstance(v, tuple) and v[0] is True
            bad += 0 if ok else 1
            print("{:16s} {:40s} {}".format(nm, k[:40], "equal" if ok else "DIFFERS {}".format(v[1:] if isinstance(v, tuple) else v)))
    print("{} quantities differ".format(bad))
    if o.out:
        json.dump(rep, open(o.out, "w"), indent=1, default=str)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
