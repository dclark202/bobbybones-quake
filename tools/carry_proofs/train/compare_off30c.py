"""(d30i, rule 20's "off = equal") Two probe folders of the trainer's two-update proof (run_here.py --probe): the reference played list 30c
(3.0c's end as it was; W-059 stage 2a, data/carry/proof/w059/a1b) and the integrated tree with every 3.0d change off (run_here.py --off-30c,
3.0c's trainer values, the start converted to list 30d), both fed the same turn and pitch steps. Compares, rollout by rollout, what the
network gave on the frames played: the summed log-probability of the played outputs (b_logp, every output's odds of its draw), the
values, the log-probabilities the record keeps apart (the target's, the weapon key's, the legs'), the actions played (the first frame and
output where one differs), the pay and the done flags (the game followed the same way), and the inputs: every list-30d column whose
3.0c column has the same average and spread in both saves (equal to the bit when the game is the same), the rest by their scaling.
Then the two updates' loss terms.

    python compare_off30c.py <reference probe> <new probe> <3.0c's start policy.pt> <the converted start policy.pt> [--out <json>]

Pass mark (the integration's brief): the largest log-probability difference under 1e-3 on the same inputs."""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def load(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("old_start")
    ap.add_argument("new_start")
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import torch
    from teacher.train import inputs_30d as I30D
    M = I30D.old_to_new()
    ck_o = torch.load(o.old_start, weights_only=False, map_location="cpu")
    ck_n = torch.load(o.new_start, weights_only=False, map_location="cpu")
    same_scale = np.array([M[c] >= 0 and float(ck_o["obs_mean"][c]) == float(ck_n["obs_mean"][M[c]])
                           and float(ck_o["obs_var"][c]) == float(ck_n["obs_var"][M[c]]) for c in range(len(M))])
    rep = dict(same_scale_columns=int(same_scale.sum()), rollouts={}, loss={})
    first_diff = None
    for u in (1, 2):
        A = load(os.path.join(o.ref, "roll_{}.pkl".format(u)))["arrays"]
        B = load(os.path.join(o.new, "roll_{}.pkl".format(u)))["arrays"]
        r = {}
        act_a, act_b = A["b_act"], B["b_act"]
        diff = act_a != act_b                                 # [T, N, 13]
        r["actions_differ"] = dict(seat_frames=int(diff.any(-1).sum()), of=int(diff.shape[0] * diff.shape[1]),
                                   by_output=[int(diff[..., j].sum()) for j in range(diff.shape[-1])])
        same_rows = ~diff.any(-1)                             # (seat-frames whose actions all agree)
        if diff.any() and first_diff is None:
            t, s, j = [int(x[0]) for x in np.nonzero(diff)]
            first_diff = dict(rollout=u, frame=t, seat=s, output=j, ref=int(act_a[t, s, j]), new=int(act_b[t, s, j]))
        for k in ("b_logp", "b_lpi", "b_lpw", "b_llp", "b_val", "b_vh", "b_val2", "b_rew", "b_done", "b_w", "b_hr", "b_rl"):
            if k in A and k in B:
                x, y = np.asarray(A[k], np.float64), np.asarray(B[k], np.float64)
                d = np.abs(x - y)
                r[k] = dict(largest=float(np.nanmax(d)), equal=bool(np.array_equal(A[k], B[k], equal_nan=True)))
        obs_a = np.asarray(A["b_obs"], np.float32)            # [N, T, 907] (list 30c), [N, T, 907] (list 30d)
        obs_b = np.asarray(B["b_obs"], np.float32)
        cols = np.nonzero(same_scale)[0]
        d = np.abs(obs_a[..., cols] - obs_b[..., M[cols]])
        r["inputs_same_scale"] = dict(columns=int(len(cols)), largest=float(d.max()), seat_frames_differing=int((d > 0).any(-1).sum()))
        resc = np.nonzero((M >= 0) & ~same_scale)[0]
        r["inputs_rescaled_columns"] = [list(I30D._OLD[c]) for c in resc]
        r["log_prob_on_frames_with_equal_actions"] = float(np.abs(np.asarray(A["b_logp"], np.float64) - np.asarray(B["b_logp"], np.float64))[same_rows].max())
        rep["rollouts"][u] = r
        la = load(os.path.join(o.ref, "loss_{}.pkl".format(u)))
        lb = load(os.path.join(o.new, "loss_{}.pkl".format(u)))
        terms = {}
        for k in sorted(set(la[0]) & set(lb[0])):
            if k.startswith("_"):
                continue
            va = np.array([x.get(k, np.nan) for x in la], np.float64)
            vb = np.array([x.get(k, np.nan) for x in lb], np.float64)
            if va.shape == vb.shape:
                terms[k] = float(np.nanmax(np.abs(va - vb))) if va.size else 0.0
        rep["loss"][u] = dict(steps=[len(la), len(lb)], largest_term_difference=max(terms.values()) if terms else None,
                              terms={k: v for k, v in sorted(terms.items(), key=lambda kv: -kv[1])[:8]})
    rep["first_action_difference"] = first_diff
    worst = max(r_["b_logp"]["largest"] for r_ in rep["rollouts"].values())
    rep["largest_log_prob_difference"] = worst
    rep["pass"] = bool(worst < 1e-3)
    print(json.dumps(rep, indent=1, default=str))
    if o.out:
        json.dump(rep, open(o.out, "w", encoding="utf-8"), indent=1, default=str)
    sys.exit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
