"""(W-059 stage 2c, proof ii) The torch check's player against the numpy player, the same network: the reference frames of the teacher's proof
5a (teacher/proof/teacher_record.py: every act() of the numpy player on a fixed-seed game, its inputs and its scores as drawn) given in order
to checks/torch_seats.py TorchSide.pre on the device asked, and every output's scores compared (the largest absolute difference per output,
and the share of seat-frames whose most likely choice differs).

    python -m checks.proof.torch_vs_numpy <record.npz> --save-a <save> --save-b <save> --zones <folder> [--device cpu|cuda] [--frames N]

The scores compared are the numpy player's draw_logits(): its network's with every add, the target's after the pull and the lever; the
torch player's pre() gives the same (no part in 3.0c's saves). The numpy player's held draws and the torch player's differ (their own
streams), which changes none of the scores: the held draw's coin is always on (share 1) and its numbers enter no score."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NAMES = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk", "zoom", "lift", "target", "legs", "way")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--save-a", required=True)
    ap.add_argument("--save-b", required=True)
    ap.add_argument("--zones", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for p in (REPO, os.path.join(REPO, "game")):
        sys.path.insert(0, p)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from checks import torch_seats as TS
    dev, why = TS.device(a.device)
    z = np.load(a.record)
    meta = json.loads(str(z["meta"]))
    off = np.concatenate([[0], np.cumsum([3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3])]).astype(int)
    rep = dict(record=a.record, device=dev, why=why, attention="bfloat16" if (dev == "cuda" and os.environ.get("ATTN_AMP", "1") == "1") else "float32",
               meta=meta, sides={})
    for i, save in enumerate((a.save_a, a.save_b)):
        side = TS.TorchSide(save, 1 + i, a.zones, device=dev)
        obs, xl, pose, zm, kf, lg_ref = (z["s{}_{}".format(i, k)] for k in ("obs", "xl", "pose", "zmap", "kf", "logits"))
        T = min(len(obs), a.frames or len(obs))
        side.start(obs.shape[1])
        mx = np.zeros(13)
        flips = np.zeros(13)
        mx_t = np.zeros(13)
        for t in range(T):
            lg, _ = side.pre(obs[t], xl[t], pose[t], zm[t], kf[t])
            d = np.abs(lg.float().cpu().numpy() - lg_ref[t])
            ln = lg.float().cpu().numpy()
            for j in range(13):
                sl = slice(off[j], off[j + 1])
                dj = d[:, sl]
                ok = np.isfinite(dj)
                m = float(dj[ok].max()) if ok.any() else 0.0
                if m > mx[j]:
                    mx[j], mx_t[j] = m, t
                flips[j] += float((ln[:, sl].argmax(1) != lg_ref[t][:, sl].argmax(1)).sum())
        n = T * obs.shape[1]
        rep["sides"][["a", "b"][i]] = dict(save=save, frames=T, seats=int(obs.shape[1]), largest={NAMES[j]: mx[j] for j in range(13)},
                                         largest_at_frame={NAMES[j]: int(mx_t[j]) for j in range(13)},
                                         most_likely_differs_share={NAMES[j]: round(flips[j] / n, 6) for j in range(13)})
        print(json.dumps(rep["sides"][["a", "b"][i]], indent=1), flush=True)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
