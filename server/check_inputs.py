"""Check (b) of the play-test server (WORKLOG W-081; docs/runs/3.0d/server/SERVER.md "The checks"): the inputs the server gave his
network, against what this repository's game computes from the same real-game frames. Decides whether the server's inputs come from the one
code path (CLAUDE.md rule 9), the same numbers on the PC under the pinned interpreter as in the server's image.

    python server/check_inputs.py --data <the check server's data folder> --save <the save it served> [--tag <record tag>] [--frames N]

The brain records, with BOBBY_RECORD=1 (server/brain.py --record), every frame's snapshot of the real game, the actions it played, his 907
inputs as his network read them (before the norm) and his output scores. This replays the recording here, on the PC, through the same
server/seat.py ServerGame (the same save, map and random seed), each frame given the recorded snapshot and playing the recorded
actions (forced: the draw is not compared, so a difference in the network's float rounding between the two builds cannot change the
frames that follow), and compares, frame by frame:
  his 907 inputs: how many are equal to the bit, the largest difference, the inputs that differ most (by name);
  his output scores (the network's, 145): the largest difference.
A replay that matches shows the server's inputs are the game's own (game/ observe() on the state the server built from the real game),
the server's code and numbers being this repository's."""
import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", default=None, help="the recording's tag (<start>_<map>); default the newest")
    ap.add_argument("--save", required=True)
    ap.add_argument("--frames", type=int, default=0, help="at most this many frames (0: all)")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.data, "record", "*.pkl")))
    if not files:
        sys.exit("no recording in {}".format(os.path.join(a.data, "record")))
    tags = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in files})
    tag = a.tag or tags[-1]
    files = [f for f in files if os.path.basename(f).rsplit("_", 1)[0] == tag]
    with open(files[0], "rb") as f:
        first = pickle.load(f)
    desc = first["desc"]
    import torch
    from server.seat import ServerGame
    g = ServerGame(a.save, first["map"], seed=int(first["seed"]), run=desc.get("run"))
    names = ["{} / {}".format(gr, nm) for gr, nm in g.side.statement.names]
    n_eq = n_all = n_frames = n_frames_diff = 0
    worst = np.zeros(len(names))
    lg_max = 0.0
    first_diff = None
    t0 = time.time()
    for fpath in files:
        with open(fpath, "rb") as f:
            part = pickle.load(f)
        for r in part["rec"]:
            with torch.inference_mode():                     # (as the server's brain runs a frame: server/brain.py)
                out = g.frame(r["snap"], forced=r["a"])
            obs = g.side.statement.flatten(out["groups"])[0].astype(np.float32)
            d = np.abs(obs.astype(np.float64) - np.asarray(r["obs"], np.float64))
            eq = obs.view(np.uint32) == np.asarray(r["obs"], np.float32).view(np.uint32)
            n_eq += int(eq.sum())
            n_all += len(eq)
            n_frames += 1
            if not eq.all():
                n_frames_diff += 1
                if first_diff is None:
                    first_diff = (n_frames - 1, [names[i] for i in np.nonzero(~eq)[0][:6]])
            worst = np.maximum(worst, d)
            if r["logits"] is not None and out["logits"] is not None:
                lg_max = max(lg_max, float(np.abs(np.asarray(out["logits"], np.float64) - np.asarray(r["logits"], np.float64)).max()))
            if a.frames and n_frames >= a.frames:
                break
        if a.frames and n_frames >= a.frames:
            break
    print("recording {} ({} files): {} frames replayed here in {:.0f} s (map {}, seed {})".format(
        tag, len(files), n_frames, time.time() - t0, first["map"], first["seed"]))
    print("the server's interpreter {}; here {}".format(desc.get("interpreter"), g.describe()["interpreter"]))
    print("his inputs: {} of {} equal to the bit ({:.4%}); frames with any difference {} of {}; the largest difference {:.3g}".format(
        n_eq, n_all, n_eq / max(1, n_all), n_frames_diff, n_frames, float(worst.max())))
    if first_diff is not None:
        print("the first frame with a difference: {} ({})".format(first_diff[0], "; ".join(first_diff[1])))
    top = np.argsort(-worst)[:8]
    print("the inputs that differ most: " + "; ".join("{} {:.3g}".format(names[i], worst[i]) for i in top if worst[i] > 0) or "none")
    print("his output scores: the largest difference {:.3g}".format(lg_max))
    return 0


if __name__ == "__main__":
    sys.exit(main())
