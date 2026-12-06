"""3.0c: the widened start (list 30c, tools/init_30c.py) plays as 2.2e's converted end (list 30a, tools/init_30a.py): the same games, the
same random draws, every output of every seat on every frame, and the turn and pitch logits (BUILD.md, test 1).

    QLBOT_ROOT=<checkout with data/> OPENBLAS_NUM_THREADS=1 python docs/runs/3.0/3.0c/widen_test_30c.py <conv_30a.pt> <start_30c.pt> <out folder>
        [--maps hektik] [--frames 1000] [--games 8]

Each map: the two networks, each in its own hidden process, through 3.0a's conv_test_30a.py `play` (tools/duel_eval.py's play(), the columns
by name, 2.2e's arena with the 61/35 steps, both seats the same network, seed 100). The arena is 2.2e's (FINGER_IN unset): the new columns
read 0 there; their weights are 0 in any case. Prints the action differences (turn, pitch, every other output) and the largest difference
of the turn and pitch logits; exit 1 on any action difference."""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONV = os.path.normpath(os.path.join(HERE, "..", "3.0a", "conv_test_30a.py"))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a30")
    ap.add_argument("c30")
    ap.add_argument("out")
    ap.add_argument("--maps", default="hektik")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--games", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    procs = []
    for mp in a.maps.split(","):
        for tag, pol in (("a30", a.a30), ("c30", a.c30)):
            f = os.path.join(a.out, "{}_{}.npz".format(mp, tag))
            cmd = [sys.executable, CONV, "play", pol, f, "--map", mp, "--frames", str(a.frames), "--games", str(a.games), "--dense", "--pad-draw"]
            procs.append((mp, tag, f, subprocess.Popen(cmd, creationflags=NOWIN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    files, bad = {}, 0
    for mp, tag, f, p in procs:
        txt, _ = p.communicate()
        print("[{} {}] exit {}: {}".format(mp, tag, p.returncode, txt.strip().splitlines()[-1] if txt.strip() else ""))
        if p.returncode != 0:
            print(txt[-4000:])
            bad += 1
        files[(mp, tag)] = f
    if bad:
        print("WIDENED START: a play failed")
        sys.exit(1)
    tot = 0
    for mp in a.maps.split(","):
        A, B = np.load(files[(mp, "a30")]), np.load(files[(mp, "c30")])
        n = min(len(A["turn"]), len(B["turn"]))
        assert len(A["turn"]) == len(B["turn"]), (len(A["turn"]), len(B["turn"]))
        dt = int((A["turn"][:n] != B["turn"][:n]).sum())
        dp = int((A["pitch"][:n] != B["pitch"][:n]).sum())
        do = int((A["other"][:n] != B["other"][:n]).sum())
        l3 = float(np.abs(A["l3"][:n].astype(np.float64) - B["l3"][:n].astype(np.float64)).max())
        l4 = float(np.abs(A["l4"][:n].astype(np.float64) - B["l4"][:n].astype(np.float64)).max())
        print("{}: {} act calls, {} seat-frames: action differences turn {} pitch {} other outputs {}; largest logit difference turn {:.3g} pitch {:.3g}".format(
            mp, n, n * A["turn"].shape[1], dt, dp, do, l3, l4))
        tot += dt + dp + do
    print("WIDENED START ACTION DIFFERENCES: {}".format(tot))
    sys.exit(1 if tot else 0)


if __name__ == "__main__":
    main()
