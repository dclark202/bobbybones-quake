"""(3.0g G1b item 5) The cost of the copy on the game side: one copy call (game/match_copy.py copy_into, a worker's game of the trainer's
set-up), and a frame of a game in which a third of the matches are copy slots, each filled with a copy of a real match every --len frames
(the copies' moments spread over the frames), against the same game without copies. Bare game, keyed random actions, one process, nice 10.
Feeds stage G2's shares: what a copy slot costs a worker.

    python -m tests.g30.measure_copy_cost [--map campgrounds] [--matches 48] [--frames 1200] [--len 120]"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--matches", type=int, default=48)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--len", type=int, default=120)
    ap.add_argument("--copies", type=int, default=1)
    a = ap.parse_args()
    os.nice(max(0, 10 - os.nice(0)))
    import game30 as E
    env = E.new_game(a.map, a.matches, 5)
    M = env.M
    D = np.array(E.ACTION_DIMS)
    acts = [np.random.default_rng(f).integers(0, D, (env.n, len(D))) for f in range(64)]
    for f in range(200):
        env.step(acts[f % 64])
    half = M // 2                                            # (the self-play matches: the first half; their last third copy slots)
    slots = list(range(half - half // 3, half)) if a.copies else []
    real = [m for m in range(half) if m not in slots]
    env.set_copy_slots(slots)
    t_copy, t_step, n_copy = 0.0, 0.0, 0
    for f in range(a.frames):
        for k, j in enumerate(slots):                        # (slot k refilled at its own phase every --len frames)
            if (f + k * a.len // max(1, len(slots))) % a.len == 0:
                t0 = time.perf_counter()
                env.copy_into(real[k % len(real)], j)
                t_copy += time.perf_counter() - t0
                n_copy += 1
        t0 = time.perf_counter()
        env.step(acts[f % 64])
        t_step += time.perf_counter() - t0
    print("{} matches ({} copy slots), {} frames: a frame's step {:.2f} ms; copies {} at {:.2f} ms each; a frame in all {:.2f} ms".format(
        M, len(slots), a.frames, 1000 * t_step / a.frames, n_copy, 1000 * t_copy / max(1, n_copy), 1000 * (t_step + t_copy) / a.frames))


if __name__ == "__main__":
    main()
