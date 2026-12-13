"""(3.0f S2; 3.0g G0) The aim label's and the fight's close's cost a frame as a share of the game's step, on a worker's size of game: 168
matches (336 seats), 3.0d's end playing every seat (tests/f30/cf_drive.py), the name on. Feeds the decision: what does what is left of
3.0f's labels cost the trainer's workers (3.0g's planning of the copies' cost)? The game's step is timed with the network's step left out;
each part by its own methods' clock.

    python -m tests.f30.measure_cf_cost [--map bloodrun] [--frames 400] [--warm 200]"""
import argparse
import collections
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

PARTS = {"frame facts": ("_cf_begin", "_cf_before_shots"), "2c aim grid": ("_cf_aim_end",), "the fight's close": ("_cf_ledger_end",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--warm", type=int, default=200)
    ap.add_argument("--matches", type=int, default=168)
    a = ap.parse_args()
    C.setup()
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import cf_drive as D
    G = D.CFGame(D.main_data(), a.map, 3, games=a.matches)
    env = G.env
    clock = collections.defaultdict(float)
    for part, names in PARTS.items():
        for nm in names:
            fn = getattr(env, nm)

            def timed(*x, fn=fn, part=part):
                t = time.perf_counter()
                out = fn(*x)
                clock[part] += time.perf_counter() - t
                return out
            setattr(env, nm, timed)
    step = env.step
    total = [0.0]

    def timed_step(act):
        t = time.perf_counter()
        out = step(act)
        total[0] += time.perf_counter() - t
        return out
    env.step = timed_step
    for t in range(a.warm):
        G.step()
    clock.clear()
    total[0] = 0.0
    for t in range(a.frames):
        G.step()
    labels = sum(clock.values())
    game = total[0] - labels
    print("seats {}, frames {}, map {}: the game's step {:.1f} ms a frame without the labels; the labels {:.1f} ms ({:.1%} of the step)"
          .format(env.n, a.frames, a.map, game / a.frames * 1000, labels / a.frames * 1000, labels / game))
    for part, v in clock.items():
        print("  {:36s} {:7.2f} ms a frame  {:6.1%}".format(part, v / a.frames * 1000, v / game))


if __name__ == "__main__":
    main()
