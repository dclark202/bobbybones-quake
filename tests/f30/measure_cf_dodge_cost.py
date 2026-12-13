"""(3.0f; card 2e) The dodge label's cost a frame, by part, on a worker's size of game: 168 matches (336 seats), 3.0d's end playing every
seat (tests/f30/cf_drive.py), COUNTERFACTUALS on. Feeds the decision: what does the dodge cost the trainer's workers (S5's planning)?

    python -m tests.f30.measure_cf_dodge_cost [--map bloodrun] [--frames 300] [--warm 300]

The game's step is timed with the network's step left out; the labels' parts by their methods' clocks (S2's labels as one sum; the dodge
by its parts: the save and the fingers' copy at the frame's start, the frame's record, the threat test, the reach test, the replays'
moves, the instant shots, the shells)."""
import argparse
import collections
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

S2 = ("_cf_shots_now", "_cf_fly", "_cf_weapon_close", "_cf_fire_close", "_cf_aim_end", "_cf_price_end", "_cf_ledger_end", "_cf_cross")
DODGE = {"the save and the fingers' copy (frame start)": "_cfd_begin", "the frame's record (moves, views, shots)": "_cfd_shots",
         "the shells' state": "_cfd_flight", "the label's end (all below)": "_cfd_end", "  threat: a shell soon": "_cfd_soon",
         "  the reach test": "_cfd_reach"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warm", type=int, default=300)
    ap.add_argument("--matches", type=int, default=168)
    a = ap.parse_args()
    C.setup()
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import cf_drive as D
    G = D.CFGame(D.main_data(), a.map, 3, games=a.matches)
    env = G.env
    clock = collections.defaultdict(float)
    for part, nm in list(DODGE.items()) + [("S2 labels", x) for x in S2]:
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
    env.cf.dodge_cost = {}
    t_due = 0
    for t in range(a.frames):
        G.step()
        li = env.cf.t % len(env.cf.cfd_due)
        t_due += int(env.cf.cfd_due[(env.cf.t - 3) % len(env.cf.cfd_due)].sum())
    labels = clock["S2 labels"] + sum(clock[p] for p in DODGE if not p.startswith("  "))
    game = total[0] - labels
    F = a.frames
    dodge = sum(clock[p] for p in DODGE if not p.startswith("  "))
    print("seats {}, frames {}, map {}: the game's step {:.1f} ms a frame without the labels; S2's labels {:.1f} ms; the dodge {:.1f} ms "
          "({:.1%} of the game's step)".format(env.n, F, a.map, game / F * 1000, clock["S2 labels"] / F * 1000, dodge / F * 1000,
                                              dodge / game))
    for part in DODGE:
        print("  {:48s} {:7.2f} ms a frame  {:6.1%}".format(part, clock[part] / F * 1000, clock[part] / game))
    k = env.cf.dodge_cost
    for nm in ("move", "instant", "shells"):
        print("  {:48s} {:7.2f} ms a frame  {:6.1%}".format("  replays: " + nm, k.get(nm, 0.0) / F * 1000, k.get(nm, 0.0) / game))
    print("  due seat-frames {} ({:.1f} a frame, {:.1%} of seat-frames); replayed jobs {} ({:.1f} a frame), combinations replayed {} ({:.1f} "
          "a job); skipped by the reach test or one combination {}".format(
              t_due, t_due / F, t_due / (F * env.n), k.get("jobs", 0), k.get("jobs", 0) / F, k.get("combos", 0),
              k.get("combos", 0) / max(1, k.get("jobs", 0)), t_due - k.get("jobs", 0)))


if __name__ == "__main__":
    main()
