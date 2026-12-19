"""(BUG-1, W-234; CLAUDE.md rules 8 and 11) A seat's movement inputs are his own: legs_prep() gives him the same numbers to the bit whatever
the other seats want, and zeros where his target has no way. Feeds the decision: may the movement network's inputs be read for all seats of
a process in one call?

    python -m tests.d30.test_legs_batch [--maps campgrounds,aerowalk,lostworld,toxicity] [--frames 600] [--save policy.pt]

3.0d's end plays itself, two games at once, by the checks' own driver (tests/f30/cf_drive.py). On every sixth frame, for every seat, the
other seats are each given every intention in turn, and one no map has, and his row of legs_prep() and his "has a way" flag are compared with
the first; then he is himself given an item that can not be walked to (a goal's row with no way from any point) while the others have a way,
and his row is zeros and his flag false. Aerowalk's red armor, which most points have no way to, is among its targets."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def one(name, save, frames):
    import numpy as np
    from tests.f30.cf_drive import CFGame
    G = CFGame(save, name, 5, labels=False, games=2)
    env = G.env
    import game_base3 as B
    intents = len(B.INTENTS)
    compared = differ = rows = blank = shown = 0
    ways = env._legs_field_o() if env.route_o is not None else env.t_field
    for t in range(frames):
        G.step()
        if t % 6:
            continue
        keep = env.intent.copy()
        for seat in range(env.n):
            others, first = np.arange(env.n) != seat, None
            for k in range(intents):
                env.intent = keep.copy()
                env.intent[others] = k
                row = (env.legs_prep()[seat].copy(), bool(env.legs_xok[seat]))
                if first is None:
                    first = row
                else:
                    compared += 1
                    differ += not (np.array_equal(first[0], row[0]) and first[1] == row[1])
            rows += first[1]
            # his own target without a way, the others' with one
            env.intent = keep.copy()
            goal = env._trip_goal(env.intent, env.route.locate(env.state[:env.n, :3]), env.route_o if env.route_o is not None else env.route, who=np.arange(env.n))
            if first[1] and 0 <= goal[seat] < len(env.t_route):
                g = int(env.t_route[goal[seat]])
                was = ways.T[g].copy()
                ways.T[g] = 1e9
                x = env.legs_prep()
                ways.T[g] = was
                if not env.legs_xok[seat]:
                    blank += 1
                    shown += bool(np.any(x[seat] != 0.0))
        env.intent = keep
    C.check(differ == 0 and compared > 1000 and rows > 100, "{}: {} rows compared, the other seats' intentions changed: {} not the same to the bit "
            "({} of his rows with a way)".format(name, compared, differ, rows))
    C.check(shown == 0 and blank > 100, "{}: {} rows of a seat whose target has no way: {} not zeros".format(name, blank, shown))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="campgrounds,aerowalk,lostworld,toxicity")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    main_ = C.setup()
    from tests.f30.cf_drive import SAVE
    maps = a.maps.split(",")
    if len(maps) == 1:
        one(maps[0], a.save or os.path.join(main_, SAVE), a.frames)
    else:                                                    # (the settings file is read once a process: a process for each map)
        run = [(m, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--maps", m, "--frames", str(a.frames)] + (["--save", a.save] if a.save else []),
                                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=C.child_flags())) for m in maps]
        for m, p in run:
            text = p.communicate()[0]
            lines = [x for x in text.splitlines() if x[:6] in ("ok    ", "FAIL  ")]
            print("\n".join(lines))
            C.check(p.returncode == 0 and len(lines) == 2, "{}: the map's process".format(m) + ("" if p.returncode == 0 else ": " + text[-800:]))
    C.finish()


if __name__ == "__main__":
    main()
