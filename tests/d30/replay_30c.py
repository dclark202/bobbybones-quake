"""(3.0d stage 2b) The replay proof with every seat at 3.0c's values of the per-player names 3.0d added (game/settings_30c.py):
the carry's replay (tests/replay/play.py, unchanged) run with the settings file's per-player block laid over by settings.use, every
3.0d name at its 3.0c value, the rest of the block as the file has it. Each recording in a process of its own, as tests.replay does.

    python -m tests.d30.replay_30c <recording.npz> [...] [--jobs 4] [--game-root <tree>] [--report <json>] [--work <folder>]

The arguments are tests.replay's. Feeds the decision: does a seat at 3.0c's values still play 3.0c's game to the bit after a 3.0d
change to the game?"""
import os
import subprocess
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _root():
    """the --game-root given (the tree replayed), else this one"""
    if "--game-root" in sys.argv:
        return os.path.abspath(sys.argv[sys.argv.index("--game-root") + 1])
    return ROOT


def use_30c(root):
    """settings.use(the file, player = its block with every 3.0d name at 3.0c's value), before anything loads the game"""
    for p in (root, os.path.join(root, "game")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import settings
    import settings_30c as B
    with open(settings.DEFAULT, "rb") as fh:
        doc = tomllib.load(fh)
    settings.use(settings.DEFAULT, player=B.block_30c(doc["player"]))
    return B.BEFORE_30D


def main():
    root = _root()
    sys.path.insert(0, root)
    changed = use_30c(root)
    from tests.replay import play as P
    real = subprocess.Popen

    def popen(cmd, *a, **k):                                  # (each child is this module, so it too plays 3.0c's values)
        cmd = ["tests.d30.replay_30c" if x == "tests.replay.play" else x for x in cmd]
        return real(cmd, *a, **k)
    subprocess.Popen = popen
    print("every seat at 3.0c's values of: {}".format(changed), flush=True)
    P.main()


if __name__ == "__main__":
    main()
