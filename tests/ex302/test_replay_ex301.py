"""(ex_3.0_2; CLAUDE.md rules 10 and 20) A save made before ex_3.0_2 plays as it did: ex_3.0_1's end (data/exploiters/ex_3.0_1/policy.pt, a
3.0g-nc-shaped network reading 36 weapon-row columns, its block's NO_LG true, its pay's weights 1) plays one seeded game against itself
through the checks' player in the tree before ex_3.0_2's build and in this tree, every frame compared: the actions drawn, every input
group, the pay, the done flags, the info, and each side's final scores and memory (hashed to the bit). The game's own attributes are not
compared here (ex_3.0_2 widens the weapon rows' added columns: tests/f30/test_cf_identical.py compares them on the reference's columns).
Feeds the decision: does teacher/side30f.py's pack by name give a network the columns it was trained on, so every save made before
ex_3.0_2 (ex_3.0_1 on the play-test server) plays as before?

    python -m tests.ex302.test_replay_ex301 <tree before ex_3.0_2> [--map bloodrun] [--frames 1500] [--seed 711] [--save <policy.pt>]

(ex_3.0_3) --save names another save, with the tree before a later build: data/exploiters/ex_3.0_2/policy.pt against the tree before ex_3.0_3's
(53 row columns, 5 facts after the turn, no bound on its weapon chooser: docs/runs/ex_3.0_3/tools.toml).

The games: tests/f30/test_layouts_replay.py's child (each tree's own checks build the job and play it), a process each, no window."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SAVE = os.path.join("data", "exploiters", "ex_3.0_1", "policy.pt")
LAYOUTS = os.path.join(ROOT, "tests", "f30", "test_layouts_replay.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=711)
    ap.add_argument("--save", default=SAVE)
    o = ap.parse_args()
    main_root = C.setup()
    work = tempfile.mkdtemp(prefix="replay_ex301_")
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    runs = []
    t0 = time.time()
    for k, tree in enumerate((os.path.abspath(o.tree), ROOT)):
        out = os.path.join(work, "ex301_{}.json".format(k))
        runs.append((out, subprocess.Popen([sys.executable, LAYOUTS, "--child", tree, os.path.join(main_root, o.save), o.map, str(o.seed),
                                            str(o.frames), out], cwd=tree, creationflags=C.child_flags(), stdout=open(out + ".log", "w"),
                                           stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[1].wait()
    print("games played ({:.0f} s): exits {}; work folder {}".format(time.time() - t0, [r[1].returncode for r in runs], work), flush=True)
    if not all(os.path.exists(r[0]) for r in runs):
        C.check(False, "a game did not finish (logs: {})".format([r[0] + ".log" for r in runs]))
        C.finish()
    A, B = (json.load(open(r[0])) for r in runs)
    C.check(A["torch_seats"] != B["torch_seats"], "the two games ran different trees' players ({} / {})".format(A["torch_seats"], B["torch_seats"]))
    n = min(len(A["frames"]), len(B["frames"]))
    first, counts = {}, dict(groups=0, nets=0)
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                first.setdefault(key, [t, 0])[1] += 1
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                first.setdefault("inputs " + g, [t, 0])[1] += 1
        for k in set(a["net"]) | set(b["net"]):
            counts["nets"] += 1
            if a["net"].get(k) != b["net"].get(k):
                first.setdefault(k, [t, 0])[1] += 1
    C.check(n >= o.frames and not first, "{} on {}: {} frames; every action, pay, done and info, {} input-group hashes, {} hashes of "
            "the sides' final scores and memory equal to the tree before's; differences (by name: first frame, frames): {}".format(
                o.save, o.map, n, counts["groups"], counts["nets"], first or "none"))
    C.finish()


if __name__ == "__main__":
    main()
