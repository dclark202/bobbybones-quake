"""(3.0e, change 19; CLAUDE.md rule 20) "Off = identical" for ABSENT_TARGET_MASK: (1) every save made before change 19 (its block lacks the
name, so it plays false: his start save and the control from the start folder's backup taken before the change) plays to the bit the same
game in this tree as in the tree before the change (beff1402, checked out apart), on Lost World (no railgun target), Campgrounds (no second
yellow armor target) and Blood Run (every target), where the mask would act if it were on; (2) his rebuilt start save (data/runs/
start_30e_from_30d/policy.pt, the name true) plays to the bit as the backup's save in the tree before, on Blood Run, where no target leads
nowhere in a check's game (no round without lightning and plasma there: NO_LG_PG_P 0). Feeds the decision: does change 19 leave every save
whose block lacks the name (3.0d's end, the control, the league's older files) playing as before, and his own where nothing is absent?

    python -m tests.e30.test_absent_replay <tree at beff1402> <the start folder's backup before change 19> [--frames 2000]
                                           [--work <folder>]

tests/e30/test_part_v2_replay.py's way: each save plays one seeded game against itself through the checks' arena in each tree
(tests/e30/test_identical_30e.py's child: the tree's own checks build the job from the save; every frame's actions, inputs by group, pay,
done flags, info and every attribute of the game hashed), each game in a process of its own, below normal, no window. Every frame compared:
the actions drawn (equal actions are equal draws), every input group, the pay, the done flags, the info, and every attribute both trees
have but the weapon readouts' own counters (wsplit and its sums: change 19 adds a column a target to them; nothing of the game reads them).
The attributes only this tree has (the targets that lead nowhere, tabsent) are listed."""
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
from tests.e30.test_part_v2_replay import compare  # noqa: E402

START = os.path.join("data", "runs", "start_30e_from_30d")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("backup")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=719)
    ap.add_argument("--work", default=None)
    o = ap.parse_args()
    main_root = C.setup()
    import torch
    work = o.work or tempfile.mkdtemp(prefix="absent_replay_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    ident = os.path.join(ROOT, "tests", "e30", "test_identical_30e.py")
    bk = os.path.abspath(o.backup)
    for f in ("policy.pt", "control_30d_end.pt"):
        blk = torch.load(os.path.join(bk, f), weights_only=False, map_location="cpu").get("player") or {}
        C.check("ABSENT_TARGET_MASK" not in blk, "the backup's {}: its block lacks ABSENT_TARGET_MASK (it plays false)".format(f))
    new = torch.load(os.path.join(main_root, START, "policy.pt"), weights_only=False, map_location="cpu").get("player") or {}
    C.check(new.get("ABSENT_TARGET_MASK") is True, "the rebuilt start's policy.pt: ABSENT_TARGET_MASK {}".format(new.get("ABSENT_TARGET_MASK")))
    games = []                                               # (what, map, the reference tree's save, this tree's save)
    for f in ("policy.pt", "control_30d_end.pt"):
        for mp in ("lostworld", "campgrounds", "bloodrun"):
            games.append(("off: " + f, mp, os.path.join(bk, f), os.path.join(bk, f)))
    games.append(("on: policy.pt (rebuilt)", "bloodrun", os.path.join(bk, "policy.pt"), os.path.join(main_root, START, "policy.pt")))
    runs = []
    t0 = time.time()
    for g_i, (what, mp, ref_save, my_save) in enumerate(games):
        for k, (tree, path) in enumerate(((os.path.abspath(o.tree), ref_save), (ROOT, my_save))):
            out = os.path.join(work, "absent_{}_{}_{}.json".format(g_i, mp, k))
            runs.append((g_i, k, out, subprocess.Popen(
                [sys.executable, ident, "--child", tree, path, mp, str(o.seed), str(o.frames), out], cwd=tree,
                creationflags=NO_WINDOW | BELOW_NORMAL, stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[3].wait()
    print("games played ({:.0f} s): exits {}".format(time.time() - t0, [r[3].returncode for r in runs]), flush=True)
    for g_i, (what, mp, _, _) in enumerate(games):
        paths = [r[2] for r in runs if r[0] == g_i]
        if not all(os.path.exists(p) for p in paths):
            C.check(False, "{} on {}: a game did not finish (logs: {})".format(what, mp, [p + ".log" for p in paths]))
            continue
        A, B = (json.load(open(p)) for p in paths)
        diffs, counts, only = compare(A, B)
        first = {}
        for t_, w_ in diffs:
            first.setdefault(w_, [t_, 0])[1] += 1
        C.check(counts["frames"] >= o.frames and not first,
                "{} on {}: {} frames, {} input-group hashes, every action, pay, done and info, {} attribute hashes compared against "
                "beff1402; differences (by name: first frame, frames): {}".format(what, mp, counts["frames"], counts["groups"],
                                                                                counts["attributes"], first or "none"))
        print("{} on {}: attributes only one tree has: {}".format(what, mp, only), flush=True)
    C.finish()


if __name__ == "__main__":
    main()
