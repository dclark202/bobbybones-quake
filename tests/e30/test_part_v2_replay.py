"""(3.0e, card 18; CLAUDE.md rule 20) The movement-and-aim part's version 2 plays to the bit as before the change: (1) his start save
(data/runs/start_30e_from_30d/policy.pt, its part made version 2 with every weapon-row weight at zero) plays the same game as his start
save before the change (the start folder's backup of W-126, version 1) in the tree before the change (ecf83351, checked out apart); (2)
a version-1 save (the control, 3.0d's end converted: data/runs/start_30e_from_30d/control_30d_end.pt) plays the same game as at
ecf83351 (its copy in the same backup). Feeds the decision: does card 18's build leave every save's play as it was at update 0 (the
draws' order kept, the new weights at zero, the version-1 saves reading no row)?

    python -m tests.e30.test_part_v2_replay <tree at ecf83351> <the start folder's backup of W-126> [--maps bloodrun,toxicity]
                                            [--frames 2000] [--work <folder>]

Each save plays one seeded game against itself through the checks' arena in each tree (tests/e30/test_identical_30e.py's child: the
tree's own checks build the job from the save; every frame's actions, inputs by group, pay, done flags, info and every attribute of
the game hashed), each game in a process of its own, below normal, no window. Every frame compared: the actions drawn (equal actions are
equal draws), every input group (the group "weapon choice" too: its two renamed inputs hold the same values), the pay, the done flags,
the info, and every attribute both trees have but the weapon readouts' own counters (wsplit and its sums: card 18 adds columns to them;
they are never read by the game). The attributes only this tree has (the weapon rows and the readouts' state) are listed."""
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

START = os.path.join("data", "runs", "start_30e_from_30d")
SAVES = ("policy.pt", "control_30d_end.pt")
READOUTS = ("wsplit", "_wsplit_his", "stats: wsplit")         # (the weapon readouts' counters: card 18 widens them; nothing of the game reads them)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)


def compare(A, B):
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, only, counts = [], set(), dict(frames=n, groups=0, attributes=0)
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                diffs.append((t, key))
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for k in set(a["state"]) | set(b["state"]):
            if k in READOUTS:
                continue
            if (k in a["state"]) != (k in b["state"]):
                only.add(("before" if k in a["state"] else "this tree") + ": " + k)
                continue
            if a["state"][k] == "<skipped>" or b["state"][k] == "<skipped>":
                continue
            counts["attributes"] += 1
            if a["state"][k] != b["state"][k]:
                diffs.append((t, "attribute " + k))
    return diffs, counts, sorted(only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("backup")
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--work", default=None)
    o = ap.parse_args()
    main_root = C.setup()
    work = o.work or tempfile.mkdtemp(prefix="partv2_")
    os.makedirs(work, exist_ok=True)
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="-1", QLBOT2_DATA=os.path.join(main_root, "data", "game"))
    ident = os.path.join(ROOT, "tests", "e30", "test_identical_30e.py")
    runs = []
    t0 = time.time()
    for save in SAVES:
        for mp in o.maps.split(","):
            for k, (tree, path) in enumerate(((os.path.abspath(o.tree), os.path.join(os.path.abspath(o.backup), save)),
                                              (ROOT, os.path.join(main_root, START, save)))):
                out = os.path.join(work, "partv2_{}_{}_{}.json".format(save.split(".")[0], mp, k))
                runs.append((save, mp, k, out, subprocess.Popen(
                    [sys.executable, ident, "--child", tree, path, mp, str(o.seed), str(o.frames), out], cwd=tree,
                    creationflags=NO_WINDOW | BELOW_NORMAL, stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env_)))
    for r in runs:
        r[4].wait()
    print("games played ({:.0f} s): exits {}".format(time.time() - t0, [r[4].returncode for r in runs]), flush=True)
    for save in SAVES:
        for mp in o.maps.split(","):
            paths = [r[3] for r in runs if r[0] == save and r[1] == mp]
            if not all(os.path.exists(p) for p in paths):
                C.check(False, "{} on {}: a game did not finish (logs: {})".format(save, mp, [p + ".log" for p in paths]))
                continue
            A, B = (json.load(open(p)) for p in paths)
            diffs, counts, only = compare(A, B)
            first = {}
            for t_, what in diffs:
                first.setdefault(what, [t_, 0])[1] += 1
            C.check(counts["frames"] >= o.frames and not first,
                    "{} on {}: {} frames, {} input-group hashes, every action, pay, done and info, {} attribute hashes compared against "
                    "ecf83351; differences (by name: first frame, frames): {}".format(save, mp, counts["frames"], counts["groups"],
                                                                                    counts["attributes"], first or "none"))
            print("{} on {}: attributes only one tree has: {}".format(save, mp, only), flush=True)
    C.finish()


if __name__ == "__main__":
    main()
