"""(3.0f, the dodge's label; the owner's word 12-12) The engine library's two calls alone: qsim_save_one and qsim_load_one (qsim5.dll).
Feeds the decision: may the dodge (game/cf_dodge.py) replay one player's body from a saved state and put his real state back, with
nothing else in the world touched?

    python -m tests.f30.test_qsim_save_load [--trials 1000] [--map bloodrun]

On one map, 16 players moved by random keys and views between trials (on the ground, in the air, crouched, through the map's jump pads
and teleporters as they meet them), so the states are many. Each trial, one player i and k random substeps (1 to 12, 8 or 9 ms, the
game's), random keys and views:
  1. save i; step i k times; his state's bytes A; load the save; step the same k; bytes B: A equals B to the byte (and the load put back
     the saved bytes exactly);
  2. every other player's bytes before and after (the save, the loads, i's steps): equal;
  3. the world's frame-start copy (qsim_backup) untouched: after the trial each other player put back from it (qsim_restore_one) has the
     bytes he had at the backup;
  4. the size: save_one with no buffer answers sizeof(playerState_t) and writes nothing; a player that does not exist answers 0."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    C.setup()
    import settings
    import qsim
    print("library:", qsim.LIB)
    w = qsim.World(settings.repo("data/maps/{}.bsp".format(a.map)), n=16)
    w.set_params2(qsim.QL_WADE, qsim.QL_STEP)
    w.set_params3(True, True)
    w.set_params4(True)
    w.set_snap(False)
    w.add_solids()
    rng = np.random.default_rng(a.seed)
    n = w.n
    sz = w.state_size()
    C.check(sz > 0 and sz == int(w.lib.qsim_save_one(0, None)), "the size: {} bytes a player (sizeof(playerState_t))".format(sz))
    C.check(int(w.lib.qsim_save_one(n, None)) == 0 and int(w.lib.qsim_save_one(-1, None)) == 0
            and int(w.lib.qsim_load_one(n, None)) == 0 and int(w.lib.qsim_load_one(0, None)) == 0,
            "no such player, or no buffer: 0, nothing written")
    spawns = [np.asarray(s["origin"], np.float32) + np.array([0, 0, 9], np.float32) for s in w.spawns()]
    for i in range(n):
        w.reset(i, spawns[i % len(spawns)], rng.normal(0, 200, 3).astype(np.float32), float(rng.uniform(-180, 180)))
    views = np.zeros((n, 2), np.float32)

    def wander(frames):
        for _ in range(frames):
            mv = rng.choice(np.array([-127, 0, 127], np.int8), size=(n, 3)).astype(np.int8)
            mv[:, 2] = rng.choice(np.array([-127, 0, 127], np.int8), size=n, p=[0.15, 0.75, 0.10])    # (mostly on the ground)
            views[:, 0] = np.clip(views[:, 0] + rng.normal(0, 5, n), -89, 89)
            views[:, 1] = (views[:, 1] + rng.normal(0, 20, n) + 180.0) % 360.0 - 180.0
            for ms in (8, 8, 9):
                w.step(mv, views, ms)

    def all_bytes():
        out = np.zeros((n, sz), np.uint8)
        for j in range(n):
            w.save_one(j, out[j])
        return out

    wander(40)
    eq, others_eq, backup_eq, load_exact = 0, 0, 0, 0
    kinds = dict(ground=0, air=0, crouched=0)
    for trial in range(a.trials):
        wander(int(rng.integers(1, 6)))
        i = int(rng.integers(0, n))
        st = w.state()
        kinds["ground" if st[i, 6] > 0.5 else "air"] += 1
        w.backup()
        before = all_bytes()
        k = int(rng.integers(1, 13))
        moves = rng.choice(np.array([-127, 0, 127], np.int8), size=(k, 3)).astype(np.int8)
        kinds["crouched"] += int((moves[:, 2] < 0).any())
        angs = np.stack([np.clip(rng.normal(0, 30, k), -89, 89), rng.uniform(-180, 180, k)], 1).astype(np.float32)
        mss = rng.choice([8, 9], size=k)
        buf = np.zeros(sz, np.uint8)
        w.save_one(i, buf)
        for s in range(k):
            w.step_one(i, moves[s], angs[s], int(mss[s]))
        A = np.zeros(sz, np.uint8)
        w.save_one(i, A)
        w.load_one(i, buf)
        back = np.zeros(sz, np.uint8)
        w.save_one(i, back)
        load_exact += int(np.array_equal(back, buf))
        for s in range(k):
            w.step_one(i, moves[s], angs[s], int(mss[s]))
        B = np.zeros(sz, np.uint8)
        w.save_one(i, B)
        eq += int(np.array_equal(A, B))
        after = all_bytes()
        others = [j for j in range(n) if j != i]
        others_eq += int(np.array_equal(before[others], after[others]))
        ok_b = True
        for j in others:
            w.restore_one(j, 0)
        restored = all_bytes()
        ok_b = np.array_equal(restored[others], before[others])
        backup_eq += int(ok_b)
    print("      states: {} on the ground, {} in the air, {} trials with a crouch".format(kinds["ground"], kinds["air"], kinds["crouched"]))
    C.check(eq == a.trials, "save, step k, load, step k: the same bytes twice in {} of {} trials".format(eq, a.trials))
    C.check(load_exact == a.trials, "the load puts back the saved bytes exactly: {} of {}".format(load_exact, a.trials))
    C.check(others_eq == a.trials, "every other player's bytes unchanged by the save, the loads and his steps: {} of {}".format(
        others_eq, a.trials))
    C.check(backup_eq == a.trials, "the world's frame-start copy (qsim_backup) untouched: {} of {}".format(backup_eq, a.trials))
    C.finish()


if __name__ == "__main__":
    main()
