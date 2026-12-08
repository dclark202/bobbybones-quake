"""The game's speed on one core: frames a second of a recording's action stream (16 seats), stepping only (no comparison, no digest).

    python -m tests.replay.speed <recording.npz> [--frames 1000] [--game-root <repository>]

Pinned to one core (core 14) at below-normal priority, one numpy thread."""
import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--game-root", default=ROOT)
    a = ap.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    from tests.replay import common as C
    C.CORE_MASK = 0x4000
    C.pin()
    from tests.replay import play as P
    P.GAME_ROOT[0] = os.path.abspath(a.game_root)
    import json
    import numpy as np
    z = np.load(a.recording)
    meta = json.loads(str(z["meta"]))
    E, env, cur = P.build(meta)
    act, lgn, fsn, fsn_on, want = z["act"], z["lgn"], z["fsn"], z["fsn_on"], z["want"]
    ans = {k: z[k] for k in ("bel", "ok", "band", "ztop", "fut")}
    hc = z["hev_call"] if "hev_call" in z.files else None
    env.set_brain_g(np.full(env.n, float(meta["brain_g"]), np.float32))
    T = min(a.frames, len(act))
    t0 = time.perf_counter()
    for t in range(T):
        if hc is not None and hc[t]:
            env.head_events()
        if fsn_on[t]:
            env.fg_score = np.asarray(fsn[t], np.float32)
        env.brain_in({k: v[t] for k, v in ans.items()})
        env.legs_lg = lgn[t]
        env.step(act[t])
        if want[t]:
            env.fight_feat()
        env.legs_prep()
    s = time.perf_counter() - t0
    print("{}: {} frames in {:.1f} s: {:.1f} frames a second ({} seats)".format(os.path.basename(a.recording), T, s, T / s, env.n))


if __name__ == "__main__":
    main()
