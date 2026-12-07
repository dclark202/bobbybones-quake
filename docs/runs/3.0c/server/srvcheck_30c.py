"""3.0c's play-test server (WORKLOG W-053): 3.0c's new inputs and the fire finger as a real game on the server gave them, from the plugin's
dumps of a recorded game (DUEL_OBSDUMP=1: obs_dump.npy, his full input list each frame he is alive; chk_dump.npy beside it: the clock,
his eye, facing and view cone, his own projectiles in flight as the server filled them). Decision it feeds: whether 3.0c's finger
inputs, fire finger and own projectiles in view (rule 8: each does what its name says) hold on the server's code path, as they do in the
simulator (first repository docs/runs/3.0/3.0c/names_test_30c.py: fingers, fire_hold, ownproj).

 1. The finger inputs (list 30c's "b30c fingers", full columns 1239-1247): each "time until free" reads 0, 0.25, 0.5 or 0.75; from one
    frame to the next it either counts down by 0.25 (to 0) or reads 0.75 (the finger acted); on the first frame of each life every one
    reads 0 (the hands of a new life: the weapon keys' hold included, which the plugin did not reset before this build).
 2. The fire finger (FIRE_HOLD 4, 100 ms): "fire button held" changes at least 4 frames apart within a life, and on each change the
    fire finger's "time until free" reads 0.75 on the same input row (it has just acted).
 3. His own projectiles in view (OWN_PROJ_VIEW): every projectile given in "his own (second) nearest projectile" (full columns 406-423)
    is one of his in flight, inside his view cone and within 1,500 units of his eye; the ones in flight that are not given are counted by
    why: out of the cone or too far; in it, behind a wall by the simulator's own line test on the map, or behind two nearer ones given.
    One in sight that should have been given is a failure.

    python srvcheck_30c.py <data folder of the recording> [map, default bloodrun]   (Anaconda Python)
"""
import os
import sys

import numpy as np

FING = list(range(1239, 1246))
WALK, FIRE = 1246, 1247
OWN = 406
PROJ_FAR = 1500.0
BB = "C:/Users/dacla/Documents/gh/BobbyBones"


def world(mp):
    """the simulator's map (its own line test), the module loaded as the server loads it for 3.0c's file (the served folder's policy.npz)"""
    import json
    P = np.load(os.path.join(BB, "data", "duellive_v30c", "policy.npz"))
    os.environ.update({k: str(v) for k, v in json.loads(str(P["env_vars"])).items()})
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, os.path.join(BB, "sim"))
    import duel_env_ffa as E
    return E.DuelEnv(os.path.join(BB, "data", "maps", mp + ".bsp"), n_matches=1, seed=1, loadout="all",
                     nav=os.path.join(BB, "data", "maps", "nav_{}_sim.json".format(mp))).w


def main():
    D = sys.argv[1]
    O = np.load(os.path.join(D, "obs_dump.npy"))
    C = np.load(os.path.join(D, "chk_dump.npy"))
    n = min(len(O), len(C))
    O, C = O[-n:], C[-n:]
    t = C[:, 0]
    lt = C[:, 1]                                             # his time since the spawn (the plugin's life_t, 0 at a spawn, + 25 ms a frame)
    new = np.concatenate([[True], np.diff(lt) < 0])         # a new life: the clock since his spawn starts again
    hitch = np.concatenate([[False], (np.diff(t) > 0.06) & ~new[1:]])   # a frame the server took longer for (his life goes on)
    K = (C.shape[1] - 2 - 3 - 3 - 1 - 3) // 4
    eye, fdir, cosf = C[:, 2:5], C[:, 5:8], C[:, 8]
    ra = C[:, 9:9 + K] > 0.5
    rp = C[:, 9 + K:9 + 4 * K].reshape(n, K, 3)
    pos = C[:, 9 + 4 * K:12 + 4 * K]
    print("frames {} ({:.1f} minutes of his life on the server), lives begun {} (the recording's first row included), server hitches {}, "
          "projectile slots {}".format(n, n / 40 / 60, int(new.sum()), int(hitch.sum()), K))
    bad = 0
    # 1. the finger inputs
    F = O[:, FING]
    okv = np.isin(np.round(F * 4), [0, 1, 2, 3]) & (np.abs(F * 4 - np.round(F * 4)) < 1e-5)
    print("1. time-until-free values outside 0 / 0.25 / 0.5 / 0.75: {} of {}".format(int((~okv).sum()), F.size))
    bad += int((~okv).sum())
    step_ok = np.zeros(F.shape[1], int)
    step_bad = np.zeros(F.shape[1], int)
    acted = np.zeros(F.shape[1], int)
    for i in range(1, n):
        if new[i]:
            continue
        down = np.isclose(F[i], np.maximum(0.0, F[i - 1] - 0.25))
        act = np.isclose(F[i], 0.75)
        step_ok += down | act
        step_bad += ~(down | act)
        acted += act & ~down
    names = ("ring", "middle", "index", "thumb", "little", "fire", "weapon keys")
    print("   frame to frame (within a life): counts down or acted: " + ", ".join("{} {}/{} (acted {})".format(
        nm, int(o), int(o + b), int(a)) for nm, o, b, a in zip(names, step_ok, step_bad, acted)))
    bad += int(step_bad.sum())
    first = F[new]
    nz = (first != 0).any(1)
    print("   first frame of a life: every finger free on {} of {} lives (weapon keys' column there: {})".format(
        int((~nz).sum()), len(first), sorted(set(np.round(first[:, 6], 3).tolist()))))
    bad += int(nz.sum())
    # 2. the fire finger
    fb = O[:, FIRE] > 0.5
    gaps, after = [], []
    last = None
    for i in range(n):
        if new[i]:
            last = None
        elif fb[i] != fb[i - 1]:
            if last is not None:
                gaps.append(i - last)
            last = i
            after.append(float(O[i, FING[5]]))
    gaps = np.array(gaps)
    print("2. fire button changes: {}; between two in a life: shortest {} frames, under 4: {} (at most {:.1f} clicks a second)".format(
        len(after), int(gaps.min()) if len(gaps) else -1, int((gaps < 4).sum()), 40.0 / (2 * max(1, gaps.min())) if len(gaps) else 0))
    bad += int((gaps < 4).sum())
    # an input row is taken before the hand acts on that frame: a change it shows was made on the frame before, so on the same row the
    # fire finger's time until free reads 0.75 (it has just acted)
    print("   fire finger's time until free on the row that shows a change: {}".format(
        {v: after.count(v) for v in sorted(set(after))}))
    bad += sum(1 for v in after if abs(v - 0.75) > 1e-6)
    # 3. his own projectiles in view
    given, inview, far_or_out, hidden, fl, third, missed = 0, 0, 0, 0, 0, 0, 0
    W = world(sys.argv[2] if len(sys.argv) > 2 else "bloodrun")
    for i in range(n):
        live = np.nonzero(ra[i])[0]
        fl += len(live)
        d_pos = np.linalg.norm(rp[i, live] - pos[i], axis=1)
        to_ = rp[i, live] - eye[i]
        dd_ = np.linalg.norm(to_, axis=1) + 1e-6
        cone = (dd_ < PROJ_FAR) & ((to_ @ fdir[i]) / dd_ > cosf[i])
        used = np.zeros(len(live), bool)
        for j in range(2):
            c0 = OWN + 9 * j
            if O[i, c0 + 6:c0 + 9].max() < 0.5:
                continue
            given += 1
            r_ = np.linalg.norm(O[i, c0:c0 + 3]) * 1000.0
            m_ = np.nonzero(~used & (np.abs(d_pos - r_) < 2.0))[0]
            if len(m_) == 0:
                bad += 1
                print("   frame {}: a given projectile at {:.0f} units matches none in flight".format(i, r_))
                continue
            k_ = m_[np.argmin(np.abs(d_pos[m_] - r_))]
            used[k_] = True
            inview += bool(cone[k_])
            bad += not bool(cone[k_])
        far_or_out += int((~used & ~cone).sum())
        rest = np.nonzero(~used & cone)[0]                   # in the cone, not given: a wall between, or two nearer ones given
        if len(rest):
            clear = W.lines(np.repeat(eye[i][None], len(rest), 0).astype(np.float32), rp[i, live[rest]].astype(np.float32)) >= 0.999
            gd_ = d_pos[used]
            behind_ = (used.sum() == 2) & (d_pos[rest] >= gd_.max() - 1e-3) if len(gd_) else np.zeros(len(rest), bool)
            hidden += int((~clear).sum())
            third += int((clear & behind_).sum())
            bad += int((clear & ~behind_).sum())             # seen, nearer than a given one or a slot free: should have been given
            missed += int((clear & ~behind_).sum())
    print("3. his own projectiles: {} frames x projectiles in flight; given {}, of them in his view cone and within {:.0f} units {} (outside: {}); "
          "not given: {} out of the cone or too far; in it {} behind a wall (the simulator's own line test on the map), {} behind two nearer "
          "ones given, {} in sight and not given".format(fl, given, PROJ_FAR, inview, given - inview, far_or_out, hidden, third, missed))
    print("SERVER CHECK 3.0c: " + ("ALL HOLD" if bad == 0 else "{} FAILURES".format(bad)))


if __name__ == "__main__":
    main()
