"""2.3c nav23: a walking-map link made or not, searched more widely than link_check.py: run-ups of 0 to 256 units back along the link's
line (only where he can stand: on a floor, not in a solid), the jump pressed when he crosses a take-off point between 64 units before the
start point and 16 past it, forward held, the view on the end point; 1.5 s. Prints the best try and how many made it.
    python link_search.py <map> <from> <to> [...]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_env as P

TREE = os.path.join(P.ROOT, "data", "sim_runs", "scratch_23c_nav_head")
mp = sys.argv[1]
pairs = [(int(sys.argv[i]), int(sys.argv[i + 1])) for i in range(2, len(sys.argv) - 1, 2)]
E, env = P.make(TREE, mp)
R, w = env.route, env.w
for a, b in pairs:
    A, B = R.nodes[a].astype(np.float64), R.nodes[b].astype(np.float64)
    yaw = float(np.degrees(np.arctan2(B[1] - A[1], B[0] - A[0])))
    u = (B[:2] - A[:2]) / max(1e-6, np.hypot(*(B[:2] - A[:2])))
    tries, made, best = 0, 0, None
    for back in (0, 16, 32, 48, 64, 96, 128, 160, 192, 256):
        st = A.copy()
        st[:2] -= u * back
        tr = w.trace(st.astype(np.float32) + np.float32([0, 0, 2]), st.astype(np.float32) - np.float32([0, 0, 64]), E.MINS, E.MAXS)
        if tr["startsolid"] or tr["fraction"] >= 1.0 or abs(float(tr["endpos"][2]) - A[2]) > 4.0:
            continue                                         # (no floor at his height there: not a run-up)
        for take in (-64, -48, -32, -16, -8, 0, 8, 16):
            if take < -back:
                continue
            tries += 1
            w.reset(0, tr["endpos"] + np.float32([0, 0, 0.25]), (0, 0, 0), yaw)
            mv = np.zeros((w.n, 3), np.int8)
            ang = np.zeros((w.n, 2), np.float32)
            ang[:, 1] = yaw
            jumped, ok = False, False
            for f in range(60):
                p = w.state()[0]
                press = (not jumped) and np.dot(p[:2] - A[:2], u) >= take and p[6] > 0.5
                mv[0] = (127, 0, 127 if press else 0)
                jumped = jumped or press
                w.step(mv, ang, 25)
                p = w.state()[0]
                if np.hypot(*(p[:2] - B[:2])) < 40 and abs(p[2] - B[2]) < 20 and p[6] > 0.5:
                    ok = True
                    break
            made += ok
            hz = float(p[2])
            if best is None or ok or (not best[0] and hz > best[3]):
                if best is None or not best[0]:
                    best = (ok, back, take, hz, p[:3].round(1).tolist())
    print("{} link {} {} -> {} {} (rise {:+.0f}, {:.0f} units): made {} of {} tries; best: {}".format(
        mp, a, A.round().tolist(), b, B.round().tolist(), B[2] - A[2], np.hypot(*(B[:2] - A[:2])), made, tries,
        "made with run-up {} take-off {}".format(best[1], best[2]) if best and best[0] else "none, highest end z {} at {}".format(best[3] if best else None, best[4] if best else None)))
