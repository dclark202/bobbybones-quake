"""2.3c nav23: can a player make a walking-map link (sim/build_nav.py's "air" links) under the simulator's movement as 2.2e's measurement
plays it (AUTO_HOP from the environment)? From the link's start point (and from a run-up 96 units back along the line), facing its end:
forward held, the jump pressed once at the take-off (frame 0, or when the run-up reaches the start point). Success: within 1.5 s he stands
within 40 units (x, y) and 20 (z) of the end point.
    python link_check.py <map> <from node> <to node> [...more pairs]"""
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
    for back in (0.0, 96.0):
        st = A.copy()
        st[:2] -= u * back
        st[2] += 0.25
        w.reset(0, st.astype(np.float32), (0, 0, 0), yaw)
        mv = np.zeros((w.n, 3), np.int8)
        ang = np.zeros((w.n, 2), np.float32)
        ang[:, 1] = yaw
        jumped, ok, best = False, False, 1e9
        for f in range(60):
            p = w.state()[0]
            press = (not jumped) and p[6] > 0.5 and (back == 0.0 or np.dot(p[:2] - A[:2], u) >= -8.0)   # (on the floor: a press in the air is lost)
            mv[0] = (127, 0, 127 if press else 0)
            jumped = jumped or press
            w.step(mv, ang, 25)
            p = w.state()[0]
            d = np.hypot(*(p[:2] - B[:2]))
            best = min(best, d + 10 * abs(p[2] - B[2]))
            if d < 40 and abs(p[2] - B[2]) < 20 and p[6] > 0.5:
                ok = True
                break
        print("{} link {} {} -> {} {} (rise {:+.0f}, {:.0f} units): run-up {:.0f}: {} (ends {} on floor {})".format(
            mp, a, A.round().tolist(), b, B.round().tolist(), B[2] - A[2], np.hypot(*(B[:2] - A[:2])), back, "MADE" if ok else "not made",
            p[:3].round(1).tolist(), int(p[6])))
