"""2.3c nav23: the ledges of the stuck cells under the simulator's own movement (sim/qsim via the env's World, 2.2e's measurement settings;
AUTO_HOP from the environment). A player is put where the samples show him standing, with his yaw there, jumps on the spot (no forward) and keeps the
jump key down as he lands (the game's "jump held" state), then holds forward for 2 s: (a) with the jump key still held throughout, (b) released one frame in every ten (a fresh press each 0.25 s); yaw as the samples show it. Prints the highest and the last height of those 2 s and where he ends.
    AUTO_HOP=0|1 python ledge_physics.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_env as P

TREE = os.path.join(P.ROOT, "data", "sim_runs", "scratch_23c_nav_head")
CASES = (("sinister", (720.87, 56.88, 56.125), 70.0, "704 64 64: the 32-unit step to the ledge (YA2, RL), his most common spot and yaw"),
         ("cure", (399.12, 776.87, -103.875), 155.0, "448 832 -64: in the pit's corner (YA), his most common spot and yaw"),
         ("cure", (399.12, 776.87, -103.875), 80.0, "448 832 -64: in the pit's corner (YA), his second yaw"),
         ("cure", (463.13, 816.88, -103.875), 89.0, "448 832 -64: below the 56-unit step to 463 815 -48 (YA)"),
         ("cure", (448.88, 832.87, -47.875), 22.0, "448 832 -64: on the ledge below 463 863 8 (YA)"))
for mp in sorted({c[0] for c in CASES}):
    E, env = P.make(TREE, mp, extra={"AUTO_HOP": os.environ.get("AUTO_HOP", "1")})
    w = env.w
    print("== {} AUTO_HOP={} (E.AUTO_HOP {})".format(mp, os.environ.get("AUTO_HOP"), E.AUTO_HOP))
    for m_, p, yaw, name in CASES:
        if m_ != mp:
            continue
        for mode in ("held", "fresh"):
            start = np.array(p, np.float32) + np.array([0, 0, 0.25], np.float32)
            w.reset(0, start, (0, 0, 0), yaw)
            mv = np.zeros((w.n, 3), np.int8)
            ang = np.zeros((w.n, 2), np.float32)
            ang[:, 1] = yaw
            zs = []
            for f in range(120):                        # 1 s: a jump on the spot (no forward), the key kept down as he lands;
                mv[0] = (0 if f < 40 else 127, 0, 127)     # then 2 s of forward with the jump key
                if mode == "fresh" and f >= 40 and f % 10 == 9:
                    mv[0, 2] = 0
                w.step(mv, ang, 25)
                if f >= 40:
                    zs.append(float(w.state()[0][2]))
            s = w.state()[0]
            print("  {} | {:5s}: start z {:.1f}, highest {:.1f}, last {:.1f}, ends at {}".format(
                name, mode, start[2], max(zs), zs[-1], s[:3].round(1).tolist()))
