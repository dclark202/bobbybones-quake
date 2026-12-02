"""2.3c nav23: per map and item, the points of the walking map (live) from which there is no way to the item in the field his games use
(JUMP_OPEN's route_o where the map has open jumps; else the route field), against the route field with the pros' ways (PRO_WAYS) and the
walking map alone (T_walk). 2.2e's measurement settings, the tree given (default: the HEAD copy).
    python noway_maps.py [tree]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_env as P

TREE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P.ROOT, "data", "sim_runs", "scratch_23c_nav_head")
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
import subprocess
if len(sys.argv) > 2:
    mp = sys.argv[2]
    E, env = P.make(TREE, mp)
    R = env.route
    O = env.route_o if env.route_o is not None else R
    live = ~R.dead
    parts = []
    for g, lab in enumerate(env.route_goal):
        a, b, c = [int(((X[g] >= 1e8) & live).sum()) for X in (O.T, R.T, R.T_walk)]
        if a or b or c:
            parts.append("{} {}: games' field {} / pros' ways {} / walking map {}".format(lab, g, a, b, c))
    print("{}: {} live points; points with no way: {}".format(mp, int(live.sum()), "; ".join(parts) or "none"), flush=True)
else:
    for mp in MAPS:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), TREE, mp], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print((r.stdout.strip().splitlines() or ["{}: FAILED {}".format(mp, r.stderr[-500:])])[-1], flush=True)
