"""3.0c's play-test server (WORKLOG W-053): the simulator module as the server's plugin loads it for 3.0c's file (plugins/duelbot.py
env_module: the file's env_vars put into the environment, then `import duel_env_ffa`), inside the image that serves it, and the values
of the 3.0c changes in it against what 3.0c trained with. Decision it feeds: whether the server plays aim_1.0's hand and eyes, the fire
finger, the finger inputs, the two repairs and 3.0b's game under them.

    docker run --rm --network none --entrypoint python3 -v <data folder>:/tmp/practice:ro -v <this folder>:/chk:ro <image> /chk/module_values_30c.py
"""
import importlib
import json
import os
import sys

import numpy as np

P = np.load("/tmp/practice/policy.npz")
ev = json.loads(str(P["env_vars"]))
os.environ.update({k: str(v) for k, v in ev.items()})
sys.path.insert(0, "/sim")
E = importlib.import_module(str(P["env"]))
# name: (what the module holds, what 3.0c trained with: docs/runs/3.0/3.0c/BUILD.md section 1-7, PLAYED.md, the card's decisions 7-9)
WANT = {
    "HAND6_ON (aim6/aim7 out)": (bool(getattr(E, "HAND6_ON", False)), False),
    "HAND7_AVG": (int(getattr(E, "HAND7_AVG", 0) or 0), 0),
    "MOUSE_SMOOTH / _FINE (inertia)": ((float(E.MOUSE_SMOOTH), float(E.MOUSE_SMOOTH_FINE)), (0.75, 0.2)),
    "AIM2_SMOOTH_K": (float(getattr(E, "AIM2_SMOOTH_K", 1.0)), 1.0),
    "TURN_CAP (deg/frame)": (float(E.TURN_CAP), 30.0),
    "HAND_BAND, HB_FC, HB_BETA, HB_CODIR (the 4 Hz stage)": ((bool(E.HAND_BAND), float(E.HB_FC), float(E.HB_BETA), float(E.HB_CODIR)),
                                                            (True, 4.0, 0.5, 1.0)),
    "MOTOR_NOISE, MOTOR_BASE (hand noise)": ((float(E.MOTOR_NOISE), float(E.MOTOR_BASE)), (0.05, 0.015)),
    "PAD_DEG": (float(E.PAD_DEG), 600.0),
    "AIM5_LEAD (no hitscan lead), AIM3_LEAD": ((float(getattr(E, "AIM5_LEAD", 0.0)), float(E.AIM3_LEAD)), (0.0, 1.0)),
    "sight error: PERCEPT_SIGMA x (AIM3_SIZE_A + AIM3_SIZE_B x hw)": ((float(E.PERCEPT_SIGMA), float(E.AIM3_SIZE_A), float(E.AIM3_SIZE_B)),
                                                                     (0.64, 0.0, 0.390625)),
    "  = x half width": (round(float(E.PERCEPT_SIGMA) * float(E.AIM3_SIZE_B), 6), 0.25),
    "FLINCH_PER_DMG, FLINCH_MAX, FLINCH_TAU": ((float(E.FLINCH_PER_DMG), float(E.FLINCH_MAX), float(E.FLINCH_TAU)), (0.008, 0.25, 0.25)),
    "react / acquire ms (the file)": ((float(P["react_ms"]), float(P["acquire_ms"])), (100.0, 175.0)),
    "EVT_DELAY, VEL_DELAY_MS, PROJ_NOTICE_MS, PROJ_READ_MS": ((bool(E.EVT_DELAY), float(E.VEL_DELAY_MS), float(E.PROJ_NOTICE_MS),
                                                              float(E.PROJ_READ_MS)), (True, 100.0, 100.0, 100.0)),
    "ZOOM_OFF": (bool(E.ZOOM_OFF), True),
    "MOUSE_HOLD[0] (fire finger, frames)": (int(E.MOUSE_HOLD[0]), 4),
    "FINGER_HOLD (frames)": (tuple(int(x) for x in E.FINGER_HOLD), (4, 4, 4, 4, 4)),
    "KEY_EVERY, KEY_RATE, KEY_BURST": ((int(E.KEY_EVERY), float(E.KEY_RATE), float(E.KEY_BURST)), (1, 64.0, 64.0)),
    "WKEY_FREE": (bool(E.WKEY_FREE), True),
    "FINGER_IN": (bool(E.FINGER_IN), True),
    "OWN_PROJ_VIEW": (bool(E.OWN_PROJ_VIEW), True),
    "DODGE_SEEN (needs SENSE_MINOR)": ((bool(E.DODGE_SEEN), bool(E.SENSE_MINOR)), (True, True)),
    "BEL24_BRAIN, CROUCH_FIX, MOUSE_DENSE": ((bool(E.BEL24_BRAIN), bool(E.CROUCH_FIX), bool(E.MOUSE_DENSE)), (True, True, True)),
    "OBS_DIM (the full list)": (int(E.OBS_DIM), 1248),
    "KEY_SETS (training only: off on a server)": (bool(getattr(E, "KEY_SETS", False)), False),
}
bad = 0
for k, (have, want) in WANT.items():
    ok = have == want
    bad += not ok
    print("{:5s} {:62s} server {!s:32} trained {!s}".format("ok" if ok else "DIFF", k, have, want))
print("MODULE ON THE SERVER: " + ("AS 3.0c TRAINED" if bad == 0 else "{} DIFFERENCES".format(bad)))
