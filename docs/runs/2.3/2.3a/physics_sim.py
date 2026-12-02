"""2.3a, before the start: what the simulator does (the simulator alone; the game's side was not measured, BUILD.md says why)
  jump    a jump key HELD through landings against one PRESSED anew at each landing, on flat floor (Blood Run's open floor by the rockets, the
          rocket-jump lab's place), from rest, forward held, 3 s: take-offs, under AUTO_HOP=0 (2.3a) and AUTO_HOP=1 (2.2e)
  climb   THE PLASMA CLIMB: facing a wall close by (Blood Run, below the red armor's ledge: the lab's "wall" place, walls 30 to 42 units away),
          looking down at it (60, 70, 80 degrees), forward held, the jump pressed at each landing, the plasma gun firing every frame it can, 4 s:
          the highest he gets above his start, against the same without firing
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3a/physics_sim.py [--out file.json]"""
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OPEN = ((673.0, -1048.0, 88.6), math.degrees(math.atan2(-1304 + 1048, 446 - 673)))
WALL = ((203.0, -391.0, 88.6), math.degrees(math.atan2(-460 + 391, -304 - 203)))


def run(ah):
    import race_test as RT
    E = RT.setup({"RACE_P": "0", "AUTO_HOP": str(ah)})
    env = RT.env_of(E, "bloodrun", matches=1, seed=9)
    env.round_len = 1e9
    env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))
    env.round_t[:] = 0.0
    i, o = 0, 1
    out = {}

    def place(p, yaw, pit):
        env.w.reset(i, (p[0], p[1], p[2] + 1.0), (0.0, 0.0, 0.0), float(yaw))
        env.w.reset(o, (-640.0, -848.0, 409.0), (0.0, 0.0, 0.0), 90.0)
        env.hp[i], env.armor[i] = 200.0, 100.0
        env.state = env.w.state()
        for _ in range(20):                                  # (settle)
            go(yaw, pit, jump=0, fwd=1)

    def go(yaw, pit, jump, fwd=2, fire=0):
        env.yaw[i], env.pitch[i] = yaw, pit
        env.mv[i] = 0.0
        a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
        a[:, 0], a[:, 1] = 1, 1
        a[:, 3], a[:, 4] = int(np.abs(E.TURN).argmin()), int(np.abs(E.PITCH).argmin())
        a[i, 0], a[i, 2], a[i, 5] = fwd, jump, fire
        a[i, 6] = 0
        env.hp[o] = 100.0
        env.step(a)
        return env.w.state()[i]

    for mode in ("held", "pressed"):
        place(*OPEN, 0.0)
        z0 = float(env.w.state()[i, 2])
        to, gr, top = 0, True, 0.0
        for t in range(120):
            s0 = env.w.state()[i]
            j = 1 if mode == "held" else (1 if s0[6] > 0.5 else 0)
            s = go(OPEN[1], 0.0, j)
            if gr and s[6] < 0.5 and s[5] > 100:
                to += 1
            gr = s[6] > 0.5
            top = max(top, float(np.hypot(s[3], s[4])))
        out["jump_" + mode] = dict(takeoffs=to, top_speed=round(top, 1))
    for fire in (0, 1):
        for pit in (60.0, 70.0, 80.0):
            place(*WALL, pit)
            env.has[i, E.PG] = True
            env.ammo[i, E.PG] = 150.0
            env.weapon[i] = E.PG
            for _ in range(30):                              # (the gun up)
                go(WALL[1], pit, 0, fwd=1)
            z0 = float(env.w.state()[i, 2])
            top, hp0 = 0.0, float(env.hp[i] + env.armor[i])
            for t in range(160):
                s0 = env.w.state()[i]
                s = go(WALL[1], pit, 1 if s0[6] > 0.5 else 0, fwd=2, fire=fire)
                top = max(top, float(s[2]) - z0)
            out["climb_{}_{}".format("fire" if fire else "nofire", int(pit))] = dict(rise=round(top, 1), spent=round(hp0 - float(env.hp[i] + env.armor[i]), 1),
                                                                                    cells_left=float(env.ammo[i, E.PG]))
    print(json.dumps(dict(auto_hop=ah, **out)), flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "_run":
        run(int(sys.argv[2]))
        return
    res = []
    for ah in (0, 1):
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "_run", str(ah)], capture_output=True, text=True, creationflags=NOWIN, env=dict(os.environ))
        ln_ = [x_ for x_ in r_.stdout.splitlines() if x_.startswith("{")]
        res.append(json.loads(ln_[-1]) if ln_ else dict(auto_hop=ah, error=(r_.stdout + r_.stderr)[-1500:]))
        print(json.dumps(res[-1]), flush=True)
    if "--out" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--out") + 1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
