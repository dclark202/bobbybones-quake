"""2.3b's physics check (the card's "Physics"): the cases, open-loop key and view scripts (plugins/physlab.py PHYSLAB_CASES), placed from the maps'
walking maps and the course list. A script: [from frame, forward, right, up, turn degrees a second] segments; up 127 = the jump key down (pressed for
two frames each time: AUTO_HOP=0, a jump needs a press).
  flat      Blood Run, a spawn on flat floor: forward held, the jump pressed at frames 10, 45, 80 (each two frames)
  stairs    Blood Run, the foot of a flight of stairs found on the walking map (3 rises in a row of 4 to 24 units, each 8 to 64 units across, within 30 degrees of a line): forward held up them, the jump pressed at frames 8 and 40
  ledge     Blood Run, a floor point with a drop of 64 units or more 48 units ahead (rays down): forward held over it, the jump pressed at frame 6
  circle    Aerowalk, the course "lightning gun to red armor" (its start, facing the red armor): forward + right, turning left 120 deg/s for 16 frames,
            the jump pressed at frame 16, then forward + right turning left in the air (the circle jump's shape; success not required)
  bridge    Campgrounds, the course "bridge to rail" (its start, facing the railgun): forward held, the jump pressed at frame 4, forward + right in the air
Each with a start speed of 0 (from rest) and 320 along the view. The rocket jump onto a ledge is plugins/rjlab.py's own Blood Run "wall" place (below
the red armor's ledge), its cases wall_p70..p90 with the shot on the jump's frame and the forward key.
    QLBOT_ROOT=<checkout> python docs/runs/2.3/2.3b/physics/make_cases.py <out cases.json>"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))


def env_of(mp):
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env as D
    data = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps")
    return D, D.DuelEnv(os.path.join(data, mp + ".bsp"), n_matches=1, seed=1, nav=os.path.join(data, "nav_{}_sim.json".format(mp)))


def jumps(frames, keys=(127, 0), air=None):
    s = []
    for f in frames:
        s += [[f, keys[0], keys[1], 127, 0.0], [f + 2, keys[0], keys[1], 0, 0.0]]
    return [[0, keys[0], keys[1], 0, 0.0]] + s


def main():
    out = []
    import race_legs as RL_
    D, env = env_of("bloodrun")
    R = env.route
    live = np.nonzero(~R.dead)[0]
    P = R.nodes
    flat = (96.0, -40.0, 24.0), 225.0                        # (physlab's Blood Run spawn 5: flat floor)
    rng = np.random.default_rng(4)
    stairs = None
    for _ in range(3000):
        a_, b_ = (int(live[int(rng.integers(len(live)))]) for _ in range(2))
        if P[b_, 2] - P[a_, 2] < 64:
            continue
        pa_ = RL_.walk_path(R, a_, b_)
        if pa_ is None:
            continue
        Q = P[[p_ for p_, _ in pa_]]
        for i_ in range(len(Q) - 4):
            d_ = np.diff(Q[i_:i_ + 4], axis=0)
            hz_ = np.hypot(d_[:, 0], d_[:, 1])
            if np.all((d_[:, 2] >= 4) & (d_[:, 2] <= 24) & (hz_ <= 64) & (hz_ >= 8)):
                ang_ = np.degrees(np.arctan2(d_[:, 1], d_[:, 0]))
                if np.ptp(ang_) < 30:
                    back_ = Q[i_] - 48.0 * np.array([math.cos(math.radians(ang_[0])), math.sin(math.radians(ang_[0])), 0.0])
                    stairs = ([round(float(x_), 1) for x_ in Q[i_]], float(np.mean(ang_)))
                    break
        if stairs:
            break
    ledge = None
    for k_ in rng.permutation(live)[:4000]:
        p_ = P[int(k_)]
        for a_ in np.linspace(0, 360, 16, endpoint=False):
            dx_ = np.array([math.cos(math.radians(a_)), math.sin(math.radians(a_)), 0.0])
            q_ = (p_ + 48.0 * dx_).astype(np.float32)
            fr0_ = env.w.rays(p_[None].astype(np.float32), dx_[None].astype(np.float32), 64.0)[0, 0]
            fr_ = env.w.rays(q_[None], np.array([[0, 0, -1.0]], np.float32), 512.0)[0, 0]
            if fr0_ > 0.999 and fr_ * 512.0 > 24.0 + 64.0 and fr_ < 0.999:
                ledge = ([round(float(x_), 1) for x_ in p_], float(a_))
                break
        if ledge:
            break
    assert stairs and ledge, (stairs, ledge)
    legs = json.load(open(os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]
    named = {L_["name"]: L_ for mp_ in ("aerowalk", "campgrounds") for L_ in legs[mp_]["legs"] if L_.get("name")}
    aw, cg = named["aerowalk_lg_to_ra"], named["campgrounds_bridge_to_rail"]
    yaw_ = lambda L_: float(math.degrees(math.atan2(L_["d"][1] - L_["s"][1], L_["d"][0] - L_["s"][0])))   # noqa: E731
    for v_ in (0.0, 320.0):
        tag = "v{}".format(int(v_))
        out.append(dict(map="bloodrun", name="flat_jump_" + tag, place=list(flat[0]), base=flat[1], v=[v_, 0, 0], frames=120, keys=[127, 0, 0],
                        script=jumps((10, 45, 80))))
        out.append(dict(map="bloodrun", name="stairs_jump_" + tag, place=stairs[0], base=stairs[1], v=[v_, 0, 0], frames=90, keys=[127, 0, 0],
                        script=jumps((8, 40))))
        out.append(dict(map="bloodrun", name="ledge_jump_" + tag, place=ledge[0], base=ledge[1], v=[v_, 0, 0], frames=70, keys=[127, 0, 0],
                        script=jumps((6,))))
        out.append(dict(map="aerowalk", name="circle_jump_" + tag, place=[float(x_) for x_ in aw["s"]], base=yaw_(aw) + 30.0, v=[v_, 0, 0], frames=80,
                        keys=[127, 127, 0], script=[[0, 127, 127, 0, 120.0], [16, 127, 127, 127, 120.0], [18, 127, 127, 0, 60.0]]))
        out.append(dict(map="campgrounds", name="bridge_jump_" + tag, place=[float(x_) for x_ in cg["s"]], base=yaw_(cg), v=[v_, 0, 0], frames=80,
                        keys=[127, 0, 0], script=[[0, 127, 0, 0, 0.0], [4, 127, 0, 127, 0.0], [6, 127, 127, 0, -30.0]]))
    json.dump(dict(made="docs/runs/2.3/2.3b/physics/make_cases.py", stairs=stairs, ledge=ledge, cases=out), open(sys.argv[1], "w"), indent=1)
    print("cases {}: stairs at {} facing {:.0f}; ledge at {} facing {:.0f}".format(len(out), stairs[0], stairs[1], ledge[0], ledge[1]))


if __name__ == "__main__":
    main()
