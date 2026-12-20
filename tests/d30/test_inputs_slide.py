"""(3.0d, CARD C1, C2) The seven slide inputs (game/inputs_slide.py), each against its definition on constructed states, and the whole
slide against the frame-to-frame turn of the line to the enemy on a recorded game. Feeds the decision: may the seven inputs go into
his input row (do they hold what their names say)?

    python -m tests.d30.test_inputs_slide [--recording <npz>] [--frames N] [--record <new npz>]

Constructed (his eye at the origin, his view along +x, the enemy 500 units ahead at eye height unless said):
- he strafes left at 320 u/s, the enemy still: input 2 = -0.458 (320/500 rad/s = 0.917 deg a frame, / 2), input 1 = 0, input 5 = +0.8;
- the enemy strafes left at 320 u/s, he still: input 1 = +0.458; both left at 320: inputs 1 + 2 = 0 (no slide);
- the up-down parts: the enemy falling at 270 u/s: input 3 = -0.387; he jumps at 270: input 4 = -0.387; his eye going down a
  crouch's 14 units in a frame (-560 u/s): input 4 = +0.802;
- his closing speed: forward at 320 toward the enemy: input 6 = +0.8; back: -0.8; the enemy off to his left the same by the line;
- the shortest line counted is 50 units; the clips at 3; the scene turned about the vertical changes nothing;
- the time until he lands: on the ground 0; 100 units up at rest 0.5 s; on the floor's height rising at 270: 0.675 s; 1,000 up: 1
  (capped); no floor: 1;
- the enemy not noticed: all seven 0.
Recorded (default: n_bloodrun_1219.npz, the carry's n_bloodrun of 12-06 (3.0c's start network, 3,000 frames; kept beside it) with the inputs recorded
again on 2026-12-19 by --record: its actions played in the game as it is now. The old one's inputs differ from today's by five things and no other, shown by
playing it in the trees before and after each (W-244): the Linux port (W-185: rounding, below 0.001 until frame 870), the point trace (W-105, 4f91e25), the old
target lock deleted (W-175, 71c4521: 141 frames), the dice of the match (W-189, afceb25), the corrected ways (W-234, 115f30b)): the group's function run on every frame's record
(the enemy group's values, captured by wrapping the game's _in_enemy, which runs unchanged); on frames where the enemy is noticed in
view on this frame and the next, at 100 units or more, neither teleported: the whole slide (inputs 1 + 2, unscaled) against the turn
of the line from his eye to the enemy's true place between the frames (times the cosine of its elevation: the turn across his view).
Reported: the agreement of the inputs' slide (the enemy's speed as he reads it, 100 ms old, at his seen place) and of the same sum
from the true speeds and places of the frame, which shows how much of the difference the reaction delay and the sight error make."""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def constructed():
    import numpy as np
    import inputs_slide as S

    def one(his_vel=(0, 0, 0), enemy=(500, 0, 0), enemy_vel=(0, 0, 0), eye_dz=0.0, yaw=0.0, ground=True, feet=0.0, noticed=True):
        return S.slide_inputs(np.array([[0, 0, 0.0]]), np.array([his_vel], float), np.array([eye_dz]), np.array([enemy], float) - [0, 0, S.EYE_UP],
                              np.array([enemy_vel], float), np.array([noticed]), np.array([yaw]), np.array([ground]), np.array([feet]))[0]

    k = math.degrees(320.0 / 500.0) * 0.025 / 2.0               # 0.4584
    x = one(his_vel=(0, 320, 0))
    C.check(abs(x[1] + k) < 1e-5 and abs(x[0]) < 1e-9 and abs(x[4] - 0.8) < 1e-6 and abs(x[5]) < 1e-6,
            "he strafes left at 320, the enemy 500 ahead and still: input 2 {:+.4f} (want {:+.4f}), input 1 {:+.4f}, input 5 {:+.3f}, input 6 {:+.3f}".format(x[1], -k, x[0], x[4], x[5]))
    x = one(enemy_vel=(0, 320, 0))
    C.check(abs(x[0] - k) < 1e-5 and abs(x[1]) < 1e-9, "the enemy strafes left at 320, he still: input 1 {:+.4f} (want {:+.4f})".format(x[0], k))
    x = one(his_vel=(0, 320, 0), enemy_vel=(0, 320, 0))
    C.check(abs(x[0] + x[1]) < 1e-6 and abs(x[0] - k) < 1e-5, "both strafe left at 320: inputs 1 + 2 = {:+.2e} (no slide), each {:+.4f} / {:+.4f}".format(x[0] + x[1], x[0], x[1]))
    k2 = math.degrees(270.0 / 500.0) * 0.025 / 2.0
    x = one(enemy_vel=(0, 0, -270))
    C.check(abs(x[2] + k2) < 1e-5 and abs(x[3]) < 1e-9, "the enemy falls at 270: input 3 {:+.4f} (want {:+.4f})".format(x[2], -k2))
    x = one(his_vel=(0, 0, 270), ground=False, feet=0.0)
    C.check(abs(x[3] + k2) < 1e-5 and abs(x[2]) < 1e-9, "he jumps at 270: input 4 {:+.4f} (want {:+.4f})".format(x[3], -k2))
    k3 = math.degrees(560.0 / 500.0) * 0.025 / 2.0
    x = one(eye_dz=-560.0)
    C.check(abs(x[3] - k3) < 1e-5 and abs(x[5]) < 1e-9, "his eye goes down a crouch in a frame (-560): input 4 {:+.4f} (want {:+.4f}); his closing speed stays 0".format(x[3], k3))
    x, xb = one(his_vel=(320, 0, 0)), one(his_vel=(-320, 0, 0))
    C.check(abs(x[5] - 0.8) < 1e-6 and abs(xb[5] + 0.8) < 1e-6 and abs(x[1]) < 1e-9, "closing: forward at 320 {:+.3f}, back {:+.3f}; no slide".format(x[5], xb[5]))
    x = one(his_vel=(0, 320, 0), enemy=(0, 500, 0))
    C.check(abs(x[5] - 0.8) < 1e-6 and abs(x[4]) < 1e-6, "the enemy 500 to his left, he moves left at 320: closing {:+.3f}, sideways {:+.3f} (by the line, not his view)".format(x[5], x[4]))
    x = one(enemy=(10, 0, 0), enemy_vel=(0, 20, 0))
    want = math.degrees(20.0 / 50.0) * 0.025 / 2.0
    C.check(abs(x[0] - want) < 1e-5, "the enemy 10 units away: the line counted as 50 units (input 1 {:+.4f}, want {:+.4f})".format(x[0], want))
    x = one(enemy=(60, 0, 0), enemy_vel=(0, 5000, 0), his_vel=(0, 0, 0))
    C.check(abs(x[0] - 3.0) < 1e-6, "a fast enemy close by: input 1 clipped at 3 ({:+.3f})".format(x[0]))
    x = one(his_vel=(5000, 0, 0))
    C.check(abs(x[5] - 3.0) < 1e-6, "his speed clipped at 3 ({:+.3f})".format(x[5]))
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        hv, en, ev = rng.normal(0, 300, 3), rng.normal(0, 600, 3), rng.normal(0, 300, 3)
        a = rng.uniform(-math.pi, math.pi)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        x0 = one(his_vel=hv, enemy=en, enemy_vel=ev, yaw=0.3, ground=True)
        x1 = one(his_vel=R @ hv, enemy=R @ en, enemy_vel=R @ ev, yaw=0.3 + a, ground=True)
        worst = max(worst, float(np.abs(x0 - x1).max()))
    C.check(worst < 1e-4, "the scene turned about the vertical (200 random scenes): the inputs do not change (worst {:.1e})".format(worst))
    t = [one(ground=True, feet=0.0)[6], one(ground=False, feet=100.0)[6], one(ground=False, feet=0.0, his_vel=(0, 0, 270))[6],
         one(ground=False, feet=1000.0)[6], one(ground=False, feet=float("nan"))[6]]
    C.check(abs(t[0]) < 1e-9 and abs(t[1] - 0.5) < 1e-6 and abs(t[2] - 0.675) < 1e-6 and t[3] == 1.0 and t[4] == 1.0,
            "time until he lands: on the ground {:.3f}, 100 up at rest {:.3f} (0.5), on the floor's height rising at 270 {:.3f} (0.675), 1,000 up {:.3f}, no floor {:.3f}".format(*t))
    x = one(his_vel=(0, 320, 0), enemy_vel=(0, 320, 0), ground=False, feet=100.0, noticed=False)
    C.check(not x.any(), "the enemy not noticed: all seven 0")
    C.check(len(S.GROUP.inputs) == 7 and len(set(S.NAMES)) == 7 and S.GROUP.function == "_in_slide",
            "the group 'slide' declares 7 inputs by name, its function _in_slide")


def recorded(path, frames):
    import numpy as np
    from tests.d30.drive import drive
    import inputs_slide as S
    rows = []
    cap = {}

    def before(t, env, act):
        if "w" in cap:
            return
        orig = env._in_enemy

        def wrapped(F):
            out = orig(F)
            x = S.GameSlidePart._in_slide(env, F)
            opp = np.asarray(F.enemy)
            cap["now"] = dict(x=x, eye=np.array(F.eye, np.float64), vis=np.array(F.visible, bool), opp=opp,
                              tpos=np.array(env.state[opp, :3], np.float64), tvel=np.array(env.state[opp, 3:6], np.float64),
                              vel=np.array(F.vel, np.float64), yaw=np.array(F.yaw, np.float64), duck=np.array(env.duck[:F.seats], bool))
            return out
        env._in_enemy = wrapped
        cap["w"] = True

    def after(t, env, act, obs):
        if "now" in cap:
            rows.append(cap.pop("now"))

    rep = drive(path, before, after, frames=frames)
    k = math.degrees(1.0) * 0.025
    inp, tru, obs_, unclipped, dly = [], [], [], [], []
    lag = 4                                                  # (VEL_DELAY_MS 100: four frames)
    for i_, (a, b) in enumerate(zip(rows[:-1], rows[1:])):
        ok = a["vis"] & b["vis"] & (a["duck"] == b["duck"])
        ta = a["tpos"] + [0, 0, S.EYE_UP] - a["eye"]
        tb = b["tpos"] + [0, 0, S.EYE_UP] - b["eye"]
        ok &= (np.linalg.norm(ta, axis=1) > 100) & (np.linalg.norm(b["eye"] - a["eye"], axis=1) < 40) & (np.linalg.norm(b["tpos"] - a["tpos"], axis=1) < 40)
        if not ok.any():
            continue
        ba, bb = np.arctan2(ta[:, 1], ta[:, 0]), np.arctan2(tb[:, 1], tb[:, 0])
        db = np.degrees((bb - ba + np.pi) % (2 * np.pi) - np.pi)
        el = np.arctan2(ta[:, 2], np.hypot(ta[:, 0], ta[:, 1]))
        obs_.append((db * np.cos(el))[ok])
        inp.append((a["x"][:, 0] + a["x"][:, 1])[ok] * S.SLIDE_SCALE)
        unclipped.append(((np.abs(a["x"][:, 0]) < S.SLIDE_CLIP) & (np.abs(a["x"][:, 1]) < S.SLIDE_CLIP))[ok])
        tp = S.slide_parts(b["eye"], b["vel"], b["tpos"], b["tvel"], b["yaw"])      # (the frame's true speeds: the move into frame b)
        tru.append((tp[:, 0] + tp[:, 1])[ok])
        old = rows[max(0, i_ - lag)]                         # (the same, the enemy's true speed 100 ms old: what the delay alone leaves)
        dp = S.slide_parts(a["eye"], a["vel"], a["tpos"], np.where((old["opp"] == a["opp"])[:, None], old["tvel"], a["tvel"]), a["yaw"])
        dly.append((dp[:, 0] + dp[:, 1])[ok])
    obs_, inp, tru, inp_raw_ok, dly = (np.concatenate(v) for v in (obs_, inp, tru, unclipped, dly))     # (the inputs: frames the clip did not touch)

    def agree(s, o):
        e = s - o
        return dict(n=int(len(o)), corr=float(np.corrcoef(s, o)[0, 1]), slope=float((s * o).sum() / (o * o).sum()),
                    median_abs_error=float(np.median(np.abs(e))), median_abs_turn=float(np.median(np.abs(o))),
                    p90_abs_error=float(np.percentile(np.abs(e), 90)))
    a_in = agree(inp[inp_raw_ok], obs_[inp_raw_ok])
    a_tr = agree(tru, obs_)
    a_dl = agree(dly, obs_)
    a_ind = agree(inp[inp_raw_ok], dly[inp_raw_ok])
    C.check(not rep["inputs_differ"], "{}: the game's inputs equal the recording's on every frame (the group's function changed none)".format(os.path.basename(path)))
    C.check(a_tr["corr"] > 0.95 and abs(a_tr["slope"] - 1) < 0.1,
            "the whole slide from the frame's true speeds against the line's turn across his view: {n} frames, correlation {corr:.3f}, "
            "slope {slope:.3f}, median error {median_abs_error:.4f} deg a frame (median turn {median_abs_turn:.3f}), 90th percentile {p90_abs_error:.4f}".format(**a_tr))
    C.check(a_in["corr"] > 0.5, "the inputs' whole slide (the enemy's speed as he reads it, 100 ms old, at his seen place) against the same turn: "
            "{n} frames, correlation {corr:.3f}, slope {slope:.3f}, median error {median_abs_error:.4f} deg a frame, 90th percentile {p90_abs_error:.4f}".format(**a_in))
    C.check(True, "for scale, the same sum from true places, his speed now and the enemy's true speed 100 ms old (the delay alone): "
            "correlation {corr:.3f}, slope {slope:.3f}, median error {median_abs_error:.4f}, 90th percentile {p90_abs_error:.4f}".format(**a_dl))
    C.check(a_ind["corr"] > 0.9, "the inputs' whole slide against that delayed sum (what is left is his sight error on the place and the "
            "line's start at frame t, not t+1): correlation {corr:.3f}, slope {slope:.3f}, median error {median_abs_error:.4f}, 90th percentile {p90_abs_error:.4f}".format(**a_ind))
    return a_in, a_tr


def record(path, out, frames):
    """the recording `path` with the inputs the game as it is gives for its actions, written to `out` (a new file)"""
    import numpy as np
    from tests.d30.drive import drive
    from tests.replay import play as P
    from teacher.train.inputs_30d import KEPT_30C
    if os.path.exists(out):
        raise SystemExit("{} exists: a recording is never written over".format(out))
    z = dict(np.load(path))
    obs = np.zeros_like(z["obs"])

    def after(t, env, act, o):
        obs[t][:, KEPT_30C] = P._row(o)
    drive(path, None, after, frames=frames)
    z["obs"] = obs
    np.savez_compressed(out, **z)
    print("recorded again: {}".format(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--record", default=None)
    a = ap.parse_args()
    main_ = C.setup()
    from tests.d30.replay_30c import use_30c                 # (the recording is 3.0c's game: every seat at 3.0c's values)
    use_30c(C.ROOT)
    rec = os.path.join(main_, "data", "carry", "rec")
    if a.record:
        return record(a.recording or os.path.join(rec, "n_bloodrun.npz"), a.record, a.frames)
    constructed()
    recorded(a.recording or os.path.join(rec, "n_bloodrun_1219.npz"), a.frames)
    C.finish()


if __name__ == "__main__":
    main()
