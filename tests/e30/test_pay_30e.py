"""(3.0e, card 8; CLAUDE.md rule 8) The damage pay: a point he deals pays a point's pay; a point of his own splash costs DMG_TAKEN_W x a
point's pay, as a point of the enemy's damage (it cost 1 before 3.0e); falls and hazards still cost 1 (game/game_pay.py
_step_damage_pay). (3.0f S0: card 2's lightning damage pay, LG_DMG_PAY, deleted; its part of this test with it.) Feeds the decision: does
the pay pay what its names say?

    python -m tests.e30.test_pay_30e [--frames 2400]

One game (every seat owning every weapon with full ammunition each frame, firing at his enemy, lightning on the even seats and rockets on
the odd, so lightning, rockets and own splash all happen). On every frame, from the damage book (dealt, taken, by an enemy, his own
splash) the damage pay's two terms as the rule says are computed and compared with the pay the game booked by term (PAY_SPLIT: dmg_dealt,
dmg_taken), to 1e-6 a seat-frame; a frame with his own splash alone costs DMG_TAKEN_W x dmg_reward a point of it. Also the list of every
pay term proportional to damage points, read from the pay code (printed)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def play(frames, seed=21):
    import numpy as np
    import duel_env_ffa as E
    env = E.new_game("campgrounds", 8, seed)
    env.observe()
    rng = np.random.default_rng(seed)
    rows = []
    real = env._step_damage_pay

    def wrapped(rec):
        real(rec)
        b = rec.damage_book
        rows.append(dict(dealt=np.array([sum(v for (i, j), v in b["by"].items() if i == s and j != s) for s in range(env.n)], np.float64),
                         taken=np.asarray(b["dmg_taken"], np.float64) + np.asarray(rec.fall_dmg, np.float64)[:env.n],
                         enemy=np.asarray(b["dmg_enemy"], np.float64), own=np.asarray(b["dmg_self"], np.float64)))
    env._step_damage_pay = wrapped
    out = []
    up = np.array([0, 0, E.VIEW_H], np.float32)
    for t in range(frames):
        env.has[:] = True
        env.ammo[:] = E.AMMO_MAX
        if t % 120 == 0:                                     # (each odd seat put 150 to 450 units from its enemy, in clear line)
            st = env.w.state()
            for m in range(env.M):
                p0 = st[2 * m, :3]
                dd = np.linalg.norm(env.spots - p0, axis=1)
                for k in rng.permutation(np.nonzero((dd > 150) & (dd < 450))[0])[:20]:
                    if env.w.trace(env.spots[k] + up, p0 + up, mask=env.sight)["fraction"] >= 0.999:
                        env.w.reset(2 * m + 1, tuple(float(x) for x in env.spots[k] + np.array([0, 0, 1.0])), (0, 0, 0), 0.0)
                        break
            env.state = env.w.state()
        st = env.state                                       # (both face their enemy: lightning on the even seats, rockets on the odd)
        en = env._others_arr()[:, 0]
        dv = st[en, :3] - st[:, :3]
        env.yaw[:] = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])).astype(np.float32)
        env.pitch[:] = np.degrees(-np.arctan2(dv[:, 2], np.hypot(dv[:, 0], dv[:, 1]))).astype(np.float32)
        env.weapon[:] = np.where(np.arange(env.n) % 2 == 0, E.LG, E.RL)
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
        a[:, 3], a[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
        a[:, 5] = 1
        a[:, 6] = 0
        g, r, d, info = env.step(a)
        terms = list(E.PAY_TERMS)
        pt = np.asarray(info["pay_terms"], np.float64)
        out.append(dict(r=np.asarray(r, np.float64), dd=pt[:, terms.index("dmg_dealt")], dt=pt[:, terms.index("dmg_taken")], **rows[-1]))
    return env, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2400)
    o = ap.parse_args()
    C.setup()
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    envA, A = play(o.frames)
    w, rew = float(envA.dmg_taken_w), float(envA.dmg_reward)
    C.check(bool(E.DMG_ENEMY_ONLY) and bool(E.PAY_SPLIT), "the pay's switches as the settings file has them: DMG_ENEMY_ONLY on, PAY_SPLIT on")
    tot = dict(dealt=0.0, own=0.0, enemy=0.0, frames_own=0)
    worst = [0.0, 0.0]
    for x in A:
        dd = rew * x["dealt"]
        dt = -rew * (x["taken"] - (1 - w) * (x["enemy"] + x["own"]))
        worst[0] = max(worst[0], float(np.abs(dd - x["dd"]).max()), float(np.abs(dt - x["dt"]).max()))
        tot["dealt"] += float(x["dealt"].sum())
        tot["own"] += float(x["own"].sum())
        tot["enemy"] += float(x["enemy"].sum())
        if x["own"].sum() > 0:
            tot["frames_own"] += 1
            only_own = (x["own"] > 0) & (x["enemy"] == 0) & (x["taken"] == x["own"])
            if only_own.any():                               # (a seat whose frame's damage is his own splash alone)
                worst[1] = max(worst[1], float(np.abs(-x["dt"][only_own] - w * rew * x["own"][only_own]).max()))
    C.check(tot["dealt"] > 0 and tot["own"] > 0,
            "{} frames: points dealt {:.0f}; his own splash {:.0f} points on {} frames; the enemy's {:.0f}".format(
                o.frames, tot["dealt"], tot["own"], tot["frames_own"], tot["enemy"]))
    C.check(worst[0] < 1e-6, "the booked damage pay (dmg_dealt, dmg_taken) is the rule's on every seat-frame (largest difference "
            "{:.3g})".format(worst[0]))
    C.check(worst[1] < 1e-6, "a point of his own splash costs DMG_TAKEN_W ({}) x dmg_reward, as a point of the enemy's damage (largest "
            "difference {:.3g})".format(w, worst[1]))
    print("the pay terms proportional to damage points (game/game_pay.py _step_damage_pay): dmg_dealt and dmg_taken (the frame's damage "
          "pay; through them the judge's combat part wb_cb and the item picker's fight part, teacher/fight22.py groups); HIGH_PAY's "
          "hit-height part ({}, off) and NEAR_PAY's near misses ({}, splash weapons only) are not scaled".format(E.HIGH_PAY, E.NEAR_PAY))
    C.finish()


if __name__ == "__main__":
    main()
