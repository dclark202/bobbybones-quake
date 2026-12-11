"""(3.0e, cards 2 and 8; CLAUDE.md rule 8) The damage pay: a lightning point he deals pays LG_DMG_PAY x a point's pay, and one he takes
costs what every other enemy point costs (owner 12-11: dealt only) (game/game_pay.py _step_damage_pay, env.lg_dmg_pay: the settings
file's LG_DMG_PAY, the trainer's lg_dmg_pay by the run's schedule), and a
point of his own splash costs DMG_TAKEN_W x a point's pay, as a point of the enemy's damage (it cost 1 before 3.0e); falls and hazards
still cost 1. Feeds the decision: does the pay pay what its names say (may 3.0e's schedule of lightning's damage pay, and card 8, start)?

    python -m tests.e30.test_pay_30e [--frames 2400]

Two games of the same seed and the same random actions (every seat owning every weapon with full ammunition each frame, firing at
his enemy, lightning on the even seats and rockets on the odd, so lightning, rockets and own splash all happen), one at lg_dmg_pay 1 and
one at 0.25: the game's state never reads the pay, so
the two games are the same frame for frame. On every frame of both, from the damage book (dealt, taken, by an enemy, his own splash,
lightning's dealt and taken) the damage pay's two terms as the rule says are computed and compared with the pay the game booked by term
(PAY_SPLIT: dmg_dealt, dmg_taken), to 1e-6 a seat-frame; the reward of the two games differs by exactly the lightning part
(dmg_reward x 0.75 x lightning dealt) and the taken term is the same in both; a frame with his own splash costs DMG_TAKEN_W x
dmg_reward a point of it. Also the list of every pay term proportional to damage points, read from the pay code (printed)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def lg_taken_now(env, b):
    """the lightning points each seat took this frame: the dealer's lightning points, booked to his enemy (a duel: one enemy each)"""
    import numpy as np
    out = np.zeros(env.n, np.float64)
    lgd = np.asarray(b["lg_dealt"], np.float64)
    en = env._others_arr()[:, 0]
    out[en] += lgd
    return out


def play(lg_pay, frames, seed=21):
    import numpy as np
    import duel_env_ffa as E
    env = E.new_game("campgrounds", 8, seed)
    env.lg_dmg_pay = float(lg_pay)
    env.observe()
    rng = np.random.default_rng(seed)
    rows = []
    real = env._step_damage_pay

    def wrapped(rec):
        real(rec)
        b = rec.damage_book
        rows.append(dict(dealt=np.array([sum(v for (i, j), v in b["by"].items() if i == s and j != s) for s in range(env.n)], np.float64),
                         taken=np.asarray(b["dmg_taken"], np.float64) + np.asarray(rec.fall_dmg, np.float64)[:env.n],
                         enemy=np.asarray(b["dmg_enemy"], np.float64), own=np.asarray(b["dmg_self"], np.float64),
                         lgd=np.asarray(b["lg_dealt"], np.float64),
                         lgt=lg_taken_now(env, b)))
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
    envA, A = play(1.0, o.frames)
    envB, B = play(0.25, o.frames)
    w, rew = float(envA.dmg_taken_w), float(envA.dmg_reward)
    C.check(bool(E.DMG_ENEMY_ONLY) and bool(E.PAY_SPLIT), "the pay's switches as the settings file has them: DMG_ENEMY_ONLY on, PAY_SPLIT on")
    tot = dict(lgd=0.0, lgt=0.0, own=0.0, enemy=0.0, frames_own=0)
    worst = [0.0, 0.0, 0.0]
    same = True
    for a, b in zip(A, B):
        same &= bool(np.array_equal(a["dealt"], b["dealt"]) and np.array_equal(a["taken"], b["taken"]) and np.array_equal(a["lgt"], b["lgt"]))
        for L, x in ((1.0, a), (0.25, b)):
            dd = rew * (x["dealt"] - (1 - L) * x["lgd"])
            dt = -rew * (x["taken"] - (1 - w) * (x["enemy"] + x["own"]))
            worst[0] = max(worst[0], float(np.abs(dd - x["dd"]).max()), float(np.abs(dt - x["dt"]).max()))
        diff = b["r"] - a["r"]
        want = rew * (-0.75 * a["lgd"])
        worst[1] = max(worst[1], float(np.abs(b["dt"] - a["dt"]).max()))
        worst[1] = max(worst[1], float(np.abs(diff - want).max()))
        tot["lgd"] += float(a["lgd"].sum())
        tot["lgt"] += float(a["lgt"].sum())
        tot["own"] += float(a["own"].sum())
        tot["enemy"] += float(a["enemy"].sum())
        if a["own"].sum() > 0:
            tot["frames_own"] += 1
            only_own = (a["own"] > 0) & (a["enemy"] == 0) & (a["taken"] == a["own"])
            if only_own.any():                               # (a seat whose frame's damage is his own splash alone)
                worst[2] = max(worst[2], float(np.abs(-a["dt"][only_own] - w * rew * a["own"][only_own]).max()))
    C.check(same, "the two games are the same frame for frame (the game never reads the pay)")
    C.check(tot["lgd"] > 0 and tot["lgt"] > 0 and tot["own"] > 0,
            "{} frames: lightning points dealt {:.0f}, taken {:.0f}; his own splash {:.0f} points on {} frames; the enemy's {:.0f}".format(
                o.frames, tot["lgd"], tot["lgt"], tot["own"], tot["frames_own"], tot["enemy"]))
    C.check(worst[0] < 1e-6, "the booked damage pay (dmg_dealt, dmg_taken) is the rule's at lg_dmg_pay 1 and 0.25 on every seat-frame "
            "(largest difference {:.3g})".format(worst[0]))
    C.check(worst[1] < 1e-5, "lg_dmg_pay 0.25 against 1: the reward differs by dmg_reward x 0.75 x lightning dealt and nothing else; the "
            "taken term the same: a lightning point taken costs as any enemy point (largest difference {:.3g})".format(worst[1]))
    C.check(worst[2] < 1e-6, "a point of his own splash costs DMG_TAKEN_W ({}) x dmg_reward, as a point of the enemy's damage (largest "
            "difference {:.3g})".format(w, worst[2]))
    print("the pay terms proportional to damage points (game/game_pay.py _step_damage_pay): dmg_dealt and dmg_taken (the frame's damage "
          "pay; through them the judge's combat part wb_cb and the item picker's fight part, teacher/fight22.py groups); HIGH_PAY's "
          "hit-height part ({}, off) and NEAR_PAY's near misses ({}, splash weapons only) are not scaled".format(E.HIGH_PAY, E.NEAR_PAY))
    C.finish()


if __name__ == "__main__":
    main()
