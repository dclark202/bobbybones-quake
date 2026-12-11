"""(3.0e, cards 6, 7, 11, 12, 13, 14; CLAUDE.md rule 8) The eleven "weapon choice" inputs (game/inputs_weapon_choice.py) each against what its
name says, and the rocket inputs for an owned launcher (game/game_inputs_belief.py rocket_ready, inputs_groups.py _in_lead) by the
per-player ROCKET_INPUTS_OWNED. Feeds the decision: may the eleven go into list 30e and the rocket inputs be live off-hand (do they hold
what their names say, from his own senses and state)?

    python -m tests.e30.test_inputs_30e [--frames 600]

A game of 8 matches on Campgrounds, random actions, every seat owning every weapon at random; on every frame after the step, every
seat, each input against its definition worked out here from the game's own state:
  1. "the enemy within the lightning gun's reach": the seen place (enemy group's, F.known) while noticed in view, else the believed
     place (the belief's own: the group "what he knows of the enemy"'s place inputs), within 768 of his eyes; 0 with nothing believed;
  2, 3. the believed health and armor / 200 = the game's belief (es_h, es_a) of his enemy, as it stood his reaction time ago (the
     belief only: the truth differs from it on most frames, counted);
  4 to 6. "seconds until it could fire": in hand, his reload left (cool); else max(cool, the last shot's reload + 0.425); 1 (2 s)
     unowned or without a round; checked also by playing it: on frames where he switches to a weapon (its key drawn, the switch made),
     the seconds until it fires are what the input said the frame before, to the frame;
  7, 8. "a rail / a direct rocket would kill him": the game's armor rule on the believed stack (80, 100);
  9, 10. "his view's turn": his view's yaw and pitch change over the frame (the game's own yaw and pitch before and after, within the
     engine's angle step; respawns, teleporters, rounds' ends and the pitch's clip left out) / 30;
  11. the rocket inputs, live off-hand: a seat with ROCKET_INPUTS_OWNED on, the lightning gun in hand and a loaded rocket launcher owned,
     has its rocket aim's "backstop: on" 1 and the lead live at the rocket's speed (flight time = distance / 1,000 within his sight
     error); the same seat with it off (3.0d's) has both 0; a seat without a rocket has both 0;
  12. "nearest lightning gun: exists" (the owner's of 12-11) and the plasma gun's "exists": 1 in the real game on a map with them, 0 for
     a seat whose LG_PG_IN_GAME is off (the other seat's 1) and for both seats in a round without them."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    o = ap.parse_args()
    C.setup()
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    import inputs_declared as D
    import inputs_weapon_choice as WC
    env = E.new_game("campgrounds", 8, 31)
    real_wc = env._in_weapon_choice
    at_call = []

    def wc_spy(F):                                           # (the belief as it stands when the group reads it)
        en = env._slot(F.enemy)
        at_call.append(np.stack([env.es_h[np.arange(env.n), en], env.es_a[np.arange(env.n), en]], 1).astype(np.float32))
        return real_wc(F)
    env._in_weapon_choice = wc_spy
    g = env.observe()
    rng = np.random.default_rng(32)
    n = env.n
    seats = np.arange(n)
    bad = dict(reach=0, stack=0, ready=0, kill=0, turn=0, switch=0)
    seen = dict(reach1=0, believed=0, truth_off=0, switches=0, frames=0)
    hist = []
    prev = None
    for t in range(o.frames):
        env.has[:] = env.has | (rng.random((n, E.NW)) < 0.02)
        env.ammo[:] = np.where(env.has & (rng.random((n, E.NW)) < 0.02), E.AMMO_MAX, env.ammo)
        a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
        a[:, 6] = np.where(rng.random(n) < 0.1, rng.integers(1, 4, n), 0)       # (the three big weapons' keys)
        yaw0, pitch0, life0, pos0 = env.yaw.copy(), env.pitch.copy(), env.life_t.copy(), env.state[:, :3].copy()
        w0 = env.weapon.copy()
        g, r, d, info = env.step(a)
        x = g["weapon choice"]
        hist = at_call
        seen["frames"] += 1
        # 2, 3: the belief as old as his reaction time (the game's delay line, _evd: the last K frames' values, the oldest standing for
        # the frames before it; each seat's row his own delay's)
        K = int(env._delay_history_frames)
        win = hist[-K:]
        win = [win[0]] * (K - len(win)) + win
        rows_ = np.asarray(env._sight_delay_rows, np.int64)
        alone = env.kind[seats // 2] == E.MOVE
        stack = np.stack([win[int(rows_[s])][s] for s in seats], 0).astype(np.float32)
        stack[alone] = 0.0
        bad["stack"] += int((np.abs(x[:, 1] - stack[:, 0] / 200.0) > 1e-6).sum() + (np.abs(x[:, 2] - stack[:, 1] / 200.0) > 1e-6).sum())
        truth = np.stack([env.hp[env._others_arr()[:, 0]], env.armor[env._others_arr()[:, 0]]], 1)
        seen["truth_off"] += int((np.abs(stack - truth).sum(1) > 1).sum())
        # 7, 8
        for col, dmg in ((6, 80.0), (7, 100.0)):
            want = WC.would_kill(stack[:, 0].astype(np.float64), stack[:, 1].astype(np.float64), dmg, float(E.ARMOR_ABSORB)) & ~alone
            bad["kill"] += int((x[:, col] != want).sum())
        # 4 to 6
        for j, w in enumerate((E.RL, E.RG, E.LG)):
            usable = env.has[:, w] & (env.ammo[:, w] >= 1)
            s_ = np.where(env.weapon == w, env.cool, np.maximum(env.cool, env.fire_cd + float(E.SWITCH)))
            want = np.where(usable, np.minimum(s_ / 2.0, 1.0), 1.0)
            bad["ready"] += int((np.abs(x[:, 3 + j] - want) > 1e-6).sum())
        # 9, 10: the view's turn (the engine keeps the view in its own steps of 360 / 65,536 degrees: within 0.012 degrees; a respawn
        # and a teleporter set a new view, a pitch at the clip stops: those seat-frames left out)
        dyaw = (env.yaw - yaw0 + 180.0) % 360.0 - 180.0
        dpitch = env.pitch - pitch0
        kept = ((env.life_t >= life0) & (np.abs(env.pitch) < 88.99) & (np.abs(pitch0) < 88.99)
                & (np.linalg.norm(env.state[:, :3] - pos0, axis=1) < 200.0)      # (a teleporter sets the view too)
                & ~np.asarray(d, bool))                      # (and a round's end: the next round's spawn)
        off_ = (np.abs(x[:, 8] * 30.0 - dyaw) > 0.012) | (np.abs(x[:, 9] * 30.0 - dpitch) > 0.012)
        bad["turn"] += int((off_ & kept).sum())
        for s_ in np.nonzero(off_ & kept)[0][:2]:
            seen.setdefault("turn_off", []).append((round(float(x[s_, 8] * 30), 3), round(float(dyaw[s_]), 3), round(float(x[s_, 9] * 30), 3),
                                                    round(float(dpitch[s_]), 3), round(float(pitch0[s_]), 2), float(env.seen_t[s_])))
        seen["turn_kept"] = seen.get("turn_kept", 0) + int(kept.sum())
        seen["turned"] = seen.get("turned", 0) + int((kept & (np.abs(dyaw) > 0.5)).sum())
        # 1: the reach (exactly on a frame below)
        seen["reach1"] += int(x[:, 0].sum())
        # 4-6 by play: a switch made to a big weapon; the frames until it fires against the input the frame before
        if prev is not None:
            sw = (env.weapon != w0) & np.isin(env.weapon, [E.RL, E.RG, E.LG]) & (a[:, 6] - 1 == env.weapon)   # (his switch, not the
            #                                                                                            game's own of an empty gun)
            for s in np.nonzero(sw)[0]:
                j = [E.RL, E.RG, E.LG].index(int(env.weapon[s]))
                said = prev[s, 3 + j] * 2.0
                if said < 1.999:                              # (not capped)
                    seen["switches"] += 1
                    if abs(float(env.cool[s]) + 0.025 - said) > 0.026:
                        bad["switch"] += 1
                        seen.setdefault("switch_off", []).append((round(float(env.cool[s]) + 0.025, 4), round(float(said), 4)))
        prev = x.copy()
    C.check(bad["stack"] == 0, "the believed health and armor: the game's belief of his enemy as old as his reaction time, every seat-frame "
            "({} wrong; the truth differs from the belief by more than a point on {} of {} seat-frames: the inputs are the belief)".format(
                bad["stack"], seen["truth_off"], o.frames * n))
    C.check(bad["kill"] == 0, "a rail / a direct rocket would kill him: the armor rule on the believed stack ({} wrong)".format(bad["kill"]))
    C.check(bad["ready"] == 0, "seconds until the rocket launcher, the railgun, the lightning gun could fire: in hand the reload, else the "
            "switch's, 1 unusable ({} wrong)".format(bad["ready"]))
    C.check(bad["switch"] == 0 and seen["switches"] > 0, "played: {} switches to a big weapon, the seconds until it could fire as the input "
            "said the frame before, within a frame ({} off: {})".format(seen["switches"], bad["switch"], seen.get("switch_off", [])[:6]))
    C.check(bad["turn"] == 0, "his view's turn: the view's yaw and pitch change over the frame / 30, within the engine's step ({} wrong of {} "
            "seat-frames, {} of them turning more than half a degree; {})".format(bad["turn"], seen["turn_kept"], seen["turned"],
                                                                     seen.get("turn_off", [])[:6]))
    C.check(seen["reach1"] > 0, "the reach was 1 on {} seat-frames".format(seen["reach1"]))
    # 1 exactly, on one frame by hand
    real = env._in_weapon_choice
    cap = {}

    def spy(F):
        cap["F"] = F
        return real(F)
    env._in_weapon_choice = spy
    g = env.observe()
    F_ = cap["F"]
    x = g["weapon choice"]
    vis = np.asarray(F_.visible, bool)
    place = np.where(vis[:, None], F_.known, F_.belief["bel"])
    ok = (vis | np.asarray(F_.belief["bel_ok"], bool)) & (env.kind[seats // 2] != E.MOVE)
    want = ok & (np.linalg.norm(place.astype(np.float64) - F_.eye.astype(np.float64), axis=1) <= 768.0)
    C.check(bool((x[:, 0] == want).all()), "the enemy within 768 of his eyes, by the place he sees him at or believes him at; 0 believing nothing "
            "({} of {} seats 1)".format(int(want.sum()), n))
    # 11: the rocket inputs off-hand
    a = np.zeros((n, len(E.ACTION_DIMS)), np.int64)
    a[:, :3] = 1
    a[:, 3], a[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
    for _ in range(400):                                     # (a seat with his enemy noticed in view: the lead is shown then)
        if np.asarray(env.visible, bool).any():
            break
        env.step(np.stack([rng.integers(0, dd, n) for dd in E.ACTION_DIMS], 1))
    s0 = int(np.argmax(np.asarray(env.visible, bool)))
    env.has[s0] = True
    env.ammo[s0] = E.AMMO_MAX
    env.weapon[s0] = E.LG
    ra = D.col("rocket aim", "backstop: on")
    lead_t = D.col("lead", "the shot's flight time")
    res = {}
    for on in (True, False):
        env.set_seat_values(np.array([s0]), dict(ROCKET_INPUTS_OWNED=on))
        g = env.observe()
        res[on] = (float(g["rocket aim"][s0, ra]), float(g["lead"][s0, lead_t]), bool(np.asarray(env.visible, bool)[s0]))
    env.set_seat_values(np.array([s0]), dict(ROCKET_INPUTS_OWNED=True))
    env.ammo[s0, E.RL] = 0.0
    g = env.observe()
    none_ = (float(g["rocket aim"][s0, ra]), float(g["lead"][s0, lead_t]))
    C.check(res[True][0] == 1.0 and res[False][0] == 0.0 and none_[0] == 0.0,
            "the rocket aim with the lightning gun in hand and a loaded rocket launcher owned: 'backstop: on' {} with ROCKET_INPUTS_OWNED on, "
            "{} off (3.0d's), {} with no rocket".format(res[True][0], res[False][0], none_[0]))
    C.check(res[True][1] > 0 and res[True][2] and res[False][1] == 0.0 and none_[1] == 0.0,
            "the lead with the lightning gun in hand: live with it on ({}, the enemy in view: {}), 0 off ({}), 0 with no rocket ({})".format(
                res[True][1], res[True][2], res[False][1], none_[1]))
    # 12: "nearest lightning gun: exists", and the plasma gun's "exists", by the seat's own LG_PG_IN_GAME and the round's draw
    ex_lg = [x.name for x in D.BY_NAME["weapon choice"].inputs].index("nearest lightning gun: exists")
    ex_pg = D.col("items", "nearest plasma gun: exists")
    s1 = s0 ^ 1
    env.set_seat_values(np.array([s0]), dict(LG_PG_IN_GAME=False))
    g = env.observe()
    seat_off = (g["weapon choice"][s0, ex_lg], g["items"][s0, ex_pg], g["weapon choice"][s1, ex_lg], g["items"][s1, ex_pg])
    env.set_seat_values(np.array([s0]), dict(LG_PG_IN_GAME=True))
    env.lgpg_round[s0 // 2] = True
    g = env.observe()
    round_off = (g["weapon choice"][s0, ex_lg], g["items"][s0, ex_pg], g["weapon choice"][s1, ex_lg], g["items"][s1, ex_pg])
    env.lgpg_round[s0 // 2] = False
    g = env.observe()
    on_ = (g["weapon choice"][s0, ex_lg], g["items"][s0, ex_pg])
    C.check(seat_off == (0.0, 0.0, 1.0, 1.0) and round_off == (0.0, 0.0, 0.0, 0.0) and on_ == (1.0, 1.0),
            "'nearest lightning gun: exists' and the plasma gun's 'exists' (Campgrounds has both): his seat off {}, the other seat on; a round "
            "without the two {} (both seats); the real game {}".format(seat_off, round_off, on_))
    C.finish()


if __name__ == "__main__":
    main()
