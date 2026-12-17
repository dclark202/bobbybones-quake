"""(3.0d stage 2b, edit 0b; CLAUDE.md rules 8 and 10) The hand's and the keys' per-player settings, a value a seat
(game/game_seats.py): for each name, two seats of one game with different values each play their own. Feeds the decision: may each
network play under its own saved settings in every seat (the control, the league), as rule 10 asks?

    python -m tests.d30.test_seat_settings

One game (Aerowalk, one two-seat match, built as training builds it; tests/names/game.py), seat 0 and seat 1 each given its own value
by set_seat_values (a save's whole block: set_seat_block, checked last). Each check prints its numbers."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

C.setup()
import numpy as np  # noqa: E402

from tests.names import game as T  # noqa: E402


def turn_index(G, deg):
    return int(np.argmin(np.abs(G.TURN - deg)))


def fresh_spots(env):
    a, b = T.open_pair(env, 600, 1400)
    T.place(env, 0, a, yaw=0.0)
    T.place(env, 1, b, yaw=180.0)
    env.hp[:] = 100.0


def main():
    G = T.E()
    env = T.build("aerowalk", 1, 3)
    T.alive(env)
    file_block = {k: np.asarray(env.seat(k)[0]).tolist() for k in env.seat_settings}   # (ex_3.0_2: DMG_W and UNOWNED_IN_PAY a row a seat)

    # the file's values in every seat: every name is a value a seat, equal to the settings file's
    C.check(all(np.all(env.seat(k) == env.seat(k)[0]) for k in env.seat_settings) and env.seat("FIRE_HOLD")[0] == G.S.FIRE_HOLD
            and env.seat("PAD_DEG")[0] == G.S.PAD_DEG, "every seat at the file's values: {}".format(file_block))

    # FIRE_HOLD: seat 0 4 frames, seat 1 1 frame; both ask for the fire button to change on every frame
    env.set_seat_values([0], {"FIRE_HOLD": 4})
    env.set_seat_values([1], {"FIRE_HOLD": 1})
    act = T.null(env)
    changes = [[], []]
    last = env.fire_last.copy()
    for t in range(40):
        act[:, 5] = ~env.fire_last                         # (asks for the button's other state on every frame)
        T.step(env, act=act)
        for i in (0, 1):
            if env.fire_last[i] != last[i]:
                changes[i].append(t)
        last = env.fire_last.copy()
    gaps = [sorted(set(np.diff(c).tolist())) for c in changes]
    C.check(gaps[0] == [4] and gaps[1] == [1], "FIRE_HOLD 4 against 1: the fire button's changes come every {} and every {} "
            "frames ({} and {} changes in 40 frames)".format(gaps[0], gaps[1], len(changes[0]), len(changes[1])))
    o = T.step(env, act=act)[0]
    C.check(True, "  the input 'fire finger free' reads each seat's own hold: seat 0 {:.0f}, seat 1 {:.0f}".format(
        T.v(o, "own hands", "fire finger free", 0), T.v(o, "own hands", "fire finger free", 1)))

    # PAD_DEG: 600 against 240; both turn right at 10 degrees a frame with the mouse never lifted by hand: the hand runs to the pad's edge
    env.set_seat_values([0], {"PAD_DEG": 600.0})
    env.set_seat_values([1], {"PAD_DEG": 240.0})
    T.still(env)
    act = T.null(env)
    act[:, 3] = turn_index(G, 10.0)
    most = np.zeros(2)
    for t in range(120):
        T.step(env, act=act, hold_still=False)
        most = np.maximum(most, np.abs(env.pad[:2]))
    C.check(abs(most[0] - 300.0) < 1e-3 and abs(most[1] - 120.0) < 1e-3, "PAD_DEG 600 against 240: the hand's farthest place on the "
            "pad {:.2f} and {:.2f} degrees (half the width each)".format(most[0], most[1]))
    o = T.step(env, act=act, hold_still=False)[0]
    want = [float(env.pad[i]) / (s / 2.0) for i, s in ((0, 600.0), (1, 240.0))]
    got = [T.v(o, "own hands", "hand on the mouse pad", i) for i in (0, 1)]
    C.check(np.allclose(got, want, atol=1e-6), "  the input 'hand on the mouse pad' by each seat's own width: {} (want {})".format(
        np.round(got, 4).tolist(), np.round(want, 4).tolist()))

    # KEY_EVERY: 1 against 4 (KEY_SETS off for the seat read every 4 frames: it needs KEY_EVERY 1)
    env.set_seat_values([0], {"KEY_EVERY": 1, "KEY_SETS": True})
    env.set_seat_values([1], {"KEY_EVERY": 4, "KEY_SETS": False})
    T.still(env)
    act = T.null(env)
    reads = np.zeros(2, np.int64)
    for t in range(40):
        T.step(env, act=act)
        reads += env.key_dec[:2]
    C.check(reads[0] == 40 and reads[1] == 10, "KEY_EVERY 1 against 4: the left hand read on {} and {} of 40 frames".format(*reads))
    try:
        env.set_seat_values([1], {"KEY_EVERY": 4, "KEY_SETS": True})
        refused = False
    except ValueError:
        refused = True
    C.check(refused, "  KEY_SETS on with KEY_EVERY 4 is refused for a seat")
    import keys_will_play as K
    try:
        K.keys_will_play(env, T.null(env), np.array([True, True]))
        refused = False
    except ValueError:
        refused = True
    C.check(refused, "  the keys that will play refuse a seat of his whose KEY_EVERY is 4")
    ans = K.keys_will_play(env, T.null(env), np.array([True, False]))
    C.check(ans.shape == (2, 4), "  ... and answer when asked only for the seat whose KEY_EVERY is 1")
    env.set_seat_values([0, 1], {"KEY_EVERY": 1, "KEY_SETS": True})

    # KEY_BURST and KEY_RATE: seat 0 64 actions refilled 64 a second, seat 1 6 actions refilled 8 a second; both strafe left and right
    # on every frame: each budget runs down, then refills at its own rate and is capped at its own burst
    env.set_seat_values([0], {"KEY_BURST": 64.0, "KEY_RATE": 64.0})
    env.set_seat_values([1], {"KEY_BURST": 6.0, "KEY_RATE": 8.0})
    tok0 = env.key_tok[:2].copy()
    act = T.null(env)
    made = np.zeros(2, np.int64)
    for t in range(40):
        act[:, 1] = 0 if t % 2 == 0 else 2
        before = env.key_last[:2, 1].copy()
        T.step(env, act=act)
        made += env.key_last[:2, 1] != before
    act = T.null(env)
    act[:, 1] = env.key_last[:, 1]
    T.step(env, act=act)
    a0 = env.key_tok[:2].copy()
    T.step(env, act=act)
    a1 = env.key_tok[:2].copy()
    rise = a1 - a0
    for _ in range(80):
        T.step(env, act=act)
    C.check(tok0[0] == 64.0 and tok0[1] == 6.0 and abs(rise[0] - min(1.6, 64.0 - a0[0])) < 1e-5 and abs(rise[1] - 0.2) < 1e-5
            and env.key_tok[0] == 64.0 and env.key_tok[1] == 6.0,
            "KEY_BURST 64 against 6, KEY_RATE 64 against 8: budgets start at {} , strafe changes made in 40 frames {} , a frame's "
            "refill {} , full again at {}".format(tok0.tolist(), made.tolist(), np.round(rise, 4).tolist(), env.key_tok[:2].tolist()))
    env.set_seat_values([0, 1], {"KEY_BURST": file_block["KEY_BURST"], "KEY_RATE": file_block["KEY_RATE"]})

    # KEY_SETS: on against off; forward pressed and released on alternate frames (the middle finger is locked on most frames): the
    # seat with it on gets the whole mask on locked frames, the seat with it off his drawn value alone on every frame
    env.set_seat_values([0], {"KEY_SETS": True})
    env.set_seat_values([1], {"KEY_SETS": False})
    act = T.null(env)
    full0, single1, frames = 0, 0, 0
    for t in range(40):
        act[:, 0] = 2 if t % 2 == 0 else 1
        T.step(env, act=act)
        ks = env.key_set[:2, 0]
        full0 += int(ks[0] == 7)
        single1 += int(ks[1] == (1 << int(act[1, 0])))
        frames += 1
    C.check(full0 > 0 and single1 == frames, "KEY_SETS on against off: forward/back's mask whole (no choice) on {} of {} frames for "
            "the seat with it on; the drawn value alone on {} of {} for the seat with it off".format(full0, frames, single1, frames))
    env.set_seat_values([0, 1], {"KEY_SETS": True})

    # HB_CODIR: 1 against 0; the view turning one way and the command the other: the hand's bandwidth widened by the view's speed
    # only for the seat with 0
    env.set_seat_values([0], {"HB_CODIR": 1.0})
    env.set_seat_values([1], {"HB_CODIR": 0.0})
    env.hb[:2] = np.array([[6.0, 0.0], [6.0, 0.0]], np.float32)
    env.mv[:2] = np.array([[-6.0, 0.0], [-6.0, 0.0]])
    hb = env._hand_band(np.ones(env.n, bool))[:2, 0].astype(np.float64)
    want = []
    for codir in (1.0, 0.0):
        fc = G.HB_FC + G.HB_BETA * (1.0 - codir) * 6.0
        k = 1.0 - math.exp(-2.0 * math.pi * fc * G.DT)
        want.append(6.0 + k * (-12.0))
    C.check(np.allclose(hb, want, atol=1e-4), "HB_CODIR 1 against 0: the view's speed a frame on {} (want {})".format(
        np.round(hb, 4).tolist(), np.round(want, 4).tolist()))
    env.set_seat_values([0, 1], {"HB_CODIR": file_block["HB_CODIR"]})
    T.still(env)

    # MOTOR_BASE: 0.015 against 0 (MOTOR_NOISE 0 for both), the hand at rest: only the seat with a base drifts
    fresh_spots(env)
    env.set_seat_values([0], {"MOTOR_BASE": 0.015, "MOTOR_NOISE": 0.0})
    env.set_seat_values([1], {"MOTOR_BASE": 0.0, "MOTOR_NOISE": 0.0})
    drift = np.zeros(2)
    for t in range(40):
        y0, p0 = env.yaw[:2].astype(np.float64).copy(), env.pitch[:2].astype(np.float64).copy()
        T.step(env)
        drift += np.abs(((env.yaw[:2] - y0 + 180.0) % 360.0) - 180.0) + np.abs(env.pitch[:2] - p0)
    C.check(drift[0] > 0.1 and drift[1] == 0.0, "MOTOR_BASE 0.015 against 0, the hand at rest for 40 frames: the view drifted "
            "{:.4f} and {:.4f} degrees in all".format(*drift))

    # MOTOR_NOISE: 0.05 against 0 (MOTOR_BASE 0 for both), both turning at 5 degrees a frame: the seat without noise turns by its
    # hand's movement exactly; the other does not
    env.set_seat_values([0], {"MOTOR_BASE": 0.0, "MOTOR_NOISE": 0.05})
    env.set_seat_values([1], {"MOTOR_BASE": 0.0, "MOTOR_NOISE": 0.0})
    T.still(env)
    act = T.null(env)
    act[:, 3] = turn_index(G, 5.0)
    off, worst = np.zeros(2), np.zeros(2)
    for t in range(40):
        env.pad[:2] = 0.0
        y0 = env.yaw[:2].astype(np.float64).copy()
        T.step(env, act=act, hold_still=False)
        d = ((env.yaw[:2].astype(np.float64) - y0 + 180.0) % 360.0) - 180.0
        off += np.abs(d - env.hb[:2, 0].astype(np.float64))
        worst = np.maximum(worst, np.abs(d - env.hb[:2, 0].astype(np.float64)))
    q = 360.0 / 65536                                       # (the engine keeps the view's angle in steps of 360 / 65,536 degrees)
    C.check(off[0] > 0.5 and worst[1] <= q, "MOTOR_NOISE 0.05 against 0, turning: the view's turn off the hand's movement by {:.4f} "
            "and {:.4f} degrees over 40 frames (worst frame {:.4f} and {:.4f}; the engine's angle step {:.4f})".format(
                off[0], off[1], worst[0], worst[1], q))
    env.set_seat_values([0, 1], {"MOTOR_BASE": file_block["MOTOR_BASE"], "MOTOR_NOISE": file_block["MOTOR_NOISE"]})

    # a whole save's block, nested by part, laid over one seat: its per-seat names land there, the other seat keeps the file's; the
    # names the game takes for every seat alike are handed back
    blk = {"eyes": {"PERCEPT_SIGMA": 0.5, "REACT_MS": 150.0}, "hand": {"PAD_DEG": 240.0, "HB_FC": 4.0}, "keys": {"FIRE_HOLD": 7,
                                                                                                                 "JUMP_EVERY": 1.0}}
    rest = env.set_seat_block([1], blk)
    C.check(env.seat("PAD_DEG")[1] == 240.0 and env.seat("PAD_DEG")[0] == file_block["PAD_DEG"] and env.seat("FIRE_HOLD")[1] == 7
            and float(env._sa("PERCEPT_SIGMA")[1]) == 0.5 and float(env._sa("PERCEPT_SIGMA")[0]) == float(env.percept_sigma)
            and sorted(rest) == ["HB_FC", "JUMP_EVERY", "REACT_MS"],
            "a save's block on seat 1: PAD_DEG {}, FIRE_HOLD {}, PERCEPT_SIGMA {}; not per seat (handed back): {}".format(
                env.seat("PAD_DEG").tolist(), env.seat("FIRE_HOLD").tolist(), np.asarray(env._sa("PERCEPT_SIGMA")).tolist(), sorted(rest)))
    # a save made before 3.0d (its block lacks 3.0d's names): its seat plays 3.0c's value of each (game/settings_30c.py), the other
    # seat the file's; a 3.0d block's own values land as given
    from settings_30c import BEFORE_30D
    env.set_seat_values([0], {k: getattr(G.S, k) for k in BEFORE_30D})      # (a block names them all: as the file has them)
    env.set_seat_block([1], {"hand": {"PAD_DEG": 600.0}})
    got1 = {k: env.seat(k)[1].item() for k in BEFORE_30D}
    got0 = {k: env.seat(k)[0].item() for k in BEFORE_30D}
    C.check(got1 == BEFORE_30D and got0 == {k: getattr(G.S, k) for k in BEFORE_30D}
            and got0 != got1, "a block without 3.0d's names: seat 1 at 3.0c's {}; seat 0 at the file's {}".format(got1, got0))
    env.set_seat_values([1], {"AIM_DICE_MEMORY_MS": 127.0, "HOLD_TARGETS": False, "ENEMY_WAY": True})
    C.check(env.seat("AIM_DICE_MEMORY_MS")[1] == 127.0 and not env.seat("HOLD_TARGETS")[1] and env.seat("ENEMY_WAY")[1],
            "a 3.0d block's own values: AIM_DICE_MEMORY_MS {}, HOLD_TARGETS {}, ENEMY_WAY {}".format(
                env.seat("AIM_DICE_MEMORY_MS").tolist(), env.seat("HOLD_TARGETS").tolist(), env.seat("ENEMY_WAY").tolist()))
    # (W-073) the retired per-player names (game/settings_30c.py RETIRED, read by nothing): a block that still holds them (3.0c's end, the
    # control, the league files) is taken, the names dropped; a name neither the file's nor retired is refused
    from settings_30c import RETIRED
    rest = env.set_seat_block([1], {"eyes": dict({k: 0.0 for k in RETIRED}, PERCEPT_SIGMA=0.64), "hand": {"PAD_DEG": 600.0}})
    C.check(not (set(rest) & set(RETIRED)) and all(k not in G.S for k in RETIRED),
            "a block with the retired names {}: taken, the names dropped (not in the settings file, not handed back)".format(list(RETIRED)))
    try:
        env.set_seat_block([1], {"eyes": {"NO_SUCH_NAME": 1.0}})
        C.check(False, "a block with an unknown name is refused")
    except ValueError as e:
        C.check("NO_SUCH_NAME" in str(e), "a block with an unknown name is refused: {}".format(str(e)[:90]))
    C.finish()


if __name__ == "__main__":
    main()
