"""Claims about inputs whose names or descriptions were doubted (stage 7's brief, claims a to d; e is test_claim_enemy_has_item.py),
each settled on a constructed state of Aerowalk. The numbers each test measures are printed (pytest -s) and asserted. Feeds:
whether those inputs' declarations are corrected (a finding) or stand."""
import inspect
import math

import numpy as np
import pytest

from tests.names import findings as F
from tests.names import game as T

G = T.E()
DEALT = [("enemy", "damage he dealt since the enemy's spawn, own splash included"),
         ("hits", "damage dealt this frame, own splash included"),
         ("what he knows of the enemy", T.names("what he knows of the enemy")[5])]


def far_apart(env):
    a, b = T.open_pair(env, 900, 2500)
    T.place(env, 0, a, yaw=0.0)
    T.place(env, 1, b, yaw=0.0)
    T.look_at(env, 1, b + (b - a))                          # the enemy looks away
    for k in (0, 1):
        env.hp[k], env.armor[k] = 100.0, 0.0
    T.step(env, 4)
    return a, b


def rocket_at_his_feet(env):
    """he fires a rocket straight down at his feet, the enemy 900 units off or more -> per frame: his health, the three
    'damage dealt' inputs, 'damage taken this frame', the dmg_dealt and dmg_taken pay terms"""
    a, b = far_apart(env)
    env.has[0, G.RL] = True
    env.ammo[0, G.RL] = 10
    env.weapon[0] = G.RL
    env.cool[0] = 0.0
    env.dmg_life[:] = 0.0
    env.pitch[0] = 89.0
    act = T.null(env)
    act[0, 5] = 1
    rows = []
    for k in range(16):
        o, r, d, info = T.step(env, act=act if k < 2 else None)
        env.pitch[0] = 89.0
        pt = info["pay_terms"][0]
        rows.append(dict(hp=float(env.hp[0]), dealt=[T.v(o, g, n) for g, n in DEALT], taken=T.v(o, "hits", "damage taken this frame"),
                         pay_dealt=float(pt[G.PT_IX["dmg_dealt"]]), pay_taken=float(pt[G.PT_IX["dmg_taken"]]),
                         enemy_hp=float(env.hp[1])))
    return rows


def test_claim_a_damage_dealt_excludes_own_splash(env):
    """Claim a, 'damage he dealt includes his own splash' (3 inputs named '... own splash included'). His own rocket at his feet
    hurts him (his health drops, 'damage taken this frame' and the damage-taken pay show it) and the enemy is untouched; the
    three damage-dealt inputs and the damage-dealt pay stay 0 on every frame: the claim is FALSE (the inputs' names and
    descriptions are wrong: tests/names/findings.py)"""
    rows = rocket_at_his_feet(env)
    lost = 100.0 - min(r["hp"] for r in rows)                # (his health was set to 100 before the shot)
    print("claim a: his health lost {:.1f}; damage taken (x100) max {:.1f}; pay taken sum {:.5f}; dealt inputs max {}; pay dealt "
          "sum {:.5f}; enemy health {}".format(lost, 100 * max(r["taken"] for r in rows), sum(r["pay_taken"] for r in rows),
                                           [max(r["dealt"][k] for r in rows) for k in range(3)], sum(r["pay_dealt"] for r in rows),
                                           rows[-1]["enemy_hp"]))
    assert lost > 10
    assert max(r["taken"] for r in rows) > 0.1
    assert sum(r["pay_taken"] for r in rows) < 0
    assert rows[-1]["enemy_hp"] == rows[0]["enemy_hp"]
    assert all(x == 0.0 for r in rows for x in r["dealt"])
    assert all(r["pay_dealt"] == 0.0 for r in rows)


@pytest.mark.xfail(strict=True, reason=F.text("damage dealt does not include his own splash"))
def test_claim_a_as_named(env):
    """the names say his own splash on himself is included in the damage he dealt: it is not"""
    rows = rocket_at_his_feet(env)
    assert max(r["dealt"][1] for r in rows) > 0.0


def test_claim_b_ways_constant_zero(env):
    """Claim b: the seven 'ways' inputs are constant 0: TRUE. Their function returns zeros (the dead code that followed its return went
    with the rename, W-038; 3.0d's list deletes them), whatever his way and target"""
    src = inspect.getsource(type(env)._in_ways)
    body = src.split('"""')[2]
    assert body.strip().endswith("return out") and "out[" not in body, "the function makes nothing but zeros"
    a, b = T.open_pair(env, 300, 900)
    T.place(env, 0, a)
    for way, intent in ((0, 1), (1, 2), (2, 3)):
        env.way[0] = way
        env.intent[0] = intent
        o = T.step(env, 2)[0]
        assert np.all(o["ways"] == 0.0)


def test_claim_c_coming_or_going(env):
    """Claim c (1): 'hearing: coming or going' is constant 0: TRUE. The enemy runs at him from behind (heard, not seen): the sound
    is heard ('sound just heard' 1 on some frames) and 'coming or going' reads 0 on every frame"""
    env.set_seat_values([0], {"HEAR_TREND": False})               # (the claim is about 3.0c's value: live per seat from 3.0d)
    a, b = T.open_pair(env, 600, 900)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, a + (a - b))                          # he faces away from the enemy
    T.look_at(env, 1, a)
    T.step(env, 4)
    act = T.null(env)
    act[1, 0] = 2
    heard, cg = [], []
    for _ in range(40):
        o = T.step(env, act=act)[0]
        heard.append(T.v(o, "hearing", "sound just heard"))
        cg.append(T.v(o, "hearing", "coming or going"))
    print("claim c: frames heard {} of 40; coming or going: min {} max {}".format(int(sum(heard)), min(cg), max(cg)))
    assert sum(heard) >= 1
    assert all(x == 0.0 for x in cg)


def test_claim_c_gauntlet_ammo(env):
    """Claim c (2): 'ammo: gauntlet' is constant 0: TRUE. Through respawns (his health set to 0: the game respawns him) and a
    pickup of every item on the map (he is placed on each), his gauntlet's ammo stays 0 on every frame"""
    seen = []
    for it in range(env.nI):
        env.item_up[:, it] = True
        T.place(env, 0, env.item_pos[it] + [0, 0, 24])
        o = T.step(env, 3)[0]
        seen.append(float(env.ammo[0, G.G]))
        seen.append(T.v(o, "weapons", "ammo: gauntlet"))
    for _ in range(3):
        env.hp[0] = 0.0
        for _ in range(60):
            o = T.step(env)[0]
            seen.append(float(env.ammo[0, G.G]))
            seen.append(T.v(o, "weapons", "ammo: gauntlet"))
    print("claim c: gauntlet ammo over {} readings: max {}".format(len(seen), max(seen)))
    assert max(seen) == 0.0 and min(seen) == 0.0


def test_claim_d_noise_near_believed_enemy(env):
    """Claim d: 'made a noise near a believed enemy' tests `known` (note_noise: the last known places, known2) against his own
    place. Measured at the moment note_noise runs, with the enemy running across his view at 320 u/s: `known` is the enemy's true
    place at the end of the frame before (one frame, 25 ms, old), not the reaction-delayed one (100 ms)"""
    env.set_seat_values([0], {"NOISE_DELAYED": False})            # (the claim is about 3.0c's value: fixed per seat from 3.0d)
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.look_at(env, 1, b + np.cross(b - a, [0, 0, 1.0]))
    T.step(env, 12)
    rec = []
    true_hist = []
    orig = env.note_noise

    def spy(shot, hop, steps):
        rec.append((env.known2[0, 0].copy(), env.state[1, :3].copy(), list(true_hist)))
        return orig(shot, hop, steps)
    env.note_noise = spy
    act = T.null(env)
    act[1, 0] = 2
    try:
        for _ in range(10):
            true_hist.append(env.state[1, :3].copy())
            T.step(env, act=act)
    finally:
        del env.note_noise
    known, now, hist = rec[-1]
    d_now = float(np.linalg.norm(known - now))
    d_prev = float(np.linalg.norm(known - hist[-1]))
    d_100 = float(np.linalg.norm(known - hist[-4]))
    print("claim d: known against the enemy's true place: now {:.2f} units, one frame before {:.2f}, 100 ms before {:.2f}".format(
        d_now, d_prev, d_100))
    assert d_prev < 0.01 and d_100 > 20.0 and d_now > 5.0
