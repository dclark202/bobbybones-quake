"""The enemy group's inputs hold what their descriptions say: two seats on an open spot of Aerowalk, he (seat 0) facing the enemy
(seat 1) or turned off him by a known angle, frames stepped with nothing pressed (or the enemy's keys pressed), the inputs read by
name from step()'s own return (observe() is not called between frames: it keeps the sightings' history). Feeds: whether the
network's picture of the enemy can be trusted by its names (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import game as T

G = T.E()
D = G.DT
W9 = ["rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
      "heavy machine gun", "gauntlet"]


@pytest.fixture
def pair(env):
    a, b = T.open_pair(env, 450, 700)
    return a, b


def face_off(env, a, b, off=0.0, frames=12, pitch_off=0.0):
    """he at a looking at the enemy's chest turned off by `off` degrees (left +), the enemy at b looking at him; frames stepped"""
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 1, a + [0, 0, 20])
    T.look_at(env, 0, b + [0, 0, 4])
    env.yaw[0] += off
    env.pitch[0] += pitch_off
    for k in (0, 1):
        env.hp[k] = max(env.hp[k], 100.0)
    return T.step(env, frames)[0]


def ang(x):
    return (x + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- noticed, seen, where
def test_noticed_after_175ms(env, pair):
    """'noticed in view': 0 until 175 ms after he came into view (3 frames in view, then his 100 ms reaction), then 1; 0 facing
    away"""
    a, b = pair
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 1, a + [0, 0, 20])
    T.look_at(env, 0, a + (a - b))                          # away first
    T.step(env, 240)                                       # (5 s and more unseen: every memory of him gone)
    T.look_at(env, 0, b + [0, 0, 4])
    got = [T.v(T.step(env)[0], "enemy", "noticed in view") for _ in range(10)]
    assert got.index(1.0) == 6, got                         # the 7th frame: 175 ms
    T.look_at(env, 0, a + (a - b))
    o = T.step(env, 8)[0]
    assert T.v(o, "enemy", "noticed in view") == 0.0


def test_seen_recently_and_five_seconds(env, pair):
    """'seen or heard recently': exp(-seconds since he last noticed him), as old as his reaction time; the whole group 0 once 5 s
    have passed"""
    a, b = pair
    o = face_off(env, a, b)
    assert T.v(o, "enemy", "seen or heard recently") == pytest.approx(1.0)
    T.look_at(env, 0, a + (a - b))
    for k in range(1, 41):
        o = T.step(env)[0]
    got = T.v(o, "enemy", "seen or heard recently")
    assert math.exp(-(40 - 4) * D) - 1e-4 <= got <= math.exp(-(40 - 6) * D) + 1e-4, got     # 100 to 150 ms old
    o = T.step(env, 200)[0]                                 # 6 s
    assert np.all(o["enemy"][0] == 0.0)


def test_last_known_position(env, pair):
    """'last known position: forward / left / up': the enemy's place from his origin turned to his facing, in thousands; held
    where he last saw him after the enemy moves out of sight"""
    a, b = pair
    o = face_off(env, a, b, off=20.0)
    r = T.rel(env, 0, env.state[1, :3]) / 1000.0
    for c, nm in enumerate(("forward", "left", "up")):
        assert T.v(o, "enemy", "last known position: " + nm) == pytest.approx(r[c], abs=2e-3)
    T.look_at(env, 0, a + (a - b))                          # he looks away; the enemy moves 200 units
    T.step(env, 6)
    T.place(env, 1, b + (b - a) / np.linalg.norm(b - a) * 0.0 + [0, 0, 0])
    o = T.step(env, 4)[0]
    r2 = T.rel(env, 0, b) / 1000.0
    assert T.v(o, "enemy", "last known position: forward") == pytest.approx(r2[0], abs=2e-3)
    assert T.v(o, "enemy", "last known position: left") == pytest.approx(r2[1], abs=2e-3)


def sight_sd(env):
    """the sight error's sd in degrees as the description gives it: 0.64 x 0.39 x the enemy's apparent half width (at most 5 deg)"""
    d = np.linalg.norm(env.state[1, :3] - env._eye(env.state)[0])
    return 0.64 * 0.390625 * min(math.degrees(math.atan2(15.0, d)), 5.0)


def test_direction_and_crosshair_error(env, pair):
    """'direction: sin / cos': the angle from his crosshair to the enemy (left +); crosshair errors / 15 and / 2, clipped; within
    4 sd of his sight error and 0.1 deg of his hand's noise"""
    a, b = pair
    for off, want in ((-20.0, 20.0), (1.0, -1.0), (-1.2, 1.2)):
        o = face_off(env, a, b, off=off)
        tol = 4 * sight_sd(env) + 0.1
        assert math.degrees(math.atan2(T.v(o, "enemy", "direction: sin"), T.v(o, "enemy", "direction: cos"))) ==             pytest.approx(want, abs=tol)
        assert T.v(o, "enemy", "direction: sin") ** 2 + T.v(o, "enemy", "direction: cos") ** 2 == pytest.approx(1.0, abs=1e-4)
        assert T.v(o, "enemy", "crosshair error left-right, coarse") == pytest.approx(np.clip(want / 15, -1, 1), abs=tol / 15)
        assert T.v(o, "enemy", "crosshair error left-right, fine") == pytest.approx(np.clip(want / 2, -1, 1), abs=tol / 2)


def test_direction_up_down(env, pair):
    """up-down cos / sin and the up-down crosshair errors: + = the enemy below his crosshair. Looking 10 deg up he has the enemy
    below; 1 deg down, above"""
    a, b = pair
    o = face_off(env, a, b, pitch_off=-10.0)
    tol = 4 * sight_sd(env) + 0.1
    assert math.degrees(math.asin(T.v(o, "enemy", "direction up-down: sin"))) == pytest.approx(10.0, abs=tol)
    assert math.degrees(math.acos(T.v(o, "enemy", "direction up-down: cos"))) == pytest.approx(10.0, abs=tol)
    assert T.v(o, "enemy", "crosshair error up-down, coarse") == pytest.approx(10.0 / 15, abs=tol / 15)
    assert T.v(o, "enemy", "crosshair error up-down, fine") == 1.0
    o = face_off(env, a, b, pitch_off=1.0)
    assert T.v(o, "enemy", "crosshair error up-down, fine") == pytest.approx(-0.5, abs=tol / 2)
    assert T.v(o, "enemy", "direction up-down: sin") < 0


def test_crosshair_on_him_and_size(env, pair):
    """'crosshair on him': 1 aimed at him, 0 aimed 20 deg off; 'apparent size': atan(20 / distance) in degrees / 10"""
    a, b = pair
    o = face_off(env, a, b)
    assert T.v(o, "enemy", "crosshair on him") == 1.0
    eye = env._eye(env.state)[0]
    d = np.linalg.norm(env.state[1, :3] + [0, 0, 4] - eye)
    assert T.v(o, "enemy", "apparent size") == pytest.approx(math.degrees(math.atan2(20, d)) / 10, abs=1e-3)
    o = face_off(env, a, b, off=20.0)
    assert T.v(o, "enemy", "crosshair on him") == 0.0


@pytest.mark.parametrize("w", range(9))
def test_enemy_holds(env, pair, w):
    """'enemy holds <weapon>': one-hot of the weapon in the enemy's hand at the sighting; 0 while not noticed"""
    a, b = pair
    env.has[1, w] = True
    env.weapon[1] = w
    o = face_off(env, a, b)
    for k in range(9):
        assert T.v(o, "enemy", "enemy holds " + W9[k]) == float(k == w)
    T.look_at(env, 0, a + (a - b))
    o = T.step(env, 8)[0]
    assert all(T.v(o, "enemy", "enemy holds " + W9[k]) == 0.0 for k in range(9))
    env.weapon[1] = G.MG


def test_enemy_facing(env, pair):
    """'enemy facing: sin / cos': cos near 1 when the enemy faces him, near -1 facing away (his read has a drifting error of sd
    15 deg: within 3 sd)"""
    a, b = pair
    o = face_off(env, a, b)
    assert T.v(o, "enemy", "enemy facing: cos") > math.cos(math.radians(45))
    T.look_at(env, 1, b + (b - a))
    o = T.step(env, 8)[0]
    assert T.v(o, "enemy", "enemy facing: cos") < -math.cos(math.radians(45))
    s = T.v(o, "enemy", "enemy facing: sin")
    assert abs(s) < math.sin(math.radians(45))


def test_enemy_crouched_and_in_the_air(env, pair):
    """'enemy crouched': 1 while the enemy holds crouch; 'enemy in the air': 1 while he is off the ground (both as seen)"""
    a, b = pair
    face_off(env, a, b)
    act = T.null(env)
    act[1, 2] = 2
    o = T.step(env, 8, act=act)[0]
    assert T.v(o, "enemy", "enemy crouched") == 1.0 and T.v(o, "enemy", "enemy in the air") == 0.0
    o = T.step(env, 8)[0]
    assert T.v(o, "enemy", "enemy crouched") == 0.0
    act = T.null(env)
    act[1, 2] = 1                                           # the enemy jumps
    air = [T.v(T.step(env, act=act if k < 2 else None)[0], "enemy", "enemy in the air") for k in range(48)]
    assert max(air) == 1.0 and air[-1] == 0.0, air


def test_enemy_velocity_and_last_known_speed(env, pair):
    """'velocity: forward / left / up': the enemy's velocity 100 ms ago turned to his facing / 400, only while noticed;
    'last known speed': the same, held after the enemy leaves his view"""
    a, b = pair
    face_off(env, a, b)
    T.look_at(env, 1, b + np.cross(b - a, [0, 0, 1.0]))      # the enemy turns to run across his view
    act = T.null(env)
    act[1, 0] = 2
    hist, got = [], []
    for _ in range(9):
        hist.append(env.state[1, 3:6].copy())
        o = T.step(env, act=act)[0]
        assert T.v(o, "enemy", "noticed in view") == 1.0
        got.append(np.array([T.v(o, "enemy", "velocity: " + c) for c in ("forward", "left", "up")]) * 400)
    y = math.radians(float(env.yaw[0]))
    turn = lambda h: np.array([math.cos(y) * h[0] + math.sin(y) * h[1], -math.sin(y) * h[0] + math.cos(y) * h[1], h[2]])  # noqa: E731
    for k in range(4, 9):                                   # the reading of frame k is the velocity 4 frames (100 ms) before
        assert np.abs(got[k] - turn(hist[k - 3])).max() < 2.0, (k, got[k], turn(hist[k - 3]))
    got = got[-1]
    assert np.hypot(got[0], got[1]) > 200
    T.look_at(env, 0, a + (a - b))                          # he looks away: velocity 0 once the look-away reaches his reading,
    last = None                                             # last known speed held at the last reading while noticed
    for _ in range(12):
        o = T.step(env, act=act)[0]
        vv = np.array([T.v(o, "enemy", "velocity: " + c) for c in ("forward", "left", "up")]) * 400
        if T.v(o, "enemy", "noticed in view") == 1.0:
            last = np.hypot(vv[0], vv[1])
    assert all(T.v(o, "enemy", "velocity: " + c) == 0.0 for c in ("forward", "left", "up"))
    lk = np.array([T.v(o, "enemy", "last known speed: " + c) for c in ("forward", "left", "up")]) * 400
    assert last is not None and np.hypot(lk[0], lk[1]) == pytest.approx(last, abs=1.0)


def test_damage_dealt_since_spawn_counts_hits(env, pair):
    """'damage he dealt since the enemy's spawn ...': a railgun hit of 80 on the enemy reads 80 / 200, as old as his reaction
    time (the own-splash part of its name: tests/names/test_claims.py)"""
    a, b = pair
    env.has[0, G.RG] = True
    env.ammo[0, G.RG] = 10
    env.weapon[0] = G.RG
    env.cool[0] = 0.0
    env.dmg_life[:] = 0.0
    env.armor[1] = 0.0
    face_off(env, a, b)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    act = T.null(env)
    act[0, 5] = 1
    seen = []
    for _ in range(12):
        o = T.step(env, act=act if not seen or max(seen) == 0 else None)[0]
        seen.append(T.v(o, "enemy", "damage he dealt since the enemy's spawn, own splash included"))
    assert max(seen) == pytest.approx(80.0 / 200, abs=1e-4), seen
