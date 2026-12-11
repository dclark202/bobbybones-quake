"""The fight's inputs hold what their descriptions say (groups: hits, enemy shots, enemy pain, lead, grenade arc, dodge, projectiles,
dropped weapon): two seats on an open spot of Aerowalk, one shooting at the other or past him, the inputs read by name from step()'s
return and checked against the game's own record of the shots (places, ages, damage) kept frame by frame. Feeds: whether the
network's picture of a fight can be trusted by its names (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import game as T

G = T.E()
D = G.DT
W9 = ["rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
      "heavy machine gun", "gauntlet"]
ORD = ["nearest", "second nearest", "third nearest", "fourth nearest", "fifth nearest", "sixth nearest"]


def arm(env, i, w, ammo=50):
    env.has[i, w] = True
    env.ammo[i, w] = ammo
    env.weapon[i] = w
    env.cool[i] = 0.0
    env.fire_cd[i] = 0.0
    env.fire_last[i] = False
    env.mouse_hold[i, 0] = 10


def shoot(env, i):
    a = T.null(env)
    a[i, 5] = 1
    return a


@pytest.fixture
def duel(env):
    """he (0) and the enemy (1) face each other 520 to 620 units apart, both alive with 200 health, no armor, noticed"""
    T.alive(env)
    a, b = T.open_pair(env, 520, 620)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.look_at(env, 1, a + [0, 0, 10])
    env.hp[:] = 200.0
    env.armor[:] = 0.0
    for i in (0, 1):
        env.has[i, :] = False
        env.has[i, G.MG] = True
        env.weapon[i] = G.MG
    env.proj_clear()
    env.ra[:] = False
    T.step(env, 12)
    return a, b


# ---------------------------------------------------------------- hits
def test_hits(env, duel):
    """'damage dealt this frame' (his hit's points / 100, as old as his reaction time), 'damage taken this frame' (the enemy's, for
    the one hit), 'hit came from: sin / cos' (the angle from his facing to the attacker, left +)"""
    a, b = duel
    arm(env, 1, G.RG)
    T.look_at(env, 1, env.state[0, :3] + [0, 0, 10])
    T.look_at(env, 0, env.state[0, :3] + (env.state[0, :3] - env.state[1, :3]) + [0, 0, 20])   # he faces away: hit from behind
    T.yaw_turn = None
    rows = []
    for k in range(8):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        rows.append([T.v(o, "hits", n_, i=i_) for i_, n_ in ((1, "damage he dealt the enemy this frame"),
                                                             (0, "damage taken this frame"), (0, "hit came from: sin"),
                                                             (0, "hit came from: cos"))])
    r = np.array(rows)
    k = int(np.nonzero(r[:, 1])[0][0])
    assert 3 <= k <= 5                                     # as old as his reaction time
    assert r[k, 0] == pytest.approx(0.8) and r[k, 1] == pytest.approx(0.8)
    assert r[k, 3] == pytest.approx(-1.0, abs=0.05)         # from behind him
    assert (r[:, 1] > 0).sum() == 1


# ---------------------------------------------------------------- the enemy's shots
@pytest.mark.parametrize("w", [G.RL, G.RG, G.LG, G.MG, G.SG, G.GL, G.PG])
def test_enemy_shots_seen(env, duel, w):
    """the enemy fires weapon w in his view: 'enemy firing now' 1 on that frame (as old as his reaction time), 'enemy shot recently'
    exp(-2 t), 'time since the enemy's last shot' t / 3, 'last shot was a <w>' one-hot, 'enemy reloading' (refire - t) / 1.5,
    'the shot was seen' 1. Aimed 300 units to his side (no hit)"""
    a, b = duel
    arm(env, 1, w)
    side = np.cross(a - b, [0, 0, 1.0])
    T.look_at(env, 1, a + side / np.linalg.norm(side) * 300 + [0, 0, 20])
    first = None
    for k in range(30):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        if first is None and T.v(o, "enemy shots", "enemy firing now") == 1.0:
            first = k
            assert all(T.v(o, "enemy shots", "last shot was a " + W9[j]) == float(j == w) for j in range(9))
            assert T.v(o, "enemy shots", "the shot was seen") == 1.0
        if first is not None and k == first + 12:
            t = T.v(o, "enemy shots", "time since the enemy's last shot") * 3
            assert t == pytest.approx(12 * D, abs=2.5 * D)
            assert T.v(o, "enemy shots", "enemy shot recently") == pytest.approx(math.exp(-2 * t), abs=1e-3)
            want_r = np.clip((G.W_REFIRE[w] - t) / 1.5, 0, 1)
            assert T.v(o, "enemy shots", "enemy reloading") == pytest.approx(want_r, abs=1e-3)
            assert T.v(o, "enemy shots", "enemy firing now") == 0.0
    assert first is not None and 3 <= first <= 6, first


def test_enemy_shots_heard_not_seen(env, duel):
    """a shot heard (within 1,200 units) with the shooter out of view registers as not seen"""
    a, b = duel
    arm(env, 1, G.MG)
    T.look_at(env, 0, a + (a - b))
    T.look_at(env, 1, b + (b - a))
    T.step(env, 8)
    seen = []
    for k in range(10):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        seen.append((T.v(o, "enemy shots", "enemy firing now"), T.v(o, "enemy shots", "the shot was seen")))
    assert max(s[0] for s in seen) == 1.0 and max(s[1] for s in seen if s[0] == 1.0) == 0.0


def test_shot_line_rail_not_bullets(env, duel):
    """'rail or lightning line': the point of the enemy's rail line nearest his eyes, from his eyes turned to his facing / 500, and
    'line just appeared' exp(-4 t); a machine gun's bullets leave no line (tests/known_faults.py)"""
    a, b = duel
    arm(env, 1, G.MG)
    side = np.cross(a - b, [0, 0, 1.0]) / np.linalg.norm(np.cross(a - b, [0, 0, 1.0]))
    T.look_at(env, 1, a + side * 150 + [0, 0, 20])
    lj = [T.v(T.step(env, act=shoot(env, 1))[0], "enemy shots", "line just appeared") for k in range(10)]
    assert all(y <= x + 1e-9 for x, y in zip(lj, lj[1:])) and lj[-1] < 1e-3   # (no new line: an old one only fades)
    T.step(env, 10)
    arm(env, 1, G.RG)
    T.look_at(env, 1, a + side * 150 + [0, 0, 20])
    eye1 = env._eye(env.state)[1].astype(np.float64)
    tgt = a + side * 150 + [0, 0, 20]
    lines = []
    for k in range(8):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        lines.append(np.array([T.v(o, "enemy shots", "rail or lightning line: nearest point " + c) for c in ("forward", "left", "up")]))
        if T.v(o, "enemy shots", "line just appeared") > 0.9:
            break
    eye0 = env._eye(env.state)[0].astype(np.float64)
    u = (tgt - eye1) / np.linalg.norm(tgt - eye1)
    near = eye1 + u * float(np.dot(eye0 - eye1, u))           # the rail's nearest point to his eyes
    y = math.radians(float(env.yaw[0]))
    d = near - eye0
    want = np.array([math.cos(y) * d[0] + math.sin(y) * d[1], -math.sin(y) * d[0] + math.cos(y) * d[1], d[2]]) / 500
    assert np.abs(lines[-1] - want).max() < 0.03, (lines[-1], want)


# ---------------------------------------------------------------- the enemy's pain
@pytest.mark.parametrize("hp,band", [(20.0, 0), (40.0, 1), (60.0, 2), (95.0, 3)])
def test_enemy_pain(env, duel, hp, band):
    """his machine gun hits the enemy (5 points): the pain sound of the enemy's health band after the hit (under 25, 25 to 49, 50
    to 74, 75 or more), as old as his reaction time; 'pain sound just heard' exp(-3 t)"""
    a, b = duel
    env.hp[1] = hp + 5.0
    arm(env, 0, G.MG)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    names = ["pain sound: enemy health under 25", "pain sound: enemy health 25 to 49", "pain sound: enemy health 50 to 74",
             "pain sound: enemy health 75 or more"]
    got = None
    for k in range(10):
        o = T.step(env, act=shoot(env, 0) if k == 0 else None)[0]
        if T.v(o, "enemy pain", "pain sound just heard") > 0.9 and got is None:
            got = [T.v(o, "enemy pain", n_) for n_ in names]
    assert got == [float(j == band) for j in range(4)], got


# ---------------------------------------------------------------- lead and grenade arc
def test_lead_still_enemy(env, duel):
    """with the rocket launcher and the enemy noticed, standing: the meeting point is his place (the crosshair errors toward it;
    aimed at it they read near 0), the flight time is the distance / 1,000 / 1.5. With the machine gun in hand (3.0e, card 12): the
    rocket's own lead while he owns the loaded rocket launcher and his ROCKET_INPUTS_OWNED is on (the settings file's); 0 with it off
    (3.0d's), and 0 with no rocket"""
    a, b = duel
    arm(env, 0, G.RL)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 4])
    o = T.step(env, 6)[0]
    eye = env._eye(env.state)[0]
    d = np.linalg.norm(env.state[1, :3] + [0, 0, 4] - eye)
    assert T.v(o, "lead", "the shot's flight time") == pytest.approx(d / 1000 / 1.5, rel=0.06)
    assert abs(T.v(o, "lead", "meeting point: crosshair error left-right, coarse")) < 0.05
    assert abs(T.v(o, "lead", "meeting point: crosshair error up-down, coarse")) < 0.15
    env.yaw[0] += 10.0
    env.w.reset(0, [float(x) for x in env.state[0, :3]], [0, 0, 0], float(env.yaw[0]))
    env.state = env.w.state()
    o = T.step(env, 2)[0]
    assert T.v(o, "lead", "meeting point: crosshair error left-right, coarse") == pytest.approx(-10 / 30, abs=0.04)
    assert T.v(o, "lead", "meeting point: crosshair error left-right, fine") == -1.0
    arm(env, 0, G.MG)
    assert bool(env.seat("ROCKET_INPUTS_OWNED")[0]) and env.has[0, G.RL] and env.ammo[0, G.RL] >= 1
    o = T.step(env, 2)[0]
    assert T.v(o, "lead", "the shot's flight time") == pytest.approx(d / 1000 / 1.5, rel=0.06)
    env.set_seat_values(np.array([0]), dict(ROCKET_INPUTS_OWNED=False))
    o = T.step(env, 2)[0]
    assert np.all(o["lead"][0] == 0.0)
    env.set_seat_values(np.array([0]), dict(ROCKET_INPUTS_OWNED=True))
    env.ammo[0, G.RL] = 0.0
    o = T.step(env, 2)[0]
    assert np.all(o["lead"][0] == 0.0)


def test_lead_floor_below(env, duel):
    """'the floor under the meeting point lies below it by': degrees between the meeting point and the floor under it as seen
    from his eyes, / 15 (a standing enemy: his feet 24 units under his origin)"""
    a, b = duel
    arm(env, 0, G.RL)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 4])
    o = T.step(env, 6)[0]
    eye = env._eye(env.state)[0].astype(np.float64)
    p = env.state[1, :3].astype(np.float64)
    hd = np.hypot(*(p[:2] - eye[:2]))
    meet_z = max(p[2] + 4, p[2] - 24 + 28)
    floor_z = p[2] - 24 + 2
    want = (math.degrees(math.atan2(meet_z - eye[2], hd)) - math.degrees(math.atan2(floor_z - eye[2], hd))) / 15
    assert T.v(o, "lead", "the floor under the meeting point lies below it by") == pytest.approx(want, abs=0.03)


def test_grenade_arc_lands_at_his_feet(env, duel):
    """with the grenade launcher: the view the inputs point to (errors 0) lands a grenade at the feet of the enemy's known place:
    he turns by the coarse errors, fires, and the grenade's first touch is within 64 units of the enemy's feet, after about the
    flight time the input gave; 'the grenade reaches' 1"""
    a, b = duel
    arm(env, 0, G.GL)
    T.look_at(env, 0, env.state[1, :3])
    o = T.step(env, 6)[0]
    assert T.v(o, "grenade arc", "the grenade reaches") == 1.0
    for _ in range(3):
        dy = T.v(o, "grenade arc", "grenade arc: view error left-right, coarse") * 30
        dp = T.v(o, "grenade arc", "grenade arc: view error up-down, coarse") * 15
        env.yaw[0] += dy
        env.pitch[0] += dp
        env.w.reset(0, [float(x) for x in env.state[0, :3]], [0, 0, 0], float(env.yaw[0]))
        env.state = env.w.state()
        o = T.step(env)[0]
    tf = T.v(o, "grenade arc", "the grenade's flight time") * 1.5
    feet = env.state[1, :3].astype(np.float64) - [0, 0, 24]
    env.ra[0] = False
    o = T.step(env, act=shoot(env, 0))[0]
    path, t = [], 0
    for k in range(120):
        live = np.nonzero(env.ra[0] & (env.rw[0] == G.GL))[0]
        if len(live):
            path.append((k, env.rp[0, live[0]].astype(np.float64).copy(), env.rv[0, live[0], 2]))
        T.step(env)
    zs = [(k, p, vz) for k, p, vz in path]
    touch = next(((k, p) for (k, p, vz), (_, _, vz2) in zip(zs, zs[1:]) if vz < 0 <= vz2), None)
    if touch is None:                                       # (no bounce: it burst on touching him, at its last place)
        touch = (zs[-1][0], zs[-1][1])
    assert len(zs) > 3
    assert np.linalg.norm(touch[1][:2] - feet[:2]) < 64.0, (touch, feet)
    assert (touch[0] + 1) * D == pytest.approx(tf, abs=0.15)


# ---------------------------------------------------------------- dodge
def test_dodge_aim_passes_him(env, duel):
    """'the enemy's aim passes him, sideways / up or down': 0 when the enemy fires the lightning gun at him (his facing read exactly
    while he fires it); about 100 units aimed 100 units to his side (within the facing error, sd 15 deg, when not firing)"""
    a, b = duel
    arm(env, 1, G.LG, ammo=100)
    T.look_at(env, 1, env.state[0, :3] + [0, 0, 4])
    o = T.step(env, 6, act=shoot(env, 1))[0]
    assert abs(T.v(o, "dodge", "dodge: the enemy's aim passes him, sideways")) < 0.2
    assert abs(T.v(o, "dodge", "dodge: the enemy's aim passes him, up or down")) < 0.3


def test_dodge_crossing(env, duel):
    """'his crossing of the enemy's line of fire': degrees a second he moves around the enemy's known place (+ counter-clockwise
    from above) / 100: he strafes at his speed v at distance d -> v / d radians a second; 'the crossing's change' that less 0.25 s
    before"""
    a, b = duel
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 4])
    act = T.null(env)
    act[0, 1] = 0                                           # strafe left, then stand
    cr, ch = [], []
    for k in range(34):
        o = T.step(env, act=act if k < 14 else None)[0]
        cr.append(T.v(o, "dodge", "dodge: his crossing of the enemy's line of fire"))
        ch.append(T.v(o, "dodge", "dodge: the crossing's change"))
        if k == 13:
            rk = env.state[0, :3] - env.state[1, :3]
            v = env.state[0, 3:6]
            want = math.degrees((rk[0] * v[1] - rk[1] * v[0]) / (rk[0] ** 2 + rk[1] ** 2 + 1)) / 100
            assert cr[-1] == pytest.approx(want, abs=0.05) and abs(want) > 0.1
    for k in range(10, 34):                                 # the change: the crossing less the crossing 0.25 s (10 frames) before
        assert ch[k] == pytest.approx(cr[k] - cr[k - 10], abs=1e-4)
    assert max(abs(x) for x in ch) > 0.1


def test_dodge_damage_and_lightning(env, duel):
    """'damage taken, short' a sum fading with 0.5 s / 50, 'long' fading with 2 s / 200; 'the enemy's lightning on him' the share
    of the ticks he perceived that hit him (lightning fired at him: near 1)"""
    a, b = duel
    arm(env, 1, G.LG, ammo=100)
    T.look_at(env, 1, env.state[0, :3] + [0, 0, 10])
    o = T.step(env, 10, act=shoot(env, 1))[0]
    assert T.v(o, "dodge", "dodge: the enemy's lightning on him") > 0.8
    assert T.v(o, "dodge", "dodge: damage taken, short") > 0.3
    T.step(env, 12)                                          # (his finger lets go; the last ticks land)
    o = T.step(env)[0]
    hs, hl = T.v(o, "dodge", "dodge: damage taken, short"), T.v(o, "dodge", "dodge: damage taken, long")
    o = T.step(env, 10)[0]
    assert T.v(o, "dodge", "dodge: damage taken, short") / hs == pytest.approx(math.exp(-10 * D / 0.5), rel=0.02)
    assert T.v(o, "dodge", "dodge: damage taken, long") / hl == pytest.approx(math.exp(-10 * D / 2.0), rel=0.02)


# ---------------------------------------------------------------- projectiles
def turn(env, i, v):
    y = math.radians(float(env.yaw[i]))
    return np.array([math.cos(y) * v[0] + math.sin(y) * v[1], -math.sin(y) * v[0] + math.cos(y) * v[1], v[2]])


def behind_the_shooter(env):
    """he stands 150 units behind the enemy, both looking the same long open way; the enemy fires plasma along it"""
    N = T.standing_spots(env)
    best = None
    for p in N[::3]:
        for yaw in range(0, 360, 30):
            y = math.radians(yaw)
            u = np.array([math.cos(y), math.sin(y), 0.0])
            if T.clear(env, p + [0, 0, 26], p + [0, 0, 26] + u * 900) and T.clear(env, p + [0, 0, 26], p + [0, 0, 26] - u * 160):
                best = (p, u)
                break
        if best:
            break
    p, u = best
    T.place(env, 1, p, yaw=math.degrees(math.atan2(u[1], u[0])))
    T.place(env, 0, p - u * 150, yaw=math.degrees(math.atan2(u[1], u[0])))
    env.pitch[:] = -3.0
    return p, u


def test_projectiles_enemy_family(env):
    """the enemy's projectiles he sees, nearest first, six slots: each slot's place (forward, left, up from his origin, thousands)
    and velocity (thousands of units a second), as they were 100 ms before (4 frames), and its kind; the slots past the ones in
    flight 0. Checked against the game's own record of the enemy's projectiles 4 frames before"""
    T.alive(env)
    p, u = behind_the_shooter(env)
    arm(env, 1, G.PG, ammo=150)
    env.ra[:] = False
    hist = []
    most = 0
    for k in range(22):
        hist.append((env.rp[1].copy(), env.rv[1].copy(), env.ra[1].copy(), env.rw[1].copy()))
        o = T.step(env, act=shoot(env, 1))[0]
        if k < 6:
            continue
        P, V, A, W = hist[-4]
        live = np.nonzero(A & env.ra[1] & (env.rage[1] >= 4 * D - 1e-4))[0]      # (flown 100 ms and alive then and now)
        order = live[np.argsort(np.linalg.norm(P[live] - env.state[0, :3], axis=1))]
        shown = 0
        for j, nm in enumerate(ORD):
            got_p = np.array([T.v(o, "projectiles", "{} enemy projectile: position {}".format(nm, c)) for c in ("forward", "left", "up")])
            got_v = np.array([T.v(o, "projectiles", "{} enemy projectile: velocity {}".format(nm, c)) for c in ("forward", "left", "up")])
            kind = [T.v(o, "projectiles", "{} enemy projectile: is a {}".format(nm, c)) for c in ("rocket", "grenade", "plasma")]
            if j >= len(order):
                assert not any(kind) and np.all(got_p == 0) and np.all(got_v == 0), (k, nm)
                continue
            shown += 1
            q = order[j]
            assert np.abs(got_p - turn(env, 0, P[q] - env.state[0, :3]) / 1000).max() < 0.002, (k, nm, got_p)
            assert np.abs(got_v - turn(env, 0, V[q]) / 1000).max() < 0.002
            assert kind == [0.0, 0.0, 1.0]
        most = max(most, shown)
    assert most >= 2


def test_projectiles_closest_pass(env):
    """'seconds until it passes closest to him' and 'how close it passes': a rocket fired to pass 60 units beside him from 500 off:
    the time to its closest pass / 2 (as if both kept their speed) and its distance then in splash radii (120) / 3; 'a grenade's
    fuse left' 0 for a rocket"""
    T.alive(env)
    a, b = T.open_pair(env, 480, 560)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 20])
    side = np.cross(a - b, [0, 0, 1.0]) / np.linalg.norm(np.cross(a - b, [0, 0, 1.0]))
    T.look_at(env, 1, a + side * 60 + [0, 0, 0])
    env.hp[:] = 200.0
    env.ra[:] = False
    T.step(env, 8)
    arm(env, 1, G.RL)
    rows = []
    for k in range(10):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        if T.v(o, "projectiles", "nearest enemy projectile: is a rocket") == 1.0:
            rows.append((T.v(o, "projectiles", "nearest enemy projectile: seconds until it passes closest to him"),
                         T.v(o, "projectiles", "nearest enemy projectile: how close it passes"),
                         T.v(o, "projectiles", "nearest enemy projectile: a grenade's fuse left"),
                         T.v(o, "projectiles", "nearest enemy projectile: position forward") * 1000))
    assert rows
    t2, near, fuse, fwd = rows[0]
    assert fuse == 0.0
    assert near == pytest.approx(60.0 / 120 / 3, abs=0.05)
    assert t2 * 2 == pytest.approx(fwd / 1000.0, abs=0.06)


def test_projectiles_grenade_fuse(env):
    """'a grenade's fuse left': (2.5 s - its age, 100 ms old) / 2.5 for an enemy grenade he has followed since it left"""
    T.alive(env)
    p, u = behind_the_shooter(env)
    arm(env, 1, G.GL)
    env.ra[:] = False
    got = []
    for k in range(20):
        o = T.step(env, act=shoot(env, 1) if k == 0 else None)[0]
        if T.v(o, "projectiles", "nearest enemy projectile: is a grenade") == 1.0:
            age = float(env.rage[1][env.ra[1] & (env.rw[1] == G.GL)].max())
            got.append((T.v(o, "projectiles", "nearest enemy projectile: a grenade's fuse left"), age))
    assert got
    for fuse, age in got:
        assert fuse == pytest.approx((2.5 - (age - 4 * D)) / 2.5, abs=0.02)


def test_projectiles_his_own(env):
    """his own nearest two projectiles in view, as they are now: place and velocity turned to his facing (thousands), kind"""
    T.alive(env)
    p, u = behind_the_shooter(env)
    T.place(env, 0, p - u * 150, yaw=math.degrees(math.atan2(u[1], u[0])))
    T.place(env, 1, p + u * 2000)
    arm(env, 0, G.PG, ammo=150)
    env.ra[:] = False
    o = T.step(env, 6, act=shoot(env, 0))[0]
    live = np.nonzero(env.ra[0])[0]
    order = live[np.argsort(np.linalg.norm(env.rp[0, live] - env.state[0, :3], axis=1))]
    for j, nm in enumerate(("his own nearest", "his own second nearest")):
        q = order[j]
        got_p = np.array([T.v(o, "projectiles", "{} projectile: position {}".format(nm, c)) for c in ("forward", "left", "up")])
        got_v = np.array([T.v(o, "projectiles", "{} projectile: velocity {}".format(nm, c)) for c in ("forward", "left", "up")])
        assert np.abs(got_p - turn(env, 0, env.rp[0, q] - env.state[0, :3]) / 1000).max() < 0.002
        assert np.abs(got_v - turn(env, 0, env.rv[0, q]) / 1000).max() < 0.002
        assert T.v(o, "projectiles", nm + " projectile: is a plasma") == 1.0


# ---------------------------------------------------------------- dropped weapon
def test_dropped_weapon(env, duel):
    """the enemy dies holding the rocket launcher in his view: the weapon he leaves lies 30 s; 'a dropped weapon is in view' 1,
    its place, 'is a rocket launcher' 1, 'time left' near 1 (he knew of the death: he was the killer)"""
    a, b = duel
    env.has[1, G.RL] = True
    env.ammo[1, G.RL] = 10
    env.weapon[1] = G.RL
    env.hp[1] = 10.0
    arm(env, 0, G.RG)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    o = T.step(env, act=shoot(env, 0))[0]
    assert env.hp[1] <= 0 and env.drop_w[0, 0] == G.RL
    dp = env.drop_pos[0, 0].astype(np.float64)
    N = T.standing_spots(env)
    q = next(x for x in N if 150 < np.linalg.norm(x - dp) < 900 and T.clear(env, x + [0, 0, 26], dp))
    T.place(env, 0, q)
    T.look_at(env, 0, dp)
    o = T.step(env, 6)[0]
    assert T.v(o, "dropped weapon", "a dropped weapon is in view") == 1.0
    assert T.v(o, "dropped weapon", "the dropped weapon is a rocket launcher") == 1.0
    assert T.v(o, "dropped weapon", "the dropped weapon is a railgun") == 0.0
    assert T.v(o, "dropped weapon", "the dropped weapon is a lightning gun") == 0.0
    assert T.v(o, "dropped weapon", "the dropped weapon's time left") == pytest.approx(1.0 - 7 * D / 30, abs=0.02)
    r = turn(env, 0, dp - env.state[0, :3]) / 1000
    got = np.array([T.v(o, "dropped weapon", "nearest dropped weapon in view: " + c) for c in ("forward", "left", "up")])
    assert np.abs(got - r).max() < 0.001
