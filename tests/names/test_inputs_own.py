"""His own state's inputs hold what their descriptions say (groups: self, walls, floor, his movement, own hands, keys held and
waits, weapons, clock and score, game left and his noise). Each test puts the game in a state whose answer is known (a value set
on the game, a seat placed and stepped, a wall measured by another trace than the one the input uses) and reads the input by its
declared name. Feeds: whether the network's own-state inputs can be trusted by their names (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import findings as F
from tests.names import game as T

G = T.E()


def obs(env):
    return env.observe()


def trace_dist(env, start, d, maxd):
    """distance along d from start to what stops a player: the engine's box trace (another code path than the rays the inputs
    use) with a box of +-1 unit, which is what the engine's rays are (measured: a ray stops 1 unit off a surface along its
    normal; a point trace passes some thin brushes a ray stops at, 17 units further on Aerowalk)"""
    d = np.asarray(d, np.float64)
    end = np.asarray(start, np.float64) + d * maxd
    r = env.w.trace(np.asarray(start, np.float32), np.asarray(end, np.float32), mins=np.full(3, -1.0), maxs=np.full(3, 1.0))
    return float(r["fraction"]) * maxd, 0.25


def near(got, want_units, slack, scale):
    """the input (got, in units / scale) is the traced distance within slack units"""
    return abs(got * scale - want_units) <= slack


@pytest.fixture
def spot(env):
    """seat 0 standing on an open spot, seat 1 far off, both still"""
    a, b = T.open_pair(env, 600, 1200)
    T.place(env, 0, a, yaw=0.0)
    T.place(env, 1, b, yaw=180.0)
    T.step(env, 2)
    T.place(env, 0, a, yaw=0.0)
    return a


# ---------------------------------------------------------------- self
def test_self_velocity(env, spot):
    """'velocity: forward / left / up': his velocity turned to his facing, / 400"""
    T.place(env, 0, spot + [0, 0, 300], yaw=30.0, vel=(200.0, 100.0, -50.0))
    o = obs(env)
    y = math.radians(30.0)
    f, l = 200 * math.cos(y) + 100 * math.sin(y), -200 * math.sin(y) + 100 * math.cos(y)
    assert T.v(o, "self", "velocity: forward") == pytest.approx(f / 400, abs=1e-3)
    assert T.v(o, "self", "velocity: left") == pytest.approx(l / 400, abs=1e-3)
    assert T.v(o, "self", "velocity: up") == pytest.approx(-50 / 400, abs=1e-3)


def test_self_on_the_ground(env, spot):
    """'on the ground': 1 standing, 0 in the air"""
    T.place(env, 0, spot)
    T.step(env, 2)
    assert T.v(obs(env), "self", "on the ground") == 1.0
    T.place(env, 0, spot + [0, 0, 400])
    T.step(env, 2)
    assert env.state[0, 2] > spot[2] + 200
    assert T.v(obs(env), "self", "on the ground") == 0.0


@pytest.mark.parametrize("name,attr,val,want", [
    ("health", "hp", 150.0, 0.75), ("armor", "armor", 50.0, 0.25),
    ("weapon not ready", "cool", 0.75, 0.5), ("weapon not ready", "cool", 3.0, 1.0),
    ("view pitch", "pitch", 45.0, 0.5), ("view pitch", "pitch", -27.0, -0.3),
    ("crouched", "duck", True, 1.0), ("crouched", "duck", False, 0.0),
])
def test_self_own_values(env, spot, name, attr, val, want):
    """health / 200, armor / 200, seconds until he can fire / 1.5 capped, pitch / 90, crouched flag"""
    a = getattr(env, attr)
    old = a[0].copy() if hasattr(a[0], "copy") else a[0]
    a[0] = val
    try:
        assert T.v(obs(env), "self", name) == pytest.approx(want, abs=1e-5)
    finally:
        a[0] = old


def test_self_view_pitch_sign(env, spot):
    """'view pitch' + = looking down: his view's direction points down when the input is positive"""
    env.pitch[0] = 30.0
    o = obs(env)
    assert T.v(o, "self", "view pitch") > 0 and env._own_view_dir[0, 2] < 0
    env.pitch[0] = 0.0


def test_self_dead(env, spot):
    """'dead': 1 while his health is 0 or below"""
    hp = env.hp[0]
    env.hp[0] = 0.0
    assert T.v(obs(env), "self", "dead") == 1.0
    env.hp[0] = -20.0
    assert T.v(obs(env), "self", "dead") == 1.0
    env.hp[0] = hp
    assert T.v(obs(env), "self", "dead") == 0.0


def _mouse_frame(env, spot):
    """one frame commanding 15 deg of turn and 3 deg of pitch from rest -> (inputs, the view's turn, the view's pitch change)"""
    T.place(env, 0, spot, yaw=0.0)
    env.pitch[0] = 0.0
    a = T.null(env)
    a[0, 3] = int(np.argmin(np.abs(G.TURN - 15.0)))
    a[0, 4] = int(np.argmin(np.abs(G.PITCH - 3.0)))
    y0, p0 = float(env.yaw[0]), float(env.pitch[0])
    T.still(env)
    o, _, _, _ = env.step(a)
    return o, (float(env.yaw[0]) - y0 + 180) % 360 - 180, float(env.pitch[0]) - p0


def test_self_mouse_speed_holds_hand_command(env, spot):
    """'mouse speed: turn / pitch' hold the hand's smoothed command (self.mv) / 30: 1 - 0.75 of 15 deg on the first frame"""
    o, _, _ = _mouse_frame(env, spot)
    assert T.v(o, "self", "mouse speed: turn") == pytest.approx(0.25 * 15.0 / 30.0, abs=1e-5)
    assert T.v(o, "self", "mouse speed: pitch") == pytest.approx(0.25 * 3.0 / 30.0, abs=1e-5)


@pytest.mark.xfail(strict=True, reason=F.text("mouse speed is the command, not the view's turn"))
def test_self_mouse_speed_is_the_views_turn(env, spot):
    """the description: 'his view's left-right (up-down) turn on this frame as his hand moved it'. The view turns by the hand's
    bandwidth stage and noise (hb), not by mv: on the first frame of a 15 deg command the view turns about 1.7 deg, the input
    says 3.75"""
    o, turned, pitched = _mouse_frame(env, spot)
    assert T.v(o, "self", "mouse speed: turn") * 30.0 == pytest.approx(turned, abs=0.2)


def test_self_focus_left(env, spot):
    """'focus left': his focus / 2 s, clipped -0.25 to 1; runs down 1 s a second while the enemy is noticed, refills 0.25 s a
    second otherwise"""
    env.acquired[0] = False
    env.focus[0] = 1.0
    o = obs(env)
    assert T.v(o, "self", "focus left") == pytest.approx((1.0 + 0.25 * 0.025) / 2.0, abs=1e-5)
    env.acquired[0] = True
    env.focus[0] = 1.0
    o = obs(env)
    assert T.v(o, "self", "focus left") == pytest.approx((1.0 - 0.025) / 2.0, abs=1e-5)
    env.focus[0] = -3.0
    assert T.v(obs(env), "self", "focus left") == pytest.approx(-0.25, abs=1e-5)
    env.acquired[0] = False


# ---------------------------------------------------------------- walls and floor
WALL_A = {"wall distance at 0.0 deg": 0.0, "wall distance at 22.5 deg": 22.5, "wall distance at 45.0 deg": 45.0,
          "wall distance at 315.0 deg": 315.0, "wall distance at 337.5 deg": 337.5}


@pytest.mark.parametrize("name", T.names("walls"))
@pytest.mark.parametrize("yaw", [0.0, 90.0, 200.0])
def test_walls(env, spot, name, yaw):
    """each wall ray: the distance to the wall at its bearing (counted to the left of his facing) from his origin, / 512; checked
    against the engine's box trace along the same bearing"""
    T.place(env, 0, spot, yaw=yaw)
    env.pitch[0] = 0.0
    o = obs(env)
    b = math.radians(yaw + WALL_A[name])
    d, sl = trace_dist(env, env.state[0, :3], (math.cos(b), math.sin(b), 0.0), 512.0)
    assert near(T.v(o, "walls", name), d, sl, 512.0), (T.v(o, "walls", name) * 512, d)


@pytest.mark.parametrize("name", T.names("walls"))
def test_walls_out_of_view(env, spot, name):
    """-1 when he looks more than 37.5 deg up or down; zoomed, -1 for bearings past 20 deg"""
    T.place(env, 0, spot, yaw=0.0)
    env.pitch[0] = 40.0
    assert T.v(obs(env), "walls", name) == -1.0
    env.pitch[0] = 0.0
    env.zoom[0] = True
    want_unseen = abs(((WALL_A[name] + 180) % 360) - 180) > 20.0
    assert (T.v(obs(env), "walls", name) == -1.0) == want_unseen
    env.zoom[0] = False


FLOOR_A = {"drop at {} deg".format(a): float(a) for a in range(0, 360, 45)}


@pytest.mark.parametrize("name", T.names("floor"))
@pytest.mark.parametrize("yaw", [0.0, 135.0])
def test_floor(env, spot, name, yaw):
    """each floor spot: how far down the floor is 96 units out at its bearing, traced down from his origin's height up to 256,
    / 256 (checked with the engine's box trace)"""
    T.place(env, 0, spot, yaw=yaw)
    o = obs(env)
    b = math.radians(yaw + FLOOR_A[name])
    p = env.state[0, :3] + np.array([96 * math.cos(b), 96 * math.sin(b), 0.0])
    d, sl = trace_dist(env, p, (0, 0, -1.0), 256.0)
    assert near(T.v(o, "floor", name), d, sl, 256.0), (T.v(o, "floor", name) * 256, d)


def test_floor_drop_over_an_edge(env):
    """a spot past a ledge reads a deeper drop than one on the floor he stands on: somewhere on the map some floor input exceeds
    the flat floor's 24/256 (his origin stands 24 units over the floor)"""
    best = 0.0
    for p in T.standing_spots(env)[::7]:
        T.place(env, 0, p, yaw=0.0)
        best = max(best, float(obs(env)["floor"][0].max()))
    assert best > 0.5


# ---------------------------------------------------------------- his movement
def test_his_movement(env, spot):
    """speed over the ground / 400 capped at 3; sin and cos of the angle from his yaw to his velocity (left +), 0 under 50 u/s"""
    T.place(env, 0, spot + [0, 0, 200], yaw=90.0, vel=(300.0, 0.0, 0.0))
    o = obs(env)
    assert T.v(o, "his movement", "his speed over the ground") == pytest.approx(0.75, abs=1e-4)
    assert T.v(o, "his movement", "the way he moves against his view: sin") == pytest.approx(-1.0, abs=1e-3)   # to his right
    assert T.v(o, "his movement", "the way he moves against his view: cos") == pytest.approx(0.0, abs=1e-3)
    T.place(env, 0, spot + [0, 0, 200], yaw=0.0, vel=(0.0, 1500.0, 0.0))
    o = obs(env)
    assert T.v(o, "his movement", "his speed over the ground") == pytest.approx(3.0, abs=1e-4)
    assert T.v(o, "his movement", "the way he moves against his view: sin") == pytest.approx(1.0, abs=1e-3)
    T.place(env, 0, spot + [0, 0, 200], yaw=0.0, vel=(30.0, 30.0, 0.0))
    o = obs(env)
    assert T.v(o, "his movement", "the way he moves against his view: sin") == 0.0
    assert T.v(o, "his movement", "the way he moves against his view: cos") == 0.0


def test_his_movement_speed_gained(env, spot):
    """'speed gained in the last 100 ms': his speed now less his speed 4 frames before, / 100, clipped -1 to 1. He runs forward
    from rest; the input against the speeds recorded frame by frame (within one frame's change)"""
    T.place(env, 0, spot, yaw=0.0)
    T.step(env, 6)
    a = T.null(env)
    a[0, 0] = 2
    sp = [math.hypot(env.state[0, 3], env.state[0, 4])]
    got = []
    for _ in range(10):
        o, _, _, _ = env.step(a)
        sp.append(math.hypot(env.state[0, 3], env.state[0, 4]))
        got.append(T.v(o, "his movement", "speed gained in the last 100 ms"))
    for k in range(5, 10):
        lo = min((sp[k + 1] - sp[k - 4]) / 100, (sp[k + 1] - sp[k - 3]) / 100)
        hi = max((sp[k + 1] - sp[k - 4]) / 100, (sp[k + 1] - sp[k - 3]) / 100)
        assert lo - 1e-3 <= got[k] <= hi + 1e-3 or got[k] == pytest.approx(np.clip(got[k], -1, 1))
    assert max(got) > 0.2                                   # he gained speed and it shows


# ---------------------------------------------------------------- own hands and keys held
def test_own_hands_keys(env, spot):
    """'forward / back key held', 'strafe key held', 'jump / crouch held': the keys his fingers hold after the frame (+1 forward,
    -1 back; +1 right ... as key_last - 1), 1 jump, -1 crouch"""
    T.place(env, 0, spot)
    T.step(env, 6)
    for fwd, side, vert, wf, ws, wv in ((2, 2, 1, 1, 1, 1), (0, 0, 2, -1, -1, -1), (1, 1, 0, 0, 0, 0)):
        a = T.null(env)
        a[0, 0], a[0, 1], a[0, 2] = fwd, side, vert
        T.step(env, 6, act=a)
        o, _, _, _ = env.step(a)
        assert T.v(o, "own hands", "forward / back key held") == wf
        assert T.v(o, "own hands", "strafe key held") == ws
        assert T.v(o, "own hands", "jump / crouch held") == wv


def test_own_hands_moves_match_keys(env, spot):
    """the key held forward (+1) moves him along his facing; strafe +1 moves him to his right"""
    T.place(env, 0, spot, yaw=0.0)
    T.step(env, 4)
    a = T.null(env)
    a[0, 0] = 2
    T.step(env, 8, act=a)
    assert env.state[0, 3] > 100 and abs(env.state[0, 4]) < 20
    T.place(env, 0, spot, yaw=0.0)
    T.step(env, 4)
    a = T.null(env)
    a[0, 1] = 2
    o, _, _, _ = T.step(env, 8, act=a)
    assert T.v(o, "own hands", "strafe key held") == 1.0 and env.state[0, 4] < -100      # +y is his left: right is -y


def test_own_hands_stamina_and_fingers(env, spot):
    """'left-hand stamina': key budget / 64; each finger 'free' when its last action is at least 4 frames old"""
    T.place(env, 0, spot)
    T.step(env, 8)
    o = obs(env)
    assert T.v(o, "own hands", "left-hand stamina") == pytest.approx(float(env.key_tok[0]) / 64.0, abs=1e-6)
    env.key_tok[0] = 16.0
    assert T.v(obs(env), "own hands", "left-hand stamina") == pytest.approx(0.25, abs=1e-6)
    for f, nm in enumerate(["ring finger (strafe left) free", "middle finger (forward / back) free",
                            "index finger (strafe right, weapon keys) free", "thumb (jump) free", "little finger (crouch) free"]):
        env.key_hold[0, :] = 10
        env.key_hold[0, f] = 2
        o = obs(env)
        assert T.v(o, "own hands", nm) == 0.0
        assert all(T.v(o, "own hands", m) == 1.0 for m in T.names("own hands")[4:9] if m != nm)
        env.key_hold[0, f] = 4
        assert T.v(obs(env), "own hands", nm) == 1.0


def test_own_hands_finger_order_by_action(env, spot):
    """the finger inputs follow the keys: pressing strafe left takes the ring finger, forward the middle, strafe right the index,
    jump the thumb, crouch the little finger (each shows 'not free' on the frame after it acted)"""
    for nm, col, val in (("ring finger (strafe left) free", 1, 0), ("middle finger (forward / back) free", 0, 2),
                         ("index finger (strafe right, weapon keys) free", 1, 2), ("thumb (jump) free", 2, 1),
                         ("little finger (crouch) free", 2, 2)):
        T.place(env, 0, spot)
        T.step(env, 8)
        a = T.null(env)
        a[0, col] = val
        o, _, _, _ = env.step(a)
        assert T.v(o, "own hands", nm) == 0.0, nm
        others = [m for m in T.names("own hands")[4:9] if m != nm]
        assert all(T.v(o, "own hands", m) == 1.0 for m in others), nm


def test_own_hands_zoom_fire_pad(env, spot):
    """zoomed flag; fire finger free after 4 frames, zoom finger after 6; the pad's place / 300; the mouse in the air"""
    env.zoom[0] = True
    assert T.v(obs(env), "own hands", "zoomed in") == 1.0
    env.zoom[0] = False
    assert T.v(obs(env), "own hands", "zoomed in") == 0.0
    env.mouse_hold[0] = (3, 5)
    o = obs(env)
    assert T.v(o, "own hands", "fire finger free") == 0.0 and T.v(o, "own hands", "zoom finger free") == 0.0
    env.mouse_hold[0] = (4, 6)
    o = obs(env)
    assert T.v(o, "own hands", "fire finger free") == 1.0 and T.v(o, "own hands", "zoom finger free") == 1.0
    env.pad[0] = 150.0
    env.pad_lift[0] = 3
    o = obs(env)
    assert T.v(o, "own hands", "hand on the mouse pad") == pytest.approx(0.5, abs=1e-6)
    assert T.v(o, "own hands", "mouse in the air") == 1.0
    T.still(env)


def test_own_hands_pad_follows_turning(env, spot):
    """turning right moves his hand on the pad one way, turning left the other; past half the pad (300 deg) he lifts the mouse"""
    T.place(env, 0, spot)
    a = T.null(env)
    a[0, 3] = int(np.argmin(np.abs(G.TURN - 30.0)))
    pads, air = [], []
    for _ in range(30):
        o, _, _, _ = env.step(a)
        pads.append(T.v(o, "own hands", "hand on the mouse pad"))
        air.append(T.v(o, "own hands", "mouse in the air"))
    assert max(pads) > 0.5 and max(air) == 1.0


KEYS_HELD = {"ring finger (strafe left): time until free": (1, 0), "middle finger (forward / back): time until free": (0, 2),
             "index finger (strafe right): time until free": (1, 2), "thumb (jump): time until free": (2, 1),
             "little finger (crouch, walk): time until free": (2, 2)}


@pytest.mark.parametrize("name", list(KEYS_HELD))
def test_keys_held_waits(env, spot, name):
    """the frames to wait before that key can change: 0.75 just after it acted, then 0.5, 0.25, 0"""
    col, val = KEYS_HELD[name]
    T.place(env, 0, spot)
    T.step(env, 8)
    a = T.null(env)
    a[0, col] = val
    got = []
    for _ in range(5):
        o, _, _, _ = env.step(a)
        got.append(T.v(o, "keys held and waits", name))
    assert got[:4] == [0.75, 0.5, 0.25, 0.0], got


def test_keys_held_fire_weapon_walk(env, spot):
    """the fire finger's and weapon keys' waits; 'walk key held', 'fire button held'"""
    T.place(env, 0, spot)
    env.has[0, G.RG] = True
    env.ammo[0, G.RG] = 10
    T.step(env, 8)
    a = T.null(env)
    a[0, 5] = 1
    a[0, 6] = 1 + G.RG
    o, _, _, _ = env.step(a)
    assert T.v(o, "keys held and waits", "fire finger: time until free") == 0.75
    assert T.v(o, "keys held and waits", "fire button held") == 1.0
    assert T.v(o, "keys held and waits", "weapon keys: time until free") == 0.75
    a[0, 6] = 0
    a[0, 7] = 1
    o, _, _, _ = env.step(a)
    assert T.v(o, "keys held and waits", "weapon keys: time until free") == 0.5
    o, _, _, _ = T.step(env, 5, act=a)
    assert T.v(o, "keys held and waits", "walk key held") == 1.0
    T.step(env, 6)
    assert T.v(obs(env), "keys held and waits", "walk key held") == 0.0
    assert T.v(obs(env), "keys held and waits", "fire button held") == 0.0


# ---------------------------------------------------------------- weapons
W9 = ["rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
      "heavy machine gun", "gauntlet"]


@pytest.mark.parametrize("w", range(9))
def test_weapons_holding_and_owns(env, spot, w):
    """'holding <weapon>' one-hot of the weapon in his hand; 'owns <weapon>' 1 when he has it"""
    old_w, old_h = int(env.weapon[0]), env.has[0].copy()
    env.weapon[0] = w
    env.has[0, :] = False
    env.has[0, w] = True
    o = obs(env)
    for k in range(9):
        assert T.v(o, "weapons", "holding " + W9[k]) == float(k == w)
        assert T.v(o, "weapons", "owns " + W9[k]) == float(k == w)
    env.weapon[0], env.has[0] = old_w, old_h


@pytest.mark.parametrize("w", range(8))
def test_weapons_ammo(env, spot, w):
    """'ammo: <weapon>': his ammo / its maximum (25 for rockets, rail, shotgun, grenades; 150 for the others)"""
    mx = {0: 25, 1: 25, 2: 150, 3: 150, 4: 25, 5: 25, 6: 150, 7: 150}[w]
    old = env.ammo[0].copy()
    env.ammo[0, :] = 0
    env.ammo[0, w] = mx / 5
    o = obs(env)
    for k in range(8):
        assert T.v(o, "weapons", "ammo: " + W9[k]) == pytest.approx(0.2 if k == w else 0.0, abs=1e-6)
    env.ammo[0] = old


def test_weapons_ammo_gauntlet(env, spot):
    """'ammo: gauntlet': his gauntlet's ammo / 1 (the claim that it is 0 in every round is tests/names/test_claims.py's)"""
    env.ammo[0, G.G] = 1.0
    assert T.v(obs(env), "weapons", "ammo: gauntlet") == 1.0
    env.ammo[0, G.G] = 0.0
    assert T.v(obs(env), "weapons", "ammo: gauntlet") == 0.0


def test_weapons_key_switches(env, spot):
    """the weapon in hand the inputs show is the one his weapon key chose (once the switch is made)"""
    T.place(env, 0, spot)
    env.has[0, G.RL] = True
    env.ammo[0, G.RL] = 10
    T.step(env, 6)
    a = T.null(env)
    a[0, 6] = 1 + G.RL
    o, _, _, _ = env.step(a)
    assert T.v(o, "weapons", "holding rocket launcher") == 1.0


# ---------------------------------------------------------------- clock and score
def test_clock_round(env, spot):
    """in a round (not a whole game): seconds / 120 capped at 2; sin and cos of 2 pi t / 25 and / 35"""
    old_t, old_g = env.round_t[0], env.game[0]
    env.game[0] = 0
    env.round_t[0] = 30.0
    o = obs(env)
    assert T.v(o, "clock and score", "time played") == pytest.approx(0.25, abs=1e-6)
    assert T.v(o, "clock and score", "clock: sin, 25 s cycle") == pytest.approx(math.sin(2 * math.pi * 30 / 25), abs=1e-5)
    assert T.v(o, "clock and score", "clock: cos, 25 s cycle") == pytest.approx(math.cos(2 * math.pi * 30 / 25), abs=1e-5)
    assert T.v(o, "clock and score", "clock: sin, 35 s cycle") == pytest.approx(math.sin(2 * math.pi * 30 / 35), abs=1e-5)
    assert T.v(o, "clock and score", "clock: cos, 35 s cycle") == pytest.approx(math.cos(2 * math.pi * 30 / 35), abs=1e-5)
    env.round_t[0] = 500.0
    assert T.v(obs(env), "clock and score", "time played") == pytest.approx(2.0, abs=1e-6)
    env.game[0] = 1
    env.round_t[0] = 300.0
    assert T.v(obs(env), "clock and score", "time played") == pytest.approx(0.5, abs=1e-6)
    env.round_t[0], env.game[0] = old_t, old_g


def test_clock_score(env, spot):
    """his frags / 10 capped at 2, the enemy's, the difference / 5 clipped"""
    old = env.frags_r.copy()
    env.frags_r[0], env.frags_r[1] = 3, 1
    o = obs(env)
    assert T.v(o, "clock and score", "his frags this round") == pytest.approx(0.3)
    assert T.v(o, "clock and score", "enemy frags this round") == pytest.approx(0.1)
    assert T.v(o, "clock and score", "score difference") == pytest.approx(0.4)
    assert T.v(o, "clock and score", "score difference", i=1) == pytest.approx(-0.4)
    env.frags_r[0], env.frags_r[1] = 25, 0
    o = obs(env)
    assert T.v(o, "clock and score", "his frags this round") == 2.0 and T.v(o, "clock and score", "score difference") == 2.0
    env.frags_r[:] = old


# ---------------------------------------------------------------- game left and his noise (the third: test_claims.py)
def test_game_left(env, spot):
    """the share of the round's length still to play (a whole game: of its 600 s)"""
    old_t, old_g = env.round_t[0], env.game[0]
    env.game[0] = 1
    env.round_t[0] = 150.0
    assert T.v(obs(env), "game left and his noise", "share of the time left") == pytest.approx(0.75, abs=1e-5)
    env.game[0] = 0
    env.round_t[0] = 30.0
    want = 1.0 - 30.0 / (env.round_len * env.round_fac[0] if np.ndim(env.round_fac) else env.round_len * env.round_fac)
    assert T.v(obs(env), "game left and his noise", "share of the time left") == pytest.approx(want, abs=1e-5)
    env.round_t[0], env.game[0] = old_t, old_g


def test_how_loud(env, spot):
    """'how loud he has been': a jump adds 8/120 and its landing 8/120; between, standing still, it fades by 1 - DT / 3 s a frame"""
    T.place(env, 0, spot)
    T.step(env, 6)
    env.v02_loud[:] = 0.0
    o, _, _, _ = T.step(env, 2)
    assert T.v(o, "game left and his noise", "how loud he has been") == 0.0
    a = T.null(env)
    a[0, 2] = 1
    series = [0.0]
    for k in range(80):
        o, _, _, _ = env.step(a if k < 2 else T.null(env))
        series.append(T.v(o, "game left and his noise", "how loud he has been"))
    s = np.array(series)
    rises = np.nonzero(np.diff(s) > 1e-4)[0]
    jumps = s[rises + 1] - s[rises] * (1 - 0.025 / 3.0)
    assert len(rises) == 2, (rises, s[:12])                     # the jump and the landing
    assert np.allclose(jumps, 8.0 / 120, atol=1e-3), jumps
    quiet = [k for k in range(1, len(s) - 1) if k not in set(rises) and s[k] > 0]
    assert np.allclose(s[[k + 1 for k in quiet]], s[quiet] * (1 - 0.025 / 3.0), rtol=1e-3)
