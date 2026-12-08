"""Every output does what its name says. The action's columns (game_base2.ACTION_DIMS): forward / back, strafe, jump / crouch,
turn (61 speeds, game_base1.TURN), pitch (35, PITCH), fire, weapon key (none or one of nine), walk, zoom, lift the mouse, the
intention (17 goals, INTENTS), his legs (the movement network drives), his way (3). Each is pressed on Aerowalk from a known
state and its effect measured; each goal is followed by its own way (the intention's 'next step' inputs) to where it leads.
Feeds: whether the outputs a network is given do what their names say (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import findings as F
from tests.names import game as T
from tests import known_faults as K

G = T.E()
D = G.DT


@pytest.fixture
def spot(env):
    T.alive(env)
    a, _ = T.open_pair(env, 300, 600)
    N = T.standing_spots(env)
    b = N[np.linalg.norm(N - a, axis=1).argmax()]           # the enemy as far off as the map allows
    T.place(env, 1, b)
    T.place(env, 0, a, yaw=0.0)
    env.pitch[0] = 0.0
    env.hp[:] = 100.0
    T.step(env, 6)
    return a


def act(env, **cols):
    a = T.null(env)
    for c, v in cols.items():
        a[0, COL[c]] = v
    return a


COL = dict(fwd=0, side=1, vert=2, turn=3, pitch=4, fire=5, weapon=6, walk=7, zoom=8, lift=9, intent=10, legs=11, way=12)


def open_run(env, spot):
    """a facing from spot along which he can run 300 units"""
    for yaw in range(0, 360, 15):
        y = math.radians(yaw)
        e = spot + [0, 0, 0]
        if T.clear(env, e, e + [400 * math.cos(y), 400 * math.sin(y), 0]):
            return float(yaw)
    raise AssertionError("no open way")


# ---------------------------------------------------------------- the movement keys
@pytest.mark.parametrize("col,val,ang", [("fwd", 2, 0.0), ("fwd", 0, 180.0), ("side", 0, 90.0), ("side", 2, -90.0)])
def test_move_keys(env, spot, col, val, ang):
    """forward (2) moves him along his facing, back (0) against it, strafe 0 to his left, 2 to his right; 1 none"""
    yaw = open_run(env, spot) - ang
    T.place(env, 0, spot, yaw=yaw)
    T.step(env, 2)
    p0 = env.state[0, :3].copy()
    T.step(env, 12, act=act(env, **{col: val}))
    d = env.state[0, :3] - p0
    want = math.radians(yaw + ang)
    assert np.hypot(d[0], d[1]) > 60
    assert math.cos(math.atan2(d[1], d[0]) - want) > math.cos(math.radians(10))


def test_no_key_no_move(env, spot):
    T.place(env, 0, spot)
    T.step(env, 2)
    p0 = env.state[0, :3].copy()
    T.step(env, 12)
    assert np.linalg.norm(env.state[0, :3] - p0) < 1.0


def test_jump_and_crouch(env, spot):
    """jump (1): he leaves the ground upward; crouch (2): he crouches (and runs slower)"""
    T.place(env, 0, spot)
    T.step(env, 3)
    z0 = env.state[0, 2]
    zs = []
    for k in range(10):
        T.step(env, act=act(env, vert=1) if k < 2 else None)
        zs.append(env.state[0, 2])
    assert max(zs) > z0 + 20
    T.step(env, 40)
    T.step(env, 5, act=act(env, vert=2))
    assert bool(env.duck[0])
    yaw = open_run(env, spot)
    T.place(env, 0, spot, yaw=yaw)
    T.step(env, 20, act=act(env, vert=2, fwd=2))
    crouched = np.hypot(*env.state[0, 3:5])
    T.place(env, 0, spot, yaw=yaw)
    T.step(env, 20, act=act(env, fwd=2))
    assert crouched < 0.6 * np.hypot(*env.state[0, 3:5])


def test_walk(env, spot):
    """walk (1): the movement keys at walking strength (58 of 127: about 146 units a second, under running's 320)"""
    yaw = open_run(env, spot)
    T.place(env, 0, spot, yaw=yaw)
    T.step(env, 20, act=act(env, fwd=2, walk=1))
    walk = np.hypot(*env.state[0, 3:5])
    T.place(env, 0, spot, yaw=yaw)
    T.step(env, 20, act=act(env, fwd=2))
    run = np.hypot(*env.state[0, 3:5])
    assert 120 < walk < 170 and run > 300


# ---------------------------------------------------------------- the mouse
def hold_turn(env, spot, col, k, frames):
    T.place(env, 0, spot, yaw=0.0)
    env.pitch[0] = 0.0
    T.step(env, 2)
    env.pad[0] = 0.0
    out = []
    a = act(env, **{col: k})
    for _ in range(frames):
        y0, p0 = float(env.yaw[0]), float(env.pitch[0])
        env.step(a)
        out.append(((float(env.yaw[0]) - y0 + 180) % 360 - 180) if col == "turn" else float(env.pitch[0]) - p0)
    return np.array(out)


@pytest.mark.parametrize("k", range(len(G.TURN)))
def test_turn(env, spot, k):
    """turn index k turns his view TURN[k] degrees a frame (+ left), reached through the hand's inertia, capped at TURN_CAP (30
    deg a frame), within the hand's noise (5% of the movement + 0.015 deg a frame); 0 turns nothing"""
    t = float(G.TURN[k])
    cap = min(abs(t), G.TURN_CAP) * np.sign(t)
    frames = 30 if abs(t) <= 6 else max(10, int(250 / abs(cap)))
    r = hold_turn(env, spot, "turn", k, frames)
    rate = r[-4:].mean()
    if t == 0:
        assert abs(r).sum() < 1.0
        return
    assert np.sign(r.sum()) == np.sign(t)
    tol = 0.08 * abs(cap) + 0.06 if abs(t) <= 6 else 0.25 * abs(cap)
    assert rate == pytest.approx(cap, abs=tol), (t, r.round(3).tolist())


@pytest.mark.parametrize("k", range(len(G.PITCH)))
def test_pitch(env, spot, k):
    """pitch index k moves his view PITCH[k] degrees a frame (+ down), through the same hand; held within 89 deg up or down"""
    t = float(G.PITCH[k])
    frames = 30 if abs(t) <= 3 else max(6, int(60 / abs(t)))
    r = hold_turn(env, spot, "pitch", k, frames)
    if t == 0:
        assert abs(r).sum() < 1.0
        return
    assert np.sign(r.sum()) == np.sign(t)
    if abs(t) <= 3:
        assert r[-4:].mean() == pytest.approx(t, abs=0.08 * abs(t) + 0.06), r.round(3).tolist()
    assert abs(float(env.pitch[0])) <= 89.0


def test_turn_pad_and_lift(env, spot):
    """lift the mouse (1) with his hand off the pad's middle: the mouse is in the air for a moment (the view does not turn) and is
    set down in the middle"""
    hold_turn(env, spot, "turn", int(np.argmin(np.abs(G.TURN - 4.0))), 20)
    assert abs(env.pad[0]) > 0.15 * G.PAD_DEG / 2
    y0 = float(env.yaw[0])
    T.still(env)
    env.pad[0] = 120.0
    env.step(act(env, lift=1, turn=int(np.argmin(np.abs(G.TURN - 4.0)))))
    assert env.pad_lift[0] > 0
    a = act(env, turn=int(np.argmin(np.abs(G.TURN - 4.0))))
    ys = []
    for _ in range(int(env.pad_lift[0])):
        y1 = float(env.yaw[0])
        env.step(a)
        ys.append(abs((float(env.yaw[0]) - y1 + 180) % 360 - 180))
    assert max(ys) < 0.5 and env.pad[0] == pytest.approx(0.0, abs=5.0)


# ---------------------------------------------------------------- fire and the weapon key
def test_fire(env, spot):
    """fire (1) shoots the weapon in his hand: the machine gun's ammo goes down by one a shot, a shot every 0.1 s while held"""
    env.has[0, G.MG] = True
    env.weapon[0] = G.MG
    env.ammo[0, G.MG] = 100
    env.cool[0] = env.fire_cd[0] = 0.0
    env.fire_last[0] = False
    env.mouse_hold[0, 0] = 10
    T.step(env, 20, act=act(env, fire=1))
    assert 100 - env.ammo[0, G.MG] in (4, 5, 6)              # (refire 0.1 s: a shot every 4 frames)
    n0 = env.ammo[0, G.MG]
    T.step(env, 20)
    assert env.ammo[0, G.MG] >= n0 - 1


@pytest.mark.parametrize("k", range(1 + G.NW))
def test_weapon_key(env, spot, k):
    """weapon key k: 0 keeps the weapon in hand; k switches to weapon k - 1 when he owns it, and does nothing when he does not"""
    env.has[0, :] = False
    env.has[0, G.MG] = True
    env.weapon[0] = G.MG
    T.step(env, 6)
    if k == 0:
        T.step(env, 3, act=act(env, weapon=0))
        assert env.weapon[0] == G.MG
        return
    w = k - 1
    T.step(env, 6, act=act(env, weapon=k))
    assert env.weapon[0] == G.MG
    env.has[0, w] = True
    env.ammo[0, w] = 10
    T.step(env, 6, act=act(env, weapon=k))
    assert env.weapon[0] == w


@pytest.mark.xfail(strict=True, reason=F.text("zoom output does nothing"))
def test_zoom(env, spot):
    """zoom (1): his view narrows to ZOOM (0.4)"""
    T.step(env, 10, act=act(env, zoom=1))
    assert bool(env.zoom[0])


@pytest.mark.xfail(strict=True, reason=F.text("way output does nothing"))
def test_way_output(env, spot):
    """his way (0 the shortest, 1 the second, 2 the third): the choice is read"""
    T.step(env, 3, act=act(env, way=2, intent=G.INTENTS.index("MH")))
    assert env.way[0] == 2


# ---------------------------------------------------------------- his legs
def test_legs_switch(env, spot):
    """his legs (1): the switch to the movement network turns on at its next reading (every LEGS_EVERY 4 frames) and stays on while
    asked; asked no more, it turns off after LEGS_OFF (2) readings. (Whether the network then moves him is not shown here: from
    this test's spots it gave no choice: tests/names/__init__.py's report lists it as not covered)"""
    T.place(env, 0, spot)
    lab = G.INTENTS.index("MH")
    choose(env, lab)
    T.step(env, 5, act=act(env, legs=1, intent=lab))
    assert bool(env.legs[0])
    T.step(env, 12, act=act(env, legs=0, intent=lab))
    assert not bool(env.legs[0])


# ---------------------------------------------------------------- the intention: each goal leads where its name says
def choose(env, k, frames=60):
    """he asks for goal k, standing, until it is read (the intention is read once a second, staggered) -> the last inputs"""
    for _ in range(frames):
        o = env.step(act(env, intent=k))[0]
        if int(env.intent[0]) == k:
            break
    return o


def way_end(env, k, own=False):
    """the route goal his goal k means from where he stands (game_targets._trip_goal) and the walking graph followed from his node
    by its next steps: -> (the goal's place, the last node's place, the seconds to go along the chain). own: on the field his ways
    come from (the map's open jumps where it has them: game_targets._alt), else the walking map's"""
    R = env.route
    if own:
        R = next((ways for on, ways in env._alt() if on[0]), env.route)
    node = int(R.locate(env.state[:1, :3])[0])
    g = int(env._trip_goal(np.array([k] + [0] * (env.n - 1)), np.array([node] * env.n), None if R is env.route else R,
                           who=np.arange(env.n))[0])
    assert g >= 0
    R = env._ways_rows(R)                                    # (3.0d, ENEMY_WAY: a hunting seat's goal is a row added for the frame)
    chain, t = [node], [float(R.T[g, node])]
    while R.walk[g, chain[-1]] >= 0 and len(chain) < 5000:
        chain.append(int(R.walk[g, chain[-1]]))
        t.append(float(R.T[g, chain[-1]]))
    return np.asarray(R.goals[g], np.float64), np.asarray(R.nodes[chain[-1]], np.float64), np.array(t)


ITEM_GOALS = [g for g in G.INTENTS if g in ("MH", "RA", "RL", "RG", "LG", "YA", "YA2")]


@pytest.mark.parametrize("goal", ITEM_GOALS)
def test_intention_item_goal_leads_to_it(env, spot, goal):
    """the goal '<item>' (the mega, the red armor, rockets, rail, lightning, the yellow armors): it is read as his goal; its way's
    goal is that item's place (the nearest of its kind by the way) and the walking graph's next steps from where he stands reach
    it, the seconds to go falling at every step; the 'next step' input points at the first step"""
    if goal not in env.route_goal:
        pytest.skip("the map has no " + goal)
    k = G.INTENTS.index(goal)
    env.intent[0] = 0
    env.intent_done[0] = True
    o = choose(env, k)
    assert int(env.intent[0]) == k
    end, last, t = way_end(env, k)
    it = env.route_item[env.route_goal.index(goal)]
    kin = [np.asarray(env.item_pos[j], np.float64) for j in range(env.nI) if env.item_def[j][4] == env.item_def[it][4]
           and env.item_def[j][:2] == env.item_def[it][:2]]
    assert min(np.linalg.norm(end[:2] - q[:2]) for q in kin) < 32.0
    assert np.linalg.norm(last[:2] - end[:2]) < 64.0
    assert np.all(np.diff(t) < 0)
    assert T.v(o, "intention", "chosen way: travel time") > 0


def test_intention_none(env, spot):
    """the goal 'none': no way (the travel time and next step inputs 0)"""
    env.intent[0] = 0
    env.intent_done[0] = True
    o = choose(env, 0)
    assert int(env.intent[0]) == 0
    assert T.v(o, "intention", "chosen way: travel time") == 0.0 and T.v(o, "intention", "going for none") == 1.0


def enemy_seen_away_from_goals(env):
    """the enemy at a spot 300 units or more from every item and holding place, seen by him a moment before"""
    N = T.standing_spots(env)
    goals = np.concatenate([np.asarray(env.item_pos, np.float64), np.asarray(env.hold_pos, np.float64).reshape(-1, 3)])
    far = N[np.linalg.norm(N[:, None, :] - goals[None], axis=2).min(1) > 300]
    for b in far:
        near = [q for q in N if 500 < np.linalg.norm(q - b) < 900 and T.clear(env, q + [0, 0, 26], b + [0, 0, 26])]
        if near:
            a = near[0]
            T.place(env, 0, a)
            T.place(env, 1, b)
            T.look_at(env, 0, b + [0, 0, 4])
            T.step(env, 12)
            T.look_at(env, 0, a + (a - b))
            return a, b
    raise AssertionError("no such spot")


def test_intention_enemy_leads_to_a_goal_row(env, spot):
    """what the goal 'EN' does (the known fault's own test): its way ends at an item's or a holding place's goal, the one nearest
    in seconds to where he believes the enemy is; his ENEMY_WAY off (3.0c's value)"""
    env.set_seat_values([0], {"ENEMY_WAY": False})
    a, b = enemy_seen_away_from_goals(env)
    k = G.INTENTS.index("EN")
    env.intent[0] = 0
    env.intent_done[0] = True
    o = choose(env, k)
    assert int(env.intent[0]) == k and T.v(o, "intention", "his intention is the enemy") == 1.0
    end, last, t = way_end(env, k)
    goals = np.concatenate([np.asarray(env.item_pos, np.float64), np.asarray(env.hold_pos, np.float64).reshape(-1, 3)])
    assert np.linalg.norm(goals[:, :2] - end[:2], axis=1).min() < 32.0
    env.set_seat_values([0], {"ENEMY_WAY": True})


def test_intention_enemy_leads_to_him(env, spot):
    """the goal 'EN' (the enemy), his ENEMY_WAY on (3.0d, the settings file's): its goal is where he believes the enemy is (within 200
    units), the enemy standing 300 units or more from every item and holding place, and the walking graph's next steps end at the
    standing point nearest that place among those his ways reach (game/enemy_way.py; the ways' table, game/ways_between.py)"""
    env.set_seat_values([0], {"ENEMY_WAY": True})
    a, b = enemy_seen_away_from_goals(env)
    env.intent[0] = 0
    env.intent_done[0] = True
    choose(env, G.INTENTS.index("EN"))
    end, last, t = way_end(env, G.INTENTS.index("EN"), own=True)
    R = next((ways for on, ways in env._alt() if on[0]), env.route)
    W, _ = env._en_tables(R)
    here = int(np.asarray(W.nearest_point(env.state[:1, :3]))[0])
    reach = W.T[:, here] < 1e8
    nodes = np.asarray(R.nodes, np.float64)
    want = nodes[int(np.argmin(np.where(reach, (((nodes - end) * np.array([1.0, 1.0, 2.0])) ** 2).sum(1), np.inf)))]
    assert np.linalg.norm(end - b) < 200.0 and np.linalg.norm(last - want) < 1e-3 and np.all(np.diff(t) < 0)


@pytest.mark.xfail(strict=True, reason=K.text("the enemy goal leads to an item"))
def test_intention_enemy_leads_to_him_at_30c(env, spot):
    """the same, his ENEMY_WAY off (3.0c's value): the way leads to an item or holding place, not to him"""
    env.set_seat_values([0], {"ENEMY_WAY": False})
    try:
        a, b = enemy_seen_away_from_goals(env)
        env.intent[0] = 0
        env.intent_done[0] = True
        choose(env, G.INTENTS.index("EN"))
        end, last, t = way_end(env, G.INTENTS.index("EN"))
        assert np.linalg.norm(end - b) < 200.0
    finally:
        env.set_seat_values([0], {"ENEMY_WAY": True})


@pytest.mark.parametrize("j", range(8))
def test_intention_holding_place_leads_to_it(env, spot, j):
    """the goal 'H<j+1>' (the map's holding places, the pros' file): read as his goal; its way's goal is that place and the walking
    graph's next steps reach it"""
    if j >= env.hold_n:
        pytest.skip("the map has {} holding places".format(env.hold_n))
    k = G.INTENTS.index("H{}".format(j + 1))
    env.intent[0] = 0
    env.intent_done[0] = True
    choose(env, k)
    assert int(env.intent[0]) == k
    end, last, t = way_end(env, k)
    assert np.linalg.norm(end[:2] - env.hold_pos[j][:2]) < 32.0
    assert np.linalg.norm(last[:2] - end[:2]) < 64.0 and np.all(np.diff(t) < 0)
