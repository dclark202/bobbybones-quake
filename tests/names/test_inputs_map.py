"""The map's, sight's and hearing's inputs hold what their descriptions say (groups: place, sight, sight rays close walls and cover,
map reader, his place on the map, hearing, sounds, and 'made a noise near a believed enemy'), on Aerowalk. Distances are checked with
the engine's box trace (another code path than the rays the inputs use; the engine's rays are +-1 unit boxes, measured in
test_inputs_own.py); his sight's rays are his senses' (SENSE_POINT, W-105: a thin line, as the settings file has it; a save made before it, as
3.0d's end, a +-1 unit box), each checked as both, seat by seat; teleporters and jump pads by using them; sounds by making them. Feeds: whether these inputs can be trusted by
their names (CARRY_PLAN stage 7)."""
import json
import math
import os

import numpy as np
import pytest

from tests.names import game as T

G = T.E()
D = G.DT


def turn(env, i, v):
    y = math.radians(float(env.yaw[i]))
    return np.array([math.cos(y) * v[0] + math.sin(y) * v[1], -math.sin(y) * v[0] + math.cos(y) * v[1], v[2]])


def dist(env, start, d, maxd, mask=None, half=1.0):
    d = np.asarray(d, np.float64) / np.linalg.norm(d)
    end = np.asarray(start, np.float64) + d * maxd
    kw = dict(mins=np.full(3, -half), maxs=np.full(3, half))
    if mask is not None:
        kw["mask"] = mask
    return float(env.w.trace(np.asarray(start, np.float32), np.asarray(end, np.float32), **kw)["fraction"]) * maxd


def view_dir(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])


@pytest.fixture
def here(env):
    T.alive(env)
    a, b = T.open_pair(env, 300, 600)
    N = T.standing_spots(env)
    T.place(env, 1, N[np.linalg.norm(N - a, axis=1).argmax()])
    T.place(env, 0, a, yaw=23.0)
    env.pitch[0] = 0.0
    env.zoom[:] = False
    T.step(env, 2)
    return a


# ---------------------------------------------------------------- place
def test_place_on_the_map(env, here):
    """'position on the map: x / y / z': his origin from -1 at the map's lowest bound to 1 at its highest"""
    lo, hi = [np.asarray(x, np.float64) for x in env.w.bounds()]
    o = env.observe()
    want = (env.state[0, :3] - lo) / (hi - lo) * 2 - 1
    got = [T.v(o, "place", "position on the map: " + c) for c in "xyz"]
    assert got == pytest.approx(list(want), abs=1e-4)


def test_place_spawn_points(env, here):
    """'spawn point 1..4': the four nearest of the map's spawn points (its info_player_deathmatch entities), nearest first, turned
    to his facing, thousands, clipped at 3"""
    sp = np.array([[float(x) for x in (e["origin"].split() if isinstance(e["origin"], str) else e["origin"])] for e in env.w.spawns()])
    o = env.observe()
    order = np.argsort(np.linalg.norm(sp - env.state[0, :3], axis=1))[:4]
    for j, k in enumerate(order):
        got = [T.v(o, "place", "spawn point {}: {}".format(j + 1, c)) for c in ("forward", "left", "up")]
        want = np.clip(turn(env, 0, sp[k] - env.state[0, :3]) / 1000, -3, 3)
        assert got[:2] == pytest.approx(list(want[:2]), abs=0.002)
        assert got[2] == pytest.approx(want[2], abs=0.04)


def test_place_teleporter(env, here):
    """'nearest teleporter entrance' and 'its exit': stepping into that entrance puts him at that exit"""
    o = env.observe()
    if not len(env.tele_in):
        assert T.v(o, "place", "map has a teleporter") == 0.0
        return
    assert T.v(o, "place", "map has a teleporter") == 1.0
    k = int(np.linalg.norm(np.asarray(env.tele_in) - env.state[0, :3], axis=1).argmin())
    got_in = np.array([T.v(o, "place", "nearest teleporter entrance: " + c) for c in ("forward", "left", "up")])
    got_out = np.array([T.v(o, "place", "nearest teleporter's exit: " + c) for c in ("forward", "left", "up")])
    assert np.abs(got_in - turn(env, 0, np.asarray(env.tele_in[k]) - env.state[0, :3]) / 1000).max() < 1e-4
    assert np.abs(got_out - turn(env, 0, np.asarray(env.tele_out[k]) - env.state[0, :3]) / 1000).max() < 1e-4
    T.place(env, 0, np.asarray(env.tele_in[k], np.float64))
    T.step(env, 4)
    assert np.linalg.norm(env.state[0, :2] - np.asarray(env.tele_out[k])[:2]) < 150.0


def test_place_jump_pad(env, here):
    """'nearest jump pad' and 'where the nearest jump pad lands': standing on that pad sends him there (within 160 units)"""
    o = env.observe()
    if not len(env.pads):
        assert T.v(o, "place", "map has a jump pad") == 0.0
        return
    assert T.v(o, "place", "map has a jump pad") == 1.0
    k = int(np.linalg.norm(np.asarray(env.pads) - env.state[0, :3], axis=1).argmin())
    got = np.array([T.v(o, "place", "nearest jump pad: " + c) for c in ("forward", "left", "up")])
    assert np.abs(got - turn(env, 0, np.asarray(env.pads[k]) - env.state[0, :3]) / 1000).max() < 1e-4
    land = np.array([T.v(o, "place", "where the nearest jump pad lands: " + c) for c in ("forward", "left", "up")])
    assert np.abs(land - np.clip(turn(env, 0, np.asarray(env.pad_dest[k]) - env.state[0, :3]) / 1000, -3, 3)).max() < 1e-4
    T.place(env, 0, np.asarray(env.pads[k], np.float64) + [0, 0, 8])
    best = 1e9
    for _ in range(120):
        T.step(env)
        best = min(best, float(np.linalg.norm(env.state[0, :2] - np.asarray(env.pad_dest[k])[:2])))
    assert best < 160.0, best


# ---------------------------------------------------------------- sight
@pytest.fixture(params=[0.0, 1.0], ids=["a thin line", "a box"])
def sense(env, request):
    """seat 0's sight rays by each trace his senses can use (SENSE_POINT on, off) -> the half width of the box they run"""
    was = bool(env.seat("SENSE_POINT")[0])
    assert was                                               # (the settings file's: the game every network here is trained in)
    env.set_seat_values([0], {"SENSE_POINT": request.param == 0.0})
    yield request.param
    env.set_seat_values([0], {"SENSE_POINT": was})


SIGHT = [(nm, (-1 if "right" in nm else 1) * float(nm.split(": ")[1].split(" deg")[0]),
          (-1 if "up" in nm else 1 if "down" in nm else 0) * float(nm.split(", ")[1].split(" deg")[0]))
         for nm in T.names("sight") if nm.startswith("view distance")]


@pytest.mark.parametrize("nm,dy,dp", SIGHT)
def test_sight_view_distance(env, here, sense, nm, dy, dp):
    """each 'view distance' ray: how far he sees along that line (left +, down +), traced from his eyes up to 2,000 units, / 2,000"""
    for yaw, pit in ((23.0, 0.0), (200.0, 10.0)):
        T.place(env, 0, here, yaw=yaw)
        env.pitch[0] = pit
        o = env.observe()
        eye = env._eye(env.state)[0]
        want = dist(env, eye, view_dir(float(env.yaw[0]) + dy, pit + dp), 2000.0, mask=1, half=sense)
        assert T.v(o, "sight", nm) * 2000 == pytest.approx(want, abs=0.5), (yaw, pit)


def test_sight_ceiling(env, here):
    """'ceiling: straight up' from his eyes up to 512 / 512, -1 unless he looks up more than 52.5 deg; 'up and ahead' (45 deg up),
    seen when within 37.5 deg of his view's pitch"""
    T.place(env, 0, here, yaw=23.0)
    env.pitch[0] = 0.0
    o = env.observe()
    assert T.v(o, "sight", "ceiling: straight up") == -1.0 and T.v(o, "sight", "ceiling: up and ahead") == -1.0
    env.pitch[0] = -60.0
    o = env.observe()
    eye = env._eye(env.state)[0]
    assert T.v(o, "sight", "ceiling: straight up") * 512 == pytest.approx(dist(env, eye, (0, 0, 1), 512.0), abs=0.5)
    env.pitch[0] = -10.0
    o = env.observe()
    y = math.radians(float(env.yaw[0]))
    want = dist(env, eye, (math.cos(y), math.sin(y), 1.0), 512.0)
    assert T.v(o, "sight", "ceiling: up and ahead") * 512 == pytest.approx(want, abs=0.5)
    env.pitch[0] = 0.0


@pytest.mark.parametrize("nm,ang", [("long distance at 0 deg", 0.0), ("long distance at 45 deg", 45.0), ("long distance at 315 deg", -45.0)])
def test_sight_long(env, here, nm, ang):
    """the long level rays from his origin, up to 2,000 / 2,000; -1 zoomed past 20 deg, and looking more than 37.5 deg up or down"""
    o = env.observe()
    y = float(env.yaw[0]) + ang
    want = dist(env, env.state[0, :3], view_dir(y, 0.0), 2000.0)
    assert T.v(o, "sight", nm) * 2000 == pytest.approx(want, abs=0.5)
    env.zoom[0] = True
    assert (T.v(env.observe(), "sight", nm) == -1.0) == (ang != 0.0)
    env.zoom[0] = False
    env.pitch[0] = 40.0
    assert T.v(env.observe(), "sight", nm) == -1.0
    env.pitch[0] = 0.0


RAYS = [(nm, (-1 if "right" in nm else 1) * float(nm.split(": ")[1].split(" deg")[0]),
         (-1 if "up" in nm else 1 if "down" in nm else 0) * float(nm.split(", ")[1].split(" deg")[0]))
        for nm in T.names("sight rays, close walls and cover") if nm.startswith("view distance")]


@pytest.mark.parametrize("nm,dy,dp", RAYS)
def test_sight_rays(env, here, sense, nm, dy, dp):
    """each of the 30 sight rays: how far he sees along that line, from his eyes up to 3,000 units, / 3,000"""
    o = env.observe()
    eye = env._eye(env.state)[0]
    want = dist(env, eye, view_dir(float(env.yaw[0]) + dy, float(env.pitch[0]) + dp), 3000.0, mask=1, half=sense)
    assert T.v(o, "sight rays, close walls and cover", nm) * 3000 == pytest.approx(want, abs=0.5)


@pytest.mark.parametrize("k", range(16))
def test_close_walls(env, here, k):
    """'close wall distance at <a> deg': the wall along a level ray from his origin at that bearing (left +), up to 256 / 256"""
    nm = "close wall distance at {:.1f} deg".format(22.5 * k)
    for yaw in (23.0, 140.0):
        T.place(env, 0, here, yaw=yaw)
        o = env.observe()
        want = dist(env, env.state[0, :3], view_dir(float(env.yaw[0]) + 22.5 * k, 0.0), 512.0)
        assert T.v(o, "sight rays, close walls and cover", nm) * 256 == pytest.approx(min(want, 256.0), abs=0.5)


def test_cover(env, here):
    """'cover: in cover': 1 when the line from his eyes to the believed enemy's eyes is blocked, 0 when clear; the three steps:
    the same from his eyes moved 72 units (less near a wall) left, right, back. Seen in the open: all clear"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.step(env, 12)
    T.look_at(env, 0, a + (a - b))
    o = T.step(env, 3)[0]
    eye = env._eye(env.state)[0].astype(np.float64)
    ref = b + [0, 0, 26]
    assert T.v(o, "sight rays, close walls and cover", "cover: in cover") == float(not T.clear(env, eye, ref))
    for nm, ang in (("cover: step left", 90.0), ("cover: step right", -90.0), ("cover: step back", 180.0)):
        u = view_dir(float(env.yaw[0]) + ang, 0.0)
        step = min(72.0, max(0.0, dist(env, env.state[0, :3], u, 512.0) - 18.0))
        assert T.v(o, "sight rays, close walls and cover", nm) == float(not T.clear(env, eye + u * step, ref)), nm
    N = T.standing_spots(env)
    hid = next(q for q in N if 300 < np.linalg.norm(q - b) < 900 and not T.clear(env, q + [0, 0, 26], ref))
    T.place(env, 0, hid)
    o = T.step(env)[0]
    assert T.v(o, "sight rays, close walls and cover", "cover: in cover") == 1.0


# ---------------------------------------------------------------- map reader, his place on the map
def test_map_reader(env, here):
    """'his own cell: reading k': the map reader's table row (data/maps/cells_<map>.npy) for the cell his origin lies in (the cell
    from the game's own _cell); 'the enemy's last known cell': the row for the enemy's cell while he is known, 0 after 5 s"""
    tab = np.load(os.path.join(G._paths.REPO, "data", "maps", "cells_aerowalk.npy")).astype(np.float32)
    o = env.observe()
    c = int(env._cell(env.state[:1, :3], np.ones(1, bool))[0])
    assert np.array_equal(o["map reader"][0, :16], tab[c])
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    o = T.step(env, 12)[0]
    ce = int(env._cell(env.state[1:2, :3], np.ones(1, bool))[0])
    assert np.allclose(o["map reader"][0, 16:], tab[ce])
    T.look_at(env, 0, a + (a - b))
    o = T.step(env, 220)[0]
    assert np.all(o["map reader"][0, 16:] == 0.0)


def test_height_among_standing_places(env, here):
    """'height among the map's standing places': the share of the walking map's points (its live nodes) lying below his origin's
    height"""
    N = np.asarray(env.route.nodes, np.float64)[~np.asarray(env.route.dead, bool)]
    for p in N[::97]:
        T.place(env, 0, p)
        o = env.observe()
        assert T.v(o, "his place on the map", "height among the map's standing places") == pytest.approx(
            float((N[:, 2] < p[2] + 1.0).mean()), abs=0.02)


def test_pros_cell_numbers_from_the_file(env, here):
    """'pros in this cell: ...' and 'this cell has numbers': the row of the pros' table (sim/pro_places/<map>_cells.json) for his
    cell; a spot with numbers reads 'has numbers' 1 and the six numbers in their ranges"""
    f = os.path.join(G._paths.SIM, "pro_places", "aerowalk_cells.json")
    assert os.path.exists(f)
    seen = 0
    for p in T.standing_spots(env)[::23]:
        T.place(env, 0, p)
        o = env.observe()
        r = o["his place on the map"][0]
        if r[7] == 1.0:
            seen += 1
            assert -1 <= r[1] <= 1 and all(0 <= x <= 1 for x in r[2:7])
        else:
            assert np.all(r[1:8] == 0)
    assert seen > 0


def test_blind_shot_share_matches_the_places(env, here):
    """'blind-shot places with a clear line': the count of the 8 nearest pros' blind-shot places with 'clear line' 1 (the blind-shot
    places group), / 8"""
    for p in T.standing_spots(env)[::131]:
        T.place(env, 0, p)
        for _ in range(9):                                  # (the look is refreshed every 8 frames a seat)
            o = T.step(env)[0]
        flags = [T.v(o, "blind-shot places", "place {}: clear line".format(j)) for j in range(1, 9)]
        assert T.v(o, "his place on the map", "blind-shot places with a clear line") == pytest.approx(sum(flags) / 8)


# ---------------------------------------------------------------- hearing and sounds
def behind_him(env, d_lo=400, d_hi=700):
    T.alive(env)
    a, b = T.open_pair(env, d_lo, d_hi)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, a + (a - b))
    T.look_at(env, 1, a)
    for i in (0, 1):
        env.has[i, :] = False
        env.has[i, G.MG] = True
        env.weapon[i] = G.MG
    T.step(env, 220)
    return a, b


def test_hearing_footsteps(env, here):
    """the enemy runs behind him (heard, not seen): 'sound just heard' 1 on some frames, 'recently' exp(-2 t), the direction (cos
    near -1: behind), 'above or below' near 0 (same floor), 'loudness' 1 - distance / 1,000 within its 10% error"""
    a, b = behind_him(env)
    act = T.null(env)
    act[1, 0] = 2
    rows = []
    for _ in range(14):
        o = T.step(env, act=act)[0]
        rows.append([T.v(o, "hearing", n_) for n_ in T.names("hearing")])
    r = np.array(rows)
    k = int(np.nonzero(r[:, 0] == 1.0)[0][-1])
    assert math.exp(-2 * 0.06) <= r[k, 1] <= 1.0            # ('just heard': under 0.06 s)
    assert r[k, 3] < -0.9
    assert abs(r[k, 4]) < 0.5
    d = np.linalg.norm(env.state[1, :3] - env.state[0, :3])
    assert r[k, 5] == pytest.approx(1 - d / 1000, abs=0.12 + 0.1)


@pytest.mark.parametrize("w,nm", [(G.RG, "railgun hum"), (G.LG, "lightning gun hum")])
def test_hearing_hum(env, here, w, nm):
    """'railgun hum' / 'lightning gun hum': the enemy holding that weapon within 500 units, heard"""
    a, b = behind_him(env, 250, 450)
    env.has[1, w] = True
    env.ammo[1, w] = 10
    env.weapon[1] = w
    got = [T.v(T.step(env)[0], "hearing", nm) for _ in range(30)]
    assert max(got) == 1.0


def test_sounds_weapon_fire_and_jump(env, here):
    """'heard: weapon fire' and 'heard: jump' exp(-seconds), their places (the enemy's place then, sd 60 units across)"""
    a, b = behind_him(env)
    env.ammo[1, G.MG] = 50
    env.fire_last[1] = False
    env.mouse_hold[1, 0] = 10
    act = T.null(env)
    act[1, 5] = 1
    o = T.step(env, 6, act=act)[0]
    assert T.v(o, "sounds", "heard: weapon fire") > 0.85
    got = np.array([T.v(o, "sounds", "weapon fire sound: position " + c) for c in ("forward", "left", "up")]) * 1000
    assert np.linalg.norm(got[:2] - turn(env, 0, b - env.state[0, :3])[:2]) < 240
    T.step(env, 10)
    act = T.null(env)
    act[1, 2] = 1
    o = T.step(env, 6, act=act)[0]
    assert T.v(o, "sounds", "heard: jump") > 0.85
    got = np.array([T.v(o, "sounds", "jump sound: position " + c) for c in ("forward", "left", "up")]) * 1000
    assert np.linalg.norm(got[:2] - turn(env, 0, b - env.state[0, :3])[:2]) < 240


def test_sounds_pickup_kind(env, here):
    """the enemy takes the red armor within earshot: 'heard: item pickup' near 1, 'pickup heard was red armor' 1 (the others 0)"""
    it = [i for i in range(env.nI) if env.item_def[i][4] == "RA"][0]
    p = np.asarray(env.item_pos[it], np.float64)
    q = next(x for x in T.standing_spots(env) if 300 < np.linalg.norm(x - p) < 800 and T.clear(env, x + [0, 0, 26], p + [0, 0, 26]))
    T.place(env, 0, q)
    T.look_at(env, 0, q + (q - p))
    T.step(env, 220)
    env.item_up[:, it] = True
    env.armor[1] = 0.0
    T.place(env, 1, p + [0, 0, 24])
    o = T.step(env, 6)[0]
    assert T.v(o, "sounds", "heard: item pickup") > 0.85
    flags = [T.v(o, "sounds", n_) for n_ in ("pickup heard was mega health", "pickup heard was red armor",
                                             "pickup heard was other armor", "pickup heard was a weapon")]
    assert flags == [0.0, 1.0, 0.0, 0.0]


def test_sounds_teleport(env, here):
    """'heard: teleport': the enemy goes through a teleporter within earshot"""
    if not len(env.tele_in):
        pytest.skip("no teleporter")
    tin = np.asarray(env.tele_in[0], np.float64)
    q = next(x for x in T.standing_spots(env) if 200 < np.linalg.norm(x - tin) < 700)
    T.place(env, 0, q)
    T.step(env, 220)
    T.place(env, 1, tin)
    got = [T.v(T.step(env)[0], "sounds", "heard: teleport") for _ in range(10)]
    assert max(got) > 0.85


@pytest.mark.parametrize("lab,nm", [("MH", "the mega health came back"), ("RA", "the red armor came back"), (None, "a weapon came back")])
def test_sounds_item_back(env, here, lab, nm):
    """'<item> came back': exp(-seconds since he heard it respawn within 1,200 units), not reaction-delayed"""
    it = [i for i in range(env.nI) if (env.item_def[i][4] == lab if lab else env.item_def[i][0] == "wp")][0]
    p = np.asarray(env.item_pos[it], np.float64)
    q = next(x for x in T.standing_spots(env) if 150 < np.linalg.norm(x - p) < 900 and T.clear(env, x + [0, 0, 26], p + [0, 0, 26]))
    T.place(env, 0, q)
    env.item_up[:, it] = False
    env.item_t[:, it] = 2 * D
    vals = [T.v(T.step(env)[0], "sounds", nm) for _ in range(10)]
    k = int(np.argmax(vals))
    assert vals[k] > 0.97
    assert vals[-1] == pytest.approx(math.exp(-(len(vals) - 1 - k) * D) * vals[k], rel=0.02)


def test_noise_near_believed_enemy(env, here):
    """'made a noise near a believed enemy': 1 after he jumps with the enemy believed within 1,000 units (seen a moment before);
    0 again after a quiet second"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.step(env, 12)
    T.step(env, 60)
    act = T.null(env)
    act[0, 2] = 1
    got = [T.v(T.step(env, act=act if k < 2 else None)[0], "game left and his noise", "made a noise near a believed enemy")
           for k in range(8)]
    assert max(got) == 1.0
    o = T.step(env, 80)[0]
    assert T.v(o, "game left and his noise", "made a noise near a believed enemy") == 0.0
