"""The items' and memory's inputs hold what their descriptions say (groups: items, more items, since he took each item, memory, yellow
armor timers, routes, intention, what he knows of the enemy, enemy stack), on Aerowalk: the nearest item of each kind found from the
map's own item list by its kind (not by the input's slot table), pickups made by placing him on an item, the enemy seen, heard or
killed. Feeds: whether the network's item and memory inputs can be trusted by their names (CARRY_PLAN stage 7)."""
import math

import numpy as np
import pytest

from tests.names import game as T

G = T.E()
D = G.DT
KINDS = {   # slot name -> (kind, value or label) as the map's item list holds it
    "mega health": ("hp", "MH"), "red armor": ("ar", "RA"), "rocket launcher": ("wp", G.RL), "railgun": ("wp", G.RG),
    "lightning gun": ("wp", G.LG), "shotgun": ("wp", G.SG), "grenade launcher": ("wp", G.GL), "plasma gun": ("wp", G.PG),
    "heavy machine gun": ("wp", G.HMG)}


def ids_of(env, kind, key):
    out = []
    for i in range(env.nI):
        k_, v_, _, _, l_ = env.item_def[i]
        if k_ == kind and (l_ == key if isinstance(key, str) else v_ == key):
            out.append(i)
    return out


def turn(env, i, v):
    y = math.radians(float(env.yaw[i]))
    return np.array([math.cos(y) * v[0] + math.sin(y) * v[1], -math.sin(y) * v[0] + math.cos(y) * v[1], v[2]])


@pytest.fixture
def here(env):
    T.alive(env)
    a, b = T.open_pair(env, 300, 600)
    N = T.standing_spots(env)
    T.place(env, 1, N[np.linalg.norm(N - a, axis=1).argmax()])
    T.place(env, 0, a, yaw=37.0)
    env.hp[:] = 100.0
    T.step(env, 2)
    return a


# ---------------------------------------------------------------- items and more items
@pytest.mark.parametrize("slot", list(KINDS))
def test_items_nearest_of_kind(env, here, slot):
    """'nearest <item>: forward / left / up': the place of that kind's item nearest him by straight distance, turned to his facing,
    thousands; 'exists' 1 where the map has one; all 0 where it has none"""
    kind, key = KINDS[slot]
    ids = ids_of(env, kind, key)
    o = T.step(env)[0]
    names = [n_ for n_ in T.names("items") if n_.startswith("nearest " + slot + ":")]
    vals = {n_.split(": ")[1]: T.v(o, "items", n_) for n_ in names}
    if not ids:
        assert all(v_ == 0.0 for v_ in vals.values())
        return
    p = np.asarray(env.item_pos, np.float64)[ids]
    q = p[np.linalg.norm(p - env.state[0, :3], axis=1).argmin()]
    r = turn(env, 0, q - env.state[0, :3]) / 1000
    assert [vals["forward"], vals["left"], vals["up"]] == pytest.approx(list(r), abs=1e-4)
    if "exists" in vals:
        assert vals["exists"] == 1.0


def los_spot(env, p, lo=150, hi=1200):
    """a standing spot whose eye has a clear line and a clear ray (the engine's rays are +-1 unit boxes) to p"""
    for q in T.standing_spots(env):
        e = q + [0, 0, 26]
        dd = np.linalg.norm(p - e)
        if lo < dd < hi and T.clear(env, e, p):
            fr = env.w.rays_md(np.asarray([e], np.float32), np.asarray([(p - e) / dd], np.float32), np.array([1500.0], np.float32))
            if fr[0] * 1500 >= dd - 24:
                return q
    raise AssertionError("no spot sees it")


@pytest.mark.parametrize("slot", ["mega health", "red armor", "rocket launcher", "lightning gun"])
def test_items_seen_up_and_gone(env, here, slot):
    """'seen up': 1 when the nearest one's place is in his view (cone, 1,500 units, clear line) and it is there; 'seen gone' 1 when
    in view and taken; both 0 looking away"""
    kind, key = KINDS[slot]
    ids = ids_of(env, kind, key)
    for near in ids:                                       # (a spot whose nearest one of the kind is the one it sees)
        p = np.asarray(env.item_pos[near], np.float64)
        q = los_spot(env, p)
        if ids[int(np.linalg.norm(np.asarray(env.item_pos, np.float64)[ids] - q, axis=1).argmin())] == near:
            break
    T.place(env, 0, q)
    T.look_at(env, 0, p)
    up, gone = "nearest {}: seen up".format(slot), "nearest {}: seen gone".format(slot)
    env.item_up[:, near] = True
    o = T.step(env)[0]
    assert (T.v(o, "items", up), T.v(o, "items", gone)) == (1.0, 0.0)
    env.item_up[:, near] = False
    env.item_t[:, near] = 30.0
    o = T.step(env)[0]
    assert (T.v(o, "items", up), T.v(o, "items", gone)) == (0.0, 1.0)
    T.look_at(env, 0, q + (q - p))
    o = T.step(env)[0]
    assert (T.v(o, "items", up), T.v(o, "items", gone)) == (0.0, 0.0)


MORE = {"nearest health (25 or 50)": (("hp", 25), ("hp", 50), 0), "second nearest health": (("hp", 25), ("hp", 50), 1),
        "nearest health bubble or armor shard": (("hp", 5), ("ar", 5), 0), "second nearest bubble or shard": (("hp", 5), ("ar", 5), 1)}


@pytest.mark.parametrize("slot", list(MORE))
def test_more_items(env, here, slot):
    """the nearest and second nearest 25 or 50 health, and 5-point bubble or shard: place turned to his facing, thousands"""
    a_, b_, rank = MORE[slot]
    ids = [i for i in range(env.nI) if tuple(env.item_def[i][:2]) in (a_, b_)]
    o = T.step(env)[0]
    got = [T.v(o, "more items", "{}: {}".format(slot, c)) for c in ("forward", "left", "up")]
    if len(ids) <= rank:
        assert got == [0.0, 0.0, 0.0]
        return
    p = np.asarray(env.item_pos, np.float64)[ids]
    q = p[np.argsort(np.linalg.norm(p - env.state[0, :3], axis=1))[rank]]
    assert got == pytest.approx(list(turn(env, 0, q - env.state[0, :3]) / 1000), abs=1e-4)


# ---------------------------------------------------------------- since he took, memory, yellow armor timers
def take(env, it):
    env.item_up[:, it] = True
    T.place(env, 0, np.asarray(env.item_pos[it], np.float64) + [0, 0, 24])
    T.step(env, 2)
    assert not env.item_up[0, it]


@pytest.mark.parametrize("slot", ["mega health", "red armor", "rocket launcher", "railgun", "lightning gun", "grenade launcher"])
def test_since_he_took(env, here, slot):
    """'since he took: nearest <item>': seconds since he himself took the one of its kind nearest him / 40, capped at 1"""
    kind, key = KINDS[slot]
    ids = ids_of(env, kind, key)
    if not ids:
        pytest.skip("not on the map")
    env.hp[0], env.armor[0] = 50.0, 0.0
    env.has[0, :] = False
    env.has[0, G.MG] = True
    take(env, ids[0])
    o = T.step(env, 40)[0]
    nm = "since he took: nearest " + slot
    assert T.v(o, "since he took each item", nm) == pytest.approx((41 * D) / 40, abs=2 * D / 40)


def test_since_he_took_not_this_round(env, here):
    """1 for a kind he has not taken this round (the shotgun: nobody took it)"""
    env.v02_took[:] = 99.0
    o = T.step(env)[0]
    assert T.v(o, "since he took each item", "since he took: nearest shotgun") == 1.0


def test_memory_mega_and_red_taken(env, here):
    """'mega health: known to be taken' 1 and 'how long ago' seconds / 35 once he took it; the red armor's / 25"""
    for lab, nm, per in (("MH", "mega health", 35.0), ("RA", "red armor", 25.0)):
        it = ids_of(env, "hp" if lab == "MH" else "ar", lab)[0]
        env.hp[0], env.armor[0] = 50.0, 0.0
        take(env, it)
        o = T.step(env, 40)[0]
        assert T.v(o, "memory", nm + ": known to be taken") == 1.0
        assert T.v(o, "memory", nm + ": how long ago") == pytest.approx((42 - 4) * D / per, abs=2 * D / per)   # (as old as his reaction time)


def test_memory_enemy_seen_with(env, here):
    """'enemy seen with <weapon>': 1 once he noticed it in the enemy's hand since the enemy's spawn; the others stay 0"""
    a, b = T.open_pair(env, 450, 700)
    env.e_got[:] = 0.0
    T.place(env, 0, a)
    T.place(env, 1, b)
    env.has[1, G.RG] = True
    env.weapon[1] = G.RG
    T.look_at(env, 0, b + [0, 0, 4])
    o = T.step(env, 12)[0]
    W9 = ["rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
          "heavy machine gun", "gauntlet"]
    for j, w in enumerate(W9):
        assert T.v(o, "memory", "enemy seen with " + w) == float(j == G.RG), w
    assert T.v(o, "what he knows of the enemy", "seen with rail this life") == 1.0
    assert T.v(o, "what he knows of the enemy", "seen with rockets this life") == 0.0
    env.weapon[1] = G.MG


def test_memory_own_respawn_clock(env, here):
    """'time since his own respawn': seconds since his spawn / 30, capped at 2"""
    env.life_t[0] = 15.0
    o = T.step(env)[0]
    assert T.v(o, "memory", "time since his own respawn") == pytest.approx((15.0 + D) / 30, abs=1e-4)
    env.life_t[0] = 100.0
    assert T.v(T.step(env)[0], "memory", "time since his own respawn") == 2.0


def test_enemy_death_known_anywhere(env, here):
    """'enemy's last death known' 1 and 'time since the enemy's last death' t / 30 once the enemy dies, wherever (out of view and
    earshot: as the game's frag message tells it, tests/known_faults.py); 'his last death is known' the same in the belief's group"""
    N = T.standing_spots(env)
    T.look_at(env, 0, env.state[0, :3] + [100, 0, 0])
    env.hp[1] = 0.0
    o = None
    for _ in range(40):
        o = T.step(env)[0]
    assert np.linalg.norm(env.state[1, :3] - env.state[0, :3]) > 0
    assert T.v(o, "memory", "enemy's last death known") == 1.0
    assert 0.0 < T.v(o, "memory", "time since the enemy's last death") * 30 <= 40 * D
    assert T.v(o, "what he knows of the enemy", "his last death is known") == 1.0


def test_yellow_armor_timer(env, here):
    """'yellow armor: known to be taken' 1 and 'how long ago' seconds / 25 once he took it"""
    if "YA" not in env.route_goal:
        pytest.skip("no yellow armor")
    it = env.route_item[env.route_goal.index("YA")]
    env.armor[0] = 0.0
    take(env, it)
    o = T.step(env, 40)[0]
    assert T.v(o, "yellow armor timers", "yellow armor: known to be taken") == 1.0
    assert T.v(o, "yellow armor timers", "yellow armor: how long ago") == pytest.approx(42 * D / 25, abs=3 * D / 25)
    if "YA2" not in env.route_goal:
        assert T.v(o, "yellow armor timers", "second yellow armor: known to be taken") == 0.0


# ---------------------------------------------------------------- routes and the intention's own inputs
ROUTES = {"mega health": "MH", "red armor": "RA", "rocket launcher": "RL", "railgun": "RG", "lightning gun": "LG", "yellow armor": "YA",
          "second yellow armor": "YA2"}


@pytest.mark.parametrize("nm", list(ROUTES))
def test_routes_travel_time(env, here, nm):
    """'<item>: travel time': seconds of way / 10: about 0 standing on the item; elsewhere at least the straight distance at
    running speed (320 u/s) less a third (the pros' open jumps are quicker), / 10; 0 where the map has none"""
    lab = ROUTES[nm]
    o = T.step(env)[0]
    if lab not in env.route_goal:
        assert T.v(o, "routes", nm + ": travel time") == 0.0
        return
    it = env.route_item[env.route_goal.index(lab)]
    p = np.asarray(env.item_pos[it], np.float64)
    d = np.linalg.norm(p - env.state[0, :3])
    t = T.v(o, "routes", nm + ": travel time") * 10
    assert t >= min(20.0, d / 320 * 0.66) - 0.05
    env.item_up[:, it] = False
    T.place(env, 0, p + [0, 0, 24])
    assert T.v(T.step(env)[0], "routes", nm + ": travel time") < 0.03


@pytest.mark.parametrize("k", range(1, 9))
def test_intention_one_hot(env, here, k):
    """'going for <goal>' one-hot of his intention as it stands; 'his intention is the enemy' for EN; 'seconds since chosen'
    intent_t / 10"""
    env.intent[0] = k
    env.intent_t[0] = 5.0
    o = env.observe()
    lab = G.INTENTS[k]
    names = {"MH": "going for the mega health", "RA": "going for the red armor", "RL": "going for the rocket launcher",
             "RG": "going for the railgun", "LG": "going for the lightning gun", "YA": "going for the yellow armor",
             "YA2": "going for the second yellow armor"}
    for g_, n_ in names.items():
        assert T.v(o, "intention", n_) == float(g_ == lab), n_
    assert T.v(o, "intention", "his intention is the enemy") == float(lab == "EN")
    assert T.v(o, "intention", "going for none") == 0.0
    assert T.v(o, "intention", "seconds since chosen") == pytest.approx(0.5, abs=1e-5)


def test_intention_item_up_and_back(env, here):
    """'chosen item is up' by his item belief, 'chosen item comes back in' (respawn - seconds since known taken) / 30"""
    k = G.INTENTS.index("MH")
    it = env.route_item[env.route_goal.index("MH")]
    g = env.route_goal.index("MH")
    env.intent[0] = k
    env.bel_t[0, g] = 99.0
    o = env.observe()
    assert T.v(o, "intention", "chosen item is up") == 1.0 and T.v(o, "intention", "chosen item comes back in") == 0.0
    env.bel_t[0, g] = 5.0
    o = env.observe()
    resp = float(env.item_def[it][2])
    assert T.v(o, "intention", "chosen item is up") == 0.0
    assert T.v(o, "intention", "chosen item comes back in") == pytest.approx((resp - 5.0 - D) / 30, abs=1e-4)   # (its clock ran a frame)


# ---------------------------------------------------------------- what he knows of the enemy, the enemy's stack
def test_believed_place_and_age(env, here):
    """seen a moment ago standing: 'a place is believed' 1, 'believed place' his place (turned, / 1,500), 'how far he can have got
    since' 400 x seconds / 3,000; after the enemy's death nothing is believed (1)"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.step(env, 12)
    T.look_at(env, 0, a + (a - b))
    o = T.step(env, 20)[0]
    assert T.v(o, "what he knows of the enemy", "a place is believed") == 1.0
    r = turn(env, 0, b - env.state[0, :3]) / 1500
    got = [T.v(o, "what he knows of the enemy", "believed place: " + c) for c in ("forward", "left", "up")]
    assert got == pytest.approx(list(r), abs=0.003)
    far = T.v(o, "what he knows of the enemy", "how far he can have got since") * 3000 / 400
    assert far == pytest.approx((20 - 5) * D, abs=D)       # (its clock is read 125 ms late)
    env.hp[1] = 0.0
    o = T.step(env, 8)[0]
    assert T.v(o, "what he knows of the enemy", "a place is believed") == 0.0
    assert T.v(o, "what he knows of the enemy", "how far he can have got since") == 1.0


def test_heard_place(env, here):
    """the enemy jumps behind him, 500 units off: 'seconds since he last heard him' near 0 and 'where he last heard him' within the
    sound's error (about 10% of the distance, 3 deg) of the enemy's place"""
    T.alive(env)
    a, b = T.open_pair(env, 450, 600)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, a + (a - b))
    T.step(env, 220)                                        # (nothing known any more)
    act = T.null(env)
    act[1, 2] = 1
    o = T.step(env, 8, act=act)[0]
    o = T.step(env, 3)[0]
    assert T.v(o, "what he knows of the enemy", "seconds since he last heard him") * 20 < 0.5
    got = np.array([T.v(o, "what he knows of the enemy", "where he last heard him: " + c) for c in ("forward", "left", "up")]) * 1500
    want = turn(env, 0, b - env.state[0, :3])
    assert np.linalg.norm(got[:2] - want[:2]) < 0.25 * np.linalg.norm(want[:2]) + 40


def test_enemy_stack_pinned_at_death(env, here):
    """'seconds since his stack was pinned': 0 at the enemy's death (a known spawn), then seconds / 30"""
    env.hp[1] = 0.0
    T.step(env, 3)
    T.alive(env)
    o = T.step(env, 30)[0]
    got = T.v(o, "enemy stack", "seconds since his stack was pinned") * 30
    assert 0.0 < got < 4.0
    o2 = T.step(env, 40)[0]
    assert T.v(o2, "enemy stack", "seconds since his stack was pinned") * 30 == pytest.approx(got + 40 * D, abs=2 * D)


def test_damage_copy_equals_enemy_group(env, here):
    """'damage he dealt ... (second copy)' holds the same number as the enemy group's damage input"""
    env.dmg_life[0] = 120.0
    o = T.step(env, 8)[0]
    assert T.v(o, "what he knows of the enemy", T.names("what he knows of the enemy")[5]) == \
        T.v(o, "enemy", "damage he dealt since the enemy's spawn, own splash included") == pytest.approx(0.6)


def test_enemy_life_clock(env, here):
    """'seconds since his life began': seconds since the enemy's last death / 60, capped at 1"""
    env.hp[1] = 0.0
    T.step(env, 2)
    o = T.step(env, 40)[0]
    assert T.v(o, "what he knows of the enemy", "seconds since his life began") * 60 == pytest.approx(41 * D, abs=6 * D)
