"""The remaining groups' inputs hold what their descriptions say (the teacher's three: blind-shot places, holding places, jump ahead;
and fight options, where the brain expects the enemy, rocket aim, splash places, small items), on Aerowalk. The pros' files are
read here on their own (sim/pro_places/<map>.json, sim/pro_holds/<map>.json) and the inputs checked against them; the values a
trainer passes in (the fight network's scores, the brain's places ahead) are set as a trainer sets them. Feeds: whether these
inputs can be trusted by their names (CARRY_PLAN stage 7)."""
import json
import math
import os

import numpy as np
import pytest

from tests.names import findings as F
from tests.names import game as T

G = T.E()
D = G.DT


def turn(env, i, v):
    y = math.radians(float(env.yaw[i]))
    return np.array([math.cos(y) * v[0] + math.sin(y) * v[1], -math.sin(y) * v[0] + math.cos(y) * v[1], v[2]])


@pytest.fixture
def here(env):
    T.alive(env)
    a, b = T.open_pair(env, 300, 600)
    N = T.standing_spots(env)
    T.place(env, 1, N[np.linalg.norm(N - a, axis=1).argmax()])
    T.place(env, 0, a, yaw=23.0)
    env.pitch[0] = 0.0
    T.step(env, 2)
    return a


# ---------------------------------------------------------------- the teacher's groups, from the pros' files
def test_blind_shot_places_from_the_file(env, here):
    """'place k: forward / left / up / distance / share / meet / hit / outcome': the k-th nearest (straight distance) of the map's
    blind-shot places in sim/pro_places/<map>.json, turned to his facing / 1,500 clipped at 2, distance / 2,000 capped at 1.5,
    share / 15, met and hit shares / 100, the outcome over expected standing there / 0.3"""
    P = json.load(open(os.path.join(G._paths.SIM, "pro_places", "aerowalk.json"), encoding="utf-8"))["places"]
    pos = np.array([p["pos"] for p in P], np.float64)
    for q in T.standing_spots(env)[::150]:
        T.place(env, 0, q, yaw=61.0)
        o = env.observe()
        order = np.argsort(np.linalg.norm(pos - env.state[0, :3], axis=1))[:8]
        for j, k in enumerate(order):
            p = P[k]
            g = lambda c: T.v(o, "blind-shot places", "place {}: {}".format(j + 1, c))   # noqa: E731
            r = np.clip(turn(env, 0, pos[k] - env.state[0, :3]) / 1500, -2, 2)
            assert [g("forward"), g("left"), g("up")] == pytest.approx(list(r), abs=2e-3)
            assert g("distance") == pytest.approx(min(np.linalg.norm(pos[k] - env.state[0, :3]) / 2000, 1.5), abs=2e-3)
            assert g("share of the pros' blind shots") == pytest.approx(min(p["share"] / 15, 1.0), abs=1e-3)
            assert g("pros meet the enemy there") == pytest.approx(p["met_share"] / 100, abs=1e-3)
            assert g("pros hit the enemy there") == pytest.approx(p["hit_share"] / 100, abs=1e-3)
            assert g("outcome over expected standing there") == pytest.approx(
                np.clip(p["standing_there"]["outcome_over_expected"] / 0.3, -1, 1), abs=1e-3)


def test_blind_shot_places_clear_line(env, here):
    """'place k: clear line': 1 when the line from his eyes to the place 8 units up was clear at his last look (every 8th frame)"""
    P = json.load(open(os.path.join(G._paths.SIM, "pro_places", "aerowalk.json"), encoding="utf-8"))["places"]
    pos = np.array([p["pos"] for p in P], np.float64)
    for q in T.standing_spots(env)[::200]:
        T.place(env, 0, q)
        for _ in range(9):
            o = T.step(env)[0]
        eye = env._eye(env.state)[0].astype(np.float64)
        order = np.argsort(np.linalg.norm(pos - env.state[0, :3], axis=1))[:8]
        flags = [T.v(o, "blind-shot places", "place {}: clear line".format(j + 1)) for j in range(8)]
        want = [float(T.clear(env, eye, pos[k] + [0, 0, 8])) for k in order]
        assert sum(abs(f - w) for f, w in zip(flags, want)) <= 1, (flags, want)   # (the place may lie up to 24 units in a wall)


def test_holding_places_from_the_file(env, here):
    """'hold k: forward / left / up / share / outcome / his target': holding place k of sim/pro_holds/<map>.json in the file's
    order, turned to his facing / 1,500, share / 10, outcome / 0.3; 'his target' 1 when his intention is that place; 'way' the
    seconds of way to it / 15"""
    H = json.load(open(os.path.join(G._paths.SIM, "pro_holds", "aerowalk.json"), encoding="utf-8"))["places"][:8]
    env.intent[0] = G.INTENTS.index("H2")
    o = env.observe()
    for j, h in enumerate(H):
        g = lambda c: T.v(o, "holding places", "hold {}: {}".format(j + 1, c))   # noqa: E731
        r = np.clip(turn(env, 0, np.asarray(h["pos"], np.float64) - env.state[0, :3]) / 1500, -2, 2)
        assert [g("forward"), g("left"), g("up")] == pytest.approx(list(r), abs=2e-3)
        assert g("share of the pros' holds") == pytest.approx(min(h["share"] / 10, 1.0), abs=1e-3)
        assert g("outcome over expected standing there") == pytest.approx(np.clip(h["outcome_over_expected"] / 0.3, -1, 1), abs=1e-3)
        assert g("his target") == float(j == 1)
        assert 0.0 < g("way") <= 1.0
    T.place(env, 0, np.asarray(H[0]["pos"], np.float64))
    o = env.observe()
    assert T.v(o, "holding places", "hold 1: way") < 0.02
    env.intent[0] = 0


def test_jump_ahead(env, here):
    """'a jump is ahead on his way' with the pros' jumps open on Aerowalk: for some goal and spot it is 1, and then the speed the jump
    needs, its length (/ 600) are above 0 and the way to its take-off within 1,500 units; with no goal all five are 0"""
    env.intent[0] = 0
    assert np.all(env.observe()["jump ahead"][0] == 0.0)
    found = 0
    for q in T.standing_spots(env)[::40]:
        for lab in ("MH", "RA", "RL", "LG", "RG"):
            if lab not in env.route_goal:
                continue
            T.place(env, 0, q)
            env.intent[0] = G.INTENTS.index(lab)
            r = env.observe()["jump ahead"][0]
            if r[0] == 1.0:
                found += 1
                assert r[1] > 0 and r[3] > 0 and 0 <= r[2] <= 1.5
            else:
                assert np.all(r == 0.0)
    env.intent[0] = 0
    assert found > 0


# ---------------------------------------------------------------- fight options and the brain's places
@pytest.mark.parametrize("k", range(5))
def test_fight_option_one_hot(env, here, k):
    """'fight option: at him / cut off / an angle / back off': one-hot of the option he is on (0: none, every column of the place
    and look 0)"""
    env.fgt_k[0] = k
    o = env.observe()
    for j, nm in enumerate(("at him", "cut off", "an angle", "back off")):
        assert T.v(o, "fight options", "fight option: " + nm) == float(j + 1 == k)
    if k == 0:
        assert np.all(o["fight options"][0, 4:15] == 0.0)
    env.fgt_k[0] = 0


def test_fight_option_at_him_points_at_the_belief(env, here):
    """with 'at him': the place to go and the point to look at are where he believes the enemy (direction from his crosshair, its
    distance / 2,000), both valid. Under 3.0c's settings every life reads the brain's answer for the believed place (BLIND_BRAIN,
    BLIND_AHEAD_P 1): the answer is passed in as the trainer passes it (brain_in)"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 4])
    T.step(env, 12)
    d0 = b - a
    r30 = math.radians(30.0)
    T.look_at(env, 0, a + [0, 0, 26] + [d0[0] * math.cos(r30) - d0[1] * math.sin(r30), d0[0] * math.sin(r30) + d0[1] * math.cos(r30), 0])
    env.fgt_k[0] = 1
    bel = np.zeros((env.n, 3), np.float32)                 # (a life on the brain reads the brain's answer: passed as a trainer does)
    bel[0] = b
    env.brain_in(dict(bel=bel, ok=np.array([True] + [False] * (env.n - 1)), band=np.zeros((env.n, 4), np.float32)))
    o = env.observe()                                       # (a step sets the option anew from his intention: read it as it stands)
    eye = env._eye(env.state)[0]
    d = b - eye
    ang = (math.degrees(math.atan2(d[1], d[0])) - float(env.yaw[0]) + 180) % 360 - 180
    assert math.degrees(math.atan2(T.v(o, "fight options", "fight place: direction sin"),
                                   T.v(o, "fight options", "fight place: direction cos"))) == pytest.approx(ang, abs=2.0)
    assert T.v(o, "fight options", "fight place: distance") == pytest.approx(np.linalg.norm(d) / 2000, abs=0.01)
    assert T.v(o, "fight options", "fight place: valid") == 1.0 and T.v(o, "fight options", "fight look: valid") == 1.0
    assert T.v(o, "fight options", "fight place: height") == pytest.approx((b[2] - env.state[0, 2]) / 200, abs=0.02)
    env.fgt_k[0] = 0


def test_fight_scores_and_seconds(env, here):
    """'fight network's score: <option>': the score the trainer sets (fg_score), clipped at 5; 'seconds headed there' the seconds
    since his target was set / 10 while he has one"""
    env.fg_score = np.array([[1.5, -2.0, 7.0, 0.0]] + [[0.0] * 4] * (env.n - 1), np.float32)
    env.intent[0] = G.INTENTS.index("MH")
    env.intent_t[0] = 4.0
    o = env.observe()
    got = [T.v(o, "fight options", "fight network's score: " + nm) for nm in ("at him", "cut off", "an angle", "back off")]
    assert got == pytest.approx([1.5, -2.0, 5.0, 0.0])
    assert T.v(o, "fight options", "seconds headed there") == pytest.approx(0.4)
    env.intent[0] = 0
    assert T.v(env.observe(), "fight options", "seconds headed there") == 0.0
    env.fg_score = np.zeros(0, np.float32)


def brain_frame(env):
    eye = env._eye(env.state)[0].astype(np.float64)
    fut = np.zeros((env.n, 3, 3), np.float32)
    pts = [eye + [300, 100, 20], eye + [-200, 400, -50], eye + [800, -600, 0]]
    fut[0] = pts
    env.brain_fut = fut
    env.brain_ok = np.array([True] + [False] * (env.n - 1))
    return env.observe(), eye, pts


SECS = ("1 s", "2 s", "4 s")


def test_brain_places_ahead_as_the_code_turns_them(env, here):
    """what the code does: the up and the horizontal distance from his eyes are right, 'there is an answer' is brain_ok, all 0
    without an answer; forward and left are turned by his yaw converted to radians twice (tests/names/findings.py)"""
    o, eye, pts = brain_frame(env)
    y2 = math.radians(math.radians(float(env.yaw[0])))
    for k, sec in enumerate(SECS):
        d = pts[k] - eye
        got = [T.v(o, "where the brain expects the enemy", "the brain's enemy in {}: {}".format(sec, c)) for c in ("forward", "left", "up", "distance")]
        assert got == pytest.approx([(math.cos(y2) * d[0] + math.sin(y2) * d[1]) / 1000, (-math.sin(y2) * d[0] + math.cos(y2) * d[1]) / 1000,
                                     d[2] / 1000, math.hypot(d[0], d[1]) / 1000], abs=1e-4)
    assert T.v(o, "where the brain expects the enemy", "the brain's places ahead: there is an answer") == 1.0
    env.brain_ok = np.zeros(env.n, bool)
    assert np.all(env.observe()["where the brain expects the enemy"][0] == 0.0)
    env.brain_fut = None


@pytest.mark.xfail(strict=True, reason=F.text("the brain's places are not turned to his facing"))
def test_brain_places_ahead_in_his_yaw(env, here):
    """the description: 'forward (left) in his yaw, from his eyes now' (his facing 23 deg)"""
    o, eye, pts = brain_frame(env)
    r = turn(env, 0, pts[0] - eye) / 1000
    got = [T.v(o, "where the brain expects the enemy", "the brain's enemy in 1 s: " + c) for c in ("forward", "left")]
    env.brain_fut = None
    assert got == pytest.approx([r[0], r[1]], abs=1e-3)


# ---------------------------------------------------------------- rocket aim and splash places
def test_rocket_aim_backstop(env, here):
    """'backstop: on' 1 with the rocket launcher; 'distance' how far along his view a rocket would burst / 2,000 (trace with the
    shots' mask); 'height' that point against his eyes / 300; 0 with another weapon"""
    env.has[0, G.RL] = True
    env.weapon[0] = G.RL
    env.pitch[0] = 5.0
    o = T.step(env)[0]
    eye = env._eye(env.state)[0].astype(np.float64)
    y, p = math.radians(float(env.yaw[0])), math.radians(float(env.pitch[0]))
    u = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    fr = env.w.trace(eye.astype(np.float32), (eye + u * 4096).astype(np.float32), mask=1)["fraction"]
    assert T.v(o, "rocket aim", "backstop: on") == 1.0
    assert T.v(o, "rocket aim", "backstop: distance") == pytest.approx(min(fr * 4096 / 2000, 2.0), abs=0.002)
    assert T.v(o, "rocket aim", "backstop: height") == pytest.approx(np.clip(fr * 4096 * u[2] / 300, -1, 1), abs=0.01)
    env.weapon[0] = G.MG
    o = T.step(env)[0]
    assert np.all(o["rocket aim"][0] == 0.0)


def test_rocket_aim_on_a_standing_enemy(env, here):
    """aimed at a standing enemy noticed in view: 'backstop: against the enemy' near 0 and 'splash on him' near 1 (the rocket
    bursts on him); the floor point under his feet: 'on' 1, 'floor found' 1, 'his height over it' 0, 'flight' distance / 1,000 /
    1.5, 'clear' 1"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    env.has[0, G.RL] = True
    env.weapon[0] = G.RL
    T.look_at(env, 0, b + [0, 0, 4])
    o = T.step(env, 12)[0]
    g = lambda c: T.v(o, "rocket aim", c)   # noqa: E731
    eye = env._eye(env.state)[0].astype(np.float64)
    y, p = math.radians(float(env.yaw[0])), math.radians(float(env.pitch[0]))
    u = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    burst = eye + u * env.w.trace(eye.astype(np.float32), (eye + u * 4096).astype(np.float32), mask=1)["fraction"] * 4096
    de = np.linalg.norm(env.state[1, :3] - eye)                # (the burst: the world behind him; the trace passes bodies)
    assert g("backstop: against the enemy") == pytest.approx(np.clip((np.linalg.norm(burst - eye) - de) / 500, -1, 1), abs=0.03)
    assert g("backstop: splash on him") == pytest.approx(max(0.0, 1 - np.linalg.norm(burst - env.state[1, :3]) / 120), abs=0.1)
    assert g("floor point: on") > 0 and g("floor point: floor found") == 1.0 and g("floor point: clear") == 1.0
    assert abs(g("floor point: his height over it")) < 0.05
    d = np.linalg.norm(b - env._eye(env.state)[0])
    assert g("floor point: flight") == pytest.approx(d / 1000 / 1.5, rel=0.1)
    env.weapon[0] = G.MG


def test_splash_places_only_out_of_view(env, here):
    """'rocket lip: on': 0 while the enemy is in view; out of view and believed under 2.5 s ago it is at most 0.65 x exp(-age / 1.5)
    (0 where no point clears); 0 again past 2.5 s"""
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    env.has[0, G.RL] = True
    env.weapon[0] = G.RL
    T.look_at(env, 0, b + [0, 0, 4])
    o = T.step(env, 12)[0]
    assert T.v(o, "splash places", "rocket lip: on") == 0.0
    T.look_at(env, 0, a + (a - b))
    vals = [T.v(T.step(env)[0], "splash places", "rocket lip: on") for _ in range(40)]
    assert all(0.0 <= v_ <= 0.65 * math.exp(-max(0, k - 5) * D / 1.5) + 1e-4 for k, v_ in enumerate(vals))
    o = T.step(env, 80)[0]
    assert np.all(o["splash places"][0] == 0.0)
    env.weapon[0] = G.MG


# ---------------------------------------------------------------- small items
SMALL_TYPES = ("is bubbles", "is 25 health", "is 50 health", "is shards", "is green armor")


@pytest.mark.parametrize("k", range(1, 9))
def test_small_places(env, here, k):
    """'small place k': exactly one type flag; its point within 200 units of a map item of that type; the places in order of
    seconds of way ('way' not falling from k to k + 1); 'step forward / left' a level unit vector; 'gives him' the least of (cap -
    his health or armor) and the value there, / 50 (0 at full health for a health)"""
    o = T.step(env)[0]
    g = lambda c, j=k: T.v(o, "small items", "small place {}: {}".format(j, c))   # noqa: E731
    flags = [g(t) for t in SMALL_TYPES]
    if sum(flags) == 0:
        if k == 8:
            assert g("there") == 0.0
        return
    assert sum(flags) == 1.0
    if k == 8:
        assert g("there") == 1.0
    kind = SMALL_TYPES[flags.index(1.0)]
    want = {"is bubbles": ("hp", 5), "is 25 health": ("hp", 25), "is 50 health": ("hp", 50), "is shards": ("ar", 5),
            "is green armor": ("ar", 25)}[kind]
    y = math.radians(float(env.yaw[0]))
    f, l, u = g("forward") * 1000, g("left") * 1000, g("up") * 1000
    pt = env.state[0, :3] + np.array([math.cos(y) * f - math.sin(y) * l, math.sin(y) * f + math.cos(y) * l, u])
    items = [np.asarray(env.item_pos[i], np.float64) for i in range(env.nI) if tuple(env.item_def[i][:2]) == want]
    assert items and min(np.linalg.norm(q - pt) for q in items) < 200.0
    assert g("step forward") ** 2 + g("step left") ** 2 == pytest.approx(1.0, abs=1e-3)
    if k > 1:
        assert g("way") >= g("way", k - 1) - 1e-6
    if want[0] == "hp" and env.hp[0] >= 100 and want[1] >= 25:
        assert g("gives him") == 0.0
