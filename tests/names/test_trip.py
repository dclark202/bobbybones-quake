"""(3.0g H3; CLAUDE.md rule 8) The trip's pay, "big_trip": the pickup pay of a main weapon he lacks spread over the trip to its pad (the
game's _step_trip_pay; BIG_PICK_SEQ, BIG_TRIP_CAP: game/game_base1_aim.py). Each test is a constructed walk on Aerowalk, played by the
game itself (the seats placed frame by frame along the route field's own way to the pad; the pay and the pickups the game's): it pays
what its name says, a trip and its pickup pay W, there and back pays nothing, standing still pays nothing, the enemy taking the pad
takes back what the trip paid, a weapon he owns pays nothing, a second pickup in a life pays nothing, a whole round pays exactly the
pickup pay by order (today's total); W from the trainer's measure and its cap. And the pads' belief the item picker reads (the game's
pad_belief: his own item belief, never the truth). Feeds the decision: may 3.0g's run train on the trip's pay and the pads' inputs?
CPU, about a minute."""
import math

import numpy as np
import pytest

from tests.names import game as T

G = T.E()
IX = G.PT_IX
RL_B, LG_B, RG_B = 0, 1, 2                                   # big_got's order


def _pad(env, lab):
    g = env.route_goal.index(lab)
    return g, env.route_item[g]


def _path(env, goal, start, n):
    """the route field's own way from node `start` toward route goal `goal`: up to n nodes (the start first)"""
    R = env.route
    out = [int(start)]
    while len(out) < n:
        nx = int(R.next[goal, out[-1]])
        if nx < 0 or nx == out[-1]:
            break
        out.append(nx)
    return [np.asarray(R.nodes[k], np.float64) for k in out]


def _far_node(env, goal, lo=4.0, hi=7.0):
    """a node from which the way to the goal takes lo .. hi seconds"""
    T_ = np.asarray(env.route.T[goal], np.float64)
    ok = np.nonzero((T_ > lo) & (T_ < hi))[0]
    assert len(ok), "no node {} .. {} s from the goal".format(lo, hi)
    return int(ok[len(ok) // 2])


def _reset(env, his=(), enemy_all=True):
    """both alive and still, the big weapons' pads up; he holds the big weapons `his` (big_got's order) and nothing else of the three; the
    enemy all three (his potential 0 and his pickups pay nothing: the term of seat 0 is his own trip alone); the trainer's measure none"""
    T.alive(env)
    env.set_trip_worth(None)
    for lab in ("RL", "RG", "LG"):
        for l_, it_ in zip(env.route_goal, env.route_item):
            if l_ == lab:
                env.item_up[:, it_] = True
                env.item_t[:, it_] = 0.0
    env.big_got[0] = False
    env.has[0, [G.RL, G.LG, G.RG]] = False
    for b in his:
        env.has[0, (G.RL, G.LG, G.RG)[b]] = True
        env.big_got[0, b] = True
    env.has[1, [G.RL, G.LG, G.RG]] = enemy_all
    env.big_got[1] = enemy_all
    pads = np.asarray([env.item_pos[it_] for it_ in env.route_item], np.float64)
    N = T.standing_spots(env)
    far = N[np.argsort(-np.linalg.norm(N[:, None, :] - pads[None], axis=2).min(1))[:2]]
    T.place(env, 0, far[0] + [0, 0, 24])                     # (both away from every pad: nothing taken on the settling frame)
    T.place(env, 1, far[1] + [0, 0, 24])
    T.step(env)                                              # (the potential's change from the weapons set here paid on this frame)


def _frame(env, p0, p1):
    """one frame with seat 0 at p0 and seat 1 at p1 (placed, still, nothing pressed) -> (the term big_trip [2], big_order [2])"""
    T.place(env, 0, p0)
    T.place(env, 1, p1)
    _, _, _, info = T.step(env)
    pt = info["pay_terms"]
    return pt[:, IX["big_trip"]].astype(np.float64), pt[:, IX["big_order"]].astype(np.float64)


def _beside(env, pad, r=70.0):
    """the standing spot nearest the pad but over r units from it (not touching it)"""
    N = T.standing_spots(env)
    d = np.linalg.norm(N[:, :2] - np.asarray(pad)[None, :2], axis=1)
    return N[int(np.argmin(np.where(d > r, d, 1e9)))]


def _enemy_spot(env, away_from):
    N = T.standing_spots(env)
    d = np.linalg.norm(N - np.asarray(away_from)[None], axis=1)
    return N[int(np.argmax(d))]


def test_walk_to_the_pad_ends_in_w(env):
    """big_trip: a walk to the rocket launcher's pad ending in its pickup (he owns the other two: it is his third, W = 0.20, the pay by
    order) pays, over the walk and the pickup's frame, minus the potential he held at its start; the pickup pays W (big_order): the trip
    and its pickup sum to W from a potential of 0, and the walk itself pays a positive amount (the potential rises as he nears it)"""
    _reset(env, his=(LG_B, RG_B))
    g, it = _pad(env, "RL")
    path = _path(env, g, _far_node(env, g), 400)
    pad = np.asarray(env.item_pos[it], np.float64)
    e = _enemy_spot(env, pad)
    _frame(env, path[0] + [0, 0, 24], e + [0, 0, 24])
    phi0 = float(env.trip_phi[0, RL_B])
    assert phi0 > 0.0
    walk, order = 0.0, 0.0
    for p in path[1:]:
        if np.linalg.norm(p[:2] - pad[:2]) < 60:
            break
        tr, bo = _frame(env, p + [0, 0, 24], e + [0, 0, 24])
        walk += tr[0]
        order += bo[0]
    assert walk > 0.0 and order == 0.0
    tr, bo = _frame(env, pad + [0, 0, 24], e + [0, 0, 24])
    assert bo[0] == pytest.approx(0.20, abs=1e-6) and bo[1] == pytest.approx(-0.20, abs=1e-6)
    assert env.big_got[0, RL_B] and env.trip_phi[0, RL_B] == 0.0
    total = walk + tr[0]
    assert total + phi0 == pytest.approx(0.0, abs=1e-6), (total, phi0)
    assert total + phi0 + bo[0] == pytest.approx(0.20, abs=1e-6)


def test_there_and_back_pays_nothing(env):
    """big_trip: a walk toward the railgun's pad and back to where it began, the pad up and the enemy still, pays 0 in total (the
    potential at the end is the one at the start)"""
    _reset(env, his=(RL_B, LG_B))
    g, it = _pad(env, "RG")
    path = [p for p in _path(env, g, _far_node(env, g), 60) if np.linalg.norm(p - env.item_pos[it]) > 200.0]   # (short of the pad)
    e = _enemy_spot(env, env.item_pos[it])
    _frame(env, path[0] + [0, 0, 24], e + [0, 0, 24])
    phi0 = float(env.trip_phi[0, RG_B])
    tot, peak = 0.0, 0.0
    for p in path[1:] + path[::-1]:
        tr, _ = _frame(env, p + [0, 0, 24], e + [0, 0, 24])
        tot += tr[0]
        peak = max(peak, tot)
    assert peak > 0.0, "the way out paid nothing"
    assert tot == pytest.approx(0.0, abs=1e-9), tot
    assert float(env.trip_phi[0, RG_B]) == pytest.approx(phi0, abs=1e-12)


def test_standing_beside_an_up_pad_pays_nothing(env):
    """big_trip: standing 70 units beside the lightning gun's pad (up, not touched) for 100 frames pays 0 after his arrival frame"""
    _reset(env, his=(RL_B, RG_B))
    g, it = _pad(env, "LG")
    pad = np.asarray(env.item_pos[it], np.float64)
    spot = _beside(env, pad)
    e = _enemy_spot(env, pad)
    _frame(env, spot + [0, 0, 24], e + [0, 0, 24])
    assert env.trip_phi[0, LG_B] > 0.0
    tot = sum(_frame(env, spot + [0, 0, 24], e + [0, 0, 24])[0][0] for _ in range(100))
    assert tot == 0.0 and not env.big_got[0, LG_B]


def test_enemy_taking_the_pad_takes_back_the_trip(env):
    """big_trip: the enemy on the lightning gun's pad (Aerowalk's only one) takes it (his pickup: the pad down 5 s); he stands still while it comes back (the
    potential rises: the trip pays) and the enemy takes it again the frame it is back: over the stretch, from the frame after the first
    take to the second, the trip pays 0 (the pad's state and every place as at the start). (He is further from it than the enemy on
    it: his chance falls as it comes back, the judge's own curve, so the trip's potential moves down and is given back at the take)"""
    _reset(env, his=(RL_B, RG_B))
    g, it = _pad(env, "LG")
    assert env.route_goal.count("LG") == 1
    pad = np.asarray(env.item_pos[it], np.float64)
    spot = np.asarray(env.route.nodes[_far_node(env, g, 2.0, 4.0)], np.float64)
    _frame(env, spot + [0, 0, 24], pad + [0, 0, 24])            # (the enemy takes it: down 5 s)
    assert not env.item_up[0, it]
    phi0 = float(env.trip_phi[0, LG_B])
    tot, peak, k = 0.0, 0.0, 0
    while True:
        k += 1
        tr, _ = _frame(env, spot + [0, 0, 24], pad + [0, 0, 24])
        tot += tr[0]
        peak = max(peak, abs(tot))
        if env.item_t[0, it] == pytest.approx(float(env.item_def[it][2])) and k > 2:
            break
        assert k < 400
    assert peak > 1e-4, "the pad coming back moved the potential by nothing"
    assert tot == pytest.approx(0.0, abs=1e-9), (tot, phi0, float(env.trip_phi[0, LG_B]))


def test_a_weapon_he_owns_pays_nothing(env):
    """big_trip: holding all three, a walk to the railgun's pad and its pickup pay nothing (no potential, no pickup pay)"""
    _reset(env, his=(RL_B, LG_B, RG_B))
    g, it = _pad(env, "RG")
    path = _path(env, g, _far_node(env, g), 400)
    pad = np.asarray(env.item_pos[it], np.float64)
    e = _enemy_spot(env, pad)
    tot = 0.0
    for p in path + [pad]:
        tr, bo = _frame(env, p + [0, 0, 24], e + [0, 0, 24])
        tot += abs(tr[0]) + abs(bo[0])
    assert tot == 0.0 and (env.trip_phi[0] == 0.0).all()


def test_second_pickup_in_a_life_pays_nothing(env):
    """big_trip, big_order: the lightning gun taken once in this life (he owns the other two: his third, 0.20), then again after its pad is
    back: the second pays nothing, nor the way to it"""
    _reset(env, his=(RL_B, RG_B))
    g, it = _pad(env, "LG")
    pad = np.asarray(env.item_pos[it], np.float64)
    e = _enemy_spot(env, pad)
    _, bo = _frame(env, pad + [0, 0, 24], e + [0, 0, 24])
    assert bo[0] == pytest.approx(0.20, abs=1e-6)
    path = _path(env, g, _far_node(env, g, 2.0, 4.0), 400)
    for p in path[:20]:
        _frame(env, p + [0, 0, 24], e + [0, 0, 24])
    env.item_up[:, it] = True
    env.item_t[:, it] = 0.0
    tot = 0.0
    for p in path[20:] + [pad]:
        tr, bo = _frame(env, p + [0, 0, 24], e + [0, 0, 24])
        tot += abs(tr[0]) + abs(bo[0])
    assert (env.trip_phi[0] == 0.0).all() and tot == 0.0


def test_w_from_the_measure_and_its_cap(env):
    """big_order with the trainer's measure: the rocket launcher as his third (pay by order 0.20) pays the measure 0.25 where it is larger,
    and BIG_TRIP_CAP (0.30) where the measure is over it; a measure under the pay by order leaves the pay by order"""
    got = []
    for m in (0.25, 0.9, 0.05):
        _reset(env, his=(LG_B, RG_B))
        env.set_trip_worth([m, float("nan"), float("nan")])
        g, it = _pad(env, "RL")
        pad = np.asarray(env.item_pos[it], np.float64)
        e = _enemy_spot(env, pad)
        _frame(env, _beside(env, pad) + [0, 0, 24], e + [0, 0, 24])
        _, bo = _frame(env, pad + [0, 0, 24], e + [0, 0, 24])
        got.append(round(float(bo[0]), 6))
    env.set_trip_worth(None)
    assert got == [0.25, 0.3, 0.2], got


def _force_end(env):
    """the match's round or game ends on the next frame (a game: past its limit, the score not level: no overtime)"""
    env.round_t[:] = 1e9
    env.g_tick[:] = np.where(env.game > 0, 10 ** 8, env.g_tick)
    env.frags_r[0] = env.frags_r[1] + 1


def _end_round(env):
    _force_end(env)
    _, _, d, _ = T.step(env)
    assert (np.asarray(d) > 0).all()


def test_a_whole_round_pays_the_pickup_pay_by_order(env):
    """big_trip over a whole round (from the frame after one round's end to the next round's end), random play of both seats: 0 on each
    seat (the potential starts and ends at 0), so the round's pay for the big three is exactly the pickup pay by order (big_order, today's
    total), and big_order equals BIG_PICK_SEQ's pays by order (stats big_seq)"""
    from tests.names import played as P
    env.set_trip_worth(None)
    _end_round(env)
    rng = np.random.default_rng(3)
    trip, order = np.zeros(2), np.zeros(2)
    s0 = np.array(env.stats["big_seq"], np.float64)
    moved = 0.0
    for _ in range(2500):
        _, _, _, info = env.step(P.random_actions(env, rng))
        pt = info["pay_terms"]
        trip += pt[:, IX["big_trip"]]
        order += pt[:, IX["big_order"]]
        moved += float(np.abs(pt[:, IX["big_trip"]]).sum())
    _force_end(env)
    _, _, d, info = env.step(P.random_actions(env, rng))
    assert (np.asarray(d) > 0).all()
    pt = info["pay_terms"]
    trip += pt[:, IX["big_trip"]]
    order += pt[:, IX["big_order"]]
    assert moved > 0.0, "the trip paid nothing in 2,500 frames"
    assert np.abs(trip).max() == pytest.approx(0.0, abs=1e-6), trip
    s1 = np.array(env.stats["big_seq"], np.float64)
    seq = np.asarray(G.BIG_PICK_SEQ)
    assert (s1[:3] - s0[:3]).sum() > 0, "no big pickup in the round"
    assert np.allclose(s1[3:] - s0[3:], (s1[:3] - s0[:3]) * seq, atol=1e-9)   # (each pickup paid its pay by order, today's)
    assert order.sum() == pytest.approx(0.0, abs=1e-6)                       # (zero-sum)
    assert (env.trip_phi == 0.0).all()


def test_pad_belief_is_his_own_belief(env):
    """the item picker's pads (pad_belief): at a round's start every pad believed up (nothing known); the enemy taking the railgun within
    his earshot: believed not up, back in its 5 s less the time since (/ 10); a pad taken where he can neither see nor hear: still believed
    up while the truth is down (his belief, not the truth)"""
    _reset(env, his=())
    g, it = _pad(env, "RG")
    pad = np.asarray(env.item_pos[it], np.float64)
    N = T.standing_spots(env)
    d = np.linalg.norm(N - pad[None], axis=1)
    near = N[int(np.argmin(np.where(d > 150, d, 1e9)))]
    env.bel_t[0, :] = 99.0
    b = env.pad_belief()
    assert (b[0, 0::2] == 1.0).all() and (b[0, 1::2] == 0.0).all()
    far = _enemy_spot(env, pad)
    _frame(env, near + [0, 0, 24], pad + [0, 0, 24])            # (the enemy takes it beside him)
    _frame(env, near + [0, 0, 24], far + [0, 0, 24])
    b = env.pad_belief()
    assert not env.item_up[0, it]
    assert b[0, 2] == 0.0 and 0.0 < b[0, 3] <= 0.8, b[0]
    env.bel_t[0, :] = 99.0
    env.item_up[:, it] = False
    env.item_t[:, it] = 3.0
    T.place(env, 0, far + [0, 0, 24])
    T.step(env)
    b = env.pad_belief()
    assert b[0, 2] == 1.0 and not env.item_up[0, it]
