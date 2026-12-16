"""(3.0g H3; CLAUDE.md rule 8) The pads' belief the item picker reads (the game's pad_belief: his own item belief, never the truth), a
constructed walk on Aerowalk played by the game itself. Feeds the decision: may a run train on the pads' inputs? (3.0g-nc: the trip's
pay, "big_trip", and its tests deleted with it; this file was tests/names/test_trip.py.) CPU, seconds."""
import numpy as np

from tests.names import game as T

G = T.E()


def _pad(env, lab):
    g = env.route_goal.index(lab)
    return g, env.route_item[g]


def _reset(env):
    """both alive and still, the big weapons' pads up; he holds none of the big three, the enemy all three; both placed away from every
    pad (nothing taken on the settling frame)"""
    T.alive(env)
    for lab in ("RL", "RG", "LG"):
        for l_, it_ in zip(env.route_goal, env.route_item):
            if l_ == lab:
                env.item_up[:, it_] = True
                env.item_t[:, it_] = 0.0
    env.big_got[0] = False
    env.has[0, [G.RL, G.LG, G.RG]] = False
    env.has[1, [G.RL, G.LG, G.RG]] = True
    env.big_got[1] = True
    pads = np.asarray([env.item_pos[it_] for it_ in env.route_item], np.float64)
    N = T.standing_spots(env)
    far = N[np.argsort(-np.linalg.norm(N[:, None, :] - pads[None], axis=2).min(1))[:2]]
    T.place(env, 0, far[0] + [0, 0, 24])
    T.place(env, 1, far[1] + [0, 0, 24])
    T.step(env)


def _frame(env, p0, p1):
    """one frame with seat 0 at p0 and seat 1 at p1 (placed, still, nothing pressed)"""
    T.place(env, 0, p0)
    T.place(env, 1, p1)
    T.step(env)


def _enemy_spot(env, away_from):
    N = T.standing_spots(env)
    d = np.linalg.norm(N - np.asarray(away_from)[None], axis=1)
    return N[int(np.argmax(d))]


def test_pad_belief_is_his_own_belief(env):
    """the item picker's pads (pad_belief): at a round's start every pad believed up (nothing known); the enemy taking the railgun within
    his earshot: believed not up, back in its 5 s less the time since (/ 10); a pad taken where he can neither see nor hear: still believed
    up while the truth is down (his belief, not the truth)"""
    _reset(env)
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
