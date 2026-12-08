"""Claim e: 'enemy has the mega health / red armor' (the group 'memory') is set when the pickup is heard only, or also when it is
seen? Its code (game_senses.note_pickup) sets it for a listener within earshot (HEAR_EVT 1,200 units, where the game sends the
sound); sight only changes how exactly he knows the time. The count 'times he took the mega health this life' ('what he knows of
the enemy', note_take) counts a pickup seen or heard. Settled on Blood Run, the one map of four with standing spots that see the
mega from beyond earshot (5 spots over 1,300 units). Feeds: the flag's description (heard only) and the count's (seen or heard)."""
import numpy as np
import pytest

from tests.names import game as T

MAP = "bloodrun"
G = T.E()
FLAG = ("memory", "enemy has the mega health")
COUNT = ("what he knows of the enemy", "times he took the mega health this life")


def mega(env):
    labs = [env.item_def[i][4] for i in range(env.nI)]
    it = labs.index("MH")
    return it, np.asarray(env.item_pos[it], np.float64)


def spot_for(env, p, lo, hi, see=True):
    for q in T.standing_spots(env):
        d = np.linalg.norm(q - p)
        if lo < d < hi and T.clear(env, q + [0, 0, 26], p + [0, 0, 8]) == see:
            return q
    raise AssertionError("no spot")


def take_mega(env, his_spot, face_it):
    """the enemy (seat 1) noticed or not by him (seat 0, at his_spot facing the mega or away), then placed on the mega -> the flag
    and the count he reads over the next 12 frames (their largest), and the enemy's health gain"""
    env.set_seat_values([0], {"ENEMY_ITEM_SEEN": False})          # (the claim is about 3.0c's value: fixed per seat from 3.0d)
    it, p = mega(env)
    T.place(env, 0, his_spot)
    T.place(env, 1, p + (his_spot - p) / np.linalg.norm(his_spot - p) * 80 + [0, 0, 24])
    T.look_at(env, 0, p + [0, 0, 20] if face_it else his_spot + (his_spot - p))
    env.hp[:] = 100.0
    T.step(env, 12)
    env.e_got[:] = 0.0
    env.v02_pk[:] = 0.0
    env.item_up[:, it] = True
    hp0 = float(env.hp[1])
    T.place(env, 1, p + [0, 0, 24])
    flag, count = [], []
    for _ in range(12):
        o = T.step(env)[0]
        flag.append(T.v(o, *FLAG))
        count.append(T.v(o, *COUNT))
    return max(flag), max(count), float(env.hp[1]) - hp0, float(np.linalg.norm(his_spot - p))


def test_claim_e_seen_out_of_earshot(env):
    """seen, beyond earshot: the flag stays 0; the count counts it (1 pickup / 2)"""
    it, p = mega(env)
    q = spot_for(env, p, 1300, 4000, see=True)
    flag, count, gain, d = take_mega(env, q, face_it=True)
    print("claim e, seen at {:.0f} units, beyond earshot: flag {}, count {}, the enemy's health +{}".format(d, flag, count, gain))
    assert gain >= 99.0
    assert flag == 0.0
    assert count == pytest.approx(0.5)


def test_claim_e_heard_not_seen(env):
    """heard, not seen (he faces away, 300 to 900 units off): the flag is 1; the count counts it"""
    it, p = mega(env)
    q = spot_for(env, p, 300, 900, see=True)
    flag, count, gain, d = take_mega(env, q, face_it=False)
    print("claim e, heard at {:.0f} units, not seen: flag {}, count {}, the enemy's health +{}".format(d, flag, count, gain))
    assert gain >= 99.0
    assert flag == 1.0
    assert count == pytest.approx(0.5)
