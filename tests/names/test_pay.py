"""Every pay pays what it is named for and nothing else. The pay is booked by named term (info["pay_terms"], game_base2.PAY_TERMS;
the played-game tests check that the terms sum to the pay on every frame). Each live term gets a constructed event on Aerowalk
and its exact amount from the settings file; each term the settings leave at zero, or that 3.0c's rounds never reach, is listed
and shown to pay nothing in a played game (CLAUDE.md rule 7: a part at zero is deleted; that is a finding for the owner, not a
change here). Feeds: whether the pay is what its names say (CARRY_PLAN stage 7)."""
import numpy as np
import pytest

from tests.names import findings as F
from tests.names import game as T

G = T.E()
S = G.S
IX = G.PT_IX
BACKGROUND = {"stack_keep", "item_decay", "win_part", "win_pay", "big_trip"}   # paid on many frames whatever else happens (big_trip, 3.0g
#                                                                               H3: the trip's potential moves as either player moves;
#                                                                               its own tests: tests/names/test_trip.py)


def frames(env, n, act=None, first=None):
    """n frames (the first with `first` if given) -> the pay terms summed per seat {term: [seat 0, seat 1]}"""
    tot = np.zeros((env.n, len(G.PAY_TERMS)))
    for k in range(n):
        _, r, _, info = T.step(env, act=first if (k == 0 and first is not None) else act)
        tot += info["pay_terms"]
    return {t: tot[:, j] for t, j in IX.items()}


def others_zero(p, allowed):
    bad = {t: v.tolist() for t, v in p.items() if t not in allowed | BACKGROUND and np.abs(v).max() > 1e-6}
    assert not bad, bad


@pytest.fixture
def arena(env):
    T.alive(env)
    a, b = T.open_pair(env, 520, 620)
    T.place(env, 0, a)
    T.place(env, 1, b)
    T.look_at(env, 0, b + [0, 0, 10])
    T.look_at(env, 1, a + [0, 0, 10])
    env.hp[:] = 100.0
    env.armor[:] = 0.0
    T.step(env, 10)
    return a, b


def arm(env, i, w, ammo=10):
    """seat i holds weapon w, ready: no reload left, his fire finger up and free"""
    env.has[i, w] = True
    env.ammo[i, w] = ammo
    env.weapon[i] = w
    env.cool[i] = 0.0
    env.fire_cd[i] = 0.0
    env.fire_last[i] = False
    env.mouse_hold[i, 0] = 10


def fire(env, i):
    a = T.null(env)
    a[i, 5] = 1
    return a


# ---------------------------------------------------------------- damage and frags
def test_dmg_dealt_and_taken(env, arena):
    """dmg_dealt: DMG_REWARD (0.005) a point he deals the enemy; dmg_taken: the victim pays DMG_REWARD x DMG_TAKEN_W (0.9) a point
    an enemy deals him. A railgun hit of 80 on a bare enemy with 200 health"""
    a, b = arena
    env.hp[1] = 200.0
    arm(env, 0, G.RG)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    p = frames(env, 4, first=fire(env, 0))
    assert env.hp[1] == pytest.approx(120.0, abs=0.2)        # (health above 100 ticks down 1 a second)
    assert p["win_part"][0] > 0 and p["win_part"][1] == pytest.approx(-p["win_part"][0], abs=1e-6)
    assert p["dmg_dealt"][0] == pytest.approx(S.DMG_REWARD * 80, abs=1e-6)
    assert p["dmg_taken"][1] == pytest.approx(-S.DMG_REWARD * S.DMG_TAKEN_W * 80, abs=1e-6)
    assert p["dmg_dealt"][1] == 0.0 and p["dmg_taken"][0] == 0.0
    others_zero(p, {"dmg_dealt", "dmg_taken", "rail", "high"})
    assert abs(p["high"]).max() < 1e-6


def test_dmg_taken_own_splash_at_enemy_price(env, arena):
    """(3.0e, card 8) his own splash costs DMG_TAKEN_W x DMG_REWARD a point, as a point of an enemy's damage (before 3.0e: DMG_REWARD,
    its full cost): a rocket at his feet, 42 points"""
    arm(env, 0, G.RL)
    env.pitch[0] = 89.0
    p = frames(env, 4, first=fire(env, 0))
    assert env.hp[0] == pytest.approx(58.0)
    assert p["dmg_taken"][0] == pytest.approx(-S.DMG_REWARD * S.DMG_TAKEN_W * 42, abs=1e-6)
    assert p["dmg_dealt"][0] == 0.0
    others_zero(p, {"dmg_taken"})


def test_frag_and_death(env, arena):
    """frag: +1 to the killer; death: -1 to the one killed (a railgun hit on an enemy with 50 health)"""
    env.hp[1] = 50.0
    arm(env, 0, G.RG)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    p = frames(env, 3, first=fire(env, 0))
    assert p["frag"].tolist() == [1.0, 0.0]
    assert p["death"].tolist() == [0.0, -1.0]
    others_zero(p, {"frag", "death", "dmg_dealt", "dmg_taken", "rail", "high", "deaths_other", "big_order",
                    "items_other", "drops"})


@pytest.mark.parametrize("dist,want", [(400.0, 0.0), (650.0, 0.1), (900.0, 0.2)])
def test_rail_far_pay(env, dist, want):
    """rail: a railgun hit pays the shooter RAIL_FAR_PAY (0.2) x the share of the way from RAIL_FAR_LO (500) to RAIL_FAR_HI (800)
    units apart (origin to origin), and takes as much from the one hit"""
    T.alive(env)
    a, b = T.open_pair(env, dist - 10, dist + 10)
    T.place(env, 0, a)
    T.place(env, 1, b)
    env.hp[:] = 200.0
    env.armor[:] = 0.0
    T.look_at(env, 1, a)
    T.step(env, 6)
    arm(env, 0, G.RG)
    T.look_at(env, 0, env.state[1, :3] + [0, 0, 10])
    d = float(np.linalg.norm(env.state[0, :3] - env.state[1, :3]))
    p = frames(env, 3, first=fire(env, 0))
    assert env.hp[1] < 125.0                                # (hit: 80 points)
    w = S.RAIL_FAR_PAY * min(1.0, max(0.0, (d - S.RAIL_FAR_LO) / (S.RAIL_FAR_HI - S.RAIL_FAR_LO)))
    assert w == pytest.approx(want, abs=0.01)
    # (the code measures the distance after the hit's push: up to 0.01 of pay, a few units, from the distance before the shot)
    assert p["rail"][0] == pytest.approx(w, abs=0.01) and p["rail"][1] == pytest.approx(-p["rail"][0], abs=1e-6)
    assert (p["rail"][0] == 0.0) == (want == 0.0)


# ---------------------------------------------------------------- items
def item_of(env, lab=None, kind=None, val=None):
    for i in range(env.nI):
        k_, v_, _, _, l_ = env.item_def[i]
        if (lab is None or l_ == lab) and (kind is None or k_ == kind) and (val is None or v_ == val):
            return i
    raise AssertionError("no such item")


def take(env, it, hp=None, armor=None):
    """he (seat 0) takes item it, the enemy far off; his health and armor set first -> the pay terms over 3 frames"""
    T.alive(env)
    a, b = T.open_pair(env, 900, 3000)
    T.place(env, 1, b)
    T.place(env, 0, np.asarray(env.item_pos[it]) + [80, 0, 24])
    T.step(env, 2)
    if hp is not None:
        env.hp[0] = hp
    if armor is not None:
        env.armor[0] = armor
    env.item_up[:, it] = True
    env.pt_bal = None
    T.place(env, 0, np.asarray(env.item_pos[it]) + [0, 0, 24])
    return frames(env, 3)


@pytest.mark.parametrize("hp0,want", [(50.0, 50 * 0.004 + 50 * 0.002), (100.0, 100 * 0.002)])
def test_item_mega_by_points(env, hp0, want):
    """item_MH: the mega's pay by the points gained: ITEM_PT_LO (0.004) a point up to 100 health, ITEM_PT_HI (0.002) above; the
    enemy loses as much"""
    p = take(env, item_of(env, lab="MH"), hp=hp0)
    assert p["item_MH"][0] == pytest.approx(want, abs=1e-6)
    assert p["item_MH"][1] == pytest.approx(-want, abs=1e-6)
    others_zero(p, {"item_MH"})


@pytest.mark.xfail(strict=True, reason=F.text("ITEM_FLAT never pays"))
def test_item_flat_pays_its_value(env):
    """ITEM_FLAT ('MH:0.35,RA:0.30,YA:0.15', the settings' [pay]) names a flat pay for the mega: taking it from 100 health should
    pay 0.35"""
    p = take(env, item_of(env, lab="MH"), hp=100.0)
    assert p["item_MH"][0] == pytest.approx(0.35, abs=1e-6)


def test_item_red_and_other_armor(env):
    """item_RA: the red armor's 100 points from none, 0.004 a point; item_flat_other: any other health or armor by the same rule
    (a 50 armor from none: 0.2; a 25 health from 50: 0.1). YA's own term (item_YA) is for the yellow armor; Aerowalk's 50 armor
    is its yellow"""
    p = take(env, item_of(env, lab="RA"), armor=0.0)
    assert p["item_RA"][0] == pytest.approx(0.4, abs=1e-6) and p["item_RA"][1] == pytest.approx(-0.4, abs=1e-6)
    others_zero(p, {"item_RA"})
    it = item_of(env, kind="ar", val=50)
    lab = env.item_def[it][4]
    p = take(env, it, armor=0.0)
    term = "item_YA" if lab == "YA" else "item_flat_other"
    assert p[term][0] == pytest.approx(0.2, abs=1e-6)
    others_zero(p, {term})
    p = take(env, item_of(env, kind="hp", val=25), hp=50.0)
    assert p["item_flat_other"][0] == pytest.approx(0.1, abs=1e-6)
    others_zero(p, {"item_flat_other"})


def test_item_decay_charges_back(env):
    """item_decay: what was paid above 100 is charged back as it ticks down: ITEM_DECAY (0.002) a point, 1 point a second, the
    enemy given as much"""
    take(env, item_of(env, lab="MH"), hp=100.0)
    p = frames(env, 40)
    assert p["item_decay"][0] == pytest.approx(-0.002 * 40 * 0.025, abs=1e-6)
    assert p["item_decay"][1] == pytest.approx(0.002 * 40 * 0.025, abs=1e-6)


def test_big_order(env):
    """big_order: the big three weapons (rockets, lightning, rail) by order in a life: the first 0.12, the second 0.16, the third
    0.20 (BIG_PICK_SEQ, 3.0g H3; with no measure from the trainer W is the pay by order); the enemy loses as much; a weapon he holds
    already pays nothing"""
    env.big_got[0] = False
    env.has[0, [G.RL, G.LG, G.RG]] = False
    got = []
    for w in (G.RL, G.LG, G.RG, G.RL):
        if w == G.RL and len(got) == 3:
            env.has[0, G.RL] = True
        p = take(env, item_of(env, kind="wp", val=w))
        got.append((round(float(p["big_order"][0]), 6), round(float(p["big_order"][1]), 6)))
    assert got == [(0.12, -0.12), (0.16, -0.16), (0.2, -0.2), (0.0, 0.0)], got


# ---------------------------------------------------------------- the stack he keeps
def test_stack_keep_bare(env, arena):
    """stack_keep: with none of the big three weapons, STACK_BARE (0.25) x min(1, seconds bare / 5) a minute is taken from him;
    holding one, nothing"""
    env.has[0, [G.RL, G.LG, G.RG]] = False
    env.bare_t[0] = 10.0
    p = frames(env, 4)
    assert p["stack_keep"][0] == pytest.approx(-0.25 * 4 * 0.025 / 60, rel=1e-4)
    env.has[0, G.RL] = True
    p = frames(env, 4)
    assert p["stack_keep"][0] == 0.0


# ---------------------------------------------------------------- the terms that pay nothing
ZERO = {   # term: why it pays nothing in this game (settings/game.toml)
    "jerk": "COST_JERK_W = 0", "hop": "JUMP_COST = 0", "blind_fire": "BLIND_FIRE_W = 0",
    "blind_rocket": "BLIND_RL_DMG = 0", "high": "HIGH_PAY = 0",
    "item_seek": "ITEM_SEEK = 0", "speed": "SPEED_PAY = 0", "intent_switch": "INTENT_SWITCH = 0",
    "watch": "WATCH_PAY = 0", "preaim": "PREAIM_PAY = 0", "lg_quiet": "LG_QUIET_COST = 0", "edge": "EDGE_PAY = 0",
    "cover": "COVER_PAY = 0", "near_miss": "NEAR_PAY = 0", "rail_line": "RAIL_LINE_PAY = 0",
    "contest": "CONTEST_W = 0", "contest_sec": "CONTEST_W = 0", "stack_diff": "no STACK_DIFF: nothing is paid between its marks",
    "move_round": "KIND_P = [1, 0, 0, 0]: no movement rounds", "course": "DRILL_P = 0: no drills",
    "runs": "ITEM_RUN_P = 0, JUMP_RUN_P = 0: no runs", "speed_run": "ITEM_RUN_P = 0: no item runs (SPEED_PAY_RUN 0.4)",
    "style": "STYLE_P = 0",
    "way_claw": "PACE_PAY = 0, SPEED_PAY = 0 (a trip given up gives back its pace and speed pay; 3.0g H3 deleted the way's own pay)",
    "shot_price": "no shot price in this game: a mark with nothing booked before it",
}
MARKS = {   # terms booked by a mark: whatever the pay gained between two marks that no named booking took
    "items_other": "a pickup's pay not booked by name",
    "deaths_other": "the deaths' phase's pay not booked as frag or death",
    "drops": "dropped weapons' pay",
    "know": "nothing between its two marks",
    "win_pay": "the judge's win pay (WIN_ADD 0.33, JUDGE_PAY): a fitted table's chance of winning; not constructed here",
    "win_part": "the blend's win part (WIN_ADD x the change of the judge's chance of winning): its amount is a fitted table's, "
                "not constructed here; its sign and zero-sum are (a hit: + to the shooter, as much - to the one hit)",
}
PAY_ZERO_SETTINGS = ["CEDE_W", "CONTEST_W", "COST_JERK_W", "COVER_PAY", "EDGE_PAY", "FADE_V", "HIGH_PAY",
                     "ITEM_SEEK", "JUMP_COST", "LG_QUIET_COST", "NEAR_PAY", "PACE_PAY", "PREAIM_PAY", "RAIL_LINE_PAY",
                     "RG_FAR_PRICE", "SPEED_PAY", "WATCH_PAY", "WIN_SHAPE_K", "WIN_W"]   # (3.0g H3: ITEM_REWARD, RAIL_PICK_PAY, STACK_LOW,
#                                                     STACK_PAY, STACK_WPN deleted with their code, rule 7)


def test_zero_terms_pay_nothing(env):
    """every term listed as paying nothing pays 0 on every seat-frame of 1,200 frames of random play (deaths, pickups, shots);
    the marks' largest amounts are printed"""
    from tests.names import played as P
    rng = np.random.default_rng(5)
    worst = {t: 0.0 for t in list(ZERO) + list(MARKS)}
    for _ in range(1200):
        _, _, _, info = env.step(P.random_actions(env, rng))
        for t in worst:
            worst[t] = max(worst[t], float(np.abs(info["pay_terms"][:, IX[t]]).max()))
    print("marks, largest |pay| a seat-frame:", {t: worst[t] for t in MARKS})
    assert all(worst[t] <= 1e-6 for t in ZERO), {t: worst[t] for t in ZERO if worst[t] > 1e-6}


def test_zero_pay_settings_listed():
    """the [pay] numbers at zero (rule 7: a part at zero is deleted; listed for the owner, nothing changed here) are exactly the
    ones this suite lists; a new zero or a new value shows here"""
    zeros = sorted(k for k in S.parts["pay"] if isinstance(getattr(S, k), (int, float)) and not isinstance(getattr(S, k), bool)
                   and getattr(S, k) == 0)
    assert zeros == sorted(PAY_ZERO_SETTINGS), zeros


def test_every_term_has_a_test():
    """every pay term is tested by a constructed event above, listed as paying nothing, or a mark"""
    constructed = {"dmg_dealt", "dmg_taken", "frag", "death", "rail", "item_MH", "item_RA", "item_YA", "item_flat_other",
                   "item_decay", "big_order", "stack_keep", "big_trip"}     # (big_trip: tests/names/test_trip.py)
    left = set(G.PAY_TERMS) - constructed - set(ZERO) - set(MARKS)
    assert not left, sorted(left)
