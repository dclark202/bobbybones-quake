"""(3.0f S4b; the card's section 4, BUILD.md ANSWERS 14) The truth of the brain's new readouts: columns of info["aux"] (game/game_base3_instr.py
AUX_COLS, the TRACK_TRUTH family, named there as AUX_30F), made once a frame by aux() (game/game_truth.py) with the rest of the truth.
Labels only: never an input, never paid, nothing in the simulator reads them; no random number is drawn and nothing the game plays with
is changed (the only state kept is this module's own clocks, bt_*, read by nothing else).

  en_has_<w>, en_ammo_<w>   the enemy's nine weapons in his possession (0/1) and his ammo for each (the game's own count; the gauntlet's
                            ammo is what the game keeps, never used): the game's `has` and `ammo` of the enemy's seat
  en_hp, en_armor           the enemy's health and armor (after the step: on the frame he died, his new life's)
  me_lethal, en_lethal      the least damage that kills him, the enemy, in one hit by the game's armor rule (inputs_weapon_choice.would_kill,
                            ARMOR_ABSORB with its ceiling): lethal_np; 0 for a body at 0 health or less
  en_died                   the enemy died in this step (step()'s `died` of the enemy's seat)
  en_shoot_me               1: within the last SHOOT_WINDOW seconds the enemy fired (his reload clock fire_cd jumped up: a shot left his
                            trigger, any weapon) while he had him in view by the game's own sight test of the enemy's seat (`visible`
                            of that seat: his cone and a clear line) and turned within FACE_DEG of the line from the enemy's eye to his
                            body's middle; or the enemy's damage reached him. A death of either clears it
  en_aims_me                1: now, the enemy has him in view by the game's sight test of the enemy's seat and is turned within FACE_DEG
                            (15 degrees, Gemini's value, the card's section 4) of the line from the enemy's eye to his body's middle
  en_los                    1: the line from his eye to the enemy's middle (the enemy's origin + 4 units, the aim label's point:
                            game/cf_aim.py) is clear, in any direction, both alive (the "clear line" of 3.0f's freelook label, deleted
                            by 3.0g: its definition, computed here for every seat every frame)"""
import numpy as np

from game_base1_const import DT, WEAPONS

SHOOT_WINDOW = 0.5                                           # seconds: "he is shooting at me" holds this long after a shot at him
FACE_DEG = 15.0                                              # "turned toward me": within this of the line to his body
MID_UP = 4.0                                                 # a body's middle above its origin (game/cf_aim.py's point)
NONE_T = 99.0


def lethal_np(hp, armor, absorb):
    """[n] the least whole damage that kills a body of this health and armor in one hit by the game's armor rule (would_kill: the armor
    takes ceil(absorb x dmg) while it lasts, the rest comes off the health). d - min(armor, ceil(absorb d)) does not fall as d rises, so the
    least d is found by halving. 0 where the health is 0 or less"""
    hp = np.asarray(hp, np.float64)
    ar = np.maximum(np.asarray(armor, np.float64), 0.0)
    lo = np.ones_like(hp)                                    # (kills at hi, not at lo - 1)
    hi = np.maximum(np.ceil(hp + ar), 1.0)                 # (kills: d - min(ar, ...) >= d - ar >= hp)

    def kills(d):
        return hp - (d - np.minimum(ar, np.ceil(absorb * d))) <= 0.0
    for _ in range(64):
        if not (hi > lo).any():
            break
        mid = np.floor((lo + hi) / 2.0)
        k = kills(mid)
        hi = np.where(k, mid, hi)
        lo = np.where(k, lo, mid + 1.0)
    return np.where(hp > 0, hi, 0.0)


def _faces(env, who, at, deg):
    """[k] bool: seat who's view (yaw, pitch) within deg of the line from his eye to `at` [k, 3]"""
    eye = env._eye(env.state)[who].astype(np.float64)
    to = np.asarray(at, np.float64) - eye
    d = np.linalg.norm(to, axis=1) + 1e-9
    yr, pr = np.radians(np.asarray(env.yaw, np.float64)[who]), np.radians(np.asarray(env.pitch, np.float64)[who])
    view = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], 1)
    return (view * to).sum(1) / d >= np.cos(np.radians(deg))


def enemy_weapons(env, out, C, rows, foe):
    """the columns of rows `rows` [k] (seats) that say their enemy's (foe [k]) weapons: en_has_<w>, en_ammo_<w> (and TRACK_TRUTH's
    en_own_<w> where info["aux"] has them: the same has), from the game's has and ammo. (3.0g G3: also called where a copy's seat is given a
    weapon before the frame's inputs are made, game/match_copy.py land: the enemy's row of the gifted seat)"""
    rows, foe = np.asarray(rows, np.int64), np.asarray(foe, np.int64)
    has = np.asarray(env.has, bool)[foe]
    ammo = np.asarray(env.ammo, np.float64)[foe]
    for w, wn in enumerate(WEAPONS):
        out[rows, C["en_has_" + wn]] = has[:, w]
        out[rows, C["en_ammo_" + wn]] = ammo[:, w]
        if "en_own_" + wn in C:
            out[rows, C["en_own_" + wn]] = has[:, w]


def cols(env, out, C, state, foe, st, died, absorb):
    """aux()'s columns of the brain's new readouts (see the module's note) into out [seats, len(AUX_COLS)] by the names C"""
    n = env.n
    foe = np.asarray(foe, np.int64)[:n]
    enemy_weapons(env, out, C, np.arange(n), foe)
    hp, ar = np.asarray(env.hp, np.float64), np.asarray(env.armor, np.float64)
    out[:, C["en_hp"]] = hp[foe]
    out[:, C["en_armor"]] = ar[foe]
    leth = lethal_np(hp[:n], ar[:n], absorb)
    out[:, C["me_lethal"]] = leth
    out[:, C["en_lethal"]] = leth[foe]
    dd = np.zeros(n, bool) if died is None else np.asarray(died, bool)[:n]
    out[:, C["en_died"]] = dd[foe]
    alive = hp[:n] > 0
    both = alive & alive[foe]
    # ---- the enemy in view of me by his own sight test, turned within FACE_DEG of the line to my middle
    mid_me = np.asarray(state, np.float64)[:n, :3] + np.array([0.0, 0.0, MID_UP])
    vis = np.asarray(env.visible, bool)[:n]
    aims = vis[foe] & both & _faces(env, foe, mid_me, FACE_DEG)
    out[:, C["en_aims_me"]] = aims
    # ---- a clear line from my eye to the enemy's middle, any direction
    eye = env._eye(state)[:n].astype(np.float32)
    mid_en = (np.asarray(state, np.float32)[foe, :3] + np.array([0, 0, MID_UP], np.float32)).astype(np.float32)
    clear = env.w.lines(eye, mid_en, mask=env.sight) >= 0.999
    out[:, C["en_los"]] = clear & both
    # ---- he is shooting at me: a shot left his trigger while he aimed at me, or his damage reached me (a clock of its own)
    cd = np.asarray(env.fire_cd, np.float64)[:n]
    if getattr(env, "bt_cd", None) is None or len(env.bt_cd) != n:
        env.bt_cd = cd.copy()
        env.bt_shot_t = np.full(n, NONE_T)
    fired = cd > env.bt_cd + 1e-6
    env.bt_cd = cd.copy()
    hit = np.zeros(n, bool)
    if st is not None:
        for (a_, v_), dmg in st["by"].items():
            if dmg > 0 and 0 <= v_ < n and 0 <= a_ < n and a_ != v_ and foe[v_] == a_:
                hit[v_] = True
    at_me = (fired[foe] & aims) | hit
    t_ = np.minimum(env.bt_shot_t + DT, NONE_T)
    t_ = np.where(at_me, 0.0, t_)
    t_ = np.where(dd | dd[foe] | ~both, NONE_T, t_)
    env.bt_shot_t = t_
    out[:, C["en_shoot_me"]] = t_ < SHOOT_WINDOW - 1e-9
