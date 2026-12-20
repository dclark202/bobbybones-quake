"""The saves of 3.0c's line as the torch path reads them (W-059 stage 2c; the one reader since the numpy player was removed at the
integration, d30i): what a save must hold to be played by 3.0c's network (check_config), its input statement (list 30d, the one list of
the run), its [player] block (eyes, hand, keys, senses, targets) from its own record.

    check_config(ck) -> [(what, holds)]          refuse a save for which one does not hold
    statement_of(ck, path) -> (statement, list)   the save's inputs by name (list 30d, 30e or 30f: teacher/train/inputs_30d.py,
                                                  inputs_30e.py; 30f for now 30e's); any other list refused
    record_of(ck) -> dict                         what player_block reads of a save
    player_block(record, list_name) -> (block, sources)
    player_flat(block) -> {name: value}           the block as one table, as a save holds it and the game's set_seat_block takes it"""
import os
import sys

import numpy as np

from teacher import head2
from teacher.train import inputs_30d, inputs_30e

STATEMENTS = {"30d": inputs_30d, "30e": inputs_30e,         # (3.0e: list 30e, 30d's with the ten "weapon choice" inputs; a 30d save plays
              "30f": inputs_30e}                             # in the checks and on the server as it is, and in 3.0e's run converted to 30e by
#                                                              3.0e's maker, now teacher/train/make_start_30gnc.py; a 3.0c-era save is converted to 30d first,
#                                                              teacher/train/make_start_30d.py). (3.0f, F-04) list 30f: for now list 30e's
#                                                              names and widths exactly; stage S6 gives it its own module and content

# the first repository's code defaults at 3.0c's code (47f2017, sim/duel_env_ffa.py) for the per-player names a save's record leaves unset
DEFAULTS_47F2017 = dict(AIM5_LEAD=0.0, PERCEPT_SPEED_MAX=1.5, PERCEPT_SPEED_MAX_LG=0.0, PERCEPT_SPEED_MAX_RG=0.001, HB_CODIR=0.0,
                        KEY_SETS=False, FIRE_HOLD=7)
# 3.0c's final values the save's record does not carry (docs/runs/3.0c/PLAYED.md: "Set in the command only")
RUN_30C_FINAL = dict(KEY_SETS=True)


PLAYER_NAMES = dict(
    eyes=("ACQUIRE_MS", "AIM2_CAP_ECC", "AIM2_CAP_SLIP", "AIM2_C_ECC", "AIM2_C_SLIP", "AIM2_E0", "AIM2_FOCUS_GAIN", "AIM2_FOCUS_SIG", "AIM2_S0",
          "AIM2_SPLIT_W", "AIM2_W", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_PURSUIT_GAIN", "AIM3_PURSUIT_TAU", "AIM3_RELOAD",
          "AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_W", "AIM5_LEAD", "FLINCH_MAX", "FLINCH_PER_DMG", "FLINCH_TAU", "PERCEPT_SIGMA", "PERCEPT_SPEED",
          "PERCEPT_SPEED_MAX", "PERCEPT_SPEED_MAX_LG", "PERCEPT_SPEED_MAX_RG", "PERCEPT_TAU", "PROJ_NOTICE_MS", "PROJ_READ_MS", "RANGE_TAU",
          "RANGE_WEBER", "REACT_MS", "VEL_DELAY_MS", "VEL_TAU", "VEL_WEBER"),
    hand=("HB_BETA", "HB_CODIR", "HB_FC", "LEVEL_PULL", "MOTOR_BASE", "MOTOR_NOISE", "PAD_DEG", "AIM_DICE_MEMORY_MS"),
    keys=("FIRE_HOLD", "JUMP_EVERY", "KEY_BURST", "KEY_EVERY", "KEY_RATE", "KEY_SETS", "NO_WALK"),
    senses=("ENEMY_ITEM_SEEN", "HEAR_TREND", "NOISE_DELAYED",                 # (3.0d) what he is told
            "SENSE_POINT",                                                    # (3.1, W-105) the trace his senses use
            "SIDE_TABLES",                                                    # (3.0f S1) the side tables beside his inputs
            "PREDICTS_ENEMY_RIGHT",                                           # (ex_3.0_3) where the enemy will be, from his path
            "SEES_ENEMY_RIGHT"),                                              # (ex_3.0_3) what he senses and remembers of the enemy
    targets=("ENEMY_WAY", "HOLD_TARGETS",                                     # (3.0d) where his targets lead
             "ABSENT_TARGET_MASK"),                                           # (3.0e, change 19) the targets that lead nowhere
    weapons=("WEAPON_KEY_MASK",                                               # (3.0e) the weapon keys he may draw
             "AIM_LABEL",                                                     # (3.0f S2) the aim label worked out for his seats
             "NO_LG",                                                         # (3.0d-rr) the lightning gun never his
             "DMG_W", "UNOWNED_IN_PAY",                                       # (ex_3.0_2) his pay by weapon (text: game/weapon_tables.py)
             "RAIL_FAR_PAY"))                                                 # (ex_3.0_3) the far-rail bonus he gets and loses
_OLD_NAMES = tuple(k for part in ("eyes", "hand", "keys") for k in PLAYER_NAMES[part] if k != "AIM_DICE_MEMORY_MS")
INT_NAMES = ("FIRE_HOLD",)
BOOL_NAMES = ("KEY_SETS", "NO_WALK", "ENEMY_ITEM_SEEN", "HEAR_TREND", "NOISE_DELAYED", "ENEMY_WAY", "HOLD_TARGETS", "SENSE_POINT",
              "WEAPON_KEY_MASK", "ABSENT_TARGET_MASK", "SIDE_TABLES", "AIM_LABEL", "NO_LG", "PREDICTS_ENEMY_RIGHT", "SEES_ENEMY_RIGHT")
TEXT_NAMES = ("DMG_W", "UNOWNED_IN_PAY")                       # (ex_3.0_2) a row of the nine weapons written as text (game/weapon_tables.py)


def _settings_30c():
    game_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "game")
    if game_dir not in sys.path:
        sys.path.append(game_dir)
    import settings_30c
    return settings_30c


def before_30d():
    """{name: value} of every per-player name 3.0d and later runs added, at the value it had in the game before it (game/settings_30c.py:
    BEFORE_30D, 3.0c's values of 3.0d's names; added_after_30d(), 3.0d's values of every name added after 3.0d, 3.0f's included): what a
    save made before the name plays when its block lacks it"""
    m = _settings_30c()
    out = dict(m.BEFORE_30D, **m.added_after_30d())
    assert set(out) == {k for names in PLAYER_NAMES.values() for k in names} - set(_OLD_NAMES), \
        "BEFORE_30D and added_after_30d() are not the names added since 3.0c"
    return out


def check_config(ck):
    """[(what, holds)] every condition 3.0c's network (teacher/torch_policy.py, its trims) keeps decided"""
    sd = ck["model"]
    h2 = ck.get("head2") or {}
    lu = ck.get("legs_unify") or {}
    f22 = ck.get("fight22") or {}
    rf = ck.get("rule_fade") or {}
    w24 = ck.get("w24") or {}
    att = ck.get("attn") or {}
    np_ = lambda k: np.asarray(sd[k].float().numpy() if hasattr(sd[k], "float") else sd[k])    # noqa: E731
    h2W = {k[6:]: np_(k) for k in sd if k.startswith("head2.")}
    out = [
        ("no learned map (cell.weight)", "cell.weight" not in sd),
        ("a list of its own (input_names) and no movement inputs inside it (inputs.legs)", bool(ck.get("input_names")) and not (ck.get("inputs") or {}).get("legs")),
        ("no meld fades (meld)", not ck.get("meld")),
        ("the attention part with its door open", ck.get("attn") is not None and float(np.abs(np_("attn.door.weight")).sum()) > 0),
        ("the attention's layout without the memory query (mem)", not att.get("mem")),
        ("the brain's token, the brain and the belief", ck.get("btoken") is not None and "attn.btok_emb.weight" in sd and ck.get("belief") is not None),
        ("the brain's token gate above 0", float((ck.get("btoken") or {}).get("gate", 0.0)) > 0),
        ("the brain's inputs not faded (belief.fade g 0)", not float(((ck.get("belief") or {}).get("fade") or {}).get("g", 0.0)) > 0),
        ("the rule fade with readers, g above 0, no second or clean group", bool(rf) and bool(rf.get("readers")) and float(rf.get("g", 0.0)) > 0
         and not ((rf.get("more") or {}).get("cols") and float((rf.get("more") or {}).get("g", 0.0)) > 0) and not (rf.get("clean") or {}).get("cols")),
        ("no weapon timing (w24)", not w24.get("motor") and "w24_emb.weight" not in sd and "w24_mot.0.weight" not in sd),
        ("the legs' yaw, look and mid settings at their neutral values", float(ck.get("legs_yaw_g", 1.0) if ck.get("legs_yaw_g") is not None else 1.0) == 1.0
         and float(ck.get("legs_yaw_gate") or 0.0) == 0.0 and float(ck.get("legs_look_fade") or 0.0) == 0.0 and float(ck.get("mid_bias_level") or 0.0) == 0.0
         and float(ck.get("unmap_fade", lu.get("unmap_fade", 0.0)) or 0.0) == 0.0 and float(ck.get("legs_pos_yaw", lu.get("pos_yaw", 0.0)) or 0.0) == 0.0
         and float(ck.get("legs_soft_floor", lu.get("soft_floor", 0.0)) or 0.0) == 0.0),
        ("the turn's opening (turn_mid30) in the save", ck.get("turn_mid30") is not None),
        ("the legs' branch inside, legs_unify with the door (feat) open and the gate, no guide, no residual", "legs.0.weight" in sd and bool(lu.get("feat"))
         and "legs_door.weight" in sd and float(np.abs(np_("legs_door.weight")).sum() + np.abs(np_("legs_door.bias")).sum()) > 0 and bool(lu.get("gate"))
         and not lu.get("guide") and not lu.get("residual")),
        ("no switch fade", not ck.get("switch_fade")),
        ("the legs' switch retired (NO_SWITCH)", str((ck.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")),
        ("no slow memory, no ordered outputs, no v0.4 head", ck.get("slow") is None and not ck.get("ordered") and ck.get("head") is None),
        ("the strategy head (head2) with the goal part and the slow plan, nothing else of its parts", bool(h2) and head2.has_goal(h2) and bool(h2.get("slowplan"))
         and not h2.get("cmb") and not h2.get("ins") and not h2.get("keep") and not h2.get("slowhalf") and not h2.get("outlook")
         and not (h2.get("trk22") and h2.get("desc22")) and not int(h2["widths"].get("wv", 0)) and not int(h2["widths"].get("fight", 0))
         and not int(h2["widths"].get("slowback", 0)) and str(h2.get("ctrl_src", "none") or "none") != "none"),
        ("the head acts by its add (add above 0, mix 0, wadd 0: the weapon scores it would add, deleted in 3.0g-nc, are dropped on load, "
         "policy_shape.RETIRED_KEYS; no pointer, no fire push)", float(h2W.get("add", 0.0)) > 0 and float(h2W.get("mix", 0.0)) == 0.0
         and float(h2W.get("wadd", 0.0)) == 0.0 and "op_v.weight" not in h2W and "fsc.weight" not in h2W
         and float(np.abs(h2W["target.weight"]).sum() + np.abs(h2W["target.bias"]).sum()) > 0),
        ("the held draw at 1 and the pull above 0", float(h2W.get("held_g", 0.0)) > 0 and float(h2W.get("pull_g", 0.0)) > 0),
        ("the head's weapon part (winp) on", "winp.weight" in h2W),
        ("the fight network as the lever, its norm measured", bool(f22) and int((f22.get("layout") or {}).get("version", 0)) == 2
         and (f22.get("layout") or {}).get("norm") is not None),
        ("no nearby rows, via points, pass odds, instructions", ck.get("near23") is None and ck.get("via24") is None and ck.get("passodds") is None
         and ck.get("ins") is None),
        ("the brain's readouts trk and trz", "track.0.weight" in sd and "trackz.0.weight" in sd),
        ("the action dims of 3.0c's game", [int(x) for x in ck["action_dims"]] == [3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3]),
    ]
    return out


def statement_of(ck, path=""):
    """the save's input statement: list 30d's (teacher/train/inputs_30d.py), its names in order and its widths; another list is refused
    (a save of 3.0c's list is converted first: teacher/train/make_start_30d.py)"""
    lst = (ck.get("inputs") or {}).get("list")
    if lst not in STATEMENTS:
        raise ValueError("{} reads list {}: the torch path plays list {} only (a 3.0c-era save is converted to it first, "
                         "teacher/train/make_start_30d.py)".format(path, lst, " ".join(STATEMENTS)))
    st = STATEMENTS[lst]
    if [tuple(x) for x in ck["input_names"]] != [tuple(x) for x in st.TEACHER_NAMES]:
        raise ValueError("{}'s input names are not list {}'s own names, in order".format(path, lst))
    if int(ck["inputs"]["n_brain"]) != st.N_BRAIN or int(ck["inputs"]["n_hands"]) != st.N_HANDS:
        raise ValueError("{}: the brain / hands widths differ from list {}'s".format(path, lst))
    return st.statement(), lst


def record_of(ck):
    """what player_block reads of a save"""
    return dict(env_vars=dict(ck.get("env_vars") or {}), live=dict(ck.get("live") or {}), react_ms=ck.get("react_ms"),
                acquire_ms=ck.get("acquire_ms"), no_walk=ck.get("no_walk"), player=ck.get("player"))


def _typed(k, v):
    if k in TEXT_NAMES:
        return str(v)
    if k in BOOL_NAMES:
        return v if isinstance(v, bool) else str(v) not in ("0", "", "0.0", "False", "false")
    return int(float(v)) if k in INT_NAMES else float(v)


def player_flat(block):
    """the nested block ({"eyes": {...}, ...}) as one table {name: value}"""
    return {k: v for names in block.values() for k, v in names.items()}


def player_block(record, list_name):
    """(block, sources): the save's [player] block ({"eyes": {...}, "hand": {...}, "keys": {...}, "senses": {...}, "targets": {...}})
    from its own record: the block whole where the save holds one (the carried trainer's saves, the converted 3.0c-era saves); else the
    live values it held at its save (live.sim), its environment (env_vars), its own entries (react_ms, acquire_ms, no_walk); a name its
    record leaves unset: 3.0c's final value where PLAYED.md names one, else the first repository's code default at 3.0c's code. A name
    3.0d added that the save does not hold (a save made before 3.0d): the value it had in 3.0c's game (game/settings_30c.py). sources
    names where each value came from"""
    R = record
    b30 = before_30d()
    if R.get("player") is not None:                      # (W-045) a save of the carried trainer (teacher/train/trainer30.py) holds its
        pl = R["player"]                                 # [player] block whole (CLAUDE.md rule 10): played as it is, every name there
        miss = [k for names in PLAYER_NAMES.values() for k in names if k not in pl and k not in b30]
        if miss:
            raise ValueError("the save's player block lacks {}".format(miss))
        known = {k for names in PLAYER_NAMES.values() for k in names} | set(_settings_30c().RETIRED)
        unknown = sorted(k for k in pl if k not in known)
        if unknown:                                      # (a name nothing plays: refused, never ignored; a retired one is dropped by name)
            raise ValueError("the save's player block holds {}: not a per-player name (PLAYER_NAMES) nor a retired one "
                             "(game/settings_30c.py RETIRED)".format(unknown))
        block = {part: {k: _typed(k, pl[k] if k in pl else b30[k]) for k in names} for part, names in PLAYER_NAMES.items()}
        return block, {k: ("the save's player block" if k in pl else "the value before the name (game/settings_30c.py): not in the save's block")
                       for names in PLAYER_NAMES.values() for k in names}
    sim = (R["live"].get("sim") or {})
    ev = R["env_vars"]
    top = dict(REACT_MS=R["react_ms"], ACQUIRE_MS=R["acquire_ms"], NO_WALK=R["no_walk"])
    fast = str(ev.get("FAST_HANDS", "0")) not in ("0", "", "0.0")
    key_every = ev.get("KEY_EVERY")
    dflt = dict(DEFAULTS_47F2017, PAD_DEG=600.0 if fast else 240.0, KEY_EVERY=4.0,
                KEY_BURST=(20.0 if (fast and int(float(key_every or 4)) == 1) else (16.0 if fast else 10.0)))
    block, src = {}, {}
    for part, names in PLAYER_NAMES.items():
        block[part] = {}
        for k in names:
            if k in b30:
                v, s = b30[k], "the value before the name (game/settings_30c.py): a save made before 3.0d"
            elif k in top and top[k] is not None:
                v, s = top[k], "the save's own entry"
            elif sim.get(k) is not None:
                v, s = sim[k], "live.sim"
            elif ev.get(k) not in (None, ""):
                v, s = ev[k], "env_vars"
            elif k in RUN_30C_FINAL:
                v, s = RUN_30C_FINAL[k], "3.0c's PLAYED.md (not in the save's record)"
            else:
                v, s = dflt[k], "not in the save's record: the code default at 47f2017"
            block[part][k] = _typed(k, v)
            src[k] = s
    return block, src
