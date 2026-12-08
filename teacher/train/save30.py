"""The saves of 3.0c's line as the torch path reads them (W-059 stage 2c): what a save must hold to be played by 3.0c's network
(check_config), its input statement (list 30c), its [player] block (eyes, hand, keys) from its own record. Moved here from
teacher/teacher.py (the numpy player's load, which now reads them from here) so that the torch path (teacher.torch_policy, the trainer,
the checks' torch player, start30) needs nothing of the numpy player; the code is the same lines.

    check_config(ck) -> [(what, holds)]          refuse a save for which one does not hold
    statement_of(ck, path) -> (statement, "30c")  the save's inputs by name (teacher/inputs_30c.py); any other list refused
    record_of(ck) -> dict                         what player_block reads of a save
    player_block(record, list_name) -> (block, sources)"""
import numpy as np

from teacher import head2, inputs_30c

# the first repository's code defaults at 3.0c's code (47f2017, sim/duel_env_ffa.py) for the per-player names a save's record leaves unset
DEFAULTS_47F2017 = dict(AIM2_SMOOTH_K=1.0, AIM5_LEAD=0.0, PERCEPT_SPEED_MAX=1.5, PERCEPT_SPEED_MAX_LG=0.0, PERCEPT_SPEED_MAX_RG=0.001, HB_CODIR=0.0,
                        KEY_SETS=False, FIRE_HOLD=7)
# 3.0c's final values the save's record does not carry (docs/runs/3.0c/PLAYED.md: "Set in the command only")
RUN_30C_FINAL = dict(KEY_SETS=True)


PLAYER_NAMES = dict(
    eyes=("ACQUIRE_MS", "AIM2_CAP_ECC", "AIM2_CAP_SLIP", "AIM2_C_ECC", "AIM2_C_SLIP", "AIM2_E0", "AIM2_FOCUS_GAIN", "AIM2_FOCUS_SIG", "AIM2_S0",
          "AIM2_SMOOTH_K", "AIM2_SPLIT_W", "AIM2_W", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_PURSUIT_GAIN", "AIM3_PURSUIT_TAU", "AIM3_RELOAD",
          "AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_W", "AIM5_LEAD", "FLINCH_MAX", "FLINCH_PER_DMG", "FLINCH_TAU", "PERCEPT_SIGMA", "PERCEPT_SPEED",
          "PERCEPT_SPEED_MAX", "PERCEPT_SPEED_MAX_LG", "PERCEPT_SPEED_MAX_RG", "PERCEPT_TAU", "PROJ_NOTICE_MS", "PROJ_READ_MS", "RANGE_TAU",
          "RANGE_WEBER", "REACT_MS", "SURPRISE_MS", "VEL_DELAY_MS", "VEL_MIN", "VEL_TAU", "VEL_WEBER"),
    hand=("HB_BETA", "HB_CODIR", "HB_FC", "LEVEL_PULL", "MOTOR_BASE", "MOTOR_NOISE", "PAD_DEG"),
    keys=("FIRE_HOLD", "JUMP_EVERY", "KEY_BURST", "KEY_EVERY", "KEY_RATE", "KEY_SETS", "NO_WALK"))
INT_NAMES = ("FIRE_HOLD",)
BOOL_NAMES = ("KEY_SETS", "NO_WALK")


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
        ("the head acts by its add (add above 0, mix 0, wadd 0, no pointer, no fire push)", float(h2W.get("add", 0.0)) > 0 and float(h2W.get("mix", 0.0)) == 0.0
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
    """the save's input statement: list 30c's (teacher/inputs_30c.py), its names in order and its widths; another list is refused"""
    lst = (ck.get("inputs") or {}).get("list")
    if lst != "30c":
        raise ValueError("{} reads list {}: the torch path plays list 30c's saves only".format(path, lst))
    st = inputs_30c
    if [tuple(x) for x in ck["input_names"]] != [tuple(x) for x in st.TEACHER_NAMES]:
        raise ValueError("{}'s input names are not list 30c's statement's run-era names, in order".format(path))
    if int(ck["inputs"]["n_brain"]) != st.N_BRAIN or int(ck["inputs"]["n_hands"]) != st.N_HANDS:
        raise ValueError("{}: the brain / hands widths differ from list 30c's".format(path))
    return st.statement(), lst


def record_of(ck):
    """what player_block reads of a save"""
    return dict(env_vars=dict(ck.get("env_vars") or {}), live=dict(ck.get("live") or {}), react_ms=ck.get("react_ms"),
                acquire_ms=ck.get("acquire_ms"), no_walk=ck.get("no_walk"), player=ck.get("player"))


def player_block(record, list_name):
    """(block, sources): the save's [player] block ({"eyes": {...}, "hand": {...}, "keys": {...}}) from its own record: the block whole
    where the save holds one (the carried trainer's saves); else the live values it held at its save (live.sim), its environment
    (env_vars), its own entries (react_ms, acquire_ms, no_walk); a name its record leaves unset: 3.0c's final value where PLAYED.md names
    one (list 30c's saves), else the first repository's code default at 3.0c's code. sources names where each value came from"""
    R = record
    if R.get("player") is not None:                      # (W-045) a save of the carried trainer (teacher/train/trainer30.py) holds its
        pl = R["player"]                                 # [player] block whole (CLAUDE.md rule 10): played as it is, every name there
        miss = [k for names in PLAYER_NAMES.values() for k in names if k not in pl]
        if miss:
            raise ValueError("the save's player block lacks {}".format(miss))
        block = {part: {k: (bool(pl[k]) if k in BOOL_NAMES else int(pl[k]) if k in INT_NAMES else float(pl[k])) for k in names}
                 for part, names in PLAYER_NAMES.items()}
        return block, {k: "the save's player block" for names in PLAYER_NAMES.values() for k in names}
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
            if k in top and top[k] is not None:
                v, s = top[k], "the save's own entry"
            elif sim.get(k) is not None:
                v, s = sim[k], "live.sim"
            elif ev.get(k) not in (None, ""):
                v, s = ev[k], "env_vars"
            elif list_name == "30c" and k in RUN_30C_FINAL:
                v, s = RUN_30C_FINAL[k], "3.0c's PLAYED.md (not in the save's record)"
            else:
                v, s = dflt[k], "not in the save's record: the code default at 47f2017"
            if k in BOOL_NAMES:
                v = v if isinstance(v, bool) else str(v) not in ("0", "", "0.0", "False", "false")
            elif k in INT_NAMES:
                v = int(float(v))
            else:
                v = float(v)
            block[part][k] = v
            src[k] = s
    return block, src
