"""Checkpoint validation, layout extraction, loading, and 3.0d helper checks for teacher/torch_policy.py."""
import json
import math
import torch

from teacher import legs_unify as LU_
from teacher import win_value as win_value_

from teacher.policy_shape import (ACTION_DIMS, BTOK_GATE, H, HOLD_OUT, LEGS_D, LEGS_SMOOTH_M, MOVE_AIM_PFX,
                                    RULE_FADE_G, TURN_MID_G)


def _eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def layouts_of(ck):
    """the layouts main() makes from the save (2652-3131): {name: layout}"""
    return dict(
        ATT=dict(ck["attn"], btok=int(ck["btoken"]["dim"])),
        TRK_L=dict(ck["track"], weights=dict(pos=1.0, vel=0.0, band=0.5, hand=0.25, own=0.25), src="belief", inp=int(ck["belief"]["hid"])),
        BEL_L=ck["belief"],
        TRZ_L=dict(ck["track_z"], weights=dict(zone=0.5, spd=0.25, dir=0.25)),
        AH_L=dict(ck["ahead"]),
        CTL_L=ck["control"],
        H2L=dict(ck["head2"], ctrl_src="belief"),
        RF_L=dict(ck["rule_fade"], readers=True, blind=True),
        UNI=LU_.as_layout(ck["legs_unify"]),
        INPUTS_CK=ck["inputs"],
    )


def ugm_for(dev):
    """[3855] the guide's maps (LU_.GuideMaps(UNI, dev)) on the device the branch's inputs are on: made once a device"""
    from teacher import torch_policy as TP
    k = str(dev)
    if k not in TP.UGM:
        TP.UGM[k] = LU_.GuideMaps(TP.UNI, dev)
    return TP.UGM[k]


def _no_floor(name, layout):
    """(3.0e) a layout as set_layouts compares it: the item picker's (H2L) without its slow plan's pull floor"""
    if name != "H2L" or not isinstance(layout, dict) or "slowplan" not in layout:
        return layout
    sp = {k: v for k, v in dict(layout["slowplan"]).items() if k != "floor"}
    return dict(layout, slowplan=sp)


def pull_floor(ck):
    """(3.0e, rule 10) the pull's floor a save plays with: its own (ck["head2"]["slowplan"]["floor"])"""
    return float(ck["head2"]["slowplan"]["floor"])


def set_layouts(ck):
    """the module's layouts from a save; a second save must have the same (one configuration a process)"""
    from teacher import torch_policy as TP
    lay = layouts_of(ck)
    if TP.ATT is not None:                                   # (3.0e: the pull's floor is each network's own, read from its save by its player:
        same = all(_eq(_no_floor(k, getattr(TP, k)), _no_floor(k, v)) for k, v in lay.items())   # not a layout the process shares)
        if not same:
            raise ValueError("torch_policy: a save with other layouts than the one this process loaded first")
        return
    for k, v in lay.items():
        setattr(TP, k, v)
    TP.UGM = {}


def check_torch(ck):
    """[(what, holds)] the conditions the trims here keep decided beyond teacher/train/save30.py check_config"""
    lu = ck.get("legs_unify") or {}
    rf = ck.get("rule_fade") or {}
    live = (ck.get("live") or {}).get("trainer") or {}
    sd = ck["model"]
    return [
        ("the rule fade at g 1 (RULE_FADE_G), its second group at 0", float(rf.get("g", 0.0)) == RULE_FADE_G and float((rf.get("more") or {}).get("g", 0.0)) == 0.0
         and not (rf.get("clean") or {}).get("cols")),
        ("the turn's opening at g 1 (TURN_MID_G): the save's turn_mid30 and its live file", float(dict(ck["turn_mid30"]).get("g", 0.0)) == TURN_MID_G
         and float(live.get("TURN_MID_G", TURN_MID_G)) == TURN_MID_G),
        ("the legs' smoothing at 0", float(ck.get("legs_smooth_m") or 0.0) == LEGS_SMOOTH_M),
        ("no guide, no residual, the gate and the door", int(lu.get("guide", 0)) == 0 and int(lu.get("residual", 0)) == 0 and bool(lu.get("gate"))
         and bool(lu.get("feat"))),
        ("the hands' memory 512, the movement network 66 wide", int(sd["gru.weight_hh"].shape[1]) == H and int(sd["legs.0.weight"].shape[1]) == LEGS_D),
        ("no head, slow memory, order, map cells, passr/fight/space, near/via/value parts, w24", ck.get("head") is None and ck.get("slow") is None
         and not ck.get("ordered") and not any(k.startswith(("cell.", "passr.", "fight.", "space.", "near.", "via.", "vpi.", "vpw.", "h2vw.",
                                                              "h2vc.", "vr.", "vwm.", "w24_emb.", "w24_mot.", "head.", "slow.", "order."))
                                               for k in sd)),
        ("the drill's vector (RDRILL) and the aux heads place/appear/fight/items/near", "rdr_emb" in sd and all("aux.{}.weight".format(k) in sd
                                                                                                    for k in ("place", "appear", "fight", "items", "near"))
         and not any("aux.{}.weight".format(k) in sd for k in ("target", "strength", "first"))),
        ("the item picker's weapon part, no fire part, no combat order", "head2.winp.weight" in sd and "head2.fsc.weight" not in sd
         and "head2.op_v.weight" not in sd),
        ("the brain's token 69 wide, its gate at 1 (BTOK_GATE)", int((ck.get("btoken") or {}).get("dim", 0)) == 69
         and float((ck.get("btoken") or {}).get("gate", 0.0)) == BTOK_GATE and float(live.get("BTOK_GATE_CAP", BTOK_GATE)) == BTOK_GATE),
    ]


def has_move_aim(sd):
    """(3.0d) does a state dict hold the movement-and-aim part's weights"""
    return any(str(k).startswith(MOVE_AIM_PFX) for k in sd)


def add_move_aim(net, cfg=None):
    """(3.0d, card B) the movement-and-aim part on the network (teacher/train/move_aim.py): its shape from a save's "move_aim" entry
    (config: version 1, or (3.0e, card 18) version 2 with the weapon row's columns by name), else the part's own; its last layers at
    zero (every add exactly 0 until it learns). Returns the part"""
    from teacher.train import move_aim as MA
    c = dict(cfg or {})
    c.setdefault("memory", H)
    c.setdefault("dims", list(ACTION_DIMS[:6]))
    net.move_aim = MA.make(c)
    assert tuple(net.move_aim.dims) == tuple(ACTION_DIMS[:6]) and int(net.move_aim.memory) == H, "the part does not fit 3.0c's network"
    return net.move_aim


def move_aim_version(sd):
    """(3.0e) the movement-and-aim part's version a state dict holds: 0 none, 1 (3.0d's), 2 (with the weapon row)"""
    if not has_move_aim(sd):
        return 0
    from teacher.train import move_aim as MA
    return 2 if any(str(k).startswith(MOVE_AIM_PFX + MA.ROW_PFX) for k in sd) else 1


def player_settings(ck):
    """(3.0d, CLAUDE.md rule 10) the per-network settings a save plays with, from its player block: HOLD_TARGETS (the pros' eight holding
    places among his targets; none: true, as every save before 3.0d) and AIM_DICE_MEMORY_MS (the aim's dice memory; none: 0, fresh dice);
    (3.0e) WEAPON_KEY_MASK (the weapon keys he cannot use out of his choices; none: false, as every save before 3.0e); (3.0e, change 19)
    ABSENT_TARGET_MASK (the targets that lead nowhere for him this round out of his choices; none: false, as every save before it)"""
    pl = ck.get("player") or {}
    return dict(hold_targets=bool(pl.get("HOLD_TARGETS", True)), aim_dice_memory_ms=float(pl.get("AIM_DICE_MEMORY_MS", 0.0)),
                wkey_mask=bool(pl.get("WEAPON_KEY_MASK", False)), absent_target_mask=bool(pl.get("ABSENT_TARGET_MASK", False)))


def hold_bound(pull_g, floor):
    """(3.0d, A3) why a masked holding place cannot come back after out_: the adds made after it are finite and bounded."""
    g_hi, g_lo = -math.log(-math.log(1.0 - 1e-7)), -math.log(-math.log(1e-12))
    return HOLD_OUT + 0.0 + g_hi, g_lo + float(pull_g) * math.log(float(floor))


def zero_move_aim(part):
    """(3.0d) the part's adds made exactly zero (its three heads' last layers; version 2: and its weapon-row weights), as a network
    without the part plays"""
    with torch.no_grad():
        for hd_ in (part.keys, part.aim, part.fire):
            hd_[2].weight.zero_()
            hd_[2].bias.zero_()
        zero_move_aim_row(part)


def zero_move_aim_row(part):
    """(3.0e) a version-2 part's weapon-row weights made zero: it then adds exactly what a version-1 part of its other weights adds"""
    if getattr(part, "wrow", None) is not None:
        with torch.no_grad():
            for p_ in part.wrow.parameters():
                p_.zero_()


def load_net(net, sd):
    """a network's weights. Only the rail drill's vector (rdr_emb: ten of the league's anchors predate it; it plays nowhere) and the
    movement-and-aim part (3.0d's: no league file has it; it stays as it is, its adds zeroed when the file lacks it) may be missing;
    nothing may be left over (W-073: the other tolerances fitted no save 3.0d plays). (3.0e, card 18) A file with a version-1 part
    loaded into a network with a version-2 part: the weapon-row weights zeroed, so it plays as its own version 1 to the bit; a file with
    a version-2 part into a network whose part is version 1 or none: refused (its row would be dropped)"""
    part = getattr(net, "move_aim", None)
    v_file, v_net = move_aim_version(sd), (0 if part is None else int(getattr(part, "version", 1)))
    if v_file == 2 and v_net != 2:
        raise ValueError("the file's movement-and-aim part is version 2 (it reads the weapon row): the network's is {}".format(v_net or "none"))
    bad = net.load_state_dict(sd, strict=False)
    odd = [k_ for k_ in list(bad.missing_keys) + list(bad.unexpected_keys) if k_ != "rdr_emb" and not k_.startswith(MOVE_AIM_PFX)]
    assert not odd, "the network does not fit: {}".format(odd)
    if part is not None and v_file == 0:
        zero_move_aim(part)
    elif part is not None and v_file == 1:
        zero_move_aim_row(part)


def load(src, device="cpu"):
    """(net, wv, ck): the save at path src (or a checkpoint dict), checked, its network and its win value, every weight strict"""
    from teacher import torch_policy as TP
    from teacher.train.save30 import check_config
    ck = torch.load(src, weights_only=False, map_location="cpu") if not isinstance(src, dict) else src
    bad = [w for w, ok in list(check_config(ck)) + list(check_torch(ck)) if not ok]
    if bad:
        raise ValueError("torch_policy: the save is outside 3.0c's configuration: {}".format("; ".join(bad)))
    TP.set_layouts(ck)
    net = TP.Policy()
    if has_move_aim(ck["model"]):
        add_move_aim(net, ck["move_aim"])
    net.hold_targets = player_settings(ck)["hold_targets"]
    net.absent_on = player_settings(ck)["absent_target_mask"]   # (3.0e, change 19) its own mask of the targets that lead nowhere
    if player_settings(ck)["wkey_mask"]:                     # (3.0e) the mask on his own inputs as his own norm makes them
        net.wkey_rule = TP.wkey_rule(ck["statement"], ck["obs_mean"], ck["obs_var"])
    load_net(net, ck["model"])
    net.load_state_dict(ck["model"], strict=True)
    net = net.to(device)
    wv = win_value_.make_module(ck["win_value"]["layout"])
    wv.load_state_dict(ck["win_value"]["model"], strict=True)
    return net, wv.to(device), ck
