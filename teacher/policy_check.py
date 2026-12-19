"""Checkpoint validation, layout extraction, loading, and 3.0d helper checks for teacher/torch_policy.py. (3.0f, F-04) Every network
holds its own layouts (LAYOUTS, Policy.layouts) and its own parts (policy_shape.PARTS, Policy.parts): saves of other layouts load and
play side by side in one process."""
import json
import math
import torch

from teacher import legs_unify as LU_
from teacher import win_value as win_value_

from teacher.policy_shape import (ACTION_DIMS, BTOK_GATE, H, HOLD_OUT, LEGS_D, LEGS_SMOOTH_M, MOVE_AIM_PFX, PARTS,
                                    RULE_FADE_G, TURN_MID_G, drop_retired)


def _eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


# (3.0f, F-04) a network's layouts, each made from its own save as main() made them (2652-3131): the one table. Every network holds
# its own (Policy.layouts: two saves of other layouts load and play in one process); nothing here or in teacher/torch_policy.py holds a
# layout for the process. A part added later registers its layout here (None where a save has no such part) and Policy reads it from
# self.layouts
LAYOUTS = dict(
    ATT=lambda ck: dict(ck["attn"], btok=int(ck["btoken"]["dim"])),
    TRK_L=lambda ck: dict(ck["track"], weights=dict(pos=1.0, vel=0.0, band=0.5, hand=0.25, own=0.25), src="belief",
                          inp=int(ck["belief"]["hid"])),
    BEL_L=lambda ck: ck["belief"],
    TRZ_L=lambda ck: dict(ck["track_z"], weights=dict(zone=0.5, spd=0.25, dir=0.25)),
    AH_L=lambda ck: dict(ck["ahead"]),
    CTL_L=lambda ck: ck["control"],
    H2L=lambda ck: dict(ck["head2"], ctrl_src="belief"),
    RF_L=lambda ck: dict(ck["rule_fade"], readers=True, blind=True),
    UNI=lambda ck: LU_.as_layout(ck["legs_unify"]),
    INPUTS_CK=lambda ck: ck["inputs"],
    SIDE=lambda ck: ck.get("side"),                          # (3.0f) the side part's config (teacher/side30f.py config), None before 3.0f
)


def layouts_of(ck):
    """the layouts of the network a save holds, by LAYOUTS: {name: layout}"""
    return {k: f(ck) for k, f in LAYOUTS.items()}


def ugm_for(net, dev):
    """[3855] the guide's maps (LU_.GuideMaps of the network's own UNI) on the device the branch's inputs are on: made once a device,
    kept on the network (net.ugm)"""
    k = str(dev)
    if k not in net.ugm:
        net.ugm[k] = LU_.GuideMaps(net.layouts["UNI"], dev)
    return net.ugm[k]


def pull_floor(ck):
    """(3.0e, rule 10) the pull's floor a save plays with: its own (ck["head2"]["slowplan"]["floor"])"""
    return float(ck["head2"]["slowplan"]["floor"])


def check_torch(ck):
    """[(what, holds)] the conditions the trims here keep decided beyond teacher/train/save30.py check_config"""
    lu = ck.get("legs_unify") or {}
    rf = ck.get("rule_fade") or {}
    live = (ck.get("live") or {}).get("trainer") or {}
    bt = ck.get("btoken") or {}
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
        ("the brain's token as wide as its own feature list, the attention's token embedding reading that width, its gate at 1 "
         "(BTOK_GATE)", 0 < int(bt.get("dim", 0)) == len(bt.get("feats") or ()) and "attn.btok_emb.weight" in sd
         and int(sd["attn.btok_emb.weight"].shape[1]) == int(bt.get("dim", 0))
         and float(bt.get("gate", 0.0)) == BTOK_GATE and float(live.get("BTOK_GATE_CAP", BTOK_GATE)) == BTOK_GATE),
    ]


def has_move_aim(sd):
    """(3.0d) does a state dict hold the movement-and-aim part's weights"""
    return any(str(k).startswith(MOVE_AIM_PFX) for k in sd)


def add_move_aim(net, cfg=None):
    """(3.0d, card B) the movement-and-aim part on the network (teacher/train/move_aim.py): its shape from a save's "move_aim" entry
    (config: version 1, or (3.0e, card 18) version 2 with the weapon row's columns by name, or (3.0f) version 3: version 2's with its
    own "v3" block), else the part's own; its last layers at zero (every add exactly 0 until it learns). The part's name joins the
    network's own parts (net.parts). Returns the part"""
    from teacher.train import move_aim as MA
    c = dict(cfg or {})
    c.setdefault("memory", H)
    c.setdefault("dims", list(ACTION_DIMS[:6]))
    net.move_aim = MA.make(c)
    assert tuple(net.move_aim.dims) == tuple(ACTION_DIMS[:6]) and int(net.move_aim.memory) == H, "the part does not fit 3.0c's network"
    net.parts = tuple(net.parts) + (("move_aim",) if "move_aim" not in net.parts else ())
    return net.move_aim


def move_aim_version(sd):
    """(3.0e) the movement-and-aim part's version a state dict holds by its weights' names: 0 none, 1 (3.0d's), 2 (with the weapon row),
    3 (with weights under its "v3" block). (3.0f) A version-3 part whose v3 block holds no weights yet has version 2's weights exactly:
    read as 2 here, it loads into a version-2 or a version-3 part alike"""
    if not has_move_aim(sd):
        return 0
    from teacher.train import move_aim as MA
    if any(str(k).startswith(MOVE_AIM_PFX + MA.V3_PFX) for k in sd):
        return 3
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


def zero_move_aim_v3(net):
    """(3.0f) a version-3 part loaded from a file without its block: the block made as side30f.make_v3 makes it (its reading layers and the
    chooser's last layer zero, the click trigger a copy of what was loaded) and left out of play (v3_on False): the part then plays
    exactly as the file's own version (teacher/side30f.py fill_v3)"""
    from teacher import side30f
    if getattr(net.move_aim, "v3", None) is not None:
        side30f.fill_v3(net)


def _fill_move_aim(net, v_file, sd):
    """what a network's movement-and-aim part becomes where the file holds less of it: no part in the file, its adds zeroed (it plays as
    a network without the part); a version-1 part, its weapon-row weights zeroed (it plays as its own version 1 to the bit); a version-1
    or -2 part into a version-3 network, its v3 block out of play (zero_move_aim_v3: it plays as its own version); (ex_3.0_3) a version-3
    file's chooser plays under the file's own bound, none where it holds none (side30f.V3Block.load_bound)"""
    part = net.move_aim
    if v_file == 0:
        zero_move_aim(part)
        zero_move_aim_v3(net)
    elif v_file == 1:
        zero_move_aim_row(part)
        zero_move_aim_v3(net)
    elif v_file == 2:
        zero_move_aim_v3(net)
    elif getattr(part, "v3", None) is not None:
        part.v3_on = True
        part.v3.load_bound(sd)


# (3.0f, F-04) what load_net does to a part the network holds (its entry in policy_shape.PARTS) where the file it loads may lack it,
# given the file's state dict: the rail drill's vector stays as made (it plays nowhere); the movement-and-aim part by _fill_move_aim
FILL = dict(
    rdr_emb=lambda net, sd: None,
    move_aim=lambda net, sd: _fill_move_aim(net, move_aim_version(sd), sd),
    side=lambda net, sd: _fill_side(net, sd),
)


def _fill_side(net, sd):
    from teacher import side30f
    side30f.fill_side(net, sd)


def _fill_30f(net, sd, pfx):
    """(3.0f S4b) a new layer of the brain's or the item picker's the file lacks: made as at the start (zero; the prior spreads of the
    half-second place), so the network plays as the file's own. A file that holds it keeps its own"""
    if any(str(k_).startswith(pfx) for k_ in sd):
        return
    from teacher import ahead as ahead_
    from teacher import belief as belief_
    from teacher import tracker as tracker_
    if pfx == PARTS["ahead30f"]:
        ahead_.zero_x30f(net.ahead)
    elif pfx == PARTS["trk30f"]:
        tracker_.zero_x30f(net.head2.trk)
    elif pfx == PARTS["shots30f"]:
        belief_.zero_shots(net.belief)
    elif pfx == PARTS["h2x30f"]:
        with torch.no_grad():
            net.head2.xinp.weight.zero_()
            net.head2.xinp.bias.zero_()


def parts_30f(net):
    """(3.0f S4b) the 3.0f parts of the brain and the item picker the network holds (Policy made them from its layouts)"""
    held = dict(ahead30f=hasattr(net.ahead, "x30f"), trk30f=hasattr(getattr(net.head2, "trk", None), "x30f"),
                shots30f=hasattr(net.belief, "shots"), h2x30f=hasattr(net.head2, "xinp"))
    return tuple(p_ for p_, h_ in held.items() if h_)


FILL.update({p_: (lambda net, sd, p_=p_: _fill_30f(net, sd, PARTS[p_])) for p_ in ("ahead30f", "trk30f", "shots30f", "h2x30f")})  # (3.0f S4b)
assert set(FILL) == set(PARTS), "every part of policy_shape.PARTS says what a file lacking it loads as (FILL)"


def load_net(net, sd):
    """a network's weights. Only the keys of the parts in policy_shape.PARTS may differ between the file and the network: a part the
    network holds (net.parts) that the file lacks is made by its FILL (the rail drill's vector: ten of the league's anchors predate it,
    it plays nowhere; the movement-and-aim part, 3.0d's: no league file before it has it, its adds zeroed); any other key missing or
    left over is refused (W-073: the other tolerances fitted no save 3.0d plays). (3.0e, card 18) A file with a version-1 part loaded
    into a network with a version-2 part: the weapon-row weights zeroed, so it plays as its own version 1 to the bit; a file with a
    version-2 part into a network whose part is version 1 or none: refused (its row would be dropped). (3.0f) A version-3 file likewise
    refused by a network whose part is below version 3; a version-1 or -2 file into a version-3 network plays as its own version"""
    sd = drop_retired(sd)                                    # (3.0g-nc: the item picker's weapon scores and their add, policy_shape.RETIRED_KEYS)
    part = getattr(net, "move_aim", None)
    v_file, v_net = move_aim_version(sd), (0 if part is None else int(getattr(part, "version", 1)))
    if v_file >= 2 and v_net < v_file:
        raise ValueError("the file's movement-and-aim part is version {} (it reads the weapon row): the network's is {}".format(
            v_file, v_net or "none"))
    bad = net.load_state_dict(sd, strict=False)
    pfx = tuple(PARTS.values())
    odd = [k_ for k_ in list(bad.missing_keys) + list(bad.unexpected_keys) if not k_.startswith(pfx)]
    held = tuple(PARTS[p_] for p_ in net.parts)
    odd += [k_ for k_ in bad.missing_keys if k_.startswith(pfx) and not k_.startswith(held)]
    odd += [k_ for k_ in bad.unexpected_keys if k_.startswith(PARTS["side"])]   # (3.0f: a file's side part a network lacks: refused)
    assert not odd, "the network does not fit: {}".format(odd)
    for p_ in net.parts:
        FILL[p_](net, sd)


def net_of(ck):
    """(3.0f, F-04) the network a save plays in, made from its own layouts (layouts_of), its part (its "move_aim" entry) and its own
    per-player settings (HOLD_TARGETS, ABSENT_TARGET_MASK, WEAPON_KEY_MASK on its own norm): its weights not loaded, the save not checked
    (load does both)"""
    from teacher import torch_policy as TP
    net = TP.Policy(layouts_of(ck))
    net.parts = tuple(net.parts) + parts_30f(net)            # (3.0f S4b) the brain's and the item picker's 3.0f parts its layouts hold
    if has_move_aim(ck["model"]):
        add_move_aim(net, ck["move_aim"])
    if net.side is not None and (net.move_aim is None or int(net.move_aim.version) != 3):
        raise ValueError("a network with the side part (3.0f) plays it with a version-3 movement-and-aim part")
    ps = player_settings(ck)
    net.hold_targets = ps["hold_targets"]
    net.absent_on = ps["absent_target_mask"]                 # (3.0e, change 19) its own mask of the targets that lead nowhere
    if ps["wkey_mask"]:                                      # (3.0e) the mask on his own inputs as his own norm makes them
        net.wkey_rule = TP.wkey_rule(ck["statement"], ck["obs_mean"], ck["obs_var"])
    return net


def load(src, device="cpu"):
    """(net, wv, ck): the save at path src (or a checkpoint dict), checked, its network (net_of: its own layouts, so saves of other
    layouts load side by side in one process) and its win value, every weight strict"""
    from teacher.train.save30 import check_config
    ck = torch.load(src, weights_only=False, map_location="cpu") if not isinstance(src, dict) else src
    bad = [w for w, ok in list(check_config(ck)) + list(check_torch(ck)) if not ok]
    if bad:
        raise ValueError("torch_policy: the save is outside 3.0c's configuration: {}".format("; ".join(bad)))
    net = net_of(ck)
    load_net(net, ck["model"])
    net.load_state_dict(drop_retired(ck["model"]), strict=True)
    net = net.to(device)
    wv = win_value_.make_module(ck["win_value"]["layout"])
    wv.load_state_dict(ck["win_value"]["model"], strict=True)
    return net, wv.to(device), ck
