"""3.0c's network in torch, for playing and training (the trainer of 3.0d imports it from here). Copied from the first repository's trainer
at 3.0c's code (47f2017, sim/train_duel_rnn.py): its class Policy and the helpers, which there are closures inside main() (lines in
brackets below), and the module-level gru_seq / gru_layout (1353-1431). Copied, not tidied: the lines are the trainer's; every name a
closure read from main() is a constant here (the table), and every branch whose condition those constants decide is cut (the trims).
The torch parts of the modules it reaches are in this package: teacher/attn.py, legs_unify.py, head2.py, tracker.py, fightnet.py (the
torch part added after the numpy player's, which is unchanged), teacher/belief.py, track.py, track_z.py, ahead.py, control.py,
win_value.py, slowplan.py (copied whole). Proof 6a (teacher/proof/torch_ref.py, torch_mine.py): every output and every gradient equal to
the first repository's own code built from its source; the numpy player against it.

THE API
    from teacher import torch_policy as TP
    net, wv, ck = TP.load(path_or_checkpoint, device="cpu")
        the save's network (Policy, every weight by load_state_dict(strict=True)) and its shadow win value (win_value's module, the save's
        top-level "win_value", strict); refuses a save outside 3.0c's configuration (teacher/train/save30.py check_config and check_torch here);
        the layouts (ATT, TRK_L, ...) are the save's own (set_layouts). ck: the checkpoint dict.
    net.step(x, h, xl=None, bt=None, g2=None, rd=None) -> (logits [n, 145], v [n], h [n, 512]); net.zl is h
        x   [n, 907] the normalised inputs (the trainer's norm(): rounded to half precision); the rule fade is applied inside (hx)
        h   [n, 512] the fast memory before the frame
        xl  [n, 66] the movement network's inputs (the game's legs_prep())
        bt  [n, 69] the brain's token (btoken.Token.features, as the rollout makes it)
        g2  head2.State.adds(net.head2): the item picker's adds
        rd  [n] 0/1: a rail drill's frame (rdr_emb), None: none
      logits: every add in (the item picker's mix and add, the weapon key's add, the legs' gate and motor layer, the turn's opening, the
      zoom mask); not in: the pull and the lever (the rollout adds them after, head2.add_bias)
    net.v2(h), head2.value(net.head2, s, h), net.track(sb), net.trackz(sb), net.ahead(sb), net.control["belief"](sb), net.belief
      (belief.State / belief.seq), net.head2 (head2.State / head2.seq / head2.feats), net.legs
    dists(logits) -> 13 distributions (JumpCat for the vertical key, KeyCat for the key outputs, Categorical else); d.log_prob(v),
      d.entropy(); jump_only(act_v, code); ks_lp, ks_has, KS_CODE; legs_fwd(net, xl) -> [n, 17]; legs_lp(lg, raw, dc, lo);
      wkey_add(lg, w); mid30_off(g, dev, dtype); gru_seq(cell, e, h0, done, lay=None); gru_layout(done_h, dev); load_net(net, sd)
    On the graphics card the numbers are not the CPU's, as in the first repository: the attention part runs in bfloat16 there
    (teacher/attn.py make_module, ATTN_AMP, on unless ATTN_AMP=0) and cuDNN's GRU (gru_seq, belief.seq with gru_fn) may use TF32
    (proof 6a: on 512 seat-frames the logits differ by up to 0.11, the memory after a 48-frame sequence by up to 0.24, 15 seat-frames
    draw another action; with ATTN_AMP=0: 0.0004 on a frame, 0.018 over the sequence, no draw differs)

THE CONSTANTS (3.0c's values; "read" says where: main()'s line at 47f2017 and what it read)
    ACTION_DIMS (3,3,3,61,35,2,10,2,2,2,17,2,3)  2377 E_.ACTION_DIMS (duel_env_ffa30c); the save's action_dims
    OBS_DIM 907                 2377 E_.OBS_DIM (list 30c); the save's attn obs_dim
    V_HEAD 2                    2379 a constant
    JE True                     2380 E_.JE_ON (JUMP_EVERY=1 in train.cmd)
    KS_ON True                  2381 --key-sets 1
    KS_HEADS (0,1,2,5,6,7)      2382 E_.KEY_SET_OUTS
    I_HEAD 10                   2386 E_.INTENT_HEAD
    LEGS_D 66                   2418 --teacher legs_30a.npz: w0's width
    LEGS_DIMS (3,3,2,9), LEGS_KEYS (T,T,T,F)   2428-2429 constants
    HAND_O 107, HAND_D 10       2444 sum(ACTION_DIMS[:6]), ACTION_DIMS[6]
    H 512                       2603 --hidden (default 512)
    HAS_CELLS False             2606 E_.CELL_COLS is None                         (trimmed: cell, CELL_DIM)
    ATT the save's "attn" with btok 69   2652, 2853 (the save's own; btok = btoken dim 69)
    ATT_MEM False               2688 no "mem" in ATT, no --attn-mem-query
    SLOW None                   2697 no "slow" in the save                        (trimmed: slow, slowmem_)
    LONG True                   2709 --long-gamma 0.9998 > 0
    AUX True                    2711 --aux 0.2
    AUX_NEW ("near",)           2715 --aux-heads place,near and the save's aux.near
    AUX_NN near 34              2716 2 x len(E_.INTENTS) (17)
    BEL True, BEL_L the save's "belief"   2794-2797 (--brain-fade 0: no fade entry)
    TRK True, TRK_L the save's "track" with weights --track-parts, src belief, inp 256   2815-2821
    TRK_IN 256                  2824 BEL_L hid
    TRZ True, TRZ_L the save's "track_z" with weights --track-z    2830-2837
    RF True, RF_L the save's "rule_fade" with readers True (E_.BRAIN_READ), blind True (E_.BLIND_BRAIN)   2863-2872
    RULE_FADE_G 1.0             7544 RF_G at the save (the save's rule_fade g; the ramp had ended)
    BTOK_GATE 1.0               7499 pol.attn.bgate = BTOK_G at the save (the save's btoken gate; its live BTOK_GATE_CAP 1)
    SF True, SF_COLS the save's rule_fade more cols, SF_G 0.0      2883-2885 (rfg2 = 0: trimmed)
    CF False, CLEAN_COLS []     2888-2893 (--clean-fade default -1)                 (trimmed)
    AH True, AH_L the save's "ahead" with weights --ahead   2912-2923
    PASS False, FOD False, SPR False       2932, 2964, 2982 none in the save      (trimmed)
    CTL True, CTL_L the save's "control" (version 2)        2943-2949
    HEADL None                  3052 no "head" in the save                        (trimmed: head_logits, the head's step)
    H2 True, H2L the save's "head2" with ctrl_src "belief"  3072-3096
    POL_LEGS_IN True            3111 E_.LEGS_IN, no --no-legs-branch
    UNI the save's "legs_unify" (main() remakes it with LU_.layout and mid30_turn_map: equal, proof 6a)   3114-3131
    UGM LU_.GuideMaps(UNI, dev) 3855 (UNI's gate on); here one a device (ugm_for)
    NO_SW True                  3134 --no-switch 1
    HD_I0 123, HD_W0 142        3147-3148
    MID30 True, MID_IDX_T None  3156-3160 --turn-mid30 1                         (trimmed: the 2.4h midpoint gate)
    TURN_MID_G 1.0              4138 / 7266: the save's turn_mid30 g, its live file's TURN_MID_G (the command's --turn-mid-g 0 was
                                overruled by the live file; the save holds 1.0)
    ZOOM_MASK True, ZM_O 119    3171-3175 --zoom-mask 1
    RDR_ON True                 3182 E_.RDRILL (RDRILL=1)
    NR_ON, VP_ON, H2_CP_ON, VWM_ON, VIA_ON, W24_ON, W24_MOTOR, RCB_ON, MOVE25_ON False    3183-3230 (trimmed)
    ORDER None                  3566 no "ordered" in the save                     (trimmed: ord_lg, draw, the order's tables)
    the network's dials at the save (4121-4131, 7555-7561): legs_g 1, door_g 1, legs_yaw_g 1, legs_yaw_gate 0, legs_look_fade 0,
      legs_smooth_m 0, mid_bias_level 0, unmap_fade 0, legs_pos_yaw 0, legs_soft_floor 0, _use_mid_g True        (trimmed where neutral)
    BRAIN_PFX ("track.","trackz.","belief.","ahead.","control.","passr.","fight.","space.")   480-484 module level

THE TRIMS (each decided by the constants above)
    Policy.__init__: cell (HAS_CELLS), the order's zero columns (n_ord_ 0: INPUTS_CK), slow (SLOW), passr/fight/space (PASS, FOD, SPR),
      order (ORDER), head (HEADL), legs_guide (UNI guide 0), legs_res_a/legs_res (UNI residual 0), near/via/vpi/vpw/h2vw/h2vc/vr/vwm
      (NR_ON, VIA_ON, VP_ON, RCB_ON, MOVE25_ON, VWM_ON), w24_emb/w24_mot (W24_ON), the attributes of the neutral dials (fade, legs_g,
      door_g, legs_yaw_g, legs_yaw_gate, legs_look_fade, legs_smooth_m, _use_mid_g, _mid_mask, mid_bias_level, unmap_fade, legs_pos_yaw,
      legs_soft_floor, w24_g; the mid lifts' buffers), h2_open and door_open (always True for the learner); the legs_in/uni/ugm arguments
    hx: the second and clean groups (rfg2 0, CF); legs_comb (no residual); out_: the mid lift, the switch fade, the midpoint gate;
    legs_x (look scale 1: identity); uni_parts (legs_g, door_g 1: uni_parts_full); uni_parts_full: the guide, the yaw gate, the mid
    lift, the yaw scale; step: f, sm, hd, ev, w24 (never given for this network), the head's and the slow memory's paths, the fire, pointer
    and w24 adds; head_logits, ord_lg, draw (HEADL, ORDER); fkey_add (no fire part); dists: the nearby rows (NR_ON); load_net: the w24,
    vwm, h2vc, vr fills; the load_net wrappers 3708-3908 (they fill parts missing from older league files: not carried, see the report)
    legs_fwd: the autocast's device type from xl (the closure read the trainer's dev)"""
import numpy as np
import torch
import torch.nn as nn

from teacher import ahead as ahead_
from teacher import attn as attn_
from teacher import belief as belief_
from teacher import control as control_
from teacher import head2 as head2_
from teacher import legs_unify as LU_
from teacher import track as track_
from teacher import track_z as trz_
from teacher import win_value as win_value_

ACTION_DIMS = (3, 3, 3, 61, 35, 2, 10, 2, 2, 2, 17, 2, 3)
OBS_DIM = 907
V_HEAD = 2
JE = True
KS_ON = True
KS_HEADS = (0, 1, 2, 5, 6, 7)
I_HEAD = 10
LEGS_D = 66
LEGS_DIMS = (3, 3, 2, 9)
LEGS_KEYS = (True, True, True, False)
HAND_O, HAND_D = 107, 10
H = 512
LONG = True
AUX = True
AUX_NEW = ("near",)
AUX_NN = dict(target=17, strength=13, first=6, near=34)
TRK_IN = 256
RULE_FADE_G = 1.0
TURN_MID_G = 1.0
BTOK_GATE = 1.0
NO_SW = True
HD_I0, HD_W0 = 123, 142
ZM_O = 119
HOLD_I0, HOLD_N = 9, 8                                       # (3.0d, A3) the pros' eight holding places among the 17 targets (the game's HOLD_INTENT, HOLD_SLOTS)
HOLD_OUT = -1e4                                              # ... their scores when the network's HOLD_TARGETS is false: "never", as the zoom's mask
LEGS_SMOOTH_M = 0.0
BRAIN_PFX = ("track.", "trackz.", "belief.", "ahead.", "control.", "passr.", "fight.", "space.")
# the layouts: the save's own (set_layouts), as main() read them on --resume
ATT = TRK_L = BEL_L = TRZ_L = AH_L = CTL_L = H2L = RF_L = UNI = INPUTS_CK = UGM = None
MID30_CACHE = {}
assert sum(ACTION_DIMS[:6]) == HAND_O and ACTION_DIMS[6] == HAND_D and sum(ACTION_DIMS[:I_HEAD]) == HD_I0 and sum(ACTION_DIMS[:12]) == HD_W0
assert sum(ACTION_DIMS[:8]) == ZM_O


def layouts_of(ck):
    """the layouts main() makes from the save (2652-3131): {name: layout}"""
    lay = dict(ATT=dict(ck["attn"], btok=int(ck["btoken"]["dim"])),
               TRK_L=dict(ck["track"], weights=dict(pos=1.0, vel=0.0, band=0.5, hand=0.25, own=0.25), src="belief", inp=int(ck["belief"]["hid"])),
               BEL_L=ck["belief"], TRZ_L=dict(ck["track_z"], weights=dict(zone=0.5, spd=0.25, dir=0.25)),
               AH_L=dict(ck["ahead"]), CTL_L=ck["control"], H2L=dict(ck["head2"], ctrl_src="belief"),
               RF_L=dict(ck["rule_fade"], readers=True, blind=True), UNI=LU_.as_layout(ck["legs_unify"]), INPUTS_CK=ck["inputs"])
    return lay


def set_layouts(ck):
    """the module's layouts from a save; a second save must have the same (one configuration a process)"""
    global ATT, TRK_L, BEL_L, TRZ_L, AH_L, CTL_L, H2L, RF_L, UNI, INPUTS_CK, UGM
    lay = layouts_of(ck)
    if ATT is not None:
        same = all(_eq(globals()[k], v) for k, v in lay.items())
        if not same:
            raise ValueError("torch_policy: a save with other layouts than the one this process loaded first")
        return
    ATT, TRK_L, BEL_L, TRZ_L, AH_L = lay["ATT"], lay["TRK_L"], lay["BEL_L"], lay["TRZ_L"], lay["AH_L"]
    CTL_L, H2L, RF_L, UNI, INPUTS_CK = lay["CTL_L"], lay["H2L"], lay["RF_L"], lay["UNI"], lay["INPUTS_CK"]
    UGM = {}


def ugm_for(dev):
    """[3855] the guide's maps (LU_.GuideMaps(UNI, dev)) on the device the branch's inputs are on: made once a device (the trainer made
    them once, on its device)"""
    k = str(dev)
    if k not in UGM:
        UGM[k] = LU_.GuideMaps(UNI, dev)
    return UGM[k]


def _eq(a, b):
    import json
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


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


def load(src, device="cpu"):
    """(net, wv, ck): the save at path src (or a checkpoint dict), checked, its network and its win value, every weight strict"""
    ck = torch.load(src, weights_only=False, map_location="cpu") if not isinstance(src, dict) else src
    from teacher.train.save30 import check_config
    bad = [w for w, ok in list(check_config(ck)) + list(check_torch(ck)) if not ok]
    if bad:
        raise ValueError("torch_policy: the save is outside 3.0c's configuration: {}".format("; ".join(bad)))
    set_layouts(ck)
    net = Policy()
    if has_move_aim(ck["model"]):                            # (3.0d) a save with the movement-and-aim part: the part made, then loaded strict
        add_move_aim(net, ck["move_aim"])
    net.hold_targets = player_settings(ck)["hold_targets"]
    load_net(net, ck["model"])
    net.load_state_dict(ck["model"], strict=True)
    net = net.to(device)
    wv = win_value_.make_module(ck["win_value"]["layout"])
    wv.load_state_dict(ck["win_value"]["model"], strict=True)
    return net, wv.to(device), ck


MOVE_AIM_PFX = "move_aim."


def has_move_aim(sd):
    """(3.0d) does a state dict hold the movement-and-aim part's weights"""
    return any(str(k).startswith(MOVE_AIM_PFX) for k in sd)


def add_move_aim(net, cfg=None):
    """(3.0d, card B) the movement-and-aim part on the network (teacher/train/move_aim.py): its shape from a save's "move_aim" entry
    (config), else the part's own; its last layers at zero (every add exactly 0 until it learns). Returns the part"""
    from teacher.train import move_aim as MA
    c = dict(cfg or {})
    net.move_aim = MA.MoveAim(memory=c.get("memory", H), hidden=c.get("hidden", (64, 64, 32)), dims=c.get("dims", ACTION_DIMS[:6]))
    assert tuple(net.move_aim.dims) == tuple(ACTION_DIMS[:6]) and int(net.move_aim.memory) == H, "the part does not fit 3.0c's network"
    return net.move_aim


def player_settings(ck):
    """(3.0d, CLAUDE.md rule 10) the per-network settings a save plays with, from its player block: HOLD_TARGETS (the pros' eight holding
    places among his targets; none: true, as every save before 3.0d) and AIM_DICE_MEMORY_MS (the aim's dice memory; none: 0, fresh dice)"""
    pl = ck.get("player") or {}
    return dict(hold_targets=bool(pl.get("HOLD_TARGETS", True)), aim_dice_memory_ms=float(pl.get("AIM_DICE_MEMORY_MS", 0.0)))


def hold_bound(pull_g, floor):
    """(3.0d, A3) why a masked holding place cannot come back after out_: the adds made after it are finite and bounded. The pull is
    pull_g x log(max(odds, floor)): between pull_g x log(floor) and 0, so it can only lower a score. The lever adds to "the enemy" only
    (not a holding place). The held draw adds Gumbel numbers of at most -log(-log(1 - 1e-7)) = 16.1 (the trainer clamps its uniforms
    there) and at least -log(-log(1e-12)) = -3.3. -> (the largest score a masked target can reach with its Gumbel number, the smallest
    margin a kept target needs: its score with its Gumbel number above the first). A kept target's score is never near -1e4"""
    import math
    g_hi, g_lo = -math.log(-math.log(1.0 - 1e-7)), -math.log(-math.log(1e-12))
    return HOLD_OUT + 0.0 + g_hi, g_lo + float(pull_g) * math.log(float(floor))


def gru_layout(done_h, dev):
    """(--learn-nosync) gru_seq's cut of the stretches worked out on the host from the done flags done_h [T, B] (a CPU
    tensor): the same integers gru_seq works out on the card, sent over without waiting for it -> dict(reset, S, L, flat,
    nz, h0rows) (flat, nz, h0rows on dev)"""
    import torch
    T, B = done_h.shape
    dn = done_h > 0.5
    st = torch.ones(T, B, dtype=torch.bool)
    st[1:] = dn[:-1]
    if not bool(st[1:].any()):
        return dict(reset=False)
    stb = st.t().reshape(-1)
    sid = torch.cumsum(stb.long(), 0) - 1
    S = int(sid[-1]) + 1
    idx = torch.arange(B * T)
    first = idx[stb]
    pos = idx - first[sid]
    L = int(pos.max()) + 1
    flat = pos * S + sid
    from0 = (first % T) == 0
    nz = torch.nonzero(from0).squeeze(1)
    h0rows = first[from0] // T
    pin = dev.type == "cuda"

    def up(x):
        return (x.pin_memory() if pin else x).to(dev, non_blocking=pin)
    return dict(reset=True, S=S, L=L, flat=up(flat), nz=up(nz), h0rows=up(h0rows))


def gru_seq(cell, e, h0, done, lay=None):
    """(--fast-gru, B-237) his memory over whole sequences by the library's GRU (cuDNN on the card), the same numbers as
    stepping the GRUCell frame by frame with the memory reset after every frame whose done flag is set:
        h_t = cell(e_t, h_{t-1} * (1 - done_{t-1})),  h_{-1} = h0
      cell  the trainer's nn.GRUCell (its four weights are used as they are: the gradient reaches them)
      e     [T, B, In] the encoder's output (with the attention part's added)
      h0    [B, H] the memory each player starts the rollout with
      done  [T, B] 1 where the memory is reset after that frame (the simulator's done: a game's or round's start or end;
            a death only in movement and jump runs, never in a game)
    -> [T, B, H] the memory after each frame (before its reset), as the frame-by-frame loop's.
    Each player's frames are cut into stretches at his resets; a stretch starts from h0 (the rollout's first) or from
    zeros (after a reset), so the cut is exact. The stretches are laid side by side, padded at their ends to the
    longest; a GRU only looks back, so the padding changes nothing that is read out (and gets no gradient).
      lay   (--learn-nosync) gru_layout()'s cut of these players, made on the host: the same integers, no waits for the card"""
    import torch
    T, B = done.shape
    if h0.dtype != e.dtype:
        h0 = h0.to(e.dtype)
    w = [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
    if e.dtype != w[0].dtype:
        w = [p.to(e.dtype) for p in w]
    if lay is not None:
        if not lay["reset"]:
            return torch._VF.gru(e, h0[None].contiguous(), w, True, 1, 0.0, cell.training, False, False)[0]
        S, L, flat = lay["S"], lay["L"], lay["flat"]
        ef = e.transpose(0, 1).reshape(B * T, e.shape[-1])
        P = ef.new_zeros(L * S, e.shape[-1]).index_copy(0, flat, ef).view(L, S, e.shape[-1])
        hi = h0.new_zeros(S, h0.shape[-1]).index_copy(0, lay["nz"], h0[lay["h0rows"]])
        out = torch._VF.gru(P, hi[None], w, True, 1, 0.0, cell.training, False, False)[0]
        return out.reshape(L * S, -1).index_select(0, flat).view(B, T, -1).transpose(0, 1).contiguous()
    dn = done.detach() > 0.5
    st = torch.ones(T, B, dtype=torch.bool, device=e.device)       # a stretch starts here: the first frame, or after a reset
    st[1:] = dn[:-1]
    if not bool(st[1:].any()):                                     # no reset inside: the whole sequences in one go
        return torch._VF.gru(e, h0[None].contiguous(), w, True, 1, 0.0, cell.training, False, False)[0]
    stb = st.t().reshape(-1)                                       # player by player, frame by frame
    sid = torch.cumsum(stb.long(), 0) - 1                          # each frame's stretch
    S = int(sid[-1]) + 1
    idx = torch.arange(B * T, device=e.device)
    first = idx[stb]                                               # each stretch's first frame
    pos = idx - first[sid]                                         # a frame's place in its stretch
    L = int(pos.max()) + 1
    flat = pos * S + sid                                           # its row in the stretches laid side by side
    ef = e.transpose(0, 1).reshape(B * T, e.shape[-1])
    P = ef.new_zeros(L * S, e.shape[-1]).index_copy(0, flat, ef).view(L, S, e.shape[-1])
    from0 = (first % T) == 0                                       # the stretches that start the rollout carry h0, the rest zeros
    hi = h0.new_zeros(S, h0.shape[-1]).index_copy(0, torch.nonzero(from0).squeeze(1), h0[first[from0] // T])
    out = torch._VF.gru(P, hi[None], w, True, 1, 0.0, cell.training, False, False)[0]
    return out.reshape(L * S, -1).index_select(0, flat).view(B, T, -1).transpose(0, 1).contiguous()


def wkey_add(lg, w):                                         # [2446-2448]
    """(1.5a) his logits with w [..., HAND_D] added to the weapon key's"""
    return torch.cat([lg[..., :HAND_O], lg[..., HAND_O:HAND_O + HAND_D] + w, lg[..., HAND_O + HAND_D:]], -1)


def mid30_off(g_, dev_, dt_):                                # [3163-3170]
    """(3.0a) legs_unify.mid30_offsets(g) as a tensor (cached by g, device, dtype)"""
    k_ = (round(float(g_), 9), str(dev_), str(dt_))
    if k_ not in MID30_CACHE:
        if len(MID30_CACHE) > 64:
            MID30_CACHE.clear()
        MID30_CACHE[k_] = torch.from_numpy(LU_.mid30_offsets(ACTION_DIMS, float(g_))).to(device=dev_, dtype=dt_)
    return MID30_CACHE[k_]


class Policy(nn.Module):                                     # [3246-3562]
    def __init__(self):
        super().__init__()
        _uni = UNI
        self._uni = _uni
        self.attn = attn_.make_module(ATT, 256)
        self.attn.bgate = BTOK_GATE                          # [7499] the brain token's gate (a plain number of the attention part)
        self.v2 = nn.Linear(H, 2)                            # (LONG) the pay for items and stack, counted as far as the fight's and two minutes ahead
        nn.init.zeros_(self.v2.weight)
        nn.init.zeros_(self.v2.bias)

        class PrefixLinear(nn.Linear):                       # (1.8, a cleaned list) the layer reads the first in_features of what it is given
            def forward(self, x_):
                return nn.functional.linear(x_[..., :self.in_features], self.weight, self.bias)
        e0_ = PrefixLinear(int(INPUTS_CK["n_hands"]), 256)
        self.enc = nn.Sequential(e0_, nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        self.gru = nn.GRUCell(256, H)
        self.pi = nn.Linear(H, sum(ACTION_DIMS))
        self.legs = nn.Sequential(nn.Linear(LEGS_D, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 17))   # (LEGS_IN)
        self.v = nn.Linear(H, 1)
        self.aux = nn.Module()                               # (--aux) from his memory: the unseen enemy's place (3), the angles to
        self.aux.place, self.aux.appear = nn.Linear(H, 3), nn.Linear(H, 2)     # where he next appears (2), the fight's end (3 classes) and its damage
        self.aux.fight, self.aux.items = nn.Linear(H, 4), nn.Linear(H, 2)      # (1), the seconds to the mega and the red armor (2)
        for l_ in self.aux.children():
            nn.init.zeros_(l_.weight)
            nn.init.zeros_(l_.bias)
        for h_ in AUX_NEW:                                   # (2026-10-12) the questions named in --aux-heads or in the network
            l_ = nn.Linear(H, AUX_NN[h_])
            nn.init.zeros_(l_.weight)
            nn.init.zeros_(l_.bias)
            setattr(self.aux, h_, l_)
        self.track = track_.make_module(TRK_IN, TRK_L)       # (--track) the belief readout (sim/track.py)
        self.belief = belief_.make_module(BEL_L)             # (--belief) the belief memory
        self.trackz = trz_.make_module(int(TRZ_L["inp"]), TRZ_L)    # (--track-z) the readout's second part
        self.ahead = ahead_.make_module(int(AH_L["inp"]), AH_L)     # (--ahead) the readout of what comes next
        self.control = control_.make_module(CTL_L)           # (--control) the readout "in control"
        with torch.random.fork_rng(devices=[]):              # (--legs-feat) the legs' features into his fast GRU (made without a draw)
            self.legs_door = nn.Linear(_uni["hid"], _uni["enc"])
        nn.init.zeros_(self.legs_door.weight)
        nn.init.zeros_(self.legs_door.bias)
        with torch.random.fork_rng(devices=[]):              # (v0.3.4 A, B: made without a draw)
            self.legs_gate = nn.Linear(H, len(_uni["outs"]))    # (--legs-gate) g(h) per guided output, the motor layer
            self.legs_motor = nn.Linear(_uni["hid"], _uni["motor"])
        for n_ in ("legs_gate", "legs_motor"):
            nn.init.zeros_(getattr(self, n_).weight)
            nn.init.zeros_(getattr(self, n_).bias)
        self.rfg = RULE_FADE_G                               # (--rule-fade) the gate: a plain number, not a weight; the mask made for it
        self.rf_m = None
        self.head2 = head2_.make_module(H2L)                 # (--head2) sim/head2.py
        self.rdr_emb = nn.Parameter(torch.zeros(256))        # (2.2e, RDRILL) the hands told "a drill": zeros
        self.turn_mid_g = TURN_MID_G
        self.hold_targets = True                             # (3.0d, A3) the network's own HOLD_TARGETS (its save's player block; none: true, as 3.0c)
        self.move_aim = None                                 # (3.0d, B) the movement-and-aim part when the network has one (add_move_aim)

    def hx(self, x):
        """(--rule-fade) the inputs as the hands read them: the rule-made columns times (1 - rfg); x itself at 0"""
        g_ = float(self.rfg)
        if not (g_ > 0):
            return x
        if self.rf_m is None or self.rf_m[0] != (g_, 0.0, 0.0) or self.rf_m[1].device != x.device:
            m_ = torch.ones(x.shape[-1], dtype=torch.float32)
            m_[torch.as_tensor(RF_L["cols"], dtype=torch.long)] = float(np.float32(1.0 - g_))
            self.rf_m = ((g_, 0.0, 0.0), m_.to(x.device))
        return x * self.rf_m[1].to(x.dtype)

    def out_(self, lg, z, gfn):
        """his logits: the parts that read his memory (--legs-gate) added, the turn's opening, the zoom mask"""
        if gfn is not None:
            lg = lg + gfn(z)
        lg = lg + mid30_off(getattr(self, "turn_mid_g", 0.0), lg.device, lg.dtype)    # (3.0a) the group rule, after every add
        zc_ = torch.tensor([0.0, -1e4], device=lg.device, dtype=lg.dtype).expand(lg.shape[:-1] + (2,))    # (3.0a, --zoom-mask) "off" for certain
        lg = torch.cat([lg[..., :ZM_O], zc_, lg[..., ZM_O + 2:]], -1)
        if not self.hold_targets:                            # (3.0d, A3) the eight holding places out of his targets: their scores "never",
            h0_ = HD_I0 + HOLD_I0                            # the other targets' ratios kept (the adds made after this, the pull and the
            hc_ = torch.full(lg.shape[:-1] + (HOLD_N,), HOLD_OUT, device=lg.device, dtype=lg.dtype)   # lever, are finite: see hold_bound)
            lg = torch.cat([lg[..., :h0_], hc_, lg[..., h0_ + HOLD_N:]], -1)
        return lg

    def uni_parts(self, xl):
        """(--legs-feat, --legs-gate) for the branch's inputs xl [..., its inputs]: (what legs_door adds to his fast GRU's input or None,
        what the gate and the motor layer add to his logits (a function of his memory) or None); the branch under the gradient (NO_SW)"""
        if xl is None:
            return None, None
        ugm_ = ugm_for(xl.device)
        uni_ = self._uni
        h2, lgl = LU_.t_branch(self.legs, xl, grad=NO_SW)     # (--no-switch: under the gradient, the branch learns through them)
        ok = LU_.t_way(xl)
        dadd = self.legs_door(h2) * ok[..., None]

        def gfn(z):                                          # (what the gate adds to his logits, from his memory z)
            gv_ = self.legs_gate(z)
            mv_ = self.legs_motor(h2)
            mv_ = mv_ * ok[..., None]
            return ugm_.add(gv_, lgl, ok, smooth_s=LEGS_SMOOTH_M, unmap_fade=0.0, pos_yaw=0.0, soft_floor=0.0) + ugm_.place(mv_)
        assert uni_["gate"]
        return dadd, gfn

    def step(self, x, h, xl=None, bt=None, g2=None, rd=None):
        dadd, gadd = self.uni_parts(xl)                      # (--legs-feat, --legs-gate; xl: the branch's inputs of this frame)
        x = self.hx(x)                                       # (--rule-fade) the hands' inputs (the brain is given its own, unfaded)
        e = self.enc(x)
        e = e + self.attn(x, bt=bt)                          # what the door lets through, added to the old encoder's
        ein_ = e if dadd is None else e + dadd               # (--legs-feat: only his fast GRU reads the legs' features)
        if g2 is not None:                                   # (--head2) the strategy head's plan into his fast GRU's input
            ein_ = ein_ + g2[0]
        if rd is not None:                                   # (2.2e, RDRILL) a drill's frame, told (rd [n] 0/1; None: none)
            ein_ = ein_ + self.rdr_emb.to(ein_.dtype) * rd.to(ein_.dtype)[:, None]
        h = self.gru(ein_, h)
        self.zl = h                                          # (what the outputs read: his memory)
        lg_ = self.pi(h)
        if g2 is not None:                                   # (--head2) ... and its bias on his intention's logits
            lg_ = head2_.mix_in(lg_, g2, HD_I0)              # (b1.4a: and the mix)
            if len(g2) > 5 and g2[5] is not None:            # (1.5a) ... and its weapon scores on the weapon key's
                lg_ = wkey_add(lg_, g2[5])
        return self.out_(lg_, h, gadd), self.v(h).squeeze(-1), h


class JumpCat(torch.distributions.Categorical):              # [3592-3602]
    """(JUMP_EVERY) the vertical key's distribution (none, jump, crouch) with two more values to score: 3 = "not jump"
    (none or crouch), his choice on a frame where only its jump bit was read; 4 = nothing of it was read (log 1).
    Sampling and entropy are the plain three. (3.0c, --key-sets) and KS_CODE + a set's bits, as KeyCat."""

    def log_prob(self, value):
        v_ = value.long()
        lp_ = self.logits.gather(-1, v_.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
        lp_ = torch.where(v_ == 3, torch.logsumexp(self.logits[..., [0, 2]], -1), lp_)
        lp_ = torch.where(v_ == 4, torch.zeros_like(lp_), lp_)
        return ks_lp(self.logits, v_, lp_) if KS_ON else lp_


KS_CODE = 64                                                 # (3.0c, --key-sets) a stored key choice of KS_CODE + bits: the set of values that


def ks_lp(lg, v_, lp_):                                      # would have played as his draw did (sim/duel_env.py KEY_SETS)
    """(--key-sets) lg the normalised logits [..., K], v_ the stored values, lp_ their plain log-probabilities: where v_ >= KS_CODE
    the log of the summed probability of the set's values (bit j: value j; every value: 0 exactly, no gradient); elsewhere lp_"""
    K_ = lg.shape[-1]
    code_ = v_ >= KS_CODE
    bits_ = torch.where(code_, v_ - KS_CODE, torch.full_like(v_, (1 << K_) - 1))   # (a plain value: all bits, so nothing is -inf)
    on_ = ((bits_.unsqueeze(-1) >> torch.arange(K_, device=lg.device)) & 1).bool()
    lse_ = torch.logsumexp(lg.masked_fill(~on_, float("-inf")), -1)
    full_ = bits_ == (1 << K_) - 1
    return torch.where(code_, torch.where(full_, torch.zeros_like(lse_), lse_), lp_)


def ks_has(v_, j_):
    """(--key-sets) is value j_ his stored choice v_: v_ itself, or (a set: KS_CODE + bits) one of the set's"""
    v_, j_ = v_.long(), j_.long()
    return torch.where(v_ >= KS_CODE, (((v_ - KS_CODE).clamp(min=0) >> j_) & 1) == 1, v_ == j_)


class KeyCat(torch.distributions.Categorical):
    """(3.0c, --key-sets) a key output's distribution: a value KS_CODE + bits scores the set (ks_lp); sampling and entropy the plain"""

    def log_prob(self, value):
        v_ = value.long()
        lp_ = self.logits.gather(-1, v_.clamp(0, self.logits.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
        return ks_lp(self.logits, v_, lp_)


def cat_of(j_):                                              # [3641-3707]
    """the distribution class of output j_: the vertical key's under JUMP_EVERY (JumpCat), a key output's under --key-sets (KeyCat)"""
    if JE and j_ == V_HEAD:
        return JumpCat
    if KS_ON and j_ in KS_HEADS:
        return KeyCat
    return torch.distributions.Categorical


def dists(logits):
    return [cat_of(j_)(logits=l) for j_, l in enumerate(logits.split(ACTION_DIMS, -1))]


def jump_only(act_v, code_):
    """(JUMP_EVERY) the vertical key's stored choice by the frame's code (1: the hand read it, 2: the jump alone, 0: nothing):
    as drawn, its jump bit (1, or 3 = not jump), or 4 (not read)"""
    return torch.where(code_ == 1, act_v, torch.where(code_ == 2, torch.where(act_v == 1, act_v, torch.full_like(act_v, 3)),
                                                      torch.full_like(act_v, 4)))


def legs_fwd(net, xl):
    """(LEGS_IN) the branch's logits in full float32 (never under the attention part's half precision, no TF32: a rounded
    sum would change a draw now and then)"""
    with torch.autocast(device_type=xl.device.type, enabled=False):
        return net.legs(xl.float())


def legs_lp(lg, raw, dc, lo):
    """(--legs-learn) the branch's log-probability of its own draws raw [..., 4] (-1: it drew nothing) under its logits
    lg [..., 17], counted on the frames his legs moved him (lo) and the branch drew; its three keys only on the frames
    his hand read them (dc), as his own keys. -> (the sum [...], the four distributions, the four masks)"""
    on = lo * (raw[..., 0] >= 0).float()
    ms = [on * dc if k_ else on for k_ in LEGS_KEYS]         # (JUMP_EVERY: its jump between the hand's readings is not counted)
    ds = [torch.distributions.Categorical(logits=l_) for l_ in lg.float().split(LEGS_DIMS, -1)]
    rl = raw.long().clamp(min=0)
    return sum(d_.log_prob(rl[..., j_]) * ms[j_] for j_, d_ in enumerate(ds)), ds, ms


def load_net(net, sd):
    """a network's weights. Only the layers of --aux may be missing (they stay as they are: fresh in the learner) or
    left over (the lesson is off and they are not in this network)"""
    own_ = net.state_dict()                                  # (v0.4.0: a league file's readout of another shape, e.g. v0.3.11's on his
    if any(k_.startswith(BRAIN_PFX) and k_ in own_ and tuple(v_.shape) != tuple(own_[k_].shape) for k_, v_ in sd.items()):
        sd = {k_: v_ for k_, v_ in sd.items() if not k_.startswith(BRAIN_PFX)}   # memory beside one on the belief: left out;
    bad = net.load_state_dict(sd, strict=False)              # the learner's own readout reads every seat)
    odd = [k_ for k_ in list(bad.missing_keys) + list(bad.unexpected_keys) if not k_.startswith("aux.") and not k_.startswith("head.aux.")
           and not k_.startswith(BRAIN_PFX) and not k_.startswith("attn.btok_")      # (v0.4.1: a file without the brain's token plays it shut)
           and k_ != "rdr_emb" and k_ not in ("vr.weight", "vr.bias") and not k_.startswith(("near.", "via.", "vpi.", "vpw.", "h2vw.", "h2vc.", "w24_emb.", "w24_mot.", "vwm."))
           and not k_.startswith(MOVE_AIM_PFX)]                    # (3.0d: a file without the movement-and-aim part; the caller zeroes its adds)
    assert not odd, "the network does not fit: {}".format(odd)
    if getattr(net, "move_aim", None) is not None and not has_move_aim(sd):   # (3.0d) a file without the part plays without it: its last
        zero_move_aim(net.move_aim)                                           # layers at zero, every add exactly 0


def zero_move_aim(part):
    """(3.0d) the part's adds made exactly zero (its three heads' last layers), as a network without the part plays"""
    with torch.no_grad():
        for hd_ in (part.keys, part.aim, part.fire):
            hd_[2].weight.zero_()
            hd_[2].bias.zero_()
