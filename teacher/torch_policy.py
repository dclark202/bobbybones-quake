"""3.0c's network in torch, for playing and training (the trainer of 3.0d imports it from here). Copied from the first repository's trainer
at 3.0c's code (47f2017, sim/train_duel_rnn.py): its class Policy and the helpers, which there are closures inside main() (lines in
brackets below), and the module-level gru_seq / gru_layout (1353-1431). Copied, not tidied: the lines are the trainer's; every name a
closure read from main() is a constant here (the table), and every branch whose condition those constants decide is cut (the trims).
The torch parts of the modules it reaches are in this package: teacher/attn.py, legs_unify.py, head2.py, tracker.py, fightnet.py (the
torch part added after the numpy player's, which is unchanged), teacher/belief.py, track.py, track_z.py, ahead.py, control.py,
win_value.py, slowplan.py (copied whole). Proof 6a (its scripts deleted with tools/carry_proofs on 12-08; WORKLOG.csv): every output
and every gradient equal to the first repository's own code built from its source.

THE API
    from teacher import torch_policy as TP
    net, wv, ck = TP.load(path_or_checkpoint, device="cpu")
        the save's network (Policy, every weight by load_state_dict(strict=True)) and its shadow win value (win_value's module, the save's
        top-level "win_value", strict); refuses a save outside 3.0c's configuration (teacher/train/save30.py check_config and check_torch here);
        the layouts (ATT, TRK_L, ...) are the save's own, held by the network (net.layouts: policy_check.LAYOUTS; 3.0f, F-04: saves of other
        layouts load and play side by side in one process). ck: the checkpoint dict.
    Policy(layouts) the network of these layouts (policy_check.layouts_of(ck)); net.parts: the parts it holds beyond 3.0c's own
      (policy_shape.PARTS); net.ugm: its legs guide's maps a device (policy_check.ugm_for)
    net.step(x, h, xl=None, bt=None, g2=None, side=None) -> (logits [n, 145], v [n], h [n, 512]); net.zl is h
      (3.0f) a network with the side part (net.side, its save's "side"; teacher/side30f.py) whose file holds it (net.f30_on) reads
      side = (trow, terow, tsit[, town]), the frame's tables (side30f.pack; town, his own facts, where its side config holds them): the every-frame part's answers, the side features' add to his memory's
      input, the weapon key's scores = the old ones + the chooser's (3.0g G3); it leaves net.f30 (the side features, the click
      trigger's base scores, the every-frame part's answers as computed and as read, the chooser's scores) for the frame's draw
      (3.0e) with net.wkey_rule set (the save's WEAPON_KEY_MASK on: load sets it), the weapon key's scores for weapons he cannot switch
      to are "never" (wkey_mask, read from x); wkey_rule(statement, obs_mean, obs_var), wkey_usable(x, rule), wkey_mask(lg, x, rule)
      (3.0e, change 19) net.step(..., absent=a): with net.absent_on (the save's ABSENT_TARGET_MASK on: load sets it), the scores of the
      targets that lead nowhere for him this round (a [n, 17] bool, the game's target_absent) are "never"; target_mask(lt, hold, absent),
      absent_mask(lg, absent): the one mask of his target scores (the holding places' too)
        x   [n, 907] the normalised inputs (the trainer's norm(): rounded to half precision); the rule fade is applied inside (hx)
        h   [n, 512] the fast memory before the frame
        xl  [n, 66] the movement network's inputs (the game's legs_prep())
        bt  [n, 69] the brain's token (btoken.Token.features, as the rollout makes it)
        g2  head2.State.adds(net.head2): the item picker's adds
      logits: every add in (the item picker's mix and add, the weapon key's add, the legs' gate and motor layer, the turn's opening, the
      zoom mask); not in: the pull and the lever (the rollout adds them after, head2.add_bias)
    net.v2(h), head2.value(net.head2, s, h), net.track(sb), net.trackz(sb), net.ahead(sb), net.control["belief"](sb), net.belief
      (belief.State / belief.seq), net.head2 (head2.State / head2.seq / head2.feats), net.legs
    dists(logits) -> 13 distributions (JumpCat for the vertical key, KeyCat for the key outputs, Categorical else); d.log_prob(v),
      d.entropy(); jump_only(act_v, code); ks_lp, KS_CODE; legs_fwd(net, xl) -> [n, 17]; legs_lp(lg, raw, dc, lo);
      wkey_add(lg, w); mid30_off(g, dev, dtype); gru_seq(cell, e, h0, done, lay=None); gru_layout(done_h, dev); load_net(net, sd)
    On the graphics card the numbers are not the CPU's, as in the first repository: the attention part runs in bfloat16 there
    (teacher/attn.py make_module, ATTN_AMP, on unless ATTN_AMP=0) and cuDNN's GRU (gru_seq, belief.seq with gru_fn) may use TF32
    (proof 6a: on 512 seat-frames the logits differ by up to 0.11, the memory after a 48-frame sequence by up to 0.24, 15 seat-frames
    draw another action; with ATTN_AMP=0: 0.0004 on a frame, 0.018 over the sequence, no draw differs)

THE CONSTANTS (3.0c's values; "read" says where: main()'s line at 47f2017 and what it read)
    ACTION_DIMS (3,3,3,61,35,2,10,2,2,2,17,2,3)  2377 E_.ACTION_DIMS (duel_env_ffa30c); the save's action_dims
    (OBS_DIM                    2377 E_.OBS_DIM: not a constant here since 3.0f; each network's inputs are its layouts' ATT obs_dim)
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
    ATT the save's "attn" with btok      2652, 2853 (the save's own; btok = its btoken dim, 69 in every save before 3.0f)
    ATT_MEM False               2688 no "mem" in ATT, no --attn-mem-query
    SLOW None                   2697 no "slow" in the save                        (trimmed: slow, slowmem_)
    LONG True                   2709 --long-gamma 0.9998 > 0 (no name here since W-073: v2 is always made)
    AUX True                    2711 --aux 0.2 (no name here since W-073: the aux layers are always made)
    AUX_NEW ("near",)           2715 --aux-heads place,near and the save's aux.near
    AUX_NN near 34              2716 2 x len(E_.INTENTS) (17)
    BEL True, BEL_L the save's "belief"   2794-2797 (--brain-fade 0: no fade entry)
    TRK True, TRK_L the save's "track" with weights --track-parts, src belief, inp 256   2815-2821
    (TRK_IN                     2824 BEL_L hid: since 3.0f each network's own, its TRK_L inp, the brain's width)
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
    UGM LU_.GuideMaps(UNI, dev) 3855 (UNI's gate on); here one a device on each network (net.ugm, ugm_for)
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

from runtime.fast_dist import FastCat
from teacher import ahead as ahead_
from teacher import attn as attn_
from teacher import belief as belief_
from teacher import control as control_
from teacher import head2 as head2_
from teacher import legs_unify as LU_
from teacher import side30f as side30f_
from teacher.policy_shape import (ABSENT_OUT, ACTION_DIMS, BRAIN_PFX, BTOK_GATE, H, HOLD_OUT, LEGS_D,  # noqa: F401 (the network's
                                    LEGS_SMOOTH_M, MOVE_AIM_PFX, RULE_FADE_G, TURN_MID_G, WKEY_OUT)   # shape, read as TP.<name>)
from teacher.policy_check import (  # noqa: F401 (the network's loader and checks, read as TP.<name>)
    _eq, add_move_aim, check_torch, has_move_aim, hold_bound,
    LAYOUTS, layouts_of, load, load_net, move_aim_version, net_of, player_settings, pull_floor, ugm_for, zero_move_aim,
    zero_move_aim_row, zero_move_aim_v3,
)
from teacher import track as track_
from teacher import track_z as trz_
from teacher import win_value as win_value_  # noqa: F401 (TP.win_value_: the loader's)

V_HEAD = 2
JE = True
KS_ON = True
KS_HEADS = (0, 1, 2, 5, 6, 7)
I_HEAD = 10
LEGS_DIMS = (3, 3, 2, 9)
LEGS_KEYS = (True, True, True, False)
HAND_O, HAND_D = 107, 10
AUX_NEW = ("near",)
AUX_NN = dict(near=34)
NO_SW = True
HD_I0, HD_W0 = 123, 142
ZM_O = 119
HOLD_I0, HOLD_N = 9, 8                                       # (3.0d, A3) the pros' eight holding places among the 17 targets (the game's HOLD_INTENT, HOLD_SLOTS)
MID30_CACHE = {}
assert sum(ACTION_DIMS[:6]) == HAND_O and ACTION_DIMS[6] == HAND_D and sum(ACTION_DIMS[:I_HEAD]) == HD_I0 and sum(ACTION_DIMS[:12]) == HD_W0
assert sum(ACTION_DIMS[:8]) == ZM_O


def gru_layout(done_h, dev):
    """(--learn-nosync) gru_seq's cut of the stretches worked out on the host from the done flags done_h [T, B] (a CPU
    tensor): the same integers gru_seq works out on the card, sent over without waiting for it -> dict(reset, S, L, flat,
    nz, h0rows) (flat, nz, h0rows on dev)"""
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
    return dict(reset=True, S=S, L=L, flat=up(flat), nz=up(nz), h0rows=up(h0rows), sid=sid, first=first)


def restart_rows(sid, first, T, restart):
    """(3.0g G3) the stretches that start from a stored memory: restart = (t [k], b [k], h [k, H]) a memory each stretch starting at
    frame t of player b begins from (a copy's start: the memory its source held there) -> (the stretches' numbers [k], h). Refuses a
    (t, b) that does not start a stretch (a copy's start always follows a reset, or is the rollout's first frame)"""
    t, b, h = restart
    fl = b.long().cpu() * T + t.long().cpu()
    s = sid.cpu()[fl]
    if not bool((first.cpu()[s] == fl).all()):
        raise ValueError("a stored memory's restart at a frame that does not start a stretch (no reset on the frame before)")
    return s, h


def gru_seq(cell, e, h0, done, lay=None, restart=None):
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
      lay   (--learn-nosync) gru_layout()'s cut of these players, made on the host: the same integers, no waits for the card
      restart  (3.0g G3) None, or (t [k], b [k], h [k, H]): the stretch of player b starting at frame t begins from h (a copy's start:
            the memory its source held there, as the rollout restarted it) in place of zeros or h0"""
    T, B = done.shape
    if restart is not None and len(restart[0]) == 0:
        restart = None
    if h0.dtype != e.dtype:
        h0 = h0.to(e.dtype)
    w = [cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh]
    if e.dtype != w[0].dtype:
        w = [p.to(e.dtype) for p in w]
    if restart is not None and lay is None:
        lay = gru_layout(done.detach().cpu(), e.device)
    if lay is not None:
        if not lay["reset"]:
            if restart is not None:                                # (no reset inside: only restarts on the first frame)
                if bool((restart[0] != 0).any()):
                    raise ValueError("a stored memory's restart at a frame that does not start a stretch (no reset inside)")
                h0 = h0.index_copy(0, restart[1].long().to(h0.device), restart[2].to(h0.device, h0.dtype))
            return torch._VF.gru(e, h0[None].contiguous(), w, True, 1, 0.0, cell.training, False, False)[0]
        S, L, flat = lay["S"], lay["L"], lay["flat"]
        ef = e.transpose(0, 1).reshape(B * T, e.shape[-1])
        P = ef.new_zeros(L * S, e.shape[-1]).index_copy(0, flat, ef).view(L, S, e.shape[-1])
        hi = h0.new_zeros(S, h0.shape[-1]).index_copy(0, lay["nz"], h0[lay["h0rows"]])
        if restart is not None:
            rs_, rh_ = restart_rows(lay["sid"], lay["first"], T, restart)
            hi = hi.index_copy(0, rs_.to(hi.device), rh_.to(hi.device, hi.dtype))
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


# (3.0e, card 4) the weapon key's values 1 to 9 are the game's weapons in its order (game/game_base1_const.py WEAPONS: rl rg lg mg sg gl pg
# hmg g; 0 keeps the weapon in hand); their inputs by name (game/inputs_decl_own.py, group "weapons") and the ammunition's maximum each
# (game/game_base1_aim.py AMMO_MAX; the gauntlet has none and no ammo input)
WKEY_WEAPONS = ("rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
                "heavy machine gun", "gauntlet")
WKEY_AMMO_MAX = (25.0, 25.0, 150.0, 150.0, 25.0, 25.0, 150.0, 150.0, None)


def wkey_rule(statement, obs_mean, obs_var):
    """(3.0e, card 4) the rule wkey_mask reads, for a network whose inputs are its statement's (the declared (group, name) of every
    column, in order) normalised by obs_mean and obs_var (the norm: (raw - mean) / sqrt(var + 1e-8), clipped to +-10, rounded to half
    precision). For each of the nine weapon keys: the column of "owns <weapon>" and the normalised value of a raw 0.5 (owned above it),
    and the column of "ammo: <weapon>" (his ammo / its maximum) and the normalised value of half a round (a round or more above it; the
    gauntlet: none, -1). -> dict(own [9] long, own_at [9], ammo [9] long, ammo_at [9]) as tensors on the CPU"""
    names = [tuple(x) for x in statement]
    m = np.asarray(obs_mean, np.float64)
    s = np.sqrt(np.asarray(obs_var, np.float64) + 1e-8)
    own, own_at, ammo, ammo_at, hold, hold_at = [], [], [], [], [], []
    for w, cap in zip(WKEY_WEAPONS, WKEY_AMMO_MAX):
        c = names.index(("weapons", "holding " + w))         # (the weapon in his hand: the readout wkey_keep_frame's, not the mask's)
        hold.append(c)
        hold_at.append((0.5 - m[c]) / s[c])
        c = names.index(("weapons", "owns " + w))
        own.append(c)
        own_at.append((0.5 - m[c]) / s[c])
        if cap is None:
            ammo.append(-1)
            ammo_at.append(0.0)
        else:
            c = names.index(("weapons", "ammo: " + w))
            ammo.append(c)
            ammo_at.append((0.5 / cap - m[c]) / s[c])
    return dict(own=torch.tensor(own, dtype=torch.long), own_at=torch.tensor(own_at, dtype=torch.float32),
                ammo=torch.tensor(ammo, dtype=torch.long), ammo_at=torch.tensor(ammo_at, dtype=torch.float32),
                hold=torch.tensor(hold, dtype=torch.long), hold_at=torch.tensor(hold_at, dtype=torch.float32))


def wkey_usable(x, rule):
    """(3.0e) [..., 9] bool: each weapon key's weapon is his and loaded (owned; and a round of its ammo or more, the gauntlet owned
    alone), read from his normalised inputs x [..., inputs] by the rule (wkey_rule)"""
    own = rule["own"].to(x.device)
    ok = x[..., own] > rule["own_at"].to(device=x.device, dtype=x.dtype)
    am = rule["ammo"].to(x.device)
    has_am = am >= 0
    loaded = x[..., am.clamp(min=0)] > rule["ammo_at"].to(device=x.device, dtype=x.dtype)
    return ok & (loaded | ~has_am)


def wkey_mask(lg, x, rule):
    """(3.0e, card 4; the one function of the rollout's draw, the learner's recomputation, the checks and the server) his logits lg
    [..., 145] with the weapon key's score for a weapon he does not own, or owns with no ammo, at WKEY_OUT ("never"); "keep" (0) and the
    usable weapons' scores as they were. x: his normalised inputs [..., inputs] of the frame; rule: wkey_rule's (None: lg unchanged,
    a network whose WEAPON_KEY_MASK is off)"""
    if rule is None:
        return lg
    ok = wkey_usable(x, rule)
    w = lg[..., HAND_O + 1:HAND_O + HAND_D]
    w = torch.where(ok, w, torch.full_like(w, WKEY_OUT))
    return torch.cat([lg[..., :HAND_O + 1], w, lg[..., HAND_O + HAND_D:]], -1)


N_TARGET = ACTION_DIMS[I_HEAD]                               # his targets (the game's INTENTS: 17)


def target_mask(lt, hold_targets, absent):
    """(3.0d, A3; 3.0e, change 19) the one mask of his target scores, read by every place that scores his targets (Policy.out_ and
    Policy.step through absent_mask: the rollout's draw, the checks' and the server's player; the learner's seq_pass; the item picker's
    own policy-gradient term, teacher/train/ppo_loss30.py): lt [..., 17] his target scores -> the same with
      - the pros' eight holding places at HOLD_OUT ("never") where hold_targets is false (the network's HOLD_TARGETS);
      - every target absent [..., 17] (bool: the game's target_absent, "this target leads nowhere for him for the whole round": a kind of
        item the map has not, the lightning gun where it does not exist for him, a holding place the map has not) at ABSENT_OUT, where
        absent is given (None: the network's ABSENT_TARGET_MASK is off, nothing masked by it).
    The other targets' scores are kept to the bit, so their ratios among themselves are as before. The adds made after the mask in the
    rollout and the checks (the slow plan's pull, the fight lever's add on "the enemy", never masked) are finite and bounded
    (policy_check.hold_bound), so a masked target stays "never" through them"""
    if not hold_targets:
        hc_ = torch.full(lt.shape[:-1] + (HOLD_N,), HOLD_OUT, device=lt.device, dtype=lt.dtype)
        lt = torch.cat([lt[..., :HOLD_I0], hc_, lt[..., HOLD_I0 + HOLD_N:]], -1)
    if absent is not None:
        lt = torch.where(absent.to(device=lt.device, dtype=torch.bool), torch.full_like(lt, ABSENT_OUT), lt)
    return lt


def absent_mask(lg, absent):
    """(3.0e, change 19) his logits lg [..., 145] with the target scores of the targets absent [..., 17] at ABSENT_OUT (target_mask);
    absent None (a network whose ABSENT_TARGET_MASK is off): lg itself"""
    if absent is None:
        return lg
    return torch.cat([lg[..., :HD_I0], target_mask(lg[..., HD_I0:HD_I0 + N_TARGET], True, absent), lg[..., HD_I0 + N_TARGET:]], -1)


def wkey_keep_frame(lg, x, rule, mine):
    """(3.0e, a readout only) the weapon key's chance of "no switch" on a frame: p(keep) + p(the key of the weapon in his hand), from his
    final scores lg [n, 145] and his normalised inputs x (the weapon in hand) -> [2] (the sum of the chance, the seat-frames) over the seats
    mine (bool [n]). (3.0f, S6) Its split by kind of round (3.0e's rounds without lightning and plasma) is gone with those rounds"""
    p = torch.softmax(lg[..., HAND_O:HAND_O + HAND_D].float(), -1)
    held = x[..., rule["hold"].to(x.device)] > rule["hold_at"].to(device=x.device, dtype=x.dtype)
    stay = p[..., 0] + (p[..., 1:] * held.to(p.dtype)).sum(-1)
    return torch.stack([stay[mine].double().sum(), mine.double().sum()])


def mid30_off(g_, dev_, dt_):                                # [3163-3170]
    """(3.0a) legs_unify.mid30_offsets(g) as a tensor (cached by g, device, dtype)"""
    k_ = (round(float(g_), 9), str(dev_), str(dt_))
    if k_ not in MID30_CACHE:
        if len(MID30_CACHE) > 64:
            MID30_CACHE.clear()
        MID30_CACHE[k_] = torch.from_numpy(LU_.mid30_offsets(ACTION_DIMS, float(g_))).to(device=dev_, dtype=dt_)
    return MID30_CACHE[k_]


class Policy(nn.Module):                                     # [3246-3562]
    def __init__(self, layouts):
        """layouts: the network's own (policy_check.layouts_of of its save: every name of policy_check.LAYOUTS), kept as self.layouts and
        read by everything that makes or plays this network (3.0f, F-04: no layout belongs to the process)"""
        super().__init__()
        if set(layouts) != set(LAYOUTS):
            raise ValueError("a network's layouts are policy_check.LAYOUTS's names: given {}".format(sorted(layouts)))
        self.layouts = dict(layouts)
        L = self.layouts
        self.parts = ("rdr_emb",)                            # (its parts beyond 3.0c's own, policy_shape.PARTS: add_move_aim adds its own)
        self.ugm = {}                                        # (its legs guide's maps a device: ugm_for)
        _uni = L["UNI"]
        self._uni = _uni
        self.attn = attn_.make_module(L["ATT"], 256)
        self.attn.bgate = BTOK_GATE                          # [7499] the brain token's gate (a plain number of the attention part)
        self.v2 = nn.Linear(H, 2)                            # (LONG) the pay for items and stack, counted as far as the fight's and two minutes ahead
        nn.init.zeros_(self.v2.weight)
        nn.init.zeros_(self.v2.bias)

        class PrefixLinear(nn.Linear):                       # (1.8, a cleaned list) the layer reads the first in_features of what it is given
            def forward(self, x_):
                return nn.functional.linear(x_[..., :self.in_features], self.weight, self.bias)
        e0_ = PrefixLinear(int(L["INPUTS_CK"]["n_hands"]), 256)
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
        self.track = track_.make_module(int(L["TRK_L"]["inp"]), L["TRK_L"])   # (--track) the belief readout (sim/track.py)
        self.belief = belief_.make_module(L["BEL_L"])        # (--belief) the belief memory
        self.trackz = trz_.make_module(int(L["TRZ_L"]["inp"]), L["TRZ_L"])    # (--track-z) the readout's second part
        self.ahead = ahead_.make_module(int(L["AH_L"]["inp"]), L["AH_L"])     # (--ahead) the readout of what comes next
        self.control = control_.make_module(L["CTL_L"])      # (--control) the readout "in control"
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
        self.head2 = head2_.make_module(L["H2L"])            # (--head2) sim/head2.py
        self.rdr_emb = nn.Parameter(torch.zeros(256))        # (2.2e, RDRILL) the hands told "a drill": kept in the saves; nothing adds it
        #                                                      since W-073 (no drill runs: the workers never had one in 3.0d)
        self.turn_mid_g = TURN_MID_G
        self.hold_targets = True                             # (3.0d, A3) the network's own HOLD_TARGETS (its save's player block; none: true, as 3.0c)
        self.move_aim = None                                 # (3.0d, B) the movement-and-aim part when the network has one (add_move_aim)
        self.wkey_rule = None                                # (3.0e, card 4) the weapon keys' mask (wkey_rule) when the network's own
        #                                                      WEAPON_KEY_MASK is on (its save's player block); None: unmasked, as 3.0d
        self.absent_on = False                               # (3.0e, change 19) the network's own ABSENT_TARGET_MASK (its save's player block;
        #                                                      none: false, as every save before it): targets that lead nowhere "never"
        self.side = None                                     # (3.0f) the side part (teacher/side30f.py) where the network's layouts hold one
        if L.get("SIDE") is not None:
            self.side = side30f_.SidePart(L["SIDE"])
            self.parts = tuple(self.parts) + ("side",)
        self.f30_on = self.side is not None                  # (3.0f) the side part and the version-3 block play (FILL: False for a file without)
        self.f30 = None                                      # (3.0f) what the frame's step leaves for the draw (step's note)

    def hx(self, x):
        """(--rule-fade) the inputs as the hands read them: the rule-made columns times (1 - rfg); x itself at 0"""
        g_ = float(self.rfg)
        if not (g_ > 0):
            return x
        if self.rf_m is None or self.rf_m[0] != (g_, 0.0, 0.0) or self.rf_m[1].device != x.device:
            m_ = torch.ones(x.shape[-1], dtype=torch.float32)
            m_[torch.as_tensor(self.layouts["RF_L"]["cols"], dtype=torch.long)] = float(np.float32(1.0 - g_))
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
            lg = torch.cat([lg[..., :HD_I0], target_mask(lg[..., HD_I0:HD_I0 + N_TARGET], False, None),   # the other targets' ratios
                            lg[..., HD_I0 + N_TARGET:]], -1)  # kept (the adds made after this, the pull and the lever, are finite: hold_bound)
        return lg

    def absent_of(self, absent):
        """(3.0e, change 19) what this network's target mask reads of the game's target_absent [n, 17] (bool): the array where its own
        ABSENT_TARGET_MASK is on (absent_on: its save's player block), None where it is off (nothing masked, as 3.0d). A network whose
        mask is on refuses to play a frame without the array (it would play unmasked)"""
        if not self.absent_on:
            return None
        if absent is None:
            raise ValueError("a network whose ABSENT_TARGET_MASK is on was given no target_absent array for the frame")
        return absent

    def uni_parts(self, xl):
        """(--legs-feat, --legs-gate) for the branch's inputs xl [..., its inputs]: (what legs_door adds to his fast GRU's input or None,
        what the gate and the motor layer add to his logits (a function of his memory) or None); the branch under the gradient (NO_SW)"""
        if xl is None:
            return None, None
        ugm_ = ugm_for(self, xl.device)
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

    def plays_f30(self):
        """(3.0f) the side part and the version-3 block play: the network holds them and its file did (f30_on)"""
        if self.side is None or not self.f30_on:
            return False
        if self.move_aim is None or int(self.move_aim.version) != 3 or not self.move_aim.v3_on:
            raise ValueError("a network whose side part plays plays it with a version-3 movement-and-aim part whose block plays")
        return True

    def step(self, x, h, xl=None, bt=None, g2=None, value=True, absent=None, side=None):
        """one frame of his hands, the one code path of the trainer's rollout and the checks' seats: (his logits, his value [n] or None
        when value is False, his memory after the frame). Leaves self.zl (that memory) and self.legs_add (what the movement part's gate
        and motor added to his logits, or None) for the readers of the frame. absent: (3.0e, change 19) the game's target_absent of the
        frame's seats [n, 17] (bool), read where the network's ABSENT_TARGET_MASK is on (absent_of). side: (3.0f) the frame's tables
        (trow, terow, tsit, and (S1b) town where the network reads his own facts: teacher/side30f.py pack), read where the side part plays
        (plays_f30); it then leaves self.f30 (dict: sf the side
        features, click_base, efp the every-frame part's answers [n, 9, 2] with their gradient, efp_r as read, chooser [n, 9], held [n, 9])"""
        f30 = self.plays_f30()
        if f30 and (side is None or bt is None):
            raise ValueError("a 3.0f network reads the frame's side tables and the brain's token: not given")
        dadd, gadd = self.uni_parts(xl)                      # (--legs-feat, --legs-gate; xl: the branch's inputs of this frame)
        x_in = x                                             # (3.0e) his inputs as given, read by the weapon keys' mask
        x = self.hx(x)                                       # (--rule-fade) the hands' inputs (the brain is given its own, unfaded)
        e = self.enc(x)
        e = e + self.attn(x, bt=bt)                          # what the door lets through, added to the old encoder's
        ein_ = e if dadd is None else e + dadd               # (--legs-feat: only his fast GRU reads the legs' features)
        if g2 is not None:                                   # (--head2) the strategy head's plan into his fast GRU's input
            ein_ = ein_ + g2[0]
        if f30:                                              # (3.0f) the every-frame part (on his memory before the frame), its answers in
            trow, terow, tsit = side[:3]                     # the block, the side features and their add to his memory's input
            town = side[3] if len(side) > 3 else None        # (S1b) his own facts, pack's fourth table, where the network reads them
            efp = self.side.efp(h, bt, trow, terow, tsit)
            efp_r = side30f_.efp_read(efp)
            sf, _ = side30f_.side_inputs(self, trow, terow, tsit, efp_r, town)
            ein_ = ein_ + self.side.mem(sf)
        h_prev = h
        h = self.gru(ein_, h)
        self.zl = h                                          # (what the outputs read: his memory)
        lg_ = self.pi(h)
        self.f30 = None
        if f30:                                              # (3.0f) the click trigger's base scores
            lg_, cb = side30f_.pi_scores(self, lg_, h)
        if g2 is not None:                                   # (--head2) ... and its bias on his intention's logits
            lg_ = head2_.mix_in(lg_, g2, HD_I0)              # (b1.4a: and the mix)
            if len(g2) > 5 and g2[5] is not None:            # (1.5a) ... and its weapon scores on the weapon key's
                lg_ = wkey_add(lg_, g2[5])
        if f30:                                              # (3.0f, card 3a; 3.0g G3) the weapon key: the old scores + the chooser's
            lg_, cs, held = side30f_.weapon_key(self, lg_, h, trow, terow, efp_r, sf)
            self.f30 = dict(sf=sf, click_base=cb, efp=efp, efp_r=efp_r, chooser=cs, held=held, h_prev=h_prev)
        self.legs_add = gadd(h) if gadd is not None else None
        lg = self.out_(lg_, h, (lambda _: self.legs_add) if self.legs_add is not None else None)
        lg = wkey_mask(lg, x_in, self.wkey_rule)             # (3.0e, card 4) a weapon he cannot switch to: "never"
        lg = absent_mask(lg, self.absent_of(absent))         # (3.0e, change 19) a target that leads nowhere for him this round: "never"
        return lg, (self.v(h).squeeze(-1) if value else None), h


class JumpCat(FastCat):                                      # [3592-3602]
    """(JUMP_EVERY) the vertical key's distribution (none, jump, crouch) with two more values to score: 3 = "not jump"
    (none or crouch), his choice on a frame where only its jump bit was read; 4 = nothing of it was read (log 1).
    Sampling and entropy are the plain three. (3.0c, --key-sets) and KS_CODE + a set's bits, as KeyCat."""

    def log_prob(self, value):
        lg = self.log_probs
        v_ = value.long()
        lp_ = lg.gather(-1, v_.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
        lp_ = torch.where(v_ == 3, torch.logsumexp(lg[..., [0, 2]], -1), lp_)
        lp_ = torch.where(v_ == 4, torch.zeros_like(lp_), lp_)
        return ks_lp(lg, v_, lp_) if KS_ON else lp_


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


class KeyCat(FastCat):
    """(3.0c, --key-sets) a key output's distribution: a value KS_CODE + bits scores the set (ks_lp); sampling and entropy the plain"""

    def log_prob(self, value):
        lg = self.log_probs
        v_ = value.long()
        lp_ = lg.gather(-1, v_.clamp(0, lg.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
        return ks_lp(lg, v_, lp_)


def cat_of(j_):                                              # [3641-3707]
    """the distribution class of output j_: the vertical key's under JUMP_EVERY (JumpCat), a key output's under --key-sets (KeyCat)"""
    if JE and j_ == V_HEAD:
        return JumpCat
    if KS_ON and j_ in KS_HEADS:
        return KeyCat
    return FastCat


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
    ds = [FastCat(logits=l_) for l_ in lg.float().split(LEGS_DIMS, -1)]
    rl = raw.long().clamp(min=0)
    return sum(d_.log_prob(rl[..., j_]) * ms[j_] for j_, d_ in enumerate(ds)), ds, ms
