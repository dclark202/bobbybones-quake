"""Checkpoint saving, league snapshot/anchor loading, and opponent network setup."""
import copy
import glob
import os
import re as re_
import time

import numpy as np
import torch

from teacher import legs_unify as LU_
from teacher import torch_policy as TP
from teacher.train.aux_fight30 import fg_save, trk22_save
from teacher.train.setup_net30 import fixed_dials


def export_sd(ctx, net, to_cpu=True):
    sd_ = {k_: (v_.detach().cpu().clone() if to_cpu else v_.detach().clone()) for k_, v_ in net.state_dict().items()}
    if ctx.MID_IDX_T is not None and ctx.TURN_MID_G[0] < 1.0 and "pi.bias" in sd_:
        idx_ = ctx.MID_IDX_T.cpu() if to_cpu else ctx.MID_IDX_T
        sd_["pi.bias"] = sd_["pi.bias"].clone()
        sd_["pi.bias"][idx_] += float(np.log(max(ctx.TURN_MID_G[0], 1e-13)))
    return sd_


def learner_block(ctx):
    """(3.0d) per-player [player] block in force for the learner."""
    S = ctx.S
    return dict(
        {k_: getattr(S, k_) for p_, ns_ in S.parts.items() if p_ == "player" or p_.startswith("player.") for k_ in ns_},
        AIM_DICE_MEMORY_MS=float(ctx.DICE_IN_FORCE[0]),
        HOLD_TARGETS=bool(ctx.HOLD_T),
    )


def league_block(ck_, f_):
    """(3.0d) saved [player] block of a league checkpoint."""
    from teacher.train import save30 as save30_
    _, lst_ = save30_.statement_of(ck_, f_)
    return save30_.player_flat(save30_.player_block(save30_.record_of(ck_), lst_)[0])


def save_checkpoint(ctx, path, minutes):
    """Save policy.pt (and opt.pt atomically alongside policy.pt)."""
    a, pol = ctx.a, ctx.pol
    uni_sv_ = ctx.UNI_SAVE
    if ctx.UNI_SAVE:
        u_ = dict(ctx.UNI_SAVE["legs_unify"])
        if ctx.UGM is not None and ctx.UGM.M3_exact is not None:
            u_["M"] = list(u_["M"])
            u_["M"][3] = ctx.UGM.m3_of(ctx.LEGS_SMOOTH_M[0]).detach().cpu().tolist()
        u_["unmap_fade"] = float(ctx.UNMAP_FADE_G[0])
        u_["pos_yaw"] = float(ctx.LEGS_POS_YAW_G[0])
        u_["soft_floor"] = float(ctx.LEGS_SOFT_FLOOR_G[0])
        uni_sv_ = {"legs_unify": u_}
    from teacher.train import move_aim as MA_
    torch.save(dict(
        model=export_sd(ctx, pol, to_cpu=True),
        obs_mean=ctx.obs_mean, obs_var=ctx.obs_var, obs_count=ctx.obs_count, map=a.map,
        obs_dim=ctx.OBS_DIM, action_dims=ctx.ACTION_DIMS, env="duel",
        arch="gru" if ctx.ATT is None else "gru+attn", attn=ctx.ATT, hidden=ctx.H, minutes=minutes,
        **ctx.SLOW_SAVE, **ctx.HEAD_SAVE, **ctx.H2_SAVE, **ctx.ORDER_SAVE, **uni_sv_, **ctx.TRK_SAVE,
        **({"belief": dict(ctx.BEL_L, fade=dict(ctx.BEL_L["fade"], g=float(ctx.BF_G[0])))} if ctx.BF else ctx.BEL_SAVE),
        **({"btoken": dict(ctx.BTOK_L, gate=float(ctx.BTOK_G[0]))} if ctx.BTOK else {}),
        **({"rule_fade": dict(ctx.RF_L, g=float(ctx.RF_G[0]),
                              **({"more": dict(ctx.RF_L["more"], g=float(a.sfade))} if ctx.SF else {}),
                              **({"clean": dict(name="clean24", cols=ctx.CLEAN_COLS, g=float(a.clean_fade))} if ctx.CF else {}))} if ctx.RF else {}),
        **({"win_value": dict(layout=ctx.WV_L, model={k_: v_.detach().cpu() for k_, v_ in ctx.WV.state_dict().items()})} if ctx.WV is not None
           else ({"win_value": ctx.WV_CK} if ctx.WV_CK is not None else {})),
        **({"plan": ctx.plan_save()} if (ctx.PLAN is not None and not ctx.PIH) else ({"plan": ctx.PLAN_CK} if ctx.PLAN_CK is not None else {})),
        **({"slow_opt": ctx.SLOW_OPT_CK} if ctx.SLOW_OPT_CK is not None else {}),
        **({"out22": ctx.O22_CK} if ctx.O22_CK is not None else {}),
        **({"fight22": fg_save(ctx), "trk22_opt": trk22_save(ctx)}),
        **(dict(**({"out_opt": ctx.OUT_OPT_CK} if ctx.OUT_OPT_CK is not None else {}),
                **({"out_stats": ctx.OUT_STATS_CK} if ctx.OUT_STATS_CK is not None else {}))),
        **({"plan_opt": ctx.plan_save()} if (ctx.PLAN is not None and ctx.PIH) else ({"plan_opt": ctx.PLAN_OPT_CK} if ctx.PLAN_OPT_CK is not None else {})),
        **({"ins": ctx.INS_CK} if ctx.INS_CK is not None else {}),
        **({"known": ctx.KN_CK} if ctx.KN_CK is not None else {}),
        **({"spawn": ctx.SPW_CK} if ctx.SPW_CK is not None else {}),
        **({"rdr_opt": ctx.RDR_OPT.state_dict()} if ctx.RDR_OPT is not None else {}),
        **({"vr_opt": ctx.VR_OPT.state_dict()} if ctx.VR_OPT is not None else {}),
        **({"w24": (dict(version=2, n=ctx.W24_N, g=float(ctx.W24_GV[0]), motor=1, hd=ctx.HD_I0)
                    if ctx.W24_MOTOR else dict(n=ctx.W24_N, g=float(ctx.W24_GV[0]))),
            "w24_opt": ctx.W24_OPT.state_dict()} if ctx.W24_OPT is not None else ({"w24": ctx.W24_CK} if ctx.W24_CK is not None else {})),
        legs_yaw_g=float(ctx.LEGS_YAW_G[0]), legs_yaw_gate=float(ctx.LEGS_YAW_GATE_G[0]),
        legs_look_fade=float(ctx.LEGS_LOOK_FADE_G[0]), turn_mid_g=float(ctx.TURN_MID_G[0]),
        turn_mid30=dict(g=float(ctx.TURN_MID_G[0]), fixed=False),
        legs_smooth_m=float(ctx.LEGS_SMOOTH_M[0]), dead_tok_fade=float(ctx.DEAD_TOK_FADE_G[0]),
        mid_bias_level=float(ctx.MID_BIAS_LEVEL_G[0]), unmap_fade=float(ctx.UNMAP_FADE_G[0]),
        legs_pos_yaw=float(ctx.LEGS_POS_YAW_G[0]), legs_soft_floor=float(ctx.LEGS_SOFT_FLOOR_G[0]),
        **({"readouts24": ctx.R24_CK} if ctx.R24_CK is not None else {}),
        group=ctx.groups[0], groups=ctx.groups,
        **({"inputs": ctx.INPUTS_CK, "input_names": ctx.INPUT_NAMES_CK} if ctx.INPUTS_CK else {}),
        react_ms=ctx.S.REACT_MS, acquire_ms=ctx.S.ACQUIRE_MS, no_walk=bool(ctx.S.NO_WALK),
        env_vars={"NO_SWITCH": "1"},
        player=learner_block(ctx),
        **({"move_aim": MA_.save(pol.move_aim)["config"]} if ctx.MA_ON else {}),
        statement=[list(x_) for x_ in ctx.E_.STATEMENT],
        round_secs=600.0, game_secs=float(getattr(ctx.E_, "GAME_LEN", 0.0)),
        cells=0, cell_dim=0, **ctx.AUX_SAVE,
        **({"schedules": ctx.RUN["schedules"]} if ctx.RUN["schedules"] else {}),
    ), path)
    if os.path.basename(path) == "policy.pt":
        osd_ = ctx.opt.state_dict()
        osd_["names"] = list(ctx.GROUP_NAMES)
        torch.save(osd_, os.path.join(os.path.dirname(path), "opt.pt.tmp"))
        os.replace(os.path.join(os.path.dirname(path), "opt.pt.tmp"), os.path.join(os.path.dirname(path), "opt.pt"))


def _record_snap_meta(ctx, sd_, ck_, name, path_):
    ctx.SNAP_HAS_LEGS[id(sd_)] = "legs.0.weight" in sd_
    if ctx.SNAP_HAS_LEGS[id(sd_)] and ck_.get("legs_unify") is not None:
        lu_ = LU_.as_layout(ck_["legs_unify"])
        if lu_ is not None and (ctx.OPP_UNI_LAYOUT[0] is None or (lu_.get("gate") and not ctx.OPP_UNI_LAYOUT[0].get("gate"))):
            ctx.OPP_UNI_LAYOUT[0] = dict(lu_)
    k_ = id(sd_)
    ctx.LG_NAME[k_] = name
    ctx.SNAP_G[k_] = float((ck_.get("btoken") or {}).get("gate", 0.0)) if any(x_.startswith("attn.btok_") for x_ in sd_) else 0.0
    ctx.SNAP_FG[k_] = float((ck_.get("rule_fade") or {}).get("g", 0.0))
    ctx.SNAP_SG[k_] = float(((ck_.get("rule_fade") or {}).get("more") or {}).get("g", 0.0))
    ctx.SNAP_CG[k_] = float(((ck_.get("rule_fade") or {}).get("clean") or {}).get("g", 0.0))
    ctx.SNAP_WG[k_] = float((ck_.get("w24") or {}).get("g", 0.0)) if (("w24_mot.2.weight" if ctx.W24_MOTOR else "w24_emb.weight") in sd_) else 0.0
    ctx.SNAP_LYG[k_] = float(ck_.get("legs_yaw_g", 1.0))
    ctx.SNAP_LYG_GATE[k_] = float(ck_.get("legs_yaw_gate", 0.0))
    ctx.SNAP_LLF[k_] = float(ck_.get("legs_look_fade", 0.0))
    ctx.SNAP_LSM[k_] = float(ck_.get("legs_smooth_m", 0.0))
    ctx.SNAP_MBL[k_] = float(ck_.get("mid_bias_level", 0.0))
    ctx.SNAP_TMG[k_] = float((ck_.get("turn_mid30") or {}).get("g", 0.0))
    ps_ = TP.player_settings(ck_)
    ctx.SNAP_DICE[k_], ctx.SNAP_HOLD[k_] = ps_["aim_dice_memory_ms"], ps_["hold_targets"]
    ctx.SNAP_BLOCK[k_], ctx.SNAP_PART[k_] = league_block(ck_, path_), TP.has_move_aim(sd_)
    ctx.SNAP_MELD[k_] = (float((ck_.get("meld") or {}).get("legs_g", 1.0)), float((ck_.get("meld") or {}).get("door_g", 1.0)))
    ctx.SNAP_UF[k_] = float(ck_.get("unmap_fade", (ck_.get("legs_unify") or {}).get("unmap_fade", 0.0)))
    ctx.SNAP_LPY[k_] = float(ck_.get("legs_pos_yaw", (ck_.get("legs_unify") or {}).get("pos_yaw", 0.0)))
    ctx.SNAP_LSF[k_] = float(ck_.get("legs_soft_floor", (ck_.get("legs_unify") or {}).get("soft_floor", 0.0)))
    ctx.SNAP_VG[k_] = float(ck_.get("via_g", 0.0)) if "via.v.weight" in sd_ else 0.0
    ctx.SNAP_NS[k_] = str((ck_.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")


def setup_league(ctx):
    """Initialize league seats, load snapshots & anchors, validate dials, and create `opp`."""
    a, dev, out = ctx.a, ctx.dev, ctx.out
    w_n = [g_ * m_ for g_, m_ in zip(ctx.w_group, ctx.w_match)]
    w_off = np.concatenate([[0], np.cumsum(w_n)]).astype(int)
    assert w_off[-1] == ctx.N, (w_off[-1], ctx.N)
    is_odd = np.concatenate([np.arange(n_) % g_ % 2 == 1 for n_, g_ in zip(w_n, ctx.w_group)])
    league = np.zeros(ctx.N, bool)
    for w in range(a.workers):
        league[w_off[w] + w_n[w] // 2:w_off[w + 1]] = True
    ctx.w_n, ctx.w_off, ctx.is_odd, ctx.league = w_n, w_off, is_odd, league
    ctx.n_groups, ctx.NP = int(sum(ctx.w_match[:a.workers])), int(w_off[a.workers])
    ctx.snap_players = torch.from_numpy(league & is_odd).to(dev)
    ctx.SNAP_IDX = torch.nonzero(ctx.snap_players, as_tuple=True)[0]
    ctx.learn = (~ctx.snap_players).float()
    for name in ("snaps", "SNAP_G", "SNAP_FG", "SNAP_SG", "SNAP_CG", "SNAP_WG", "SNAP_LYG", "SNAP_LYG_GATE", "SNAP_LLF",
                 "SNAP_LSM", "SNAP_MBL", "SNAP_UF", "SNAP_LPY", "SNAP_LSF", "SNAP_MELD", "SNAP_TMG", "SNAP_DICE",
                 "SNAP_HOLD", "SNAP_BLOCK", "SNAP_PART", "SNAP_VG", "SNAP_NS", "LG_NAME", "SNAP_HAS_LEGS"):
        setattr(ctx, name, [] if name == "snaps" else {})
    ctx.OPP_NAME, ctx.OPP_NS, ctx.OPP_VG, ctx.OPP_UNI_LAYOUT = [None], [False], [0.0], [None]
    from teacher.train.setup_layout30 import TP_input_list
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "snap_*.pt")),
                    key=lambda f_: (int((re_.findall(r"\d+", os.path.basename(f_)) or ["0"])[0]), f_))[-8:]:
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        TP_input_list(ck_, f, ctx.E_)
        ctx.snaps.append(ck_["model"])
        _record_snap_meta(ctx, ctx.snaps[-1], ck_, ctx.RUN["run"]["name"] + "/" + os.path.basename(f), f)
    ctx.anchors, ctx.vs_anchor = [], False
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "anchor_*.pt"))):
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        TP_input_list(ck_, f, ctx.E_)
        ctx.anchors.append(ck_["model"])
        _record_snap_meta(ctx, ctx.anchors[-1], ck_, os.path.basename(f), f)
        assert "turn_mid30" in ck_, "--turn-mid30 1: a league file not converted: {}".format(f)
    print("league anchors: {} (in {:.0%} of the rollouts)".format(len(ctx.anchors), a.anchor_p), flush=True)
    for sd_l_ in ctx.snaps + ctx.anchors:
        k_ = id(sd_l_)
        fixed_dials(ctx, "the league's {}".format(ctx.LG_NAME.get(k_)),
                    legs_g=ctx.SNAP_MELD.get(k_, (1.0, 1.0))[0], door_g=ctx.SNAP_MELD.get(k_, (1.0, 1.0))[1],
                    legs_yaw_g=ctx.SNAP_LYG.get(k_, 1.0), legs_yaw_gate=ctx.SNAP_LYG_GATE.get(k_, 0.0),
                    legs_look_fade=ctx.SNAP_LLF.get(k_, 0.0), legs_smooth_m=ctx.SNAP_LSM.get(k_, 0.0),
                    mid_bias_level=ctx.SNAP_MBL.get(k_, 0.0), unmap_fade=ctx.SNAP_UF.get(k_, 0.0),
                    legs_pos_yaw=ctx.SNAP_LPY.get(k_, 0.0), legs_soft_floor=ctx.SNAP_LSF.get(k_, 0.0),
                    sfade=ctx.SNAP_SG.get(k_, 0.0), clean_fade=ctx.SNAP_CG.get(k_, 0.0), w24=ctx.SNAP_WG.get(k_, 0.0))
        if not float(sd_l_["attn.door.weight"].abs().sum()) > 0:
            raise SystemExit("the league's {}: its attention part's door is shut".format(ctx.LG_NAME.get(k_)))
    ctx.opp = copy.deepcopy(ctx.pol).eval()
    ctx.OPP_CUR = [ctx.opp]
    ctx.last_snap = time.time()
    ctx.h = torch.zeros(ctx.N, ctx.H, device=dev)
    ctx.h_opp = torch.zeros(ctx.N, ctx.H, device=dev)
    ctx.SM = ctx.SM_O = ctx.RING = None
    ctx.H2S = ctx.H2O = None
    ctx.H2_G, ctx.H2_LAST, ctx.H2_T0 = [0.0], [None], 0.0
    ctx.H2_M, ctx.H2_CW, ctx.SEEK_W = [0.0], [1.0], [1.0]
    ctx.KEEP_GV, ctx.HELD_GV = [0.0], [0.0]
    ctx.HELD = bool(ctx.H2 and a.held)
    ctx.HGEN, ctx.HELD_ST = None, [None]
