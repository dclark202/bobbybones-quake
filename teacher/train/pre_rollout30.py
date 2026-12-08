"""Pre-rollout schedule application, opponent selection, async rollout launch/join, and check launcher."""
import math as math_
import os
import threading
import time

import numpy as np
import torch

from teacher import attn as attn_
from teacher import btoken as btoken_
from teacher.train import ctx30, settings30
from teacher.train.setup_league30 import export_sd, learner_block, save_checkpoint
from teacher.train.setup_net30 import fixed_dials, learner_dials


def trz_lesson_w(ctx, mins):
    return ctx.a.track_z_w if ctx.TRZ_ON else 0.0


def rj_teach_w(mins):
    return 0.0, 1.0


def ah_lesson_w(ctx, mins):
    if not ctx.AH_ON:
        return 0.0
    return ctx.a.ahead_w * min(1.0, max(0.0, mins - ctx.AH_T0) / ctx.a.ahead_warm)


def trk_pay_k(mins):
    return 0.0


def trk_lesson_w(ctx, mins):
    if not ctx.TRK_ON or ctx.a.track <= 0:
        return 0.0
    return float(ctx.a.track)


def norm(ctx, o):
    return np.clip((o - ctx.obs_mean) / np.sqrt(ctx.obs_var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)


def hands_logits(net_, z_, gfn_):
    return net_.out_(net_.pi(z_), z_, gfn_)


def hold_lsm(lg_, sl_):
    return torch.cat([torch.log_softmax(lg_[..., o0_:o1_].float(), -1) for _, o0_, o1_ in sl_], -1)


def pre_rollout(ctx, upd):
    """Apply run-update schedules, step gates, send curriculum, snapshot & select opponent."""
    a, pol, S, E_ = ctx.a, ctx.pol, ctx.S, ctx.E_
    learner_dials(ctx, "rollout {}".format(upd))
    mins = ctx.elapsed0 + (time.time() - ctx.t_start) / 60
    LIVE_REC = settings30.apply_schedules(a, ctx.RUN, ctx.RU0 + upd - 1)
    if ctx.TRK_ON:
        ctx.TRK_K[0] = trk_pay_k(mins)
    if ctx.BTOK_ON:
        ctx.BTOK_G[0] = btoken_.gate_step(ctx.BTOK_G[0], mins, ctx.BTOK_LAST[0], ctx.BTOK_T0, a.btoken_delay, a.btoken_open, a.btoken_cap)
        ctx.BTOK_LAST[0] = mins
        pol.attn.bgate = ctx.BTOK_G[0]
        ctx.CARRY["btg"] = ctx.BTOK_G[0]
    if ctx.H2:
        ctx.H2_G[0] = btoken_.gate_step(ctx.H2_G[0], mins, ctx.H2_LAST[0], ctx.H2_T0, a.head2_delay, a.head2_open, a.head2_cap)
        ctx.H2_LAST[0] = mins
        with torch.no_grad():
            pol.head2.gate.fill_(ctx.H2_G[0])
            if ctx.H2HS_ON:
                pol.head2.mix.fill_(1.0 - ctx.H2_HS[0])
                pol.head2.add.fill_(ctx.H2_HS[0])
                ctx.H2_M[0] = float(pol.head2.mix)
            else:
                pol.head2.mix.fill_(ctx.H2_M[0])
            if ctx.HELD:
                pol.head2.held_g.fill_(ctx.HELD_GV[0])
            pol.head2.pull_g.fill_(ctx.PULL_GV[0])
    if ctx.RF_ON:
        ctx.RF_G[0] = btoken_.gate_step(ctx.RF_G[0], mins, ctx.RF_LAST[0], ctx.RF_T0, a.rule_fade_delay, a.rule_fade_open, a.rule_fade_cap)
        ctx.RF_LAST[0] = mins
        pol.rfg = ctx.RF_G[0]
        ctx.CARRY["rfg"] = ctx.RF_G[0]
    if ctx.SF:
        ctx.CARRY["sfg"] = a.sfade
    if ctx.CF:
        ctx.CARRY["cfg"] = a.clean_fade
    if ctx.W24_ON:
        ctx.CARRY["w24g"] = ctx.W24_GV[0]
    ctx.CARRY.update(
        lyg=ctx.LEGS_YAW_G[0], lygg=ctx.LEGS_YAW_GATE_G[0], llf=ctx.LEGS_LOOK_FADE_G[0],
        tmg=ctx.TURN_MID_G[0], lsm=ctx.LEGS_SMOOTH_M[0], mbl=ctx.MID_BIAS_LEVEL_G[0],
        uf=ctx.UNMAP_FADE_G[0], lpy=ctx.LEGS_POS_YAW_G[0], lsf=ctx.LEGS_SOFT_FLOOR_G[0],
    )
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    if ctx.DEAD_ROWS_T is not None:
        with torch.no_grad():
            pol.attn.gate[ctx.DEAD_ROWS_T] = -30.0 * float(ctx.DEAD_TOK_FADE_G[0])
        ctx.CARRY["dtf"] = float(ctx.DEAD_TOK_FADE_G[0])
    if ctx.BF:
        ctx.CARRY["bfg"] = ctx.BF_G[0]
    with torch.no_grad():
        if ctx.FGTK_M is not None:
            pol.attn.gate[ctx.FGTK_M] = float(ctx.FGT_GATE_V[0])
        pol.head2.wadd.fill_(float(ctx.H2_WADD_V[0]))
        for p_, q_ in zip(ctx.FN_ACT.parameters(), ctx.FN.parameters()):
            p_.copy_(q_)
    if ctx.DGT_M is not None:
        dgv_ = float(E_.DODGE_G)
        with torch.no_grad():
            pol.attn.gate[ctx.DGT_M] = max(float(attn_.GATE_SHUT), math_.log(dgv_)) if dgv_ > 0.0 else float(attn_.GATE_SHUT)
    close_p, round_len, dmg_reward = S.CLOSE_P, S.ROUND_LEN, S.DMG_REWARD
    seek_now = a.intent_seek_w * S.INTENT_SEEK
    for p in ctx.pipes:
        p.send(("curriculum", (close_p, round_len, dmg_reward, seek_now)))
    for p in ctx.pipes:
        p.recv()
    if time.time() - ctx.last_snap > a.snapshot_min * 60:
        ctx.last_snap = time.time()
        sd_new = export_sd(ctx, pol, to_cpu=False)
        ctx.snaps.append(sd_new)
        k_new = id(sd_new)
        ctx.SNAP_HAS_LEGS[k_new] = "legs.0.weight" in sd_new
        ctx.SNAP_G[k_new] = float(ctx.BTOK_G[0])
        ctx.SNAP_FG[k_new] = float(ctx.RF_G[0])
        ctx.SNAP_SG[k_new] = float(a.sfade)
        ctx.SNAP_CG[k_new] = float(a.clean_fade)
        ctx.SNAP_WG[k_new] = float(ctx.W24_GV[0])
        ctx.SNAP_LYG[k_new], ctx.SNAP_LYG_GATE[k_new] = float(ctx.LEGS_YAW_G[0]), float(ctx.LEGS_YAW_GATE_G[0])
        ctx.SNAP_LLF[k_new], ctx.SNAP_LSM[k_new] = float(ctx.LEGS_LOOK_FADE_G[0]), float(ctx.LEGS_SMOOTH_M[0])
        ctx.SNAP_MBL[k_new], ctx.SNAP_TMG[k_new] = float(ctx.MID_BIAS_LEVEL_G[0]), float(ctx.TURN_MID_G[0])
        ctx.SNAP_DICE[k_new], ctx.SNAP_HOLD[k_new] = float(ctx.DICE_IN_FORCE[0]), ctx.HOLD_T
        ctx.SNAP_BLOCK[k_new], ctx.SNAP_PART[k_new] = learner_block(ctx), ctx.MA_ON
        ctx.SNAP_MELD[k_new] = (float(ctx.LEGS_G_[0]), float(ctx.DOOR_G_[0]))
        ctx.SNAP_UF[k_new], ctx.SNAP_LPY[k_new], ctx.SNAP_LSF[k_new] = float(ctx.UNMAP_FADE_G[0]), float(ctx.LEGS_POS_YAW_G[0]), float(ctx.LEGS_SOFT_FLOOR_G[0])
        ctx.SNAP_VG[k_new], ctx.SNAP_NS[k_new] = 0.0, True
        ctx.SNAP_FN[k_new] = ({k_: v_.detach().clone() for k_, v_ in ctx.FN.state_dict().items()}, float(ctx.LEV_GV[0]), float(ctx.FGT_WV[0]))
        ctx.snaps = ctx.snaps[-8:]
        snap_name = "snap_{:04d}.pt".format(int(mins))
        save_checkpoint(ctx, os.path.join(ctx.out, "snapshots", snap_name), mins)
        ctx.LG_NAME[k_new] = ctx.RUN["run"]["name"] + "/" + snap_name
    if ctx.snaps:
        ctx.vs_anchor = bool(ctx.anchors) and np.random.random() < a.anchor_p
        pool_ = ctx.anchors if ctx.vs_anchor else ctx.snaps
        sd_o_ = pool_[np.random.randint(len(pool_))]
        k_ = id(sd_o_)
        ctx.OPP_NAME[0] = ctx.LG_NAME.get(k_)
        _opp_t = ctx.opp
        ctx.OPP_CUR[0] = _opp_t
        ctx.load_net(_opp_t, sd_o_)
        if ctx.BTOK:
            _opp_t.attn.bgate = float(ctx.SNAP_G.get(k_, 0.0)) if ctx.BTOK_ON else 0.0
        if ctx.RF:
            _opp_t.rfg = ctx.RF_OPP[0] = float(ctx.SNAP_FG.get(k_, 0.0)) if ctx.RF_ON else 0.0
        _opp_t.turn_mid_g = float(ctx.SNAP_TMG.get(k_, 0.0))
        _opp_t.hold_targets = bool(ctx.SNAP_HOLD.get(k_, True))
        ctx.OPP_DICE[0] = float(ctx.SNAP_DICE.get(k_, 0.0))
        ctx.OPP_PART[0] = bool(ctx.SNAP_PART.get(k_, False))
        blk_o_ = ctx.SNAP_BLOCK[k_]
        if blk_o_ != ctx.OPP_BLOCK_SENT[0]:
            for w_, p in enumerate(ctx.pipes):
                p.send(("seat_block", (np.nonzero((ctx.league & ctx.is_odd)[ctx.w_off[w_]:ctx.w_off[w_ + 1]])[0], blk_o_)))
            alike_ = [p.recv() for p in ctx.pipes][0]
            ctx.OPP_BLOCK_SENT[0] = blk_o_
            nw_ = {kn_: vn_ for kn_, vn_ in alike_.items() if hasattr(S, kn_) and vn_ != getattr(S, kn_)}
            if nw_ and ctx.OPP_NAME[0] not in ctx.OPP_BLOCK_TOLD:
                ctx.OPP_BLOCK_TOLD.add(ctx.OPP_NAME[0])
                print("the league's {}: block values shared across seats: {}".format(
                    ctx.OPP_NAME[0], {kn_: [getattr(S, kn_), vn_] for kn_, vn_ in nw_.items()}), flush=True)
        fixed_dials(ctx, "the league's {}".format(ctx.OPP_NAME[0]),
                    legs_g=ctx.SNAP_MELD.get(k_, (1.0, 1.0))[0], door_g=ctx.SNAP_MELD.get(k_, (1.0, 1.0))[1],
                    legs_yaw_g=ctx.SNAP_LYG.get(k_, 1.0), legs_yaw_gate=ctx.SNAP_LYG_GATE.get(k_, 0.0),
                    legs_look_fade=ctx.SNAP_LLF.get(k_, 0.0), legs_smooth_m=ctx.SNAP_LSM.get(k_, 0.0),
                    mid_bias_level=ctx.SNAP_MBL.get(k_, 0.0), unmap_fade=ctx.SNAP_UF.get(k_, 0.0),
                    legs_pos_yaw=ctx.SNAP_LPY.get(k_, 0.0), legs_soft_floor=ctx.SNAP_LSF.get(k_, 0.0),
                    sfade=ctx.SNAP_SG.get(k_, 0.0), clean_fade=ctx.SNAP_CG.get(k_, 0.0), w24=ctx.SNAP_WG.get(k_, 0.0))
        ctx.OPP_VG[0] = 0.0
        ctx.OPP_NS[0] = bool(ctx.SNAP_NS.get(k_, False))
        fo_ = ctx.SNAP_FN.get(k_)
        ctx.FN_OPP_ON[0] = fo_ is not None
        if fo_ is not None:
            ctx.FN_OPP.load_state_dict(fo_[0])
            ctx.FN_OPP_D[:] = [fo_[1], fo_[2]]
        else:
            ctx.FN_OPP_D[:] = [0.0, 0.0]
        if not float(_opp_t.attn.door.weight.abs().sum()) > 0:
            raise SystemExit("the league's {}: attention door is shut".format(ctx.OPP_NAME[0]))
    gs_ = np.where(ctx.league & ctx.is_odd, ctx.RF_OPP[0] if ctx.snaps else ctx.RF_G[0], ctx.RF_G[0]).astype(np.float32)
    for w_, p in enumerate(ctx.pipes):
        p.send(("brain_g", gs_[ctx.w_off[w_]:ctx.w_off[w_ + 1]]))
    for p in ctx.pipes:
        p.recv()
    return dict(mins=mins, live_rec=LIVE_REC, close_p=close_p, seek_now=seek_now, vs_anchor=ctx.vs_anchor,
                has_snaps=bool(ctx.snaps), n_snaps=len(ctx.snaps), opp_ns=bool(ctx.OPP_NS[0]),
                opp_vg=float(ctx.OPP_VG[0]), opp_name=ctx.OPP_NAME[0], opp_net=ctx.OPP_CUR[0], lg_shares=None)


def launch(ctx, upd):
    """Prepare next rollout and launch its worker/network thread."""
    from teacher.train.rollout30 import rollout
    a, pol = ctx.a, ctx.pol
    RM_ = pre_rollout(ctx, upd)
    kr_ = ctx.obs_count < ctx30.OBS_FREEZE or (bool(a.obs_dump) and a.obs_dump_from <= upd <= a.obs_dump_to)
    with torch.no_grad():
        sp_ = pol.state_dict()
        for k_, v_ in ctx.ACT.state_dict().items():
            v_.copy_(sp_[k_])
        ctx.PLAY_SD[upd] = {k_: v_.detach().to("cpu", copy=True) for k_, v_ in ctx.ACT.state_dict().items()}
        for k_ in [k_ for k_ in ctx.PLAY_SD if k_ < upd - 2]:
            ctx.PLAY_SD.pop(k_, None)
    ctx.ACT.turn_mid_g = pol.turn_mid_g
    if ctx.WV_ACT is not ctx.WV:
        with torch.no_grad():
            for p_, q_ in zip(ctx.WV_ACT.parameters(), ctx.WV.parameters()):
                p_.copy_(q_)
    if ctx.dev.type == "cuda":
        torch.cuda.synchronize()
    box = dict(meta=RM_, R=None, err=None, upd=upd)

    def run_():
        settings30.in_force(a, RM_["live_rec"])
        try:
            if ctx.RS is not None:
                with torch.cuda.stream(ctx.RS):
                    box["R"] = rollout(ctx, ctx.ACT, RM_.get("opp_net", ctx.opp), ctx.CARRY, upd, kr_, RM_["has_snaps"], RM_["opp_ns"], ctx.STOP)
                    ctx.RS.synchronize()
            else:
                box["R"] = rollout(ctx, ctx.ACT, RM_.get("opp_net", ctx.opp), ctx.CARRY, upd, kr_, RM_["has_snaps"], RM_["opp_ns"], ctx.STOP)
        except BaseException:  # noqa: BLE001
            import traceback
            box["err"] = traceback.format_exc()

    box["th"] = threading.Thread(target=run_, name="rollout {}".format(upd), daemon=True)
    box["th"].start()
    return box


def join(box):
    box["th"].join()
    if box["err"] is not None:
        raise RuntimeError("the rollout's thread (update {}) failed:\n{}".format(box["upd"], box["err"]))
    return box["R"]


def run_check(ctx, upd):
    ru_ = ctx.UPD_DONE0 + upd
    pid_ = ctx.checks_entry.start(run_dir=ctx.out, save=os.path.join(ctx.out, "policy.pt"), update=ru_)
    ctx.CHECKED.add(upd)
    print("check of update {} (the run's {}) started (pid {}): {}".format(
        upd, ru_, pid_, os.path.join(ctx.out, "checks", "u{}".format(ru_))), flush=True)
