"""An update's preparation (prep_update): R unpacked into u, the next rollout launched (overlap), the proximal pass at the
played weights (its log-probabilities and values: the importance weights), the advantages (GAE, the long value's share, the item
picker's own), the aux and brain-readout labels. seq_pass is the one sequence forward pass of the learning (the proximal pass and every
PPO minibatch).

Reads ctx and R; writes u (and ctx's obs statistics, the way store, the learning rates)."""
import time
from types import SimpleNamespace

import numpy as np
import torch

from teacher import ahead as ahead_
from teacher import fightnet as fightnet_
from teacher import head2 as head2_
from teacher import legs_unify as LU_
from teacher import torch_policy as TP
from teacher import track as track_
from teacher import track_z as trz_
from teacher.train import aux_labels30 as AL_
from teacher.train import ctx30, settings30
from teacher.train import move_aim as MA_
from teacher.train.pre_rollout30 import launch, trz_lesson_w, ah_lesson_w, trk_lesson_w
from teacher.train.setup_layout30 import head_masks


def rd_of(u, chunk_):
    """the drill frames of these players [T, n] as 0/1 (head_masks' rd)"""
    return u.B_RDRF[:, chunk_]


def played_at(ctx, u):
    """Restore rollout's gates/mix/dials onto `pol` so learning evaluates at played values."""
    pol = ctx.pol
    if ctx.BTOK:
        pol.attn.bgate = u.BTG_R if u.B_BTOK is not None else 0.0
    if ctx.RF:
        pol.rfg = u.RFG_R
    pol.turn_mid_g = u.TMG_R
    if ctx.DEAD_ROWS_T is not None and u.DTF_R is not None:
        with torch.no_grad():
            pol.attn.gate[ctx.DEAD_ROWS_T] = -30.0 * float(u.DTF_R)
    if ctx.BF:
        pol.belief.fade_g = u.BFG_R


def h2pi_(ctx, u, hs_):
    lg_ = ctx.pol.pi(hs_)
    if ctx.H2:
        ho2_ = u.HO2_[0]
        ho2_["hands_int"] = lg_[..., ctx.HD_I0:ctx.HD_I0 + int(ctx.H2L["n_target"])].detach()
        if u.H2ADD:
            ho2_["hands_g"] = lg_[..., ctx.HD_I0:ctx.HD_I0 + int(ctx.H2L["n_target"])]
        lg_ = head2_.mix_in(lg_, (None, ho2_["bias"].detach(), ho2_["k"],
                                  ho2_["raw"] if u.H2ADD else ho2_["raw"].detach(), ho2_["a"]), ctx.HD_I0)
        if ho2_.get("pull") is not None:
            lg_ = head2_.add_bias(lg_, ho2_["pull"], ctx.HD_I0)
        if ho2_.get("lev") is not None:
            lg_ = head2_.add_bias(lg_, ho2_["lev"], ctx.HD_I0)
    return lg_


def aux_o(ctx, name, hx_):
    return getattr(ctx.pol.aux, name)(hx_)


def seq_pass(ctx, u, chunk, hh, xs_over=None):
    """Run encoder, attention, head2 sequence, GRU, and policy/value heads for one player chunk."""
    pol, dev, T = ctx.pol, ctx.dev, ctx.T
    xs_ = ctx30.hsel(ctx, u.b_obs, 0, chunk).float().transpose(0, 1).contiguous()
    if xs_over is not None:
        xs_ = xs_over.float()
    if ctx.BEL:
        u.XS_[0] = xs_
    xs_ = pol.hx(xs_)
    e_ = pol.enc(xs_)
    if pol.attn is not None:
        if ctx.ATT_MEM:
            btm_ = ctx30.hsel(ctx, u.B_BTOK, 0, chunk).transpose(0, 1).contiguous().reshape(-1, u.B_BTOK.shape[-1]).float() if (u.B_BTOK is not None and u.BTG_R > 0) else None
            e_ = e_ + pol.attn(xs_.reshape(-1, ctx.OBS_DIM), hm=ctx30.hsel(ctx, u.b_hq, 1, chunk).float().reshape(-1, ctx.H),
                               bt=btm_, bg=u.BTG_R).view(T, len(chunk), -1)
        else:
            btc_ = ctx30.hsel(ctx, u.B_BTOK, 0, chunk).transpose(0, 1).contiguous().reshape(-1, u.B_BTOK.shape[-1]).float() if (u.B_BTOK is not None and u.BTG_R > 0) else None
            e_ = e_ + pol.attn(xs_.reshape(-1, ctx.OBS_DIM), bt=btc_, bg=u.BTG_R).view(T, len(chunk), -1)
    dadd_ = gadd_ = None
    if ctx.UNI_ON:
        xlc_ = ctx30.legs_x_of(ctx, u.b_lx, chunk)
        dadd_, gadd_ = pol.uni_parts(xlc_)
        if ctx.UNI_GUIDE:
            u.UG_[1], u.UG_[2] = LU_.t_branch(pol.legs, pol.legs_x(xlc_))[1], LU_.t_way(xlc_)
    eg_ = e_ if dadd_ is None else e_ + dadd_
    if ctx.W24_ON and not ctx.W24_MOTOR and u.B_W24 is not None and float(getattr(pol, "w24_g", 0.0)) > 0.0:
        eg_ = eg_ + float(pol.w24_g) * pol.w24_emb(u.B_W24[:, chunk].to(eg_.dtype))
    if ctx.H2:
        ho2_ = head2_.seq(pol.head2, ctx.H2L, ctx30.hsel(ctx, u.B_U2, 1, chunk).float(), 1.0 - u.b_done[:, chunk],
                          u.H2_S0V0[0][chunk], u.H2_S0V0[1][chunk], plan_grad=ctx.a.h2_plan_grad)
        if u.HO_[2]:
            with torch.no_grad():
                ho2_["gin_share"] = ho2_["gin"].float().norm(dim=-1).mean() / (eg_.float().norm(dim=-1).mean() + 1e-8)
        eg_ = eg_ + torch.where(u.B_HO[:, chunk][..., None], ho2_["gin"].detach(), ho2_["gin"])   # (not through a drill's frames)
        ho2_["pull"] = u.B_PULL[:, chunk].float() if u.B_PULL is not None else None
        ho2_["fw"] = None
        ho2_["out"] = None
        ho2_["lev"] = fightnet_.lever_vec(u.B_LEV[:, chunk].float(), ctx.ACTION_DIMS[ctx.I_HEAD], torch) if u.B_LEV is not None else None
        u.HO2_[0] = ho2_
    if bool(u.B_RDR_H[:, ctx30.hchunk(ctx, chunk)].any()):   # (the drill vector only where a drill played: its Adam steps only then)
        eg_ = eg_ + pol.rdr_emb.to(eg_.dtype) * u.B_RDR[:, chunk][..., None].float().to(eg_.dtype)
    hs_a = TP.gru_seq(pol.gru, eg_, hh, u.b_done[:, chunk], lay=TP.gru_layout(u.DN_H[:, ctx30.hchunk(ctx, chunk)], dev))
    lg_in_ = h2pi_(ctx, u, hs_a)
    if ctx.W24_MOTOR and u.B_W24 is not None and float(getattr(pol, "w24_g", 0.0)) > 0.0:
        w_add_ = float(pol.w24_g) * pol.w24_mot(u.B_W24[:, chunk].to(lg_in_.dtype))
        lg_in_ = torch.cat([lg_in_[..., :ctx.HD_I0] + w_add_, lg_in_[..., ctx.HD_I0:]], -1)
    u.UG_[0] = gadd_(hs_a) if gadd_ is not None else None
    lg_out_ = pol.out_(lg_in_, hs_a, (lambda _: u.UG_[0]) if u.UG_[0] is not None else None)
    if ctx.MA_ON:
        ac_ = u.b_act[:, chunk]
        lg_out_ = MA_.learn_scores(pol.move_aim, lg_out_, hs_a, MA_.eleven(u.B_KP[:, chunk]).to(hs_a.dtype),
                                   ac_[..., 3], ac_[..., 4], ctx.TURN_T, ctx.PITCH_T)
    v_out_ = ctx.pol.v(hs_a).squeeze(-1)
    v2_out_ = pol.v2(hs_a)
    return lg_out_.float(), v_out_.float(), hs_a.float(), (v2_out_.float() if v2_out_ is not None else None)


def _gae(ctx, u):
    a, dev, T, N, gamma, lam = ctx.a, ctx.dev, ctx.T, ctx.N, ctx.gamma, ctx.lam
    adv = torch.zeros(T, N, device=dev)
    last = torch.zeros(N, device=dev)
    for t in reversed(range(T)):
        nonterm = 1.0 - u.b_done[t]
        dl = u.b_rew[t] + gamma * u.b_val[t + 1] * nonterm - u.b_val[t]
        last = dl + gamma * lam * nonterm * last
        adv[t] = last
    ret = adv + u.b_val[:T]
    long_c = 1.0
    adv2 = torch.zeros(T, N, 2, device=dev)
    last2 = torch.zeros(N, 2, device=dev)
    g2 = torch.tensor([gamma, a.long_gamma], device=dev)
    for t in reversed(range(T)):
        nt2 = (1.0 - u.b_done[t])[:, None]
        dl2 = u.b_rl[t][:, None] + g2 * u.b_val2[t + 1] * nt2 - u.b_val2[t]
        last2 = dl2 + g2 * lam * nt2 * last2
        adv2[t] = last2
    ret2 = adv2 + u.b_val2[:T]
    long_gap = float((adv2[..., 1] - adv2[..., 0]).abs().mean() / (adv.abs().mean() + 1e-8))
    if a.long_cap > 0 and long_c * long_gap > a.long_cap:
        long_c = a.long_cap / long_gap
    adv = adv + long_c * (adv2[..., 1] - adv2[..., 0])
    return adv, ret, ret2, long_c, long_gap


def _proof_worst(ctx, u, ltp_, R, ch_d_, wpm_):
    with torch.no_grad():
        e_ = (ltp_ - R["b_lpi"][:, ch_d_]).abs() * wpm_
        ev_ = e_[wpm_ > 0].float()
        fl_ = int(torch.argmax(e_.reshape(-1)))
        t_, j_ = fl_ // e_.shape[1], fl_ % e_.shape[1]
        i_, tp_ = int(ch_d_[j_]), max(t_ - 1, 0)
        mk = lambda b_: None if b_ is None else [bool(b_[tp_, i_]) if t_ > 0 else None, bool(b_[t_, i_])]
        bp_ = R.get("b_pull")
        return dict(
            t=int(t_), reading=bool(t_ % ctx.BK == 0), seat=i_, err=round(float(e_[t_, j_]), 6),
            lp_played=round(float(R["b_lpi"][t_, i_]), 5), lp_learner=round(float(ltp_[t_, j_]), 5),
            target=int(u.b_act[t_, i_, ctx.I_HEAD]),
            reset=[bool(u.b_done[tp_, i_] > 0) if t_ > 0 else None, bool(u.b_done[t_, i_] > 0)],
            new_draw=mk(R.get("b_hfr")), change=mk(R.get("b_hchg")), plan_refresh=mk(R.get("b_prf")), slow_tick=None,
            pull_max=round(float(bp_[t_, i_].float().abs().max()), 5) if bp_ is not None else None, out_max=None,
            edge=bool(t_ < ctx.BK or t_ >= ctx.T - ctx.BK), p999=float(AL_._qt(ev_, 0.999)) if len(ev_) else None,
            over_003=int((ev_ > 0.003).sum()), over_01=int((ev_ > 0.01).sum()), frames=int(len(ev_)),
        )


def prep_update(ctx, update, R, RM, t_prev, ovl_wait):
    """Unpack rollout `R`, overlap-launch next rollout, compute IS weights, GAE, and aux/track labels."""
    a, pol, dev, T, N = ctx.a, ctx.pol, ctx.dev, ctx.T, ctx.N
    u = SimpleNamespace(update=update, R=R, RM=RM, t_prev=t_prev, ovl_wait=ovl_wait)
    for k_ in ("b_obs", "b_hq", "b_rl", "b_val2", "b_act", "b_logp", "b_val", "b_rew", "b_done", "b_w", "b_live",
               "b_dec", "b_ll", "b_so", "b_lo", "b_lx", "b_lr", "b_llp", "b_lab", "b_iteach", "b_aux",
               "b_ht", "b_bel", "h0", "raw", "agg", "agg_map", "lk", "keep_raw", "t_roll"):
        setattr(u, k_, R[k_])
    u.B_RDR = R["b_rdr"]                                     # (the drill frames: held out of the target's and the weapon key's terms)
    u.B_RDRF = u.B_RDR.float()
    u.B_HO, u.B_HOF, u.B_RDR_H = u.B_RDR, u.B_RDRF, u.B_RDR.cpu()
    with torch.no_grad():
        ir_m_ = (u.b_iteach >= 0) & (u.b_live > 0) & (u.b_w > 0)
        u.IR_AGREE = [float(((u.b_act[..., ctx.I_HEAD] == u.b_iteach) & ir_m_).sum()), float(ir_m_.sum())]
    u.b_rj = R["b_rj"]
    u.CTL_B, u.WV_B, u.BS0 = R.pop("ctl_b", None), R.pop("wv", None), R.get("bs0")
    u.B_U2, u.B_VH, u.B_LPI, u.H2_S0V0 = R["b_u2"], R["b_vh"], R["b_lpi"], R["h2s0"]
    u.B_W24, u.CFG_R, u.W24G_R = R.get("b_w24"), float(R.get("cfg") or 0.0), float(R.get("w24g") or 0.0)
    u.LYG_R = float(R["lyg"]) if R.get("lyg") is not None else 1.0
    u.LYGG_R = float(R["lygg"]) if R.get("lygg") is not None else 0.0
    u.LLFG_R = float(R["llf"]) if R.get("llf") is not None else 0.0
    u.TMG_R = float(R["tmg"]) if R.get("tmg") is not None else float(ctx.TURN_MID_G[0])
    u.DTF_R = R.get("dtf")
    u.D30_R = (R["d30"].clone(), tuple(R["dice_ms"]), float(R["h2_cpay"]))
    ctx.DICE_IN_FORCE[0] = float(R["dice_ms"][0])
    u.W24_ACC = [0.0, 0.0]
    if ctx.HELD:
        ctx.HELD_ST[0] = R.get("held")
    if ctx.PLAN is not None:
        ctx.PLAN_ST[0] = R.get("plan")
    u.B_KP = R.get("b_kp")
    u.MA_ACC = torch.zeros(8, dtype=torch.float64, device=dev)
    u.B_PULL, u.PULL_R = R.get("b_pull"), R.get("pull")
    u.PULL_WORST, u.PULL_ERR = [None, None], [None, None]
    u.FGR = R.get("fg")
    u.B_LEV = u.FGR["b_lev"] if (u.FGR is not None and u.FGR.get("lever")) else None
    u.B_BTOK, u.BTG_R, u.RFG_R, u.BFG_R = R.get("b_btok"), float(R.get("btg") or 0.0), float(R.get("rfg") or 0.0), float(R.get("bfg") or 0.0)
    played_at(ctx, u)
    for m_, f_, t_, p_ in R["trips"]:
        l_ = ctx.WAY_STORE.setdefault(m_, {}).setdefault((f_, t_), [])
        l_.append(p_)
        del l_[:-ctx.WAY_KEEP]
    u.mins, u.LIVE_REC, u.close_p, u.seek_now = RM["mins"], RM["live_rec"], RM["close_p"], RM["seek_now"]
    u.R_VA, u.R_SN, u.R_NS = RM["vs_anchor"], RM["has_snaps"], RM["n_snaps"]
    if ctx.obs_count < ctx30.OBS_FREEZE:
        flat = np.concatenate(u.raw)
        bm, bv, bc = flat.mean(0), flat.var(0), len(flat)
        delta, tot = bm - ctx.obs_mean, ctx.obs_count + bc
        ctx.obs_mean = ctx.obs_mean + delta * bc / tot
        ctx.obs_var = (ctx.obs_var * ctx.obs_count + bv * bc + delta ** 2 * ctx.obs_count * bc / tot) / tot
        ctx.obs_count = tot
    elif u.keep_raw:
        ctx.dump.append(np.concatenate(u.raw).astype(np.float32))
        if update == a.obs_dump_to:
            np.save(a.obs_dump, np.concatenate(ctx.dump))
            print("wrote {} rows of raw inputs to {}".format(sum(len(d_) for d_ in ctx.dump), a.obs_dump), flush=True)
            ctx.dump = []
    u.PEND = None
    if time.time() - ctx.t_start < ctx.RUN_MINUTES * 60 and not (ctx.RU0 + update >= ctx.RUN_UPDATES):
        u.PEND = launch(ctx, update + 1)
        played_at(ctx, u)
        settings30.in_force(a, RM["live_rec"])
    u.t_learn, u.T_ROLL = time.time(), R["t_done"] - u.t_roll
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    frac = min(1.0, u.mins / a.lr_minutes)
    for g in ctx.opt.param_groups:
        if any(p_ is pol.belief.inp.weight for p_ in g["params"]):
            g["lr_scale"] = a.belief_lr
    lr_now = a.lr * (1.0 - (1.0 - a.lr_end) * frac)
    lr_now *= min(1.0, 0.1 + 0.9 * max(0.0, u.mins - a.lr_warm_start) / a.lr_warm)
    for g in ctx.opt.param_groups:
        g["lr"] = lr_now * g.get("lr_scale", 1.0)
    u.lr_now, u.n_mb = lr_now, a.minibatches
    u.DN_H, u.WP_H = u.b_done.cpu(), (u.b_w > 0).cpu()
    u.lt_acc = torch.zeros(4, 6, dtype=torch.float64, device=dev)
    u.lt_fr = torch.zeros(3, dtype=torch.float64, device=dev)
    u.rj_acc = torch.zeros(12, dtype=torch.float64, device=dev)
    u.HO_, u.HO2_, u.H2ADD = [None, [], False], [None], bool(ctx.H2 and a.head2_add)
    u.UG_, u.XS_ = [None, None, None], [None]
    _px_merges = max(1, u.n_mb // max(1, a.overlap_prox_merge))
    with torch.no_grad():
        LP_PX = torch.zeros(T, N, device=dev)
        LPI_PX = torch.zeros(T, N, device=dev) if ctx.H2 else None
        V_PX = torch.zeros(T, N, device=dev)
        V2_PX = torch.zeros(T, N, 2, device=dev)
        old_h = torch.zeros(T, N, len(ctx.ACTION_DIMS), device=dev) if (a.kl_heads and (update % a.kl_heads == 0 or update <= 20)) else None
        t_px = time.time()
        for chunk, ch_h in zip(torch.arange(N, device=dev).chunk(_px_merges), torch.arange(N).chunk(_px_merges)):
            ctx.CHK_[:] = [ch_h, chunk]
            lg_, v_, _, v2_ = seq_pass(ctx, u, chunk, u.h0[chunk])
            hm_ = head_masks(ctx, u.b_dec[:, chunk], u.b_live[:, chunk], u.b_lo[:, chunk], u.b_act[:, chunk], rd=rd_of(u, chunk))
            lp_ = 0
            for j, dd in enumerate(TP.dists(lg_)):
                l_ = dd.log_prob(u.b_act[:, chunk, j])
                if old_h is not None:
                    old_h[:, chunk, j] = l_
                if LPI_PX is not None and j == ctx.I_HEAD:
                    LPI_PX[:, chunk] = l_
                lp_ = lp_ + l_ * (1.0 if hm_[j] is None else hm_[j])
            lgl_ = TP.legs_fwd(pol, ctx30.legs_x_of(ctx, u.b_lx, chunk))
            lp_ = lp_ + TP.legs_lp(lgl_, u.b_lr[:, chunk], u.b_dec[:, chunk], u.b_lo[:, chunk])[0]
            LP_PX[:, chunk], V_PX[:, chunk], V2_PX[:, chunk] = lp_.float(), v_.float(), v2_.float()
        w_ = u.b_w
        d_ = u.b_logp - LP_PX
        r_ = (-d_).clamp(max=30.0).exp()
        u.LP_PX, u.LPI_PX, u.old_h = LP_PX, LPI_PX, old_h
        u.ISW = r_.clamp(max=a.overlap_is_cap)
        u.ISW2 = (LPI_PX - u.B_LPI).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap) if LPI_PX is not None else None
        u.OV_ = torch.stack([w_.sum(), (d_ * w_).sum(), (((r_ - 1.0).abs() > ctx.clip).float() * w_).sum(),
                             ((r_ - 1.0).abs() * w_).sum(), ((V_PX - u.b_val[:T]).abs() * w_).sum(),
                             (r_.clamp(max=1e3) * w_).sum()]).double().cpu()
        u.IS_ = [float((u.ISW * w_).sum() / w_.sum().clamp(min=1.0)), float((r_ * (w_ > 0)).max()),
                 float(((r_ > a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0)),
                 float(((r_ < 1.0 / a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0)), time.time() - t_px]
        u.b_val[:T], u.b_val2[:T] = V_PX, V2_PX
    u.adv, u.ret, u.ret2, u.long_c, u.long_gap = _gae(ctx, u)
    with torch.no_grad():
        lw_, rx_, RDR_NF = u.b_w > 0, u.B_RDR if u.B_RDR is not None else torch.zeros_like(u.b_w > 0), {}
        for nm_x, x_ in (("logp", u.b_logp), ("logp_prox", u.LP_PX), ("adv", u.adv), ("ret", u.ret), ("rew", u.b_rew), ("val", u.b_val[:T])):
            bad_x = ~torch.isfinite(x_) & lw_
            if bool(bad_x.any()):
                RDR_NF[nm_x] = [int((bad_x & rx_).sum()), int((bad_x & ~rx_).sum())]
        if RDR_NF:
            print("MAJOR PROBLEM: non-finite numbers in the learning's inputs (drill frames, other frames): {}".format(RDR_NF), flush=True)
    u.B_HR = R.get("b_hr") if R.get("b_hr") is not None else u.b_rew
    u.H2_PAYS = [float(u.B_HR.abs().mean()), float(u.b_rew.abs().mean())]
    u.ADV_H, u.RET_H = head2_.gae(u.B_HR, u.B_VH, u.b_done, float(ctx.H2L["gamma"]), a.head2_lam)
    u.h2_acc = torch.zeros(28, dtype=torch.float64, device=dev)
    u.LP0 = [None]
    u.IF_ACC = torch.zeros(len(ctx.IF_MAPS), ctx.IF_OK.shape[1], device=dev)
    u.IF_CNT = torch.zeros(len(ctx.IF_MAPS), device=dev)
    u.IF_LS = torch.zeros(4, dtype=torch.float64, device=dev)
    if ctx.H2 and u.B_PULL is not None:
        ch_h_ = torch.arange(0, N, max(1, u.n_mb))
        ch_d_ = ch_h_.to(dev)
        ctx.CHK_[:] = [ch_h_, ch_d_]
        psd_ = ctx.PLAY_SD.pop(update, None)
        if psd_ is not None:
            with torch.no_grad():
                now_sd_ = {k_: v_.detach().clone() for k_, v_ in pol.state_dict().items()}
                pol.load_state_dict(psd_)
                played_at(ctx, u)
                try:
                    wpm_ = (u.b_w[:, ch_d_] > 0).float()
                    for k_, xo_ in ((0, R.get("b_xp")), (1, None)):
                        if k_ == 0 and xo_ is None:
                            continue
                        lgp_ = seq_pass(ctx, u, ch_d_, u.h0[ch_d_], xs_over=xo_)[0]
                        ltp_ = TP.dists(lgp_)[ctx.I_HEAD].log_prob(u.b_act[:, ch_d_, ctx.I_HEAD])
                        u.PULL_ERR[k_] = float(((ltp_ - R["b_lpi"][:, ch_d_]).abs() * wpm_).max())
                        try:
                            u.PULL_WORST[k_] = _proof_worst(ctx, u, ltp_, R, ch_d_, wpm_)
                        except Exception as e_pw:  # noqa: BLE001
                            u.PULL_WORST[k_] = dict(error=repr(e_pw)[:300])
                finally:
                    pol.load_state_dict(now_sd_)
                    played_at(ctx, u)
    _prepare_aux_and_track(ctx, u)
    u.ll_acc, u.ll_first = torch.zeros(8, dtype=torch.float64, device=ctx.ADEV), [True]
    u.ug_acc, u.ug_first = torch.zeros(len(ctx.L_TAKES), 3, dtype=torch.float64, device=ctx.ADEV), [None]
    u.wy_acc = torch.zeros(8, dtype=torch.float64, device=dev)
    u.kl_sum, u.cf_sum, u.kl_n, u.OVK_ = 0.0, 0.0, 0, [0.0]
    u.loss_acc = torch.zeros(4, dtype=torch.float64, device=dev)   # (the last epoch's PPO term, value loss, entropy, minibatches)
    u.klh = torch.zeros(len(ctx.ACTION_DIMS), dtype=torch.float64, device=dev)
    return u


def _prepare_aux_and_track(ctx, u):
    dev, ADEV, T, N, BK = ctx.dev, ctx.ADEV, ctx.T, ctx.N, ctx.BK
    u.trk_w = trk_lesson_w(ctx, u.mins) if ctx.TRK_ON else 0.0
    u.trz_w = trz_lesson_w(ctx, u.mins) if (ctx.TRZ_ON and u.trk_w > 0) else 0.0
    u.ah_w = ah_lesson_w(ctx, u.mins) if (ctx.AH_ON and u.trk_w > 0) else 0.0
    if u.trz_w > 0:
        u.TRZ_Y = u.b_aux[:T][..., ctx.TRZ_TC][torch.arange(BK - 1, T, BK)].contiguous()
        u.tz_acc = torch.zeros(len(trz_.PARTS) + 1, dtype=torch.float64, device=ADEV)
    if u.ah_w > 0:
        AHC_ = tuple(ctx.AH_L["cols"])
        AH_C = [ctx.TRK_IX[c_] for c_ in AHC_]
        ys_ = [ahead_.labels(u.b_aux[:, c0_:c0_ + 2048][..., AH_C].float(), u.b_done[:, c0_:c0_ + 2048].cpu(),
                             AHC_, BK, ctx.AH_L["n_target"], race=bool(ctx.AH_L.get("race"))) for c0_ in range(0, N, 2048)]
        u.AH_Y = [torch.cat([y_[i_] for y_ in ys_], 1) for i_ in range(len(ys_[0]))]
        u.NPA_ = len(ahead_.PARTS)
        u.ah_acc = torch.zeros(2 * u.NPA_ + 4, dtype=torch.float64, device=ADEV)
    u.BTOK_ISO = u.BEL_ISO = None
    if u.trk_w > 0:
        u.TRK_TF = torch.arange(BK - 1, T, BK)
        u.TRK_TFD = u.TRK_TF.to(dev)
        u.TRK_Y = u.b_aux[:T][..., ctx.TRK_TC][u.TRK_TF].contiguous()
        u.TRK_M = (u.b_aux[:T][..., ctx.TRK_IX["trk_on"]] > 0.5)[u.TRK_TF].contiguous()
        u.tk_acc = torch.zeros(len(track_.PARTS) + 1, dtype=torch.float64, device=ADEV)
    u.aux_w = ctx.AUX_W
    t_aux = time.time()
    dn_ = u.b_done.cpu()
    AX2_ = AL_.aux2_labels(u.b_aux, dn_, u.b_bel, ctx.AUX_IX, ctx.AUX_FR, ctx.AUX_FW if ctx.AUX_Q else 0,
                           ctx.AUX_NW if "near" in ctx.AUX_Q else 0, bool(ctx.AUX_Q), "near" in ctx.AUX_Q,
                           ctx.AUX_FRESH, True, ctx.AUX_TW, ctx.AUX_TAILD, ctx.AUX_LIFE)
    u.AUX_Y, u.AUX_M, u.AUX_C = AX2_["Y"], AX2_["M"], AX2_["C"]
    if ctx.AUX_Q:
        u.AUX_K, u.AUX_KM = AX2_["K"], AX2_["KM"]
    if "near" in ctx.AUX_Q:
        u.AUX_N, u.AUX_NM = AX2_["N"], AX2_["NM"]
        u.nx_s, u.nx_n = torch.zeros(6, dtype=torch.float64, device=ADEV), torch.zeros(4, dtype=torch.float64, device=ADEV)
        u.nx_h = [torch.zeros(ctx.AUX_NN["target"], dtype=torch.float64, device=ADEV) for _ in range(4)]
    if ctx.AUX_Q:
        u.gx_s, u.gx_n = torch.zeros(11, dtype=torch.float64, device=ADEV), torch.zeros(6, dtype=torch.float64, device=ADEV)
        u.gx_h = [torch.zeros(n_, dtype=torch.float64, device=ADEV) for n_ in ctx.AUX_KN]
    u.AUX_TWN = AX2_["tw"]
    u.AUX_TH, u.AUX_TWG = (ctx.AUX_TAILD["h"], ctx.AUX_TAILD["w"]) if u.AUX_TWN else (None, None)
    ctx.AUX_LIFE, ctx.AX2_ST, ctx.AUX_TAILD = AX2_["life"], AX2_["stats"], AX2_["tail"]
    if ctx.AUX_TAILD is not None:
        ctx.AUX_TAILD.update(h=u.b_ht, w=(u.b_w[T - ctx.AUX_TW:] * (1.0 - u.B_HOF[T - ctx.AUX_TW:]) if u.B_HOF is not None else u.b_w[T - ctx.AUX_TW:]).cpu())
    u.aux_secs = time.time() - t_aux
    u.ax_s, u.ax_n, u.ax_w = torch.zeros(len(ctx.AUX_MI), dtype=torch.float64, device=ADEV), torch.zeros(6, dtype=torch.float64, device=ADEV), 0.0
    u.mb_s = torch.zeros(4, 4, dtype=torch.float64, device=ADEV)
    u.AUX_BL = u.b_bel[:T]
