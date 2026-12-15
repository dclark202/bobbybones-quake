"""An update's preparation (prep_update): R unpacked into u, the next rollout launched (overlap), the proximal pass at the
played weights (its log-probabilities and values: the importance weights), the advantages (GAE, the long value's share, the item
picker's own), the aux and brain-readout labels. seq_pass is the one sequence forward pass of the learning (the proximal pass and every
PPO minibatch).

Reads ctx and R; writes u (and ctx's way store and learning rates; the input statistics are the save's, frozen)."""
import time
from types import SimpleNamespace

import torch

from teacher import ahead as ahead_
from teacher import fightnet as fightnet_
from teacher import head2 as head2_
from teacher import side30f as side30f_
from teacher import torch_policy as TP
from teacher import track as track_
from teacher import track_z as trz_
from teacher.train import aux_labels30 as AL_
from teacher.train import credit30g as CR30_
from teacher.train import learn30g as L30G_
from teacher.train import ctx30, settings30
from teacher.train import move_aim as MA_
from teacher.train.pre_rollout30 import launch, trz_lesson_w, ah_lesson_w, trk_lesson_w
from teacher.train.setup_layout30 import head_masks


def played_at(ctx, u):
    """Restore rollout's gates/mix/dials onto `pol` so learning evaluates at played values."""
    pol = ctx.pol
    if ctx.BTOK:
        pol.attn.bgate = u.BTG_R if u.B_BTOK is not None else 0.0
    if ctx.RF:
        pol.rfg = u.RFG_R
    pol.turn_mid_g = u.TMG_R


def f30_tables(ctx, u, chunk, xs_):
    """(3.0f, stage S5) the side tables of the seats `chunk` as the rollout's step read them [T, n, ...] on the card: the stored values and
    known bits back to the network's (trow, terow, tsit), and his own facts (town) from his stored inputs xs_ [T, n, inputs] by name, as the
    step's pack made them (side30f.town_table: the same columns, rounded to half precision, known 1)"""
    F3 = u.F30R
    ci_ = ctx30.hchunk(ctx, chunk)
    R_, E_, S_ = F3["nv"]
    rv = ctx30.hsel(ctx, F3["trow"], 1, chunk, ci_).float()
    ev = ctx30.hsel(ctx, F3["terow"], 1, chunk, ci_).float()
    sv = ctx30.hsel(ctx, F3["tsit"], 1, chunk, ci_).float()
    from teacher.train.cf_loss30f import unpack_bits
    kn = unpack_bits(ctx30.hsel(ctx, F3["known"], 1, chunk, ci_), 9 * R_ + 9 * E_ + S_)
    T_, n_ = kn.shape[0], kn.shape[1]
    trow = torch.cat([rv, kn[..., :9 * R_].reshape(T_, n_, 9, R_)], -1)
    terow = torch.cat([ev, kn[..., 9 * R_:9 * R_ + 9 * E_].reshape(T_, n_, 9, E_)], -1)
    tsit = torch.cat([sv, kn[..., 9 * R_ + 9 * E_:]], -1)
    town = None
    if F3["town"]:
        cols = torch.as_tensor(side30f_.town_cols(ctx.INPUT_NAMES_CK, ctx.pol.side.cfg["tables"]["town"]), device=xs_.device)
        v_ = xs_[..., cols].half().float()
        town = torch.cat([v_, torch.ones_like(v_)], -1)
    return trow, terow, tsit, town


def h2pi_(ctx, u, hs_, f3=None):
    lg_ = ctx.pol.pi(hs_)
    if f3 is not None:                                       # (3.0f) the old weapon rows held, the click trigger's base (side30f.pi_scores)
        lg_, f3["cb"] = side30f_.pi_scores(ctx.pol, lg_, hs_)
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


def played_rows(ctx, u, chunk):
    """(3.0e, card 18) for a version-2 part: the weapon row as it was read [T, n, width] (float, on the card), the weapon that played
    [T, n] and the trigger's facts after the turn as read [T, n, len(AFTER)] of the seats `chunk`, as the rollout stored them; (None,
    None, None) for a version-1 part"""
    if u.B_WPN is None:
        return None, None, None
    return ctx30.hsel(ctx, u.B_WROW, 1, chunk).float(), u.B_WPN[:, chunk].long(), ctx30.hsel(ctx, u.B_WAFT, 1, chunk).float()


def seq_pass(ctx, u, chunk, hh, xs_over=None):
    """Run encoder, attention, head2 sequence, GRU, and policy/value heads for one player chunk. (3.0f) For a network whose side part plays:
    the side tables as stored (f30_tables), the side features' add to his memory's input, the held old weapon rows and the chooser on the
    weapon key, the version-3 part's scores (move_aim.learn_scores with the reading layers' input, the click trigger's base and fire_ready
    as played), the every-frame part on his memory before each frame (its lesson); what the signals read left in u.F3X[0]"""
    pol, dev, T = ctx.pol, ctx.dev, ctx.T
    f3 = {} if (getattr(u, "F30R", None) is not None and pol.plays_f30()) else None
    rc = L30G_.chunk_restarts(ctx, u, chunk)                 # (3.0g G3) the copies' starts among these seats: their stored memories
    u.RC_ = [rc]
    xs_ = ctx30.hsel(ctx, u.b_obs, 0, chunk).float().transpose(0, 1).contiguous()
    if xs_over is not None:
        xs_ = xs_over.float()
    if ctx.BEL:
        u.XS_[0] = xs_
    if f3 is not None:
        f3["trow"], f3["terow"], f3["tsit"], f3["town"] = f30_tables(ctx, u, chunk, xs_)
        f3["efp_r"] = ctx30.hsel(ctx, u.F30R["efp"], 1, chunk).float()
        f3["sf"], _ = side30f_.side_inputs(pol, f3["trow"], f3["terow"], f3["tsit"], f3["efp_r"], f3["town"])
    xs_in_ = xs_                                             # (3.0e) his inputs as stored, read by the weapon keys' mask
    xs_ = pol.hx(xs_)
    e_ = pol.enc(xs_)
    if pol.attn is not None:
        btc_ = ctx30.hsel(ctx, u.B_BTOK, 0, chunk).transpose(0, 1).contiguous().reshape(-1, u.B_BTOK.shape[-1]).float() if (u.B_BTOK is not None and u.BTG_R > 0) else None
        e_ = e_ + pol.attn(xs_.reshape(-1, ctx.OBS_DIM), bt=btc_, bg=u.BTG_R).view(T, len(chunk), -1)
    dadd_, gadd_ = pol.uni_parts(ctx30.legs_x_of(ctx, u.b_lx, chunk))
    eg_ = e_ + dadd_
    if ctx.H2:
        ho2_ = head2_.seq(pol.head2, ctx.H2L, ctx30.hsel(ctx, u.B_U2, 1, chunk).float(), 1.0 - u.b_done[:, chunk],
                          u.H2_S0V0[0][chunk], u.H2_S0V0[1][chunk], plan_grad=ctx.a.h2_plan_grad,
                          restart=(rc["h2"] if rc is not None else None))
        if u.HO_[2]:
            with torch.no_grad():
                ho2_["gin_share"] = ho2_["gin"].float().norm(dim=-1).mean() / (eg_.float().norm(dim=-1).mean() + 1e-8)
        eg_ = eg_ + ho2_["gin"]
        ho2_["pull"] = u.B_PULL[:, chunk].float() if u.B_PULL is not None else None
        ho2_["fw"] = None
        ho2_["out"] = None
        ho2_["lev"] = fightnet_.lever_vec(u.B_LEV[:, chunk].float(), ctx.ACTION_DIMS[ctx.I_HEAD], torch) if u.B_LEV is not None else None
        u.HO2_[0] = ho2_
    if f3 is not None:                                       # (3.0f) the side features' add to his memory's input (after every add, as the step)
        eg_ = eg_ + pol.side.mem(f3["sf"])
    hs_a = TP.gru_seq(pol.gru, eg_, hh, u.b_done[:, chunk], lay=TP.gru_layout(u.DN_H[:, ctx30.hchunk(ctx, chunk)], dev),
                      restart=L30G_.gru_restart(rc))
    lg_in_ = h2pi_(ctx, u, hs_a, f3)
    if f3 is not None:                                       # (3.0f, card 3a; 3.0g G3) the weapon key: the old scores + the chooser's
        lg_in_, f3["cs"], f3["held"] = side30f_.weapon_key(pol, lg_in_, hs_a, f3["trow"], f3["terow"], f3["efp_r"], f3["sf"])
    u.UG_[0] = gadd_(hs_a)
    lg_out_ = pol.out_(lg_in_, hs_a, lambda _: u.UG_[0])
    u.WKCH_ = [side30f_.chooser_add(f3["cs"], f3["held"]).float() if f3 is not None else None]   # (3.0g H1) the chooser's add on the
    lg_out_ = TP.wkey_mask(lg_out_, xs_in_, pol.wkey_rule)  # weapon key's scores: the weapon key's credit term moves it alone (credit30g.loss)
    ab_ = pol.absent_of(ctx30.hsel(ctx, u.B_TABS, 1, chunk) if u.B_TABS is not None else None)   # (3.0e, change 19) the targets that led
    lg_out_ = TP.absent_mask(lg_out_, ab_)                   # nowhere on each frame, as the rollout's draw read them: the same mask
    if ctx.H2:
        u.HO2_[0]["absent"] = ab_                            # (the item picker's own term masks its target scores the same: ppo_loss30)
    if ctx.MA_ON:
        ac_ = u.b_act[:, chunk]
        wr_, wp_, wa_ = played_rows(ctx, u, chunk)
        if f3 is None:
            lg_out_ = MA_.learn_scores(pol.move_aim, lg_out_, hs_a, MA_.eleven(u.B_KP[:, chunk]).to(hs_a.dtype),
                                       ac_[..., 3], ac_[..., 4], ctx.TURN_T, ctx.PITCH_T, row=wr_, wpn=wp_, after=wa_)
        else:                                                # (3.0f, cards 3b, 3c) the reading layers, the click trigger, the forced-off fire
            f3["row_full"] = f3["trow"].gather(2, wp_.clamp(0, 8)[..., None, None].expand(-1, -1, 1, f3["trow"].shape[-1])).squeeze(2)
            f3["rd"] = side30f_.reader_input(f3["sf"], f3["row_full"])
            f3["ready"] = u.F30R["ready"][:, chunk]
            f3["p11"] = MA_.eleven(u.B_KP[:, chunk]).to(hs_a.dtype)
            f3["row"], f3["wpn"], f3["after"] = wr_, wp_, wa_
            lg_out_, f3["click"], f3["fmask"] = MA_.learn_scores(pol.move_aim, lg_out_, hs_a, f3["p11"], ac_[..., 3], ac_[..., 4],
                                                                 ctx.TURN_T, ctx.PITCH_T, row=wr_, wpn=wp_, after=wa_, rd=f3["rd"],
                                                                 click_base=f3["cb"], ready=f3["ready"])
    if f3 is not None:                                       # (3.0f, card 3d) the every-frame part on his memory before each frame (its lesson)
        hp_ = L30G_.h_before(hh, hs_a, u.b_done[:, chunk], rc)   # (3.0g G3: a copy's first frame reads its stored memory)
        bt3_ = ctx30.hsel(ctx, u.B_BTOK, 0, chunk).transpose(0, 1).float()
        f3["efp"] = pol.side.efp(hp_, bt3_, f3["trow"], f3["terow"], f3["tsit"])
        f3["hs"] = hs_a
        u.F3X[0] = f3
    v_out_ = ctx.pol.v(hs_a).squeeze(-1)
    v2_out_ = pol.v2(hs_a)
    return lg_out_.float(), v_out_.float(), hs_a.float(), (v2_out_.float() if v2_out_ is not None else None)


def _gae(ctx, u):
    """the advantages (GAE) of the usual pay and of the long value's two horizons; (3.0g G3) on a copy's last frame whose game did not end
    there (u.G30_CUT) the trace stops and the next frame's value is the critic that sees the truth's (u.G30_BOOT, u.G30_BOOT2)"""
    a, dev, T, N, gamma, lam = ctx.a, ctx.dev, ctx.T, ctx.N, ctx.gamma, ctx.lam
    cut = getattr(u, "G30_CUT", None)
    adv = torch.zeros(T, N, device=dev)
    last = torch.zeros(N, device=dev)
    for t in reversed(range(T)):
        nonterm = 1.0 - u.b_done[t]
        nv = u.b_val[t + 1]
        tr = nonterm
        if cut is not None:
            nv = torch.where(cut[t] > 0.5, u.G30_BOOT[t], nv)
            tr = nonterm * (1.0 - cut[t])
        dl = u.b_rew[t] + gamma * nv * nonterm - u.b_val[t]
        last = dl + gamma * lam * tr * last
        adv[t] = last
    ret = adv + u.b_val[:T]
    long_c = 1.0
    adv2 = torch.zeros(T, N, 2, device=dev)
    last2 = torch.zeros(N, 2, device=dev)
    g2 = torch.tensor([gamma, a.long_gamma], device=dev)
    for t in reversed(range(T)):
        nt2 = (1.0 - u.b_done[t])[:, None]
        nv2 = u.b_val2[t + 1]
        tr2 = nt2
        if cut is not None:
            nv2 = torch.where(cut[t][:, None] > 0.5, u.G30_BOOT2[t], nv2)
            tr2 = nt2 * (1.0 - cut[t])[:, None]
        dl2 = u.b_rl[t][:, None] + g2 * nv2 * nt2 - u.b_val2[t]
        last2 = dl2 + g2 * lam * tr2 * last2
        adv2[t] = last2
    ret2 = adv2 + u.b_val2[:T]
    long_gap = float((adv2[..., 1] - adv2[..., 0]).abs().mean() / (adv.abs().mean() + 1e-8))
    if a.long_cap > 0 and long_c * long_gap > a.long_cap:
        long_c = a.long_cap / long_gap
    adv = adv + long_c * (adv2[..., 1] - adv2[..., 0])
    return adv, ret, ret2, long_c, long_gap


def f30_masks(u, chunk, hm):
    """(3.0f, card 3c) the fire output left out on a click weapon's frames forced off (the stored fire_mask), on the head masks hm; (3.0g
    G3) each given or concerned output left out on its frames (teacher/train/learn30g.py head_mask); (3.0g H1) the target output left out
    of a copy slot's frames (it learns on real matches only: learn30g.real_frames)"""
    if getattr(u, "B_GMARK_D", None) is not None:
        hm = L30G_.head_mask(hm, u.B_GMARK_D.index_select(1, chunk), u.B_GOUT_D.index_select(1, chunk), len(hm))
    if getattr(u, "G30_REAL", None) is not None:
        hm = list(hm)
        rl_ = u.G30_REAL.index_select(1, chunk)
        hm[TP.I_HEAD] = rl_ if hm[TP.I_HEAD] is None else hm[TP.I_HEAD] * rl_.to(hm[TP.I_HEAD].dtype)
    if getattr(u, "F30R", None) is None:
        return hm
    fm_ = u.F30R["mask"][:, chunk].float()
    hm = list(hm)
    hm[5] = fm_ if hm[5] is None else hm[5] * fm_
    return hm


def _logp_err(ctx, u, lgp_, ch_d_, wpm_):
    """(3.0e, card 18) the learner's log-probability of every frame's whole action (each output under its mask, and the legs'), worked
    out from what the rollout stored with the weights it played (lgp_: seq_pass's scores of the seats ch_d_ under the played state),
    against the one the rollout stored (b_logp) -> dict(max_err, mean_err, frames) over his learning frames (wpm_). The played and the
    recomputed scores are one computation (draw30.frame and move_aim.learn_scores: the keys, the weapon and its row as played)"""
    with torch.no_grad():
        hm_ = f30_masks(u, ch_d_, head_masks(ctx, u.b_dec[:, ch_d_], u.b_live[:, ch_d_], u.b_lo[:, ch_d_], u.b_act[:, ch_d_]))
        lp_ = 0
        for j, dd in enumerate(TP.dists(lgp_)):
            lp_ = lp_ + dd.log_prob(u.b_act[:, ch_d_, j]) * (1.0 if hm_[j] is None else hm_[j])
        lgl_ = TP.legs_fwd(ctx.pol, ctx30.legs_x_of(ctx, u.b_lx, ch_d_))
        lp_ = lp_ + TP.legs_lp(lgl_, u.b_lr[:, ch_d_], u.b_dec[:, ch_d_], u.b_lo[:, ch_d_])[0]
        e_ = (lp_.float() - u.b_logp[:, ch_d_].float()).abs() * wpm_
        n_ = float(wpm_.sum())
        return dict(max_err=float("{:.3g}".format(float(e_.max()))), mean_err=float("{:.3g}".format(float(e_.sum()) / max(n_, 1.0))),
                    frames=int(n_))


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
    for k_ in ("b_obs", "b_rl", "b_val2", "b_act", "b_logp", "b_val", "b_rew", "b_done", "b_w", "b_live",
               "b_dec", "b_lo", "b_lx", "b_lr", "b_llp", "b_lab", "b_iteach", "b_aux",
               "b_ht", "b_bel", "h0", "agg", "agg_map", "lk", "t_roll"):
        setattr(u, k_, R[k_])
    with torch.no_grad():
        ir_m_ = (u.b_iteach >= 0) & (u.b_live > 0) & (u.b_w > 0)
        u.IR_AGREE = [float(((u.b_act[..., ctx.I_HEAD] == u.b_iteach) & ir_m_).sum()), float(ir_m_.sum())]
    u.b_rj = R["b_rj"]
    u.CTL_B, u.WV_B, u.BS0 = R.pop("ctl_b", None), R.pop("wv", None), R.get("bs0")
    u.B_U2, u.B_VH, u.B_LPI, u.H2_S0V0 = R["b_u2"], R["b_vh"], R["b_lpi"], R["h2s0"]
    u.TMG_R = float(R["tmg"]) if R.get("tmg") is not None else float(ctx.TURN_MID_G[0])
    u.D30_R = (R["d30"].clone(), tuple(R["dice_ms"]), float(R["h2_cpay"]))
    ctx.DICE_IN_FORCE[0] = float(R["dice_ms"][0])
    if ctx.HELD:
        ctx.HELD_ST[0] = R.get("held")
    if ctx.PLAN is not None:
        ctx.PLAN_ST[0] = R.get("plan")
    u.B_KP = R.get("b_kp")
    u.B_WPN, u.B_WROW, u.B_WAFT = R.get("b_wpn"), R.get("b_wrow"), R.get("b_waft")   # (3.0e, card 18) the weapon that played, its row
    u.F30R = R.get("f30")                                    # (3.0f, stage S5) the side tables, labels and trigger facts as played
    u.F3X = [None]
    u.B_TABS = R.get("b_tabs")                               # (3.0e, change 19) the targets that led nowhere, each frame (host, bool)
    #                                                                                     and the trigger's facts after the turn (version 2)
    u.MA_ACC = torch.zeros(10, dtype=torch.float64, device=dev)
    u.B_PULL, u.PULL_R = R.get("b_pull"), R.get("pull")
    u.PULL_WORST, u.PULL_ERR = [None, None], [None, None]
    u.LOGP_ERR = None
    u.FGR = R.get("fg")
    u.B_LEV = u.FGR["b_lev"] if (u.FGR is not None and u.FGR.get("lever")) else None
    u.B_BTOK, u.BTG_R, u.RFG_R = R.get("b_btok"), float(R.get("btg") or 0.0), float(R.get("rfg") or 0.0)
    played_at(ctx, u)
    for m_, f_, t_, p_ in R["trips"]:
        l_ = ctx.WAY_STORE.setdefault(m_, {}).setdefault((f_, t_), [])
        l_.append(p_)
        del l_[:-ctx.WAY_KEEP]
    u.G30 = R.get("g30")                                     # (3.0g G2) the copies' records and counts (teacher/train/copies30g.py)
    _g30_unpack(ctx, u, R)                                   # (3.0g G3) the copies' marks, the memories at their starts, the credited moments
    u.mins, u.LIVE_REC, u.close_p = RM["mins"], RM["live_rec"], RM["close_p"]
    u.R_VA, u.R_SN, u.R_NS = RM["vs_anchor"], RM["has_snaps"], RM["n_snaps"]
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
    u.UG_, u.XS_ = [None], [None]
    _px_merges = max(1, u.n_mb // max(1, a.overlap_prox_merge))
    with torch.no_grad():
        LP_PX = torch.zeros(T, N, device=dev)
        LPI_PX = torch.zeros(T, N, device=dev) if ctx.H2 else None
        V_PX = torch.zeros(T, N, device=dev)
        V2_PX = torch.zeros(T, N, 2, device=dev)
        old_h = torch.zeros(T, N, len(ctx.ACTION_DIMS), device=dev) if (a.kl_heads and (update % a.kl_heads == 0 or update <= 20)) else None
        LPJ_PX = torch.zeros(T, N, 7, device=dev) if u.F30R is not None else None   # (3.0f: the body keys, turn, pitch, fire, weapon key at the played weights)
        t_px = time.time()
        for chunk, ch_h in zip(torch.arange(N, device=dev).chunk(_px_merges), torch.arange(N).chunk(_px_merges)):
            ctx.CHK_[:] = [ch_h, chunk]
            lg_, v_, _, v2_ = seq_pass(ctx, u, chunk, u.h0[chunk])
            CR30_.capture_prox(ctx, u, chunk, lg_)           # (3.0g G3) the credited options' chances at the played weights (the gate)
            _g30_weapon_readouts(ctx, u, chunk)
            hm_ = f30_masks(u, chunk, head_masks(ctx, u.b_dec[:, chunk], u.b_live[:, chunk], u.b_lo[:, chunk], u.b_act[:, chunk]))
            lp_ = 0
            for j, dd in enumerate(TP.dists(lg_)):
                l_ = dd.log_prob(u.b_act[:, chunk, j])
                if LPJ_PX is not None and j <= 6:
                    LPJ_PX[:, chunk, j] = l_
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
        u.LPJ_PX = LPJ_PX
        u.ISW = r_.clamp(max=a.overlap_is_cap)
        u.ISW2 = (LPI_PX - u.B_LPI).clamp(max=30.0).exp().clamp(max=a.overlap_is_cap) if LPI_PX is not None else None
        u.OV_ = torch.stack([w_.sum(), (d_ * w_).sum(), (((r_ - 1.0).abs() > ctx.clip).float() * w_).sum(),
                             ((r_ - 1.0).abs() * w_).sum(), ((V_PX - u.b_val[:T]).abs() * w_).sum(),
                             (r_.clamp(max=1e3) * w_).sum()]).double().cpu()
        u.IS_ = [float((u.ISW * w_).sum() / w_.sum().clamp(min=1.0)), float((r_ * (w_ > 0)).max()),
                 float(((r_ > a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0)),
                 float(((r_ < 1.0 / a.overlap_is_cap).float() * w_).sum() / w_.sum().clamp(min=1.0)), time.time() - t_px]
        u.b_val[:T], u.b_val2[:T] = V_PX, V2_PX
    _g30_boot(ctx, u)                                        # (3.0g G3) the copies' cuts valued by the critic that sees the truth
    u.adv, u.ret, u.ret2, u.long_c, u.long_gap = _gae(ctx, u)
    _g30_after_gae(ctx, u)                                   # (3.0g G3) the options' values; the critic's lesson; the worth lesson's rows
    with torch.no_grad():
        lw_, NF_ = u.b_w > 0, {}
        for nm_x, x_ in (("logp", u.b_logp), ("logp_prox", u.LP_PX), ("adv", u.adv), ("ret", u.ret), ("rew", u.b_rew), ("val", u.b_val[:T])):
            bad_x = ~torch.isfinite(x_) & lw_
            if bool(bad_x.any()):
                NF_[nm_x] = int(bad_x.sum())
        if NF_:
            print("MAJOR PROBLEM: non-finite numbers in the learning's inputs (frames): {}".format(NF_), flush=True)
    u.B_HR = R.get("b_hr") if R.get("b_hr") is not None else u.b_rew
    u.H2_PAYS = [float(u.B_HR.abs().mean()), float(u.b_rew.abs().mean())]
    u.ADV_H, u.RET_H = head2_.gae(u.B_HR, u.B_VH, L30G_.done_or_cut(u.b_done, u.G30_CUT), float(ctx.H2L["gamma"]), a.head2_lam)
    #                                                          (3.0g H1: a copy's cut ends the item picker's trace as a round's end does)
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
                        if k_ == 1:                          # (3.0e, card 18) every output's log-probability as the rollout stored it
                            u.LOGP_ERR = _logp_err(ctx, u, lgp_, ch_d_, wpm_)
                            if R.get("b_gst") is not None:   # (3.0g G2) the same on his copy frames of these seats (not learnt in G2: the
                                gcm_ = ((R["b_gst"][:, ch_h_] == 1).to(dev) & (ctx.learn[ch_d_] > 0)[None, :]).float()   # learner starts
                                u.G30_LPX = _logp_err(ctx, u, lgp_, ch_d_, gcm_)   # their memory from zero at a copy's start)
                        try:
                            u.PULL_WORST[k_] = _proof_worst(ctx, u, ltp_, R, ch_d_, wpm_)
                        except Exception as e_pw:  # noqa: BLE001
                            u.PULL_WORST[k_] = dict(error=repr(e_pw)[:300])
                finally:
                    pol.load_state_dict(now_sd_)
                    played_at(ctx, u)
    _prepare_aux_and_track(ctx, u)
    u.ll_acc, u.ll_first = torch.zeros(8, dtype=torch.float64, device=ctx.ADEV), [True]
    u.ug_first = [None]
    u.wy_acc = torch.zeros(8, dtype=torch.float64, device=dev)
    u.kl_sum, u.cf_sum, u.kl_n, u.OVK_ = 0.0, 0.0, 0, [0.0]
    u.loss_acc = torch.zeros(4, dtype=torch.float64, device=dev)   # (the last epoch's PPO term, value loss, entropy, minibatches)
    u.klh = torch.zeros(len(ctx.ACTION_DIMS), dtype=torch.float64, device=dev)
    return u


def _g30_weapon_readouts(ctx, u, chunk):
    """(3.0g G3, readouts at the played weights) the share of his learnt frames he keeps the weapon in hand from the frame before (the weapon
    that played: B_WPN), and the chooser's scores' spread (its largest less its smallest score among the three main weapons), summed into
    u.G30_WR [kept, frames, spread sum, frames]"""
    f3 = u.F3X[0]
    if f3 is None or u.B_WPN is None or getattr(u, "G30", None) is None:
        return
    with torch.no_grad():
        if getattr(u, "G30_WR", None) is None:
            u.G30_WR = torch.zeros(4, dtype=torch.float64)
        w_ = (u.b_w[:, chunk] > 0)
        wp_ = u.B_WPN[:, chunk].long()
        pair = w_[1:] & w_[:-1] & (u.b_done[:-1, chunk] < 0.5)
        u.G30_WR[0] += float(((wp_[1:] == wp_[:-1]) & pair).sum())
        u.G30_WR[1] += float(pair.sum())
        cs = f3["cs"][..., list(CR30_.MAIN_W)]
        u.G30_WR[2] += float(((cs.max(-1).values - cs.min(-1).values) * w_).sum())
        u.G30_WR[3] += float(w_.sum())


def _g30_unpack(ctx, u, R):
    """(3.0g G3) what the learner reads of the copies: the frames' marks on the card (the given or concerned outputs left out: f30_masks),
    the memories at the copies' starts (learn30g.restarts: seq_pass restarts there), his value outputs' lesson left out on a copy's given
    frame (VMASK), the truth the critic reads, the credited moments (credit30g.records)"""
    u.B_GMARK_D = u.B_GOUT_D = u.G30_RS = u.VMASK = u.CR = u.G30_CUT = u.G30_WR = u.G30_REAL = None
    u.b_truth = R.get("b_truth")
    if R.get("b_gmark") is None:
        return
    dev = ctx.dev
    u.B_GMARK_D, u.B_GOUT_D = R["b_gmark"].to(dev), R["b_gout"].to(dev)
    u.b_logp = L30G_.played_logp(u.b_logp, R["b_glp"], u.B_GMARK_D, u.B_GOUT_D)   # (the given output left out of the played joint too)
    u.G30_CUT = L30G_.cut_frames(u.B_GMARK_D, R["b_dgame"]).to(dev)   # (a copy's cut: GAE, the item picker's trace, the look-ahead labels)
    u.G30_REAL = L30G_.real_frames(R["b_gst"].to(dev))       # (3.0g H1: the target output learns on real matches' frames only)
    if R.get("b_lpi") is None:
        raise ValueError("copies need the target output's played log-chance (b_lpi) to leave it out of a copy slot's frames")
    mi_ = head_masks(ctx, u.b_dec, u.b_live, u.b_lo, u.b_act)[ctx.I_HEAD]
    u.b_logp = L30G_.target_logp_out(u.b_logp, R["b_lpi"], mi_, u.G30_REAL)
    u.VMASK = L30G_.value_mask(u.B_GMARK_D, u.B_GOUT_D)
    u.G30_RS = L30G_.restarts(R)
    u.CR = CR30_.records(u)


def _g30_boot(ctx, u):
    """(3.0g G3; H1) the values at the next frame of each copy's cut (u.G30_CUT, made by _g30_unpack): G30_BOOT [T, N] (the short) and
    G30_BOOT2 [T, N, 2] (the long value's two), read by _gae. The critic that sees the truth's once it has passed its mark (critic30g:
    g30_critic_mark of the short return explained on the held-out matches); before that his own value outputs' at that frame (b_val, b_val2:
    the proximal pass's), so the critic never values a copy before it has learnt (on the first update it learns first: _g30_after_gae)"""
    C = getattr(ctx, "CRITIC", None)
    if u.G30_CUT is None or C is None:
        return
    dev = ctx.dev
    cut = u.G30_CUT
    u.G30_BOOT = torch.zeros_like(u.b_rew)
    u.G30_BOOT2 = torch.zeros(u.b_rew.shape + (2,), device=dev)
    t_, s_ = torch.nonzero(cut > 0.5, as_tuple=True)
    u.G30_BOOT_BY = "critic" if C.passed() else "his value"
    if len(t_):
        if C.passed():
            V = C.values(u.b_aux, u.b_truth, (t_ + 1).cpu(), s_.cpu()).to(dev)
            u.G30_BOOT[t_, s_] = V[:, 0]
            u.G30_BOOT2[t_, s_] = V[:, 1:]
        else:
            u.G30_BOOT[t_, s_] = u.b_val[t_ + 1, s_]
            u.G30_BOOT2[t_, s_] = u.b_val2[t_ + 1, s_]


def _g30_after_gae(ctx, u):
    """(3.0g G3; H1) the critic's lesson on this update's returns (critic30g: every learnt frame but a copy's given frame, the held-out
    matches left out), then its mark (passed once its short return's share explained on the held-out matches after the lesson reaches
    g30_critic_mark; kept for the run), then the credited options' values (credit30g.q_values, by the critic as it is after the lesson) and
    the worth lesson's rows (credit30g.worth_targets). Until the mark is passed the credit terms and the worth lesson are not taught
    (u.CR_ON False: credit30g.loss and efp_lesson give nothing)"""
    C = getattr(ctx, "CRITIC", None)
    u.CRITIC_R = None
    u.CR_WT = None
    u.CR_ON = False
    if C is None:
        return
    w_ = (u.b_w > 0).float() * (u.VMASK if u.VMASK is not None else 1.0)
    t0_ = time.time()
    u.CRITIC_R = C.learn(u.b_aux, u.b_truth, u.ret, u.ret2, w_)
    C.mark(u.CRITIC_R, ctx.RU0 + u.update, float(ctx.a.g30_critic_mark))
    u.CRITIC_R["secs"] = round(time.time() - t0_, 2)
    u.CRITIC_R["mark"] = dict(level=float(ctx.a.g30_critic_mark), passed_at=C.passed_at, boot=getattr(u, "G30_BOOT_BY", None))
    C.save(ctx.out)
    CR30_.q_values(ctx, u)
    u.CR_ON = C.passed()
    if u.CR_ON:
        u.CR_WT = CR30_.worth_targets(u.CR)
    T_ = getattr(ctx, "TRIP_W", None)                         # (3.0g H3) the gift copies' measure of the main weapons' worth: fed only once
    if T_ is not None:                                       # the critic has passed its mark; sent to the workers at the next rollout
        T_.feed(CR30_.gift_gains(u.CR) if u.CR_ON else None)
        T_.save(ctx.out)
        u.TRIP_R = dict(measure=[None if x != x else round(x, 5) for x in T_.measure()], **T_.last, fed=bool(u.CR_ON))


def _prepare_aux_and_track(ctx, u):
    dev, ADEV, T, N, BK = ctx.dev, ctx.ADEV, ctx.T, ctx.N, ctx.BK
    dc_ = L30G_.done_or_cut(u.b_done, getattr(u, "G30_CUT", None)).cpu()   # (3.0g H1: a copy's cut ends the look-ahead labels as a round's end)
    u.trk_w = trk_lesson_w(ctx, u.mins) if ctx.TRK_ON else 0.0
    u.trz_w = trz_lesson_w(ctx, u.mins) if (ctx.TRZ_ON and u.trk_w > 0) else 0.0
    u.ah_w = ah_lesson_w(ctx, u.mins) if (ctx.AH_ON and u.trk_w > 0) else 0.0
    if u.trz_w > 0:
        u.TRZ_Y = u.b_aux[:T][..., ctx.TRZ_TC][torch.arange(BK - 1, T, BK)].contiguous()
        u.tz_acc = torch.zeros(len(trz_.PARTS) + 1, dtype=torch.float64, device=ADEV)
    if u.ah_w > 0:
        AHC_ = tuple(ctx.AH_L["cols"])
        AH_C = [ctx.TRK_IX[c_] for c_ in AHC_]
        ys_ = [ahead_.labels(u.b_aux[:, c0_:c0_ + 2048][..., AH_C].float(), dc_[:, c0_:c0_ + 2048],
                             AHC_, BK, ctx.AH_L["n_target"], race=bool(ctx.AH_L.get("race"))) for c0_ in range(0, N, 2048)]
        u.AH_Y = [torch.cat([y_[i_] for y_ in ys_], 1) for i_ in range(len(ys_[0]))]
        u.NPA_ = len(ahead_.PARTS)
        u.AH30_Y = None
        if ctx.AH_L.get("x30f"):                             # (3.0f S4b) the new readouts' truth at the brain's ticks (ahead.labels30f)
            C30_ = [ctx.TRK_IX[c_] for c_ in ahead_.X30F_COLS]
            ys30_ = [ahead_.labels30f(u.b_aux[:, c0_:c0_ + 2048][..., C30_].float(), dc_[:, c0_:c0_ + 2048],
                                      ahead_.X30F_COLS, BK) for c0_ in range(0, N, 2048)]
            u.AH30_Y = [torch.cat([y_[i_] for y_ in ys30_], 1) for i_ in range(len(ys30_[0]))]
            u.ah30_acc = torch.zeros(4, dtype=torch.float64, device=ADEV)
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
    AX2_ = AL_.aux2_labels(u.b_aux, dc_, u.b_bel, ctx.AUX_IX, ctx.AUX_FR, ctx.AUX_NW if ctx.AUX_NEAR else 0, ctx.AUX_NEAR,
                           ctx.AUX_FRESH, True, ctx.AUX_TW, ctx.AUX_TAILD, ctx.AUX_LIFE)
    u.AUX_Y, u.AUX_M, u.AUX_C = AX2_["Y"], AX2_["M"], AX2_["C"]
    if ctx.AUX_NEAR:
        u.AUX_N, u.AUX_NM = AX2_["N"], AX2_["NM"]
        u.nx_s, u.nx_n = torch.zeros(6, dtype=torch.float64, device=ADEV), torch.zeros(4, dtype=torch.float64, device=ADEV)
        u.nx_h = [torch.zeros(ctx.AUX_NN["target"], dtype=torch.float64, device=ADEV) for _ in range(4)]
    u.AUX_TWN = AX2_["tw"]
    u.AUX_TH, u.AUX_TWG = (ctx.AUX_TAILD["h"], ctx.AUX_TAILD["w"]) if u.AUX_TWN else (None, None)
    ctx.AUX_LIFE, ctx.AX2_ST, ctx.AUX_TAILD = AX2_["life"], AX2_["stats"], AX2_["tail"]
    if ctx.AUX_TAILD is not None:
        ctx.AUX_TAILD.update(h=u.b_ht, w=u.b_w[T - ctx.AUX_TW:].cpu())
    u.aux_secs = time.time() - t_aux
    u.ax_s, u.ax_n, u.ax_w = torch.zeros(len(ctx.AUX_MI), dtype=torch.float64, device=ADEV), torch.zeros(6, dtype=torch.float64, device=ADEV), 0.0
    u.mb_s = torch.zeros(4, 4, dtype=torch.float64, device=ADEV)
    u.AUX_BL = u.b_bel[:T]
