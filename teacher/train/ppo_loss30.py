"""The minibatch's other terms (ppo_epoch30 adds them): the aux foretelling lesson (aux_loss), the brain's readout
lessons with their isolation proofs (belief_track_loss), the item picker's PPO and value terms, the readouts of the movement labels and
of the rocket jump's labels, and the movement-and-aim part's size cost (head2_and_teachers_loss). Reads ctx and u; writes u."""
import numpy as np
import torch
import torch.nn as nn

from teacher import ahead as ahead_
from teacher import belief as belief_
from teacher import head2 as head2_
from teacher import side30f as side30f_
from teacher import torch_policy as TP
from teacher import track as track_
from teacher import track_z as trz_
from teacher.train import aux_labels30 as AL_
from teacher.train import ctx30
from teacher.train import move_aim as MA_
from teacher.train import ppo_prep30 as PP_
from teacher.train.ppo_prep30 import aux_o


def aux_loss(ctx, u, chunk, hs_all, wgt, epoch):
    """Compute aux foretelling losses and epoch-0 telemetry."""
    a, dev = ctx.a, ctx.dev
    ci_ = ctx30.hchunk(ctx, chunk)
    ay_ = ctx30.hsel(ctx, u.AUX_Y, 1, chunk, ci_).float()
    am_ = ctx30.hsel(ctx, u.AUX_M, 1, chunk, ci_)
    ac_ = ctx30.hsel(ctx, u.AUX_C, 1, chunk, ci_).long()
    hx_ = a.aux_trunk * hs_all + (1.0 - a.aux_trunk) * hs_all.detach()
    wa_ = wgt
    if u.AUX_TWN:
        hx_ = torch.cat([ctx30.hsel(ctx, u.AUX_TH, 1, chunk, ci_).float(), hx_])
        wa_ = torch.cat([ctx30.hsel(ctx, u.AUX_TWG, 1, chunk, ci_), wgt])
    wm_ = am_.float() * wa_[..., None]
    wn_ = wm_.sum((0, 1)).clamp(min=1.0)
    o_fi = aux_o(ctx, "fight", hx_)
    e_pl = aux_o(ctx, "place", hx_) - ay_[..., 0:3]
    e_ap = aux_o(ctx, "appear", hx_) - ay_[..., 3:5]
    e_sd = e_ap[..., 0] - 4.0 * torch.round(e_ap[..., 0] / 4.0)
    ce_ = nn.functional.cross_entropy(o_fi[..., :3].reshape(-1, 3), ac_.reshape(-1), reduction="none").view(ac_.shape)
    e_dm = o_fi[..., 3] - ay_[..., 5]
    e_it = aux_o(ctx, "items", hx_) - ay_[..., 6:8]
    al_ = dict(
        place=(e_pl.pow(2).sum(-1) * wm_[..., 0]).sum() / wn_[0],
        appear=((e_sd.pow(2) + e_ap[..., 1].pow(2)) * wm_[..., 1]).sum() / wn_[1],
        fight=(ce_ * wm_[..., 2]).sum() / wn_[2] + (e_dm.pow(2) * wm_[..., 3]).sum() / wn_[3],
        items=(e_it[..., 0].pow(2) * wm_[..., 4]).sum() / wn_[4] + (e_it[..., 1].pow(2) * wm_[..., 5]).sum() / wn_[5],
    )
    if ctx.AUX_NEAR:
        an_ = ctx30.hsel(ctx, u.AUX_N, 1, chunk, ci_).long().clamp(max=ctx.AUX_NN["target"] - 1)
        wr_ = ctx30.hsel(ctx, u.AUX_NM, 1, chunk, ci_).float() * wa_[..., None]
        wrn_ = wr_.sum((0, 1)).clamp(min=1.0)
        og_ = aux_o(ctx, "near", hx_)
        on_ = og_.view(og_.shape[0], og_.shape[1], 2, ctx.AUX_NN["target"])
        cn_ = nn.functional.cross_entropy(on_.reshape(-1, ctx.AUX_NN["target"]), an_.reshape(-1), reduction="none").view(an_.shape)
        al_["near"] = (cn_[..., 0] * wr_[..., 0]).sum() / wrn_[0] + (cn_[..., 1] * wr_[..., 1]).sum() / wrn_[1]
    if epoch == 0:
        with torch.no_grad():
            mv_ = torch.stack([
                e_pl.pow(2).sum(-1), e_pl.norm(dim=-1) * 1500.0, ay_[..., 0:3].norm(dim=-1) * 1500.0,
                e_sd.pow(2) + e_ap[..., 1].pow(2), e_sd.abs() * 90.0, e_ap[..., 1].abs() * 90.0,
                ay_[..., 3].abs() * 90.0, ay_[..., 4].abs() * 90.0,
                ce_, (o_fi[..., :3].argmax(-1) == ac_).float(), (ac_ == 0).float(), (ac_ == 1).float(), (ac_ == 2).float(),
                e_dm.pow(2), e_dm.abs() * 100.0, ay_[..., 5].abs() * 100.0,
                e_it[..., 0].pow(2), e_it[..., 0].abs() * 40.0, ay_[..., 6].abs() * 40.0,
                e_it[..., 1].pow(2), e_it[..., 1].abs() * 40.0, ay_[..., 7].abs() * 40.0,
            ], -1)
            u.ax_s += ctx30.HC_((mv_ * wm_[..., ctx.AUX_MI]).sum((0, 1)).double())
            u.ax_n += ctx30.HC_(wm_.sum((0, 1)).double())
            u.ax_w += ctx30.FV_(wgt.sum())
            bl_ = ctx30.hsel(ctx, u.AUX_BL, 1, chunk, ci_)
            wp_ = wm_[u.AUX_TWN:, :, 0]
            tr_ = ay_[u.AUX_TWN:, :, 0:3] * 1500.0
            hd_ = e_pl[u.AUX_TWN:].norm(dim=-1) * 1500.0
            ok_ = bl_[..., 0] > 0.5
            be_ = torch.where(ok_, (bl_[..., 1:4] * 1500.0 - tr_).norm(dim=-1), tr_.norm(dim=-1))
            bd_ = torch.full(ok_.shape, 3, dtype=torch.long, device=dev)
            bd_.masked_fill_(bl_[..., 4] < 0.99999, 2)
            bd_.masked_fill_(bl_[..., 4] * AL_.AUX_BEL_AGE < 2.0, 1)
            bd_.masked_fill_(~ok_, 0)
            for b_ in range(4):
                w_ = wp_ * (bd_ == b_).float()
                u.mb_s[b_] += ctx30.HC_(torch.stack([w_.sum(), (hd_ * w_).sum(), (be_ * w_).sum(), ((hd_ < be_).float() * w_).sum()]).double())
            if ctx.AUX_NEAR:
                rn_ = (on_.argmax(-1) == an_).float()
                for j_ in range(4):
                    u.nx_s[2 + j_] += ctx30.FV_((rn_[..., j_ % 2] * wr_[..., j_]).sum())
                    u.nx_h[j_] += ctx30.BC_(an_[..., j_ % 2].reshape(-1), wr_[..., j_].reshape(-1).double(), ctx.AUX_NN["target"])
                u.nx_s[0] += ctx30.FV_((cn_[..., 0] * wr_[..., 0]).sum())
                u.nx_s[1] += ctx30.FV_((cn_[..., 1] * wr_[..., 1]).sum())
                u.nx_n += ctx30.HC_(wr_.sum((0, 1)).double())
    return u.aux_w * sum(al_[k_] for k_ in ctx.AUX_HEADS)


def belief_track_loss(ctx, u, chunk, wgt, loss, epoch):
    """Run belief isolation proof and track/ahead/trz losses on this chunk."""
    pol, dev = ctx.pol, ctx.dev
    if ctx.BTOK and u.BTOK_ISO is None and ctx.BEL and torch.is_tensor(loss) and loss.requires_grad:
        bp_ = [(n_, p_) for n_, p_ in pol.named_parameters() if n_.startswith(ctx.BRAIN_PFX) and p_.requires_grad]
        gb_ = torch.autograd.grad(loss, [p_ for _, p_ in bp_], allow_unused=True, retain_graph=True) if bp_ else ()
        br_ = [n_ for (n_, _), g_ in zip(bp_, gb_) if g_ is not None and float(g_.abs().sum()) != 0.0]
        u.BTOK_ISO = dict(brain_params=len(bp_), brain_reached=len(br_), gate=u.BTG_R)
        assert not br_, "the game's losses reached the brain: {}".format(br_[:5])
        ctx.ISO_CACHE["btok"] = u.BTOK_ISO
    if not (u.trk_w > 0 and ctx.BEL):
        return loss
    ci_ = ctx30.hchunk(ctx, chunk)
    ty_ = ctx30.hsel(ctx, u.TRK_Y, 1, chunk, ci_).float()
    tm_ = ctx30.hsel(ctx, u.TRK_M, 1, chunk, ci_).float() * wgt.index_select(0, u.TRK_TFD)
    lay_ = TP.gru_layout(belief_.tick_resets(u.DN_H[:, ci_], ctx.BK)[1], dev)
    sh_ = (ctx30.hsel(ctx, u.F30R["shot"], 1, chunk, ci_).float() if (belief_.has_shots(pol.belief) and u.F30R is not None) else None)
    bs_ = belief_.seq(pol.belief, u.XS_[0], u.b_done[:, chunk], u.BS0[chunk], ctx.BK,
                      gru_fn=(lambda c_, e_, h_, d_: TP.gru_seq(c_, e_, h_, d_, lay=lay_)), shots=sh_).float()
    tl_, tp_ = track_.loss(pol.track(bs_), ty_, ctx.TRK_PARTS, tm_)
    if u.ah_w > 0:
        ay_ = tuple(ctx30.hsel(ctx, y_, 1, chunk, ci_) for y_ in u.AH_Y)
        am_ = wgt.index_select(0, u.TRK_TFD)
        ao_ = pol.ahead(bs_)
        al_, ap_, an_ = ahead_.loss(ao_, ctx.AH_L, ay_, ctx.AH_PARTS, am_)
        tl_ = tl_ + (u.ah_w / u.trk_w) * al_
        if getattr(u, "AH30_Y", None) is not None:          # (3.0f S4b) the new readouts' lesson: the place in half a second, where he next appears
            y30_ = tuple(ctx30.hsel(ctx, y_, 1, chunk, ci_) for y_ in u.AH30_Y)
            l30_, p30_, n30_ = ahead_.loss30f(pol.ahead.x30f_out(bs_), ctx.AH_L, y30_, ctx.AH_L["x30f"]["weights"], am_)
            tl_ = tl_ + (u.ah_w / u.trk_w) * l30_
            if epoch == 0:
                with torch.no_grad():
                    u.ah30_acc += ctx30.HC_(torch.cat([p30_ * n30_.clamp(min=1.0), n30_]).double())
        if epoch == 0:
            with torch.no_grad():
                u.ah_acc += ctx30.HC_(torch.cat([ap_ * an_.clamp(min=1.0), an_, ahead_.errors(ao_, ay_, am_) * an_[0], an_[0:1]]).double())
    if u.trz_w > 0:
        zl_, zp_ = trz_.loss(pol.trackz(bs_), ctx30.hsel(ctx, u.TRZ_Y, 1, chunk, ci_).float(), ctx.TRZ_PARTS, tm_)
        tl_ = tl_ + (u.trz_w / u.trk_w) * zl_
        if epoch == 0:
            with torch.no_grad():
                u.tz_acc += ctx30.HC_(torch.cat([zp_ * tm_.sum(), tm_.sum()[None]]).double())
    if u.BEL_ISO is None:
        nm_ = [n_ for n_, p_ in pol.named_parameters() if p_.requires_grad]
        gr_ = torch.autograd.grad(u.trk_w * tl_, [p_ for _, p_ in pol.named_parameters() if p_.requires_grad],
                                  allow_unused=True, retain_graph=True)
        pr_ = [n_ for n_, g_ in zip(nm_, gr_) if not n_.startswith(ctx.BRAIN_PFX) and g_ is not None and float(g_.abs().sum()) != 0.0]
        bn_ = [float(g_.norm()) for n_, g_ in zip(nm_, gr_) if n_.startswith("belief.") and g_ is not None]
        tn_ = [float(g_.norm()) for n_, g_ in zip(nm_, gr_) if n_.startswith(("track.", "trackz.")) and g_ is not None]
        u.BEL_ISO = dict(policy_params=sum(not n_.startswith(ctx.BRAIN_PFX) for n_ in nm_), policy_reached=len(pr_),
                         belief_grad=round(float(np.sqrt(np.sum(np.square(bn_)))), 6) if bn_ else 0.0,
                         track_grad=round(float(np.sqrt(np.sum(np.square(tn_)))), 6) if tn_ else 0.0)
        assert not pr_, "the belief's lesson reached the policy's weights: {}".format(pr_[:5])
        if u.trz_w > 0:
            u.BEL_ISO["trackz_grad"] = round(float(np.sqrt(sum(float(g_.norm()) ** 2 for n_, g_ in zip(nm_, gr_)
                                                                 if n_.startswith("trackz.") and g_ is not None))), 6)
        ctx.ISO_CACHE["bel"] = u.BEL_ISO
    if epoch == 0:
        with torch.no_grad():
            n_ = tm_.sum()
            u.tk_acc += ctx30.HC_(torch.cat([tp_ * n_, n_[None]]).double())
    return loss + u.trk_w * tl_


def f30_size_cost(ctx, u, z, p11, td, pd, mask, row, after):
    """(3.0f, card 3f; PRINCIPLES 6.3) the version-3 part's size costs, his memory read detached (they move the part's weights only):
    move_aim_cost x (the mean square of the keys' add + of the hold trigger's whole fire add, its per-weapon layers with it); the shared aim's add CENTRED (turn and pitch
    each less its own mean: a shift of every bin changes no odds) at f30_aim_cost x the sum of its 96 squares, a frame's mean (in place of
    0.01 x the mean over 96); the click trigger's pull toward where it started: f30_click_pull x the mean square of its two scores less
    their starting values, on his click weapons' frames that can fire; (ex_3.0_3) the weapon chooser's scores, centred over the weapons he can
    pick, at chooser_cost x their mean square over those weapons. The reading layers enter the adds as played (rd)"""
    a, pol = ctx.a, ctx.pol
    f3 = u.F3X[0]
    part = pol.move_aim
    zd, rd = z.detach(), f3["rd"].detach()
    m = mask.to(zd.dtype)
    den = m.sum().clamp(min=1.0)
    ka = part.keys_add(zd, rd)
    aa = part.aim_add(zd, p11.detach(), None if row is None else row.detach(), f3["wpn"], rd)   # (3.0g G3: the whole aim add)
    fa = part.fire_add(zd, p11.detach(), td.detach(), pd.detach(), None if row is None else row.detach(), f3["wpn"],
                       None if after is None else after.detach(), rd)   # (12-16, W-219: the whole hold-fire add, its per-weapon layers
    #                                                                     wrow.fire_w / fire_b with it, as the aim's; the shared layer
    #                                                                     alone left them uncosted: in ex_3.0_1 the add's size in contact
    #                                                                     rose 0.005 to 0.114 while the shared layer stayed 0.015 to 0.011)
    nt = part.dims[3]
    ac = torch.cat([aa[..., :nt] - aa[..., :nt].mean(-1, keepdim=True), aa[..., nt:] - aa[..., nt:].mean(-1, keepdim=True)], -1)
    cost = float(a.move_aim_cost) * (((ka * ka).mean(-1) * m).sum() / den + ((fa * fa).mean(-1) * m).sum() / den)
    cost = cost + float(a.f30_aim_cost) * (((ac * ac).sum(-1)) * m).sum() / den
    us = side30f_.pickable(pol, f3["x_in"])                  # (ex_3.0_3, card section 4: the chooser's, before its bound)
    cc = side30f_.chooser_centred(part.v3.chooser(zd, f3["trow"], f3["terow"], f3["efp_r"], f3["sf"].detach()), us)
    uw = us.to(cc.dtype)
    c2 = (cc * cc * uw).sum(-1) / uw.sum(-1).clamp(min=1.0)
    cost = cost + float(a.chooser_cost) * (c2 * m).sum() / den
    mc = m * (f3["click"].to(m.dtype) if f3.get("click") is not None else 0.0) * f3["fmask"].to(m.dtype)
    if float(mc.sum()) > 0:
        from torch.nn import functional as Fn_
        wpn, aft = f3["wpn"], f3["after"]
        kc = part.v3.click
        c_now = Fn_.linear(zd, kc.base_w, kc.base_b)
        c_st = Fn_.linear(zd, kc.start_base_w, kc.start_base_b)
        ad_now = part.click_add(zd, p11.detach(), td.detach(), pd.detach(), row.detach(), wpn, aft.detach(), rd)
        ad_st = part.click_add(zd, p11.detach(), td.detach(), pd.detach(), row.detach(), wpn, aft.detach(), rd, start=True)
        d_ = torch.cat([c_now[..., :1] - c_st[..., :1], (c_now[..., 1:2] + ad_now) - (c_st[..., 1:2] + ad_st).detach()], -1)
        cost = cost + float(a.f30_click_pull) * ((d_ * d_).mean(-1) * mc).sum() / mc.sum().clamp(min=1.0)
        with torch.no_grad():                                # (ex_3.0_2's readout ex302.triggers: the click trigger's fire add against the
            tr_ = getattr(u, "EX302_TRIG", None)             # hold trigger's on the same frames, his click weapons' frames that can fire)
            if tr_ is None:
                tr_ = u.EX302_TRIG = [0.0, 0.0, 0.0]
            tr_[0] += float(mc.sum())
            tr_[1] += float(((ad_now[..., 0] ** 2) * mc).sum())
            tr_[2] += float(((fa * fa).mean(-1) * mc).sum())
    u.F30_SIZE = dict(aim_centred=ac.detach(), mask=m)
    return cost


def head2_and_teachers_loss(ctx, u, chunk, hs_all, ds, hm, lv, A, wgt, wsum, epoch):
    """Compute item_floor telemetry, head2 PG/V loss, imitation/legs/rj telemetry, and MoveAim cost."""
    a, pol = ctx.a, ctx.pol
    loss_extra = wgt.new_zeros(())
    if ctx.I_HEAD >= 0 and epoch == 0:
        pi_ = ds[ctx.I_HEAD].probs[..., :ctx.ACTION_DIMS[ctx.I_HEAD]]
        mr_ = lv * wgt
        oh_ = ctx.IF_ONE[chunk]
        u.IF_ACC += torch.einsum("tn,tnk,nm->mk", mr_, pi_, oh_).detach()
        u.IF_CNT += torch.einsum("tn,nm->m", mr_, oh_).detach()
    if ctx.H2:
        ho2_ = u.HO2_[0]
        m2_ = lv * wgt
        ms2_ = m2_.sum().clamp(min=1.0)
        if u.H2ADD:
            lmx_ = (1.0 - ho2_["k"]) * ho2_["hands_g"] + (ho2_["k"] + ho2_["a"]) * ho2_["raw"] + ho2_["bias"]
        else:
            lmx_ = (1.0 - ho2_["k"]) * ho2_["hands_int"] + ho2_["k"] * ho2_["raw"] + ho2_["bias"]
        if ho2_.get("pull") is not None:
            lmx_ = lmx_ + ho2_["pull"]
        if ho2_.get("lev") is not None:
            lmx_ = lmx_ + ho2_["lev"]
        lmx_ = TP.target_mask(lmx_, pol.hold_targets, ho2_.get("absent"))   # (3.0e, change 19) the one mask of his target scores, as
        lpi_ = torch.log_softmax(lmx_, -1)                   # the draw and the learner's seq_pass (the holding places and the absent ones)
        lpi_ = lpi_.gather(-1, A[..., ctx.I_HEAD:ctx.I_HEAD + 1]).squeeze(-1)
        r2_ = (lpi_ - u.LPI_PX[:, chunk]).clamp(max=30.0).exp()
        ah_ = u.ADV_H[:, chunk]
        mu2_ = (ah_ * m2_).sum() / ms2_
        ah_ = (ah_ - mu2_) / (((ah_ - mu2_).pow(2) * m2_).sum() / ms2_).sqrt().clamp(min=1e-8)
        pg2t_ = torch.min(r2_ * ah_, r2_.clamp(1 - ctx.clip, 1 + ctx.clip) * ah_)
        pg2t_ = torch.where(ah_ < 0, torch.max(pg2t_, 3.0 * ah_), pg2t_)
        pg2_ = -(u.ISW2[:, chunk] * pg2t_ * m2_).sum() / ms2_
        if u.H2ADD and epoch == 0:
            hs2_ = (1.0 - ho2_["k"]) * ho2_["hands_g"]
            hc2_ = hs2_ - hs2_.mean(-1, keepdim=True)
            rr2_ = (ho2_["k"] + ho2_["a"]) * ho2_["raw"]
            rc2_ = rr2_ - rr2_.mean(-1, keepdim=True)
            hn2_, rn2_ = hc2_.norm(dim=-1), rc2_.norm(dim=-1)
            with torch.no_grad():
                mv2_ = m2_ * (rn2_ > 1e-6).float()
                u.h2_acc[19] += ((hc2_ * rc2_).sum(-1) / (hn2_ * rn2_).clamp(min=1e-9) * mv2_).sum()
                u.h2_acc[20] += mv2_.sum()
                u.h2_acc[21] += ((hc2_ + rc2_).norm(dim=-1) * m2_).sum()
        vh_ = head2_.value(pol.head2, ho2_["s_held"], hs_all.detach())
        vl2_ = (0.5 * (vh_ - u.RET_H[:, chunk]).pow(2) * wgt).sum() / wsum
        pg_coef = 0.0 if (ctx.UPD_DONE0 + u.update <= a.h2_choice_warm) else (
            min(1.0, max(0.0, ctx.H2_PG_[0] * a.h2_pg)) if u.H2ADD else ctx.H2_PG_[0] * a.h2_pg
        )
        loss_extra = loss_extra + pg_coef * pg2_ + a.head2_v * vl2_
        if epoch == 0:
            with torch.no_grad():
                bc_ = ho2_["bias"] - ho2_["bias"].mean(-1, keepdim=True)
                hc_ = ho2_["hands_int"] - ho2_["hands_int"].mean(-1, keepdim=True)
                u.h2_acc[0] += wgt.sum()
                u.h2_acc[1] += pg2_.detach() * ms2_
                u.h2_acc[2] += vl2_.detach() * wsum
                u.h2_acc[3] += ho2_["plan"][1:].norm(dim=-1).mean() * wsum
                u.h2_acc[4] += (bc_.norm(dim=-1) * m2_).sum()
                u.h2_acc[5] += (hc_.norm(dim=-1) * m2_).sum()
                rc_ = ho2_["raw"] * (ho2_["k"] + ho2_["a"]) if u.H2ADD else ho2_["raw"]
                u.h2_acc[18] += ((rc_ - rc_.mean(-1, keepdim=True)).norm(dim=-1) * m2_).sum()
                u.h2_acc[6] += m2_.sum()
                mm2_ = (m2_ > 0)[..., None]                   # (the largest sizes on his counted frames; 0 where there are none)
                u.h2_acc[25] = torch.maximum(u.h2_acc[25], torch.where(mm2_, ho2_["raw"].abs(), 0.0).max().double())
                u.h2_acc[26] = torch.maximum(u.h2_acc[26], torch.where(mm2_, ho2_["hands_int"].abs(), 0.0).max().double())
                u.h2_acc[27] = torch.maximum(u.h2_acc[27], torch.where(mm2_, ((1.0 - ho2_["k"]) * ho2_["hands_int"]).abs(), 0.0).max().double())
                if "gin_share" in ho2_:
                    u.h2_acc[9] += ho2_["gin_share"]
                    u.h2_acc[10] += 1.0
                u.h2_acc[11] += (((r2_ - 1.0).abs() > ctx.clip).float() * m2_).sum()
    if epoch == 0:
        L_ = u.b_lab[:, chunk].long()
        lm_ = (L_[..., 0] >= 0).float() * wgt
        dc = u.b_dec[:, chunk]
        lms_ = [lm_ * dc, lm_ * dc, lm_ * dc, lm_]
        lj_ = [L_[..., j].clamp(min=0) for j in range(4)]
        with torch.no_grad():
            hd_ = (L_[..., 4] > 0).float()
            for j in range(4):
                lpj_ = ds[j].log_prob(lj_[j])
                hit_ = (ds[j].logits.argmax(-1) == lj_[j]).float()
                u.lt_acc[j] += torch.stack([lms_[j].sum(), (-lpj_ * lms_[j]).sum(), (hit_ * lms_[j]).sum(),
                                            (lpj_.exp() * lms_[j]).sum(), (lms_[j] * hd_).sum(), (hit_ * lms_[j] * hd_).sum()]).double()
            u.lt_fr += torch.stack([wgt.sum(), lm_.sum(), (lm_ * hd_).sum()]).double()
    if epoch == 0:                                           # (the rocket jump's labels: readouts only, no lesson)
        with torch.no_grad():
            yr_ = (u.b_rj[:, chunk] > 0).float() * wgt
            Av_, Af_ = A[..., ctx.V_HEAD], A[..., ctx.FIRE_HEAD]
            mj_ = yr_ * (1.0 if hm[ctx.V_HEAD] is None else hm[ctx.V_HEAD]) * (Av_ != 4).float()
            mf_ = yr_ * (1.0 if hm[ctx.FIRE_HEAD] is None else hm[ctx.FIRE_HEAD])
            one_ = torch.ones_like(Av_)
            pj_, pf_ = ds[ctx.V_HEAD].log_prob(one_), ds[ctx.FIRE_HEAD].log_prob(one_)
            u.rj_acc += torch.stack([
                yr_.sum(), mj_.sum(), (pj_.exp() * mj_).sum(), ((Av_ == 1).float() * mj_).sum(), (-pj_ * mj_).sum(),
                mf_.sum(), (pf_.exp() * mf_).sum(), ((Af_ == 1).float() * mf_).sum(), (-pf_ * mf_).sum(),
                ((Av_ == 1).float() * (Af_ == 1).float() * mj_ * mf_).sum(), (mj_ * mf_).sum(), torch.zeros((), device=yr_.device),
            ]).double()
    if ctx.MA_ON:
        p11c_ = MA_.eleven(u.B_KP[:, chunk]).to(hs_all.dtype)
        tdc_, pdc_ = ctx.TURN_T[A[..., 3].long()], ctx.PITCH_T[A[..., 4].long()]
        wrc_, wpc_, wac_ = PP_.played_rows(ctx, u, chunk)          # (3.0e, card 18: version 2's row; the cost is not charged on the per-weapon layers)
        if u.F3X[0] is not None:                            # (3.0f, card 3f) the size costs of the version-3 part
            mac_ = f30_size_cost(ctx, u, hs_all[..., :ctx.H], p11c_, tdc_, pdc_, wgt > 0, wrc_, wac_)
        else:
            mac_ = pol.move_aim.size_cost(hs_all[..., :ctx.H], p11c_, tdc_, pdc_, weight=float(a.move_aim_cost), mask=wgt > 0, row=wrc_, after=wac_)
        loss_extra = loss_extra + mac_
        if epoch == 0:
            with torch.no_grad():
                zd_ = hs_all[..., :ctx.H].detach()
                m_ = (wgt > 0).double()[..., None]
                ads_ = {2: pol.move_aim.keys_add(zd_), 3: pol.move_aim.aim_add(zd_, p11c_, wrc_, wpc_),
                        4: pol.move_aim.fire_add(zd_, p11c_, tdc_, pdc_, wrc_, wpc_, wac_)}
                if wpc_ is not None:                         # (version 2: the per-weapon layers' own adds, readouts 8 and 9)
                    ads_[8] = pol.move_aim.aim_weapon(zd_, p11c_, wrc_, wpc_)
                    ads_[9] = pol.move_aim.fire_weapon(zd_, p11c_, tdc_, pdc_, wrc_, wpc_, wac_)
                u.MA_ACC[0] += float(mac_.detach())
                u.MA_ACC[1] += 1.0
                for i_, ad_ in ads_.items():
                    u.MA_ACC[i_] += float(((ad_.double() ** 2) * m_).sum() / ad_.shape[-1])
                u.MA_ACC[7] += float(m_.sum())
    return loss_extra
