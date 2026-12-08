"""3-epoch minibatch PPO loop, separate gradient clipping, optimizer steps, and decoupled h2_l2 decay."""
import torch
import torch.nn as nn

from teacher import torch_policy as TP
from teacher.train import ctx30
from teacher.train.ctx30 import LazyDists
from teacher.train.ppo_loss30 import aux_loss, belief_track_loss, head2_and_teachers_loss
from teacher.train.ppo_prep30 import pi_t, rd_of, seq_pass
from teacher.train.setup_layout30 import head_masks
from teacher.train.setup_net30 import group_lr


def _clip_and_step(ctx, u):
    """Clip per-component gradients cleanly, restore head2/w24 grads, step optimizers, and apply h2_l2 decay."""
    a, pol = ctx.a, ctx.pol
    H2GR_ = None
    if ctx.H2:
        if ctx.FIRE and not float(pol.head2.fadd) > 0:
            for p_ in pol.head2.fsc.parameters():
                p_.grad = None
        if ctx.H2FZ is not None:
            ctx.H2FZ.drop_grads()
        _h2_clip_ps = list(pol.head2.parameters())
        u.h2_acc[7] += nn.utils.clip_grad_norm_(_h2_clip_ps, 0.5).detach().double()
        u.h2_acc[8] += 1.0
        H2GR_ = [p_.grad for p_ in pol.head2.parameters()]
        for p_ in pol.head2.parameters():
            p_.grad = None
    W24GR_ = None
    _w24_m = (pol.w24_mot if ctx.W24_MOTOR else pol.w24_emb) if ctx.W24_OPT is not None else None
    if _w24_m is not None and any(p_.grad is not None for p_ in _w24_m.parameters()):
        nn.utils.clip_grad_norm_(_w24_m.parameters(), 0.5)
        W24GR_ = [p_.grad for p_ in _w24_m.parameters()]
        for p_ in _w24_m.parameters():
            p_.grad = None
    if not ctx.LEGS_SAID:
        ctx.LEGS_SAID.append(sum(int(p_.grad is not None and bool(p_.grad.abs().sum() > 0)) for p_ in pol.legs.parameters()))
        print("legs inside: the first backward reached {} of the branch's {} tensors (learning: all)".format(
            ctx.LEGS_SAID[0], len(list(pol.legs.parameters()))), flush=True)
    u.ll_acc[6] += ctx30.FV_(nn.utils.clip_grad_norm_(pol.legs.parameters(), 0.5))
    u.ll_acc[7] += 1.0
    if ctx.UNI_ON:
        nn.utils.clip_grad_norm_([p_ for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)], 0.5)
    if ctx.TRK:
        nn.utils.clip_grad_norm_(pol.track.parameters(), 0.5)
    if ctx.BEL:
        nn.utils.clip_grad_norm_(pol.belief.parameters(), 0.5)
    if ctx.TRZ:
        nn.utils.clip_grad_norm_(pol.trackz.parameters(), 0.5)
    if ctx.AH:
        nn.utils.clip_grad_norm_(pol.ahead.parameters(), 0.5)
    if ctx.MA_ON:
        u.MA_ACC[5] += float(nn.utils.clip_grad_norm_(pol.move_aim.parameters(), 0.5))
        u.MA_ACC[6] += 1.0
    _main_excl = ("w24_mot.", TP.MOVE_AIM_PFX)
    _main_ps = [
        p_ for n_, p_ in pol.named_parameters()
        if not n_.startswith(_main_excl) and not n_.startswith("aux.")
        and not (ctx.UNI_ON and n_.startswith(ctx.UNI_PFX)) and not n_.startswith("legs.")
        and not n_.startswith(ctx.BRAIN_PFX)
    ]
    nn.utils.clip_grad_norm_(_main_ps, 0.5)
    nn.utils.clip_grad_norm_(pol.aux.parameters(), 0.5)
    if H2GR_ is not None:
        for p_, g_ in zip(pol.head2.parameters(), H2GR_):
            p_.grad = g_
    ctx.opt.step()
    if ctx.RDR_OPT is not None and pol.rdr_emb.grad is not None:
        u.RDR_ACC[0] += float(pol.rdr_emb.grad.norm())
        u.RDR_ACC[1] += 1.0
        for g_ in ctx.RDR_OPT.param_groups:
            g_["lr"] = ctx.opt.param_groups[0]["lr"]
        ctx.RDR_OPT.step()
        pol.rdr_emb.grad = None
    if ctx.W24_OPT is not None:
        if W24GR_ is not None:
            for p_, g_ in zip(_w24_m.parameters(), W24GR_):
                p_.grad = g_
            if any(p_.grad is not None for p_ in _w24_m.parameters()):
                _w24_gn_r = torch.stack([p_.grad.detach().norm().double().pow(2) for p_ in _w24_m.parameters() if p_.grad is not None]).sum().sqrt()
                u.W24_ACC[0] += float(_w24_gn_r)
                u.W24_ACC[1] += 1.0
                for g_ in ctx.W24_OPT.param_groups:
                    g_["lr"] = ctx.opt.param_groups[0]["lr"]
                ctx.W24_OPT.step()
        ctx.W24_OPT.zero_grad(set_to_none=True)
        if a.h2_l2 > 0 and u.W24G_R > 0:
            with torch.no_grad():
                _w24_mult = float(a.via_l2_mult) if ctx.W24_MOTOR else 1.0
                for p_ in _w24_m.parameters():
                    p_.mul_(1.0 - float(ctx.opt.param_groups[0]["lr"]) * float(a.h2_l2) * _w24_mult)
    if ctx.VR_OPT is not None and pol.vr.weight.grad is not None:
        if u.VR_ACC is not None:
            u.VR_ACC[0] += float(pol.vr.weight.grad.norm())
            u.VR_ACC[1] += 1.0
        for g_ in ctx.VR_OPT.param_groups:
            g_["lr"] = ctx.opt.param_groups[0]["lr"]
        ctx.VR_OPT.step()
        ctx.VR_OPT.zero_grad(set_to_none=True)
    if u.H2ADD and a.h2_l2 > 0:
        with torch.no_grad():
            n2_ = int(ctx.H2L["n_target"])
            pol.pi.weight[ctx.HD_I0:ctx.HD_I0 + n2_] *= 1.0 - ctx.opt.param_groups[0]["lr"] * a.h2_l2
            if ctx.H2FZ is None or not ctx.H2FZ.frozen("target.weight"):
                pol.head2.target.weight *= 1.0 - group_lr(ctx, "h2") * a.h2_l2
    if ctx.WPN and a.h2_l2 > 0:
        with torch.no_grad():
            pol.pi.weight[ctx.HAND_O:ctx.HAND_O + ctx.HAND_D] *= 1.0 - ctx.opt.param_groups[0]["lr"] * a.h2_l2
            if ctx.H2FZ is None or not ctx.H2FZ.frozen("wsc.weight"):
                pol.head2.wsc.weight *= 1.0 - group_lr(ctx, "wpn") * a.h2_l2
    if ctx.FIRE and a.h2_l2 > 0 and ctx.FADD_V[0] > 0:
        with torch.no_grad():
            pol.pi.weight[ctx.FIRE_O:ctx.FIRE_O + 2] *= 1.0 - ctx.opt.param_groups[0]["lr"] * a.h2_l2
            if ctx.H2FZ is None or not ctx.H2FZ.frozen("fsc.weight"):
                pol.head2.fsc.weight *= 1.0 - group_lr(ctx, "cmb") * a.h2_l2
    if ctx.CMB and a.h2_l2 > 0 and ctx.PADD_V[0] > 0:
        with torch.no_grad():
            if ctx.H2FZ is None or not ctx.H2FZ.frozen("op_v.weight"):
                pol.head2.op_v.weight *= 1.0 - group_lr(ctx, "cmb") * a.h2_l2
            pol.pi.weight[ctx.HD_W0:ctx.HD_W0 + 3] *= 1.0 - ctx.opt.param_groups[0]["lr"] * a.h2_l2
            if not u.H2ADD:
                pol.pi.weight[ctx.HD_I0:ctx.HD_I0 + int(ctx.H2L["n_target"])] *= 1.0 - ctx.opt.param_groups[0]["lr"] * a.h2_l2


def run_ppo_epochs(ctx, u):
    """Execute 3 PPO epochs over player minibatches for update `u`."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    u.en = torch.zeros((), device=dev)
    for epoch in range(3):
        u.HO_[2] = (epoch == 0)
        perm = torch.randperm(ctx.N, device=dev)
        perm_h = perm.cpu().chunk(u.n_mb)
        for k_mb, chunk in enumerate(perm.chunk(u.n_mb)):
            ctx.CHK_[:] = [perm_h[k_mb], chunk]
            lg, v, hs_all, v2_all = seq_pass(ctx, u, chunk, u.h0[chunk])
            ds = TP.dists(lg)
            dst = ds
            if ctx.UNI_GUIDE and epoch == 0:
                with torch.no_grad():
                    hmu_ = head_masks(ctx, u.b_dec[:, chunk], u.b_live[:, chunk], u.b_ll[:, chunk], u.b_lo[:, chunk],
                                      u.b_act[:, chunk], u.b_so[:, chunk], rd=rd_of(u, chunk))
                    for i_, (o_, mp_) in enumerate(ctx.UGM.mapped(
                        u.UG_[1], smooth_s=float(getattr(pol, "legs_smooth_m", 0.0)),
                        unmap_fade=float(getattr(pol, "unmap_fade", 0.0)), soft_floor=float(getattr(pol, "legs_soft_floor", 0.0)),
                    )):
                        m_ = (1.0 if hmu_[o_] is None else hmu_[o_]) * u.UG_[2] * u.b_w[:, chunk]
                        u.ug_acc[i_] += ctx30.HC_(torch.stack([
                            m_.sum(), ((mp_.argmax(-1) == u.b_act[:, chunk, o_]).float() * m_).sum(),
                            ((ds[o_].probs * mp_.exp()).sum(-1) * m_).sum(),
                        ]).double())
            if a.teach_trunk < 1.0 and (u.kick > 0 or u.wk > 0):
                dst = LazyDists(pi_t(ctx, u, a.teach_trunk * hs_all + (1.0 - a.teach_trunk) * hs_all.detach()),
                                ctx.ACTION_DIMS, ctx.V_HEAD, TP.JumpCat)
            dstm = dst
            if u.kick > 0 and a.teach_trunk_move >= 0 and a.teach_trunk_move != a.teach_trunk:
                tm_ = a.teach_trunk_move
                dstm = ds if tm_ >= 1.0 else LazyDists(pi_t(ctx, u, tm_ * hs_all + (1.0 - tm_) * hs_all.detach()),
                                                       ctx.ACTION_DIMS, ctx.V_HEAD, TP.JumpCat)
            A, lv, dc = u.b_act[:, chunk], u.b_live[:, chunk], u.b_dec[:, chunk]
            hm = head_masks(ctx, dc, lv, u.b_ll[:, chunk], u.b_lo[:, chunk], A, u.b_so[:, chunk], rd=rd_of(u, chunk))
            lp = sum(dd.log_prob(A[..., j]) * (1.0 if hm[j] is None else hm[j]) for j, dd in enumerate(ds))
            if u.H2ADD:
                c_ = min(1.0, max(0.0, ctx.H2_PG_[0] * a.h2_pg))
                lt_ = ds[ctx.I_HEAD].log_prob(A[..., ctx.I_HEAD]) * (1.0 if hm[ctx.I_HEAD] is None else hm[ctx.I_HEAD])
                lp = lp - c_ * (lt_ - lt_.detach())
            cf_ = min(1.0, max(0.0, a.h2_fpg)) if ctx.FCR else 0.0
            hme = head_masks(ctx, dc, lv, u.b_ll[:, chunk], u.b_lo[:, chunk], A, u.b_so[:, chunk], ent=True, rd=rd_of(u, chunk))
            ent = sum(w_ * dd.entropy() * (1.0 if hme[j] is None else hme[j]) for j, (w_, dd) in enumerate(zip(ctx.ent_heads, ds)))
            wgt = u.b_w[:, chunk]
            lgl_ = TP.legs_fwd(pol, ctx30.legs_x_of(ctx, u.b_lx, chunk))
            lpl_, dsl_, msl_ = TP.legs_lp(lgl_, u.b_lr[:, chunk], dc, u.b_lo[:, chunk])
            if ctx.UNI_RES and a.legs_residual_ent > 0:
                ent = ent + a.legs_residual_ent * sum(w_ * d_.entropy() * m_ for w_, d_, m_ in zip(ctx.ent_heads[:4], dsl_, msl_))
            lp = lp + lpl_
            enl_ = sum(d_.entropy() * m_ for d_, m_ in zip(dsl_, msl_))
            with torch.no_grad():
                if epoch == 0:
                    u.ll_acc[0] += ctx30.FV_(wgt.sum())
                    u.ll_acc[1] += ctx30.FV_((msl_[3] * wgt).sum())
                    u.ll_acc[5] += ctx30.FV_((enl_ * wgt).sum())
                if u.ll_first[0]:
                    u.ll_acc[4] = ctx30.FV_(((lpl_ - u.b_llp[:, chunk]).abs() * (wgt > 0)).max())
                    u.ll_first[0] = False
                if epoch == 2:
                    u.ll_acc[2] += ctx30.FV_(((u.b_llp[:, chunk] - lpl_) * wgt).sum() / wgt.sum().clamp(min=1.0))
                    u.ll_acc[3] += 1.0
            if ctx.UNI_ON and u.ug_first[0] is None:
                with torch.no_grad():
                    u.ug_first[0] = ctx30.FV_(((lp - u.LP_PX[:, chunk]).abs() * (wgt > 0)).max())
            wsum = wgt.sum().clamp(min=1.0)
            if not bool(u.WP_H[:, ctx30.hchunk(ctx, chunk)].any()):
                u.RDR_SKIP[0] += 1
                continue
            ad = u.adv[:, chunk]
            ad = (ad - (ad * wgt).sum() / wsum) / (ad.reshape(-1).index_select(0, ctx30.up_(ctx, u.WP_H[:, ctx30.hchunk(ctx, chunk)].reshape(-1).nonzero().squeeze(1))).std() + 1e-8)
            ratio = (lp - u.LP_PX[:, chunk]).exp()
            isw = u.ISW[:, chunk]
            if epoch == 2:
                with torch.no_grad():
                    iw_ = isw * wgt
                    iws_ = iw_.sum().clamp(min=1e-6)
                    u.kl_sum += ctx30.FV_(((u.LP_PX[:, chunk] - lp) * iw_).sum() / iws_)
                    u.cf_sum += ctx30.FV_((((ratio - 1.0).abs() > ctx.clip).float() * iw_).sum() / iws_)
                    u.kl_n += 1
                    u.OVK_[0] += ctx30.FV_(((u.b_logp[:, chunk] - lp) * wgt).sum() / wsum)
                    if u.old_h is not None:
                        for j, dd in enumerate(ds):
                            mk_ = 1.0 if hm[j] is None else hm[j]
                            u.klh[j] += ctx30.FV_(((u.old_h[:, chunk, j] - dd.log_prob(A[..., j])) * mk_ * iw_).sum() / iws_)
            pg = -(isw * torch.min(ratio * ad, ratio.clamp(1 - ctx.clip, 1 + ctx.clip) * ad) * wgt).sum() / wsum
            vl = (0.5 * (v - u.ret[:, chunk]).pow(2) * wgt).sum() / wsum
            vl = vl + (0.5 * (v2_all - u.ret2[:, chunk]).pow(2).sum(-1) * wgt).sum() / wsum
            u.en = (ent * wgt).sum() / wsum
            loss = pg + 0.5 * vl - ctx.ent_coef * u.en + cf_ * 0.0
            if u.B_HOF is not None and bool(u.B_HO[:, chunk].any()):
                wgt = wgt * (1.0 - u.B_HOF[:, chunk])
                wsum = wgt.sum().clamp(min=1.0)
            loss = loss + head2_and_teachers_loss(ctx, u, chunk, hs_all, ds, dst, dstm, hm, lv, A, wgt, wsum, epoch)
            loss = loss + aux_loss(ctx, u, chunk, hs_all, wgt, epoch)
            loss = belief_track_loss(ctx, u, chunk, wgt, loss, epoch)
            ctx.opt.zero_grad()
            if ctx.RDR_OPT is not None:
                pol.rdr_emb.grad = None
            if ctx.W24_OPT is not None:
                ctx.W24_OPT.zero_grad(set_to_none=True)
            if ctx.VR_OPT is not None:
                ctx.VR_OPT.zero_grad(set_to_none=True)
            loss.backward()
            _clip_and_step(ctx, u)
