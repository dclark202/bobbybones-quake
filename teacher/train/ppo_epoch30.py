"""The update's learning: three epochs of PPO over player minibatches (run_ppo_epochs), each minibatch's loss (the
hands' PPO, values and entropy; ppo_loss30's terms), its gradients clipped by part and its optimizer steps with the decoupled decays
(_clip_and_step). Reads ctx and u; writes the network, the optimizers and u's accumulators."""
import torch
import torch.nn as nn

from teacher import torch_policy as TP
from teacher.train import cf_loss30f as CF_
from teacher.train import ctx30
from teacher.train.ppo_loss30 import aux_loss, belief_track_loss, head2_and_teachers_loss
from teacher.train.ppo_prep30 import f30_masks, seq_pass
from teacher.train.setup_net30 import F30_PULL_DODGE
from teacher.train.setup_layout30 import head_masks


def _clip_and_step(ctx, u):
    """Clip per-component gradients cleanly, restore head2 grads, step the optimizers."""
    pol = ctx.pol
    H2GR_ = None
    if ctx.H2:
        if ctx.H2FZ is not None:
            ctx.H2FZ.drop_grads()
        _h2_clip_ps = list(pol.head2.parameters())
        u.h2_acc[7] += nn.utils.clip_grad_norm_(_h2_clip_ps, 0.5).detach().double()
        u.h2_acc[8] += 1.0
        H2GR_ = [p_.grad for p_ in pol.head2.parameters()]
        for p_ in pol.head2.parameters():
            p_.grad = None
    if not ctx.LEGS_SAID:
        ctx.LEGS_SAID.append(sum(int(p_.grad is not None and bool(p_.grad.abs().sum() > 0)) for p_ in pol.legs.parameters()))
        print("legs inside: the first backward reached {} of the branch's {} tensors (learning: all)".format(
            ctx.LEGS_SAID[0], len(list(pol.legs.parameters()))), flush=True)
    u.ll_acc[6] += ctx30.FV_(nn.utils.clip_grad_norm_(pol.legs.parameters(), 0.5))
    u.ll_acc[7] += 1.0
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
        u.MA_ACC[5] += nn.utils.clip_grad_norm_(pol.move_aim.parameters(), 0.5).double()
        u.MA_ACC[6] += 1.0
    _main_ps = [
        p_ for n_, p_ in pol.named_parameters()
        if not n_.startswith(TP.MOVE_AIM_PFX) and not n_.startswith("aux.")
        and not n_.startswith(ctx.UNI_PFX) and not n_.startswith("legs.")
        and not n_.startswith(ctx.BRAIN_PFX)
    ]
    u.CLIP_MAIN_ = nn.utils.clip_grad_norm_(_main_ps, CLIP_MAIN)   # (its norm before the clip: 3.0f's readout of whether it binds)
    nn.utils.clip_grad_norm_(pol.aux.parameters(), 0.5)
    if H2GR_ is not None:
        for p_, g_ in zip(pol.head2.parameters(), H2GR_):
            p_.grad = g_
    ctx.opt.step()                                           # (3.0e, cards 5 and 16: no decoupled decay of his target rows, the item
    #                                                          picker's target scores or the weapon key's rows; h2_l2 decays the fight lever's
    #                                                          net, aux_fight30, and the slow plan, metrics30)


# ---- (3.0f, stage S5) the shares of the usual pay, the signals' pieces, the decays after the step
def f30_shares(ctx, u, chunk):
    """(card 3a, 2c) the usual pay's share on the weapon output (f30_share_weapon where a shot could land: some weapon's finished label
    above zero; 1 elsewhere) and on turn and pitch (f30_share_aim on the aim label's judged frames; 1 elsewhere) -> {output: [T, n]}"""
    a = ctx.a
    L = u.F30L
    cw = ctx30.hsel(ctx, L["cfw"], 1, chunk)                # (the labels are kept on the host: the minibatch's seats by the host index)
    shot = ctx30.hsel(ctx, L["cfw_ok"], 1, chunk) & (cw > 0).any(-1)
    sw = torch.where(shot, torch.full_like(cw[..., 0], float(a.f30_share_weapon)), torch.ones_like(cw[..., 0]))
    sa = torch.where(ctx30.hsel(ctx, L["cfa_ok"], 1, chunk), torch.full_like(sw, float(a.f30_share_aim)), torch.ones_like(sw))
    return {CF_.WEAPON_J: sw, CF_.TURN_J: sa, CF_.PITCH_J: sa}


def _rows(ctx, u, name, chunk):
    """the judged rows of the aim (cfa) or freelook (cfl) label for the seats of `chunk`: t, i (their place in the chunk) and their grids"""
    R_ = u.F30L.get(name + "_rows")
    if R_ is None:
        return None
    pos = torch.full((ctx.N,), -1, dtype=torch.long)
    pos[ctx30.hchunk(ctx, chunk)] = torch.arange(len(chunk))
    i_ = pos[R_["seat"]]
    k_ = torch.nonzero(i_ >= 0, as_tuple=True)[0]
    if len(k_) == 0:
        return None
    dev = ctx.dev
    out = dict(t=R_["t"][k_].to(dev), i=i_[k_].to(dev), et=R_["err_turn"][k_].to(dev).float(), ep=R_["err_pitch"][k_].to(dev).float())
    if name == "cfa":
        nt_, np_ = out["et"].shape[-1], out["ep"].shape[-1]
        out["hits"] = CF_.unpack_bits(R_["hits"][k_].to(dev), nt_ * np_).reshape(-1, nt_, np_)
        out["weapon"] = R_["weapon"][k_].to(dev)
    else:
        out["w"] = R_["w"][k_].to(dev).float()
        out["turn"] = R_["turn"][k_].to(dev).bool()
    return out


def f30_pieces(ctx, u, chunk, ds, A, hm, wgt, wsum, lp_parts, a_lp):
    """the signals' inputs on this minibatch (cf_loss30f.signal_loss): the odds, the played values' ratios against the proximal pass, the
    labels of these seats, the adds recomputed from his memory UNDER the gradient (owner 12-13: the signals train his memory, its encoder,
    attention and GRU, and the side part's add to it; the bounding is measured on the scores as before): the chooser's, the aim's, the
    triggers', the body keys' (the movement network itself read detached)"""
    pol, f3 = ctx.pol, u.F3X[0]
    L = {k_: (ctx30.hsel(ctx, v_, 1, chunk) if torch.is_tensor(v_) and v_.dim() >= 2 else v_) for k_, v_ in u.F30L.items()
         if k_ in ("cfw", "cfw_ok", "cff", "cff_ok", "cfp", "cfp_ok", "cfa_ok", "cfd", "cfd_mask", "cfd_ok")}
    P = {j: ds[j].probs for j in CF_.BODY_J + (CF_.TURN_J, CF_.PITCH_J, CF_.FIRE_J, CF_.WEAPON_J)}
    r = {j: (ds[j].log_prob(A[..., j]).detach() - u.LPJ_PX[:, chunk, j]).clamp(max=30.0).exp() for j in P}
    hs_d = f3["hs"]                                          # (his memory, under the gradient: owner 12-13)
    part = pol.move_aim
    cs_d = part.v3.chooser(hs_d, f3["trow"], f3["terow"], f3["efp_r"], f3["sf"])
    held = f3["held"].detach()
    td, pd = ctx.TURN_T[A[..., 3].long()], ctx.PITCH_T[A[..., 4].long()]
    from torch.nn import functional as Fn_
    aim_d = part.aim_add(hs_d, f3["p11"], f3["row"], f3["wpn"], f3["rd"])
    hold_d = part.fire_add(hs_d, f3["p11"], td, pd, f3["row"], f3["wpn"], f3["after"], f3["rd"])
    kc = part.v3.click
    cb_d = Fn_.linear(hs_d, kc.base_w, kc.base_b)
    ca_d = part.click_add(hs_d, f3["p11"], td, pd, f3["row"], f3["wpn"], f3["after"], f3["rd"])
    fire_d = torch.where(f3["click"][..., None], torch.cat([cb_d[..., :1], cb_d[..., 1:2] + ca_d], -1),
                         torch.cat([torch.zeros_like(hold_d), hold_d], -1))
    hm1 = {j: (torch.ones_like(wgt) if hm[j] is None else hm[j]) for j in P}
    body_d = None
    if L.get("cfd") is not None:                             # (2e) the body keys' scores' trained parts, his memory and the movement network
        from teacher import legs_unify as LU_                # read detached: the keys head and its reading layer, the gate and motor rows, his memory
        xl_ = ctx30.legs_x_of(ctx, u.b_lx, chunk)
        h2b_, lgl_ = LU_.t_branch(pol.legs, xl_, grad=False)
        ok_ = LU_.t_way(xl_)
        ugm_ = TP.ugm_for(pol, xl_.device)
        la_ = ugm_.add(pol.legs_gate(hs_d), lgl_.detach(), ok_, smooth_s=TP.LEGS_SMOOTH_M, unmap_fade=0.0, pos_yaw=0.0, soft_floor=0.0) + \
            ugm_.place(pol.legs_motor(h2b_.detach()) * ok_[..., None])
        body_d = part.keys_add(hs_d, f3["rd"]) + la_[..., :9]
    X = dict(P=P, r=r, A=A, hm1=hm1, wgt=wgt, wsum=wsum, a_lp=a_lp, lab=L, held_ix=held.argmax(-1),
             owned=ctx30.hsel(ctx, u.F30R["owned"], 1, chunk), wfree=u.F30R["wfree"][:, chunk], fire_mask=u.F30R["mask"][:, chunk],
             rows=dict(aim=_rows(ctx, u, "cfa", chunk), freelook=_rows(ctx, u, "cfl", chunk)),
             adds=dict(weapon=torch.cat([(cs_d * held).sum(-1, keepdim=True), cs_d], -1), aim=aim_d, fire=fire_d, body=body_d),
             h2=getattr(u, "F30_H2", None), efp=f3["efp"])
    return X


CLIP_MAIN = 0.5                                              # the global clip of the main parameters' gradient (his memory, encoder, attention, pi)


def _f30_memory_push(ctx, pg, sig):
    """(owner 12-13) the gradient norm on his memory's parameters (the GRU, the encoder, the attention: one number each) from the usual
    pay's PPO term alone and from all the signals together, on this minibatch: two extra backward passes through its graph"""
    pol = ctx.pol
    parts = dict(gru=list(pol.gru.parameters()), enc=list(pol.enc.parameters()), attn=[p_ for n_, p_ in pol.attn.named_parameters()
                                                                                        if not n_.startswith("btok_")])
    out = {}
    for nm, x_ in (("usual", pg), ("signals", sig)):
        out[nm] = {}
        for k_, ps_ in parts.items():
            g_ = torch.autograd.grad(x_, ps_, retain_graph=True, allow_unused=True) if x_.requires_grad else [None] * len(ps_)
            out[nm][k_] = float(sum(float((gg_.double() ** 2).sum()) for gg_ in g_ if gg_ is not None)) ** 0.5   # (on the host: a number)
    out["ratio"] = {k_: (round(out["signals"][k_] / out["usual"][k_], 4) if out["usual"][k_] > 0 else None) for k_ in parts}
    return out


def _f30_decays(ctx, u):
    """(card 3f; PRINCIPLES 6.3) after the optimizer's step, decoupled, at each group's rate: the chooser's plain decay (f30_chooser_decay);
    the pull toward where each part started (f30_read_pull: setup_net30.F30_PULL_PFX); the per-weapon layers of the aim and both triggers
    by f30_weapon_decay x the share of his frames that weapon was in his hand this rollout; the brain's new readout layers and the item
    picker's item facts plain (f30_readout_decay)"""
    a, pol = ctx.a, ctx.pol
    lr_ = {id(p_): g_["lr"] for g_ in ctx.opt.param_groups for p_ in g_["params"]}
    with torch.no_grad():
        for n_, p_ in pol.named_parameters():
            lr = lr_.get(id(p_))
            if lr is None:
                continue
            if n_.startswith("move_aim.v3.ch_"):
                p_.mul_(1.0 - lr * float(a.f30_chooser_decay))
            elif n_ in ctx.F30_ANCHOR and (u.F30L.get("cfd") is not None or not n_.startswith(F30_PULL_DODGE)):
                p_.sub_(lr * float(a.f30_read_pull) * (p_ - ctx.F30_ANCHOR[n_]))
            elif n_.startswith(("ahead.x30f.", "belief.shots.", "head2.xinp.")):
                p_.mul_(1.0 - lr * float(a.f30_readout_decay))
        sh_ = u.F30_WSHARE
        for n_ in ("wrow.aim_w", "wrow.aim_b", "wrow.fire_w", "wrow.fire_b", "v3.click.fire_w", "v3.click.fire_b"):
            p_ = pol.move_aim.get_parameter(n_)
            lr = lr_.get(id(p_))
            if lr is None:
                continue
            f_ = (1.0 - lr * float(a.f30_weapon_decay) * sh_).to(p_.dtype)
            p_.mul_(f_.reshape((-1,) + (1,) * (p_.dim() - 1)))


def run_ppo_epochs(ctx, u):
    """Execute 3 PPO epochs over player minibatches for update `u`."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    u.en = torch.zeros((), device=dev)
    F30 = u.F30R is not None and pol.plays_f30()
    if F30:
        import time as time_
        u.F30L = u.F30R["lab"]
        u.F30_PUSH = CF_.Pushes()
        u.F30_EFP = dict(err=torch.zeros(9, dtype=torch.float64, device=dev), n=0.0, rank=0.0, rank_n=0.0, hit_bce=0.0, hit_n=0.0)
        u.F30_SECS = 0.0
        u.F30_MEM, u.F30_CLIP = None, [0.0, 0.0, 0.0]
        wp_ = u.B_WPN.long()
        mw_ = (u.b_w > 0)
        u.F30_WSHARE = torch.stack([((wp_ == w_) & mw_).sum() for w_ in range(9)]).double().to(dev) / mw_.sum().clamp(min=1).double()
        if u.F30L is None:
            raise ValueError("a 3.0f rollout came without its labels (the workers' games make none: COUNTERFACTUALS off?)")
        if getattr(ctx, "F30_LEVEL", None) is None:          # (owner 12-13, option A) the level's running averages: the run folder's if saved
            ctx.F30_LEVEL = CF_.Level(a.f30_level, a.f30_level_decay, a.f30_scale_max, a.f30_level_min_frames)
            ru_ = ctx.F30_LEVEL.load(ctx.out)
            if ru_ is not None:
                print("3.0f level: the signals' running averages loaded from {} (saved after run-update {})".format(
                    CF_.Level.FILE, ru_), flush=True)
    for epoch in range(3):
        u.HO_[2] = (epoch == 0)
        perm = torch.randperm(ctx.N, device=dev)
        perm_h = perm.cpu().chunk(u.n_mb)
        for k_mb, chunk in enumerate(perm.chunk(u.n_mb)):
            ctx.CHK_[:] = [perm_h[k_mb], chunk]
            lg, v, hs_all, v2_all = seq_pass(ctx, u, chunk, u.h0[chunk])
            ds = TP.dists(lg)
            A, lv, dc = u.b_act[:, chunk], u.b_live[:, chunk], u.b_dec[:, chunk]
            hm = f30_masks(u, chunk, head_masks(ctx, dc, lv, u.b_lo[:, chunk], A))
            lpj = [dd.log_prob(A[..., j]) * (1.0 if hm[j] is None else hm[j]) for j, dd in enumerate(ds)]
            lp = sum(lpj)
            if F30:                                          # (3.0f, cards 3a, 2c) the usual pay's share on the weapon output and the aim:
                for j_, s_ in f30_shares(ctx, u, chunk).items():   # the value of the joint ratio unchanged, its gradient there times the share
                    lp = lp + (s_ - 1.0) * (lpj[j_] - lpj[j_].detach())
                u.F30_H2 = None
            if u.H2ADD:
                c_ = min(1.0, max(0.0, ctx.H2_PG_[0] * a.h2_pg))
                lt_ = ds[ctx.I_HEAD].log_prob(A[..., ctx.I_HEAD]) * (1.0 if hm[ctx.I_HEAD] is None else hm[ctx.I_HEAD])
                lp = lp - c_ * (lt_ - lt_.detach())
            hme = head_masks(ctx, dc, lv, u.b_lo[:, chunk], A, ent=True)
            ent = sum(w_ * dd.entropy() * (1.0 if hme[j] is None else hme[j]) for j, (w_, dd) in enumerate(zip(ctx.ent_heads, ds)))
            wgt = u.b_w[:, chunk]
            lgl_ = TP.legs_fwd(pol, ctx30.legs_x_of(ctx, u.b_lx, chunk))
            lpl_, dsl_, msl_ = TP.legs_lp(lgl_, u.b_lr[:, chunk], dc, u.b_lo[:, chunk])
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
            if u.ug_first[0] is None:
                with torch.no_grad():
                    u.ug_first[0] = ctx30.FV_(((lp - u.LP_PX[:, chunk]).abs() * (wgt > 0)).max())
            wsum = wgt.sum().clamp(min=1.0)
            if not bool(u.WP_H[:, ctx30.hchunk(ctx, chunk)].any()):   # (no frame of his in these players: nothing to learn)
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
            loss = pg + 0.5 * vl - ctx.ent_coef * u.en
            if epoch == 2:
                u.loss_acc += torch.stack([pg.detach(), vl.detach(), u.en.detach(), torch.ones((), device=dev)]).double()
            loss = loss + head2_and_teachers_loss(ctx, u, chunk, hs_all, ds, hm, lv, A, wgt, wsum, epoch)
            loss = loss + aux_loss(ctx, u, chunk, hs_all, wgt, epoch)
            loss = belief_track_loss(ctx, u, chunk, wgt, loss, epoch)
            if F30:                                          # (3.0f, stage S5) the counterfactual signals and the every-frame part's lesson
                t3_ = time_.perf_counter()
                a_lp = torch.autograd.grad(pg, lp, retain_graph=True)[0].detach()
                X3 = f30_pieces(ctx, u, chunk, ds, A, hm, wgt, wsum, lpj, a_lp)
                sig_ = CF_.signal_loss(a, ctx, X3, u.F30_PUSH, ctx.F30_LEVEL)
                if epoch == 0 and u.F30_MEM is None:         # (owner 12-13) one minibatch an update: the memory's gradient from each side
                    u.F30_MEM = _f30_memory_push(ctx, pg, sig_)
                loss = loss + sig_
                le_, eo_ = CF_.efp_lesson(a, X3)
                loss = loss + le_
                if epoch == 0:
                    for k_ in ("err",):
                        u.F30_EFP[k_] += eo_[k_].double()
                    for k_ in ("n", "rank", "rank_n", "hit_bce", "hit_n"):
                        u.F30_EFP[k_] += float(eo_[k_])
                    if getattr(u, "F30_SIZE", None) is not None:   # (G-11 1: the size cost's push on the aim's scores)
                        ac_, m_ = u.F30_SIZE["aim_centred"], u.F30_SIZE["mask"]
                        u.F30_PUSH.aim_grad["size"] += float((2.0 * float(a.f30_aim_cost) * ac_ * m_[..., None]).norm() / m_.sum().clamp(min=1.0))
                u.F30_SECS += time_.perf_counter() - t3_
            ctx.opt.zero_grad()
            loss.backward()
            _clip_and_step(ctx, u)
            if F30:
                _f30_decays(ctx, u)
                u.F30_CLIP[0] += float(u.CLIP_MAIN_)
                u.F30_CLIP[1] += float(u.CLIP_MAIN_ > CLIP_MAIN)
                u.F30_CLIP[2] += 1.0
    if F30:                                                  # (the level's running averages kept with the run: a resume continues them)
        ctx.F30_LEVEL.save(ctx.out, ctx.RU0 + u.update)
