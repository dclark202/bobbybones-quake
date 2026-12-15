"""The fight lever's lesson and its pass-odds lesson from a rollout's fight rows (R["fg"]), its save block, and the
fight part's record. Reads ctx and u."""
import copy
import time

import numpy as np
import torch

from teacher import fightnet as fightnet_
from teacher import tracker as tracker_


def fg_save(ctx):
    """(2.2b) checkpoint top-level 'fight22'."""
    with ctx.PLAN_LOCK:
        return dict(
            layout=ctx.FL,
            model={k_: v_.detach().cpu().clone() for k_, v_ in ctx.FN.state_dict().items()},
            opt=copy.deepcopy(ctx.FN_OPT.state_dict()),
            dials=dict(H2_WADD=float(ctx.pol.head2.wadd), LEV_G=float(ctx.LEV_GV[0])),
        )


def trk22_save(ctx):
    """(2.2b) tracker optimizer state."""
    with ctx.PLAN_LOCK:
        return copy.deepcopy(ctx.TRK_OPT.state_dict()) if ctx.TRK_OPT is not None else None


def fg_learn(ctx, FGR, update):
    return fg_learn_lever(ctx, FGR, update)


def fg_learn_lever(ctx, FGR, update):
    """(2.2c, --lever) fight lever forecast and PPO lesson."""
    a, dev, E_, BK, FN, FN_OPT = ctx.a, ctx.dev, ctx.E_, ctx.BK, ctx.FN, ctx.FN_OPT
    t0_ = time.time()
    X, V0, pay, dn = FGR["X"], FGR["V"].to(dev), FGR["pay"].to(dev), FGR["done"].to(dev)
    X30 = FGR.get("X30")                                     # (3.0f S4b) the fight facts [J, NM, x30f width] as played (fightnet.lever_x30f)
    if fightnet_.x30f_width(ctx.FL) and X30 is None:
        raise ValueError("the lever reads the fight facts: the rollout must store them (FGR['X30'])")
    J_, NMf = X.shape[0], X.shape[1]
    T_ = J_ * BK
    rl_ = FGR.get("real")                                    # (3.0g H1) its rows' seats of real matches (None: no copies): the forecast
    rw_ = (torch.ones(NMf) if rl_ is None else rl_.float()).to(dev)   # learns on those rows only (the events were taken there only)
    payJ = pay[:T_].reshape(J_, BK, NMf, 3).sum(1)
    dJ = (dn[:T_].reshape(J_, BK, NMf).sum(1) > 0).float()
    gam_, lam_ = float(ctx.H2L["gamma"]) ** BK, (a.head2_lam) ** BK
    pd_, pw_ = payJ[..., 1], payJ[..., 2] * float(a.win_scale_fight)
    Ad_, Rd_ = fightnet_.gae_ticks(pd_, V0[..., 0], dJ, gam_, lam_)
    Aw_, Rw_ = fightnet_.gae_ticks(pw_, V0[..., 1], dJ, gam_, lam_)
    ones_ = rw_[None, :].expand_as(Ad_)                      # (3.0g H1: the advantages' spread over the real matches' rows)
    As_ = fightnet_.std_adv(Ad_, ones_) + fightnet_.std_adv(Aw_, ones_)
    rk_ = rw_ > 0.5
    err_ = dict(dmg=round(float(((V0[:J_, rk_, 0] - Rd_[:, rk_]) ** 2).mean()), 6),
                win=round(float(((V0[:J_, rk_, 1] - Rw_[:, rk_]) ** 2).mean()), 6),
                dmg_var=round(float(Rd_[:, rk_].var()), 6), win_var=round(float(Rw_[:, rk_].var()), 6))
    ev_ = FGR["ev"]
    NE_ = int(len(ev_["t"])) if ev_ else 0
    rec_ = dict(rows=int(J_ * NMf), events=NE_, forecast_err_before=err_)
    if rl_ is not None:                                      # (3.0g H1) its rows and events on a copy slot's seats: 0 events, rows unweighted
        rec_.update(rows_real=int(J_ * int(rl_.sum())), events_copy_slot=(int((~rl_.bool()[ev_["seat"].long()]).sum()) if NE_ else 0))
    EN_ = int(E_.EN_INTENT)
    if NE_:
        jE_ = (ev_["t"] // BK).clamp(max=J_ - 1).to(dev)
        sE_ = ev_["seat"].long().to(dev)
        AE_ = As_[jE_, sE_]
        pk_e = ev_["pick"].to(dev).long()
        rec_.update(
            picked_enemy=round(float((pk_e == EN_).float().mean()), 4),
            g_played=round(float(ev_["g"].float().mean()), 4),
            add_abs_played=round(float(ev_["la"].float().abs().mean()), 5),
            adv_enemy=round(float(AE_[pk_e == EN_].mean()), 4) if bool((pk_e == EN_).any()) else None,
            adv_item=round(float(AE_[pk_e != EN_].mean()), 4) if bool((pk_e != EN_).any()) else None,
        )
    fl_, wl_, il_ = float(pay[..., 1].abs().sum()), float(pay[..., 2].abs().sum()), float(pay[..., 0].abs().sum())
    ws_rec = dict(
        fight=float(a.win_scale_fight), items=float(a.win_scale_items),
        fight_ratio=round(float(a.win_scale_fight) * wl_ / max(fl_, 1e-9), 4),
        items_ratio=round(float(a.win_scale_items) * wl_ / max(il_, 1e-9), 4),
        flat_fight=round(fl_, 4), flat_items=round(il_, 4), win=round(wl_, 4),
    )
    L_ = dict(v=0.0, pg=0.0, clip=0.0, n=0, kl=0.0)
    SH_ = None
    with ctx.PLAN_LOCK, torch.enable_grad():
        for g_ in FN_OPT.param_groups:
            g_["lr"] = float(a.fight22_lr)
        Xf_ = X.reshape(J_ * NMf, -1)
        X30f_ = X30.reshape(J_ * NMf, -1) if X30 is not None else None

        def fn_(x_, rows_=None, x30_=None):                  # (3.0f S4b) the lever with its fight facts where it has them
            if X30f_ is None:
                return FN(x_)
            return FN(x_, (X30f_[rows_] if x30_ is None else x30_).to(dev).float())
        Rdf_, Rwf_ = Rd_.reshape(-1), Rw_.reshape(-1)
        for _ in range(max(1, int(a.fight_epochs))):
            pm_ = torch.randperm(J_ * NMf, generator=ctx.TRK_GEN)
            nb_ = max(1, (J_ * NMf) // 16384)
            eb_ = torch.randperm(NE_, generator=ctx.TRK_GEN).chunk(nb_) if NE_ else [None] * nb_
            for b_, rr_ in enumerate(pm_.chunk(nb_)):
                if rr_.numel() == 0:
                    continue
                xb_ = Xf_[rr_].to(dev).float()
                _, Vb_ = fn_(xb_, rr_)
                wb_ = rw_[(rr_ % NMf).to(dev)]
                wn_ = wb_.sum().clamp(min=1.0)
                lv_ = (0.5 * ((Vb_[:, 0] - Rdf_[rr_.to(dev)]) ** 2 * wb_).sum() + 0.5 * ((Vb_[:, 1] - Rwf_[rr_.to(dev)]) ** 2 * wb_).sum()) / wn_
                loss_ = lv_
                e_ = eb_[b_] if b_ < len(eb_) else None
                if e_ is not None and len(e_):
                    e_ = e_.to(dev)
                    xe_ = X[jE_[e_].cpu(), sE_[e_].cpu()].to(dev).float()
                    Le_, _ = fn_(xe_, x30_=None if X30 is None else X30[jE_[e_].cpu(), sE_[e_].cpu()])
                    lvv_ = fightnet_.lever_vec(ev_["g"].to(dev)[e_].float() * Le_, ctx.ACTION_DIMS[ctx.I_HEAD], torch)
                    it_l = ev_["it"].to(dev)[e_].float()
                    lp0_ = ev_["lp"].to(dev)[e_].float()
                    isw_e = torch.ones_like(AE_[e_])
                    if it_l.shape[-1] > lvv_.shape[-1]:
                        lvv_ = torch.cat([lvv_, torch.zeros(lvv_.shape[0], it_l.shape[-1] - lvv_.shape[-1], device=lvv_.device)], -1)
                    lp_ = torch.log_softmax(it_l + lvv_, -1).gather(1, pk_e[e_][:, None]).squeeze(1)
                    ae_ = fightnet_.std_adv(AE_[e_], torch.ones_like(AE_[e_]))
                    pg_, cf_ = fightnet_.ppo_term(lp_, lp0_, ae_, isw_e, ctx.clip)
                    loss_ = loss_ + pg_
                    L_["pg"] += float(pg_)
                    L_["clip"] += cf_
                    L_["kl"] += float((lp0_ - lp_).mean())
                FN_OPT.zero_grad(set_to_none=True)
                loss_.backward()
                torch.nn.utils.clip_grad_norm_(FN.parameters(), 1.0)
                FN_OPT.step()
                fightnet_.l2_decay(FN, a.h2_l2, a.fight22_lr, step_mult=1.0, all_layers=bool(a.norm_sum_l2), lever_row_mult=1.0)
                fightnet_.x30f_decay(FN, a.fight22_lr, float(a.f30_readout_decay))   # (3.0f, card 3f: the new input layer's decay)
                L_["v"] += float(lv_)
                L_["n"] += 1
        with torch.no_grad():
            rs_ = torch.randperm(J_ * NMf, generator=ctx.TRK_GEN)[:8192]
            xs_ = Xf_[rs_].to(dev).float()
            Ls_, _ = fn_(xs_, rs_)
            SH_ = dict(lever_mean=round(float(Ls_.mean()), 5), lever_abs=round(float(Ls_.abs().mean()), 5),
                       lever_max=round(float(Ls_.abs().max()), 5), lever_sd=round(float(Ls_.std()), 5), **fightnet_.sizes(FN))
    for p_ in FN.parameters():
        p_.grad = None
    n_ = max(1, L_["n"])
    rec_.update(loss_value=round(L_["v"] / n_, 6), loss_pg=round(L_["pg"] / n_, 6), clip_share=round(L_["clip"] / n_, 4),
                approx_kl=round(L_["kl"] / n_, 6), sizes=SH_, secs=round(time.time() - t0_, 2), decay=float(a.h2_l2), win_scale=ws_rec)
    return rec_


def fg_pass_learn(ctx, FGR, b_aux_, b_done_, T_):
    """(2.2b) tracker pass-odds lesson on fight rows."""
    a, pol, dev, E_ = ctx.a, ctx.pol, ctx.dev, ctx.E_
    t0_ = time.time()
    P_ = FGR["pas"]
    if P_ is None or P_.get("t") is None or not len(P_["t"]):
        ctx.O22_ST[0]["pass"] = dict(skipped="no rows")
        return
    cn_ = ("x", "y", "z", "yaw", "en_fwd", "en_left", "en_up", "frag", "fragged", "trk_on", "en_in_view")
    Cc = {c_: k_ for k_, c_ in enumerate(cn_)}
    ax_ = b_aux_[:T_ + 1][..., [list(E_.AUX_COLS).index(c_) for c_ in cn_]].float()
    ew_ = tracker_.enemy_world(ax_, Cc)
    evn_ = (ax_[..., Cc["frag"]] > 0.5) | (ax_[..., Cc["fragged"]] > 0.5)
    on_ = ax_[..., Cc["trk_on"]] > 0.5
    rt_, ri_ = P_["t"].long(), P_["i"].long()
    Y_, M_ = tracker_.pass_labels_rows(ew_, b_done_[:T_].cpu(), evn_, on_, rt_, ri_, P_["pts"].float(), T_)
    Mq_ = P_["ok"].float()[..., None] * M_[:, None, :]
    acc_ = tracker_.PassAcc()
    with torch.no_grad():
        Pp_ = torch.cat([torch.sigmoid(pol.head2.trk.pass_logits(pol.head2.trk.trunk(P_["tin"][i_:i_ + 8192].to(dev)),
                                                                 P_["G"][i_:i_ + 8192].to(dev))).float().cpu()
                         for i_ in range(0, len(rt_), 8192)])
    evw_ = ax_[rt_, ri_, Cc["en_in_view"]] > 0.5
    for sp_, sel_ in (("all", torch.ones(len(rt_), dtype=torch.bool)), ("in_view", evw_), ("out_view", ~evw_)):
        for h_ in range(3):
            q_ = Mq_[sel_][..., h_] > 0.5
            if bool(q_.any()):
                acc_.add_h(sp_, h_, Pp_[sel_][..., h_][q_].numpy(), Y_[sel_][..., h_][q_].numpy())
    l_ = None
    hz_ = ctx.H2FZ is not None and ctx.H2FZ.own_adam_frozen("trk.")
    with ctx.PLAN_LOCK, torch.enable_grad():
        for g_ in ctx.TRK_OPT.param_groups:
            g_["lr"] = float(a.out22_lr)
        pm_ = torch.randperm(len(rt_), generator=ctx.TRK_GEN)
        for i_ in (range(0, len(rt_), 4096) if not hz_ else ()):
            j_ = pm_[i_:i_ + 4096]
            mq_ = Mq_[j_].to(dev)
            if float(mq_.sum()) == 0:
                continue
            lg_ = pol.head2.trk.pass_logits(pol.head2.trk.trunk(P_["tin"][j_].to(dev).float()), P_["G"][j_].to(dev).float())
            ls_ = (torch.nn.functional.binary_cross_entropy_with_logits(lg_.float(), Y_[j_].to(dev), reduction="none") * mq_).sum() / mq_.sum()
            ctx.TRK_OPT.zero_grad(set_to_none=True)
            ls_.backward()
            torch.nn.utils.clip_grad_norm_(pol.head2.trk.parameters(), 1.0)
            ctx.TRK_OPT.step()
            l_ = float(ls_)
    for p_ in pol.head2.trk.parameters():
        p_.grad = None
    ctx.O22_ST[0]["pass"] = dict(acc_.record(), rows=int(len(rt_)), questions=int(Mq_.sum()),
                                 loss=round(l_, 5) if l_ is not None else None,
                                 p2=round(float(pol.head2.trk.p2.weight.norm()), 5), secs=round(time.time() - t0_, 3))


def fg_record_lever(ctx, FGR, agg):
    """(2.2c) update 'fight' telemetry block."""
    S, E_ = ctx.S, ctx.E_
    dr_ = float(S.DMG_REWARD)
    lvc_, lvf_, sz_ = np.asarray(FGR["lvc"], np.float64), np.asarray(FGR["lvf"], np.float64), np.asarray(FGR["sz"], np.float64)
    ag_ = agg if isinstance(agg, dict) else {}
    by_ = {}
    for s_, nm_ in enumerate(("ahead", "level", "behind", "after_frag_5s", "all")):
        n_ = lvc_[s_, 0]
        by_[nm_] = dict(readings=int(n_), lever_mean=round(lvc_[s_, 1] / n_, 5) if n_ else None,
                        lever_abs=round(lvc_[s_, 2] / n_, 5) if n_ else None,
                        headed_for_enemy=round(lvc_[s_, 3] / n_, 4) if n_ else None,
                        add_mean=round(lvc_[s_, 4] / n_, 5) if n_ else None)
    rd_ = max(1.0, sz_[4])
    sizes_ = dict(items=round(sz_[0] / rd_, 4), lever_add_abs=round(sz_[1] / rd_, 5),
                  lever_abs=round(sz_[5] / rd_, 5), lever_mean=round(sz_[7] / rd_, 5),
                  lever_max=round(float(FGR.get("lvmax", 0.0)), 5))
    mins_ = max(1e-9, lvf_[0] * 0.025 / 60.0)
    play_ = dict(seat_minutes=round(mins_, 2), frags_min=round(lvf_[1] / mins_, 4),
                 damage_min=round(lvf_[2] / dr_ / mins_, 2), headed_for_enemy=round(lvf_[3] / max(1.0, lvf_[0]), 4))
    proj_ = {}
    for w_ in ("rl", "gl", "pg"):
        sh_, sv_, hi_ = float(ag_.get(w_ + "_shots", 0)), float(ag_.get(w_ + "_shots_vis", 0)), float(ag_.get(w_ + "_hits", 0))
        proj_[w_] = dict(fired_min_in_view=round(sv_ / mins_, 3), fired_min_out_of_view=round((sh_ - sv_) / mins_, 3), hits_min=round(hi_ / mins_, 3))
    C_ = np.asarray(ag_.get("contest", np.zeros(len(getattr(E_, "CB_COLS", ())) or 24)), np.float64)
    CB_ = np.asarray(ag_.get("contest_burst", np.zeros((3, 2, 3))), np.float64).reshape(3, 2, 3)
    con_ = None
    if len(C_) >= 24:
        nb_ = max(1.0, C_[0])
        con_ = dict(
            enemy_big_pickups=int(C_[0]), under_pressure_share=round(C_[1] / nb_, 4), pressure_mean=round(C_[2] / nb_, 4),
            rung1_mean=round(C_[3] / nb_, 4), rung2_mean=round(C_[4] / nb_, 4), rung3_mean=round(C_[5] / nb_, 4),
            taken_off_mean=round(C_[6] / nb_, 4), free_pickups=int(C_[7]), free_distance_mean=round(C_[8] / max(1.0, C_[7]), 1),
            free_distance_bins=dict(under_1000=int(C_[21]), d1000_2000=int(C_[22]), over_2000=int(C_[23])),
            enemy_weapon_pickups=int(C_[9]), weapon_under_pressure_share=round(C_[10] / max(1.0, C_[9]), 4), steals=int(C_[11]),
            pickup_pay_to_him=round(C_[12], 4), pickup_pay_from_him=round(C_[13], 4), by_second_to_him=round(C_[14], 4),
            by_second_from_him=round(C_[15], 4), by_second_frames=int(C_[16]), cap_reached=int(C_[17]),
            bursts_near_item_nobody_took=int(C_[18]), bursts_4_to_8s_before_pickup=int(C_[19]), his_big_pickups=int(C_[20]),
            his_big_pickups_min=round(C_[20] / mins_, 4),
            shells_at_items={w_: {v_: dict(up=int(CB_[j_, k_, 0]), coming_4s=int(CB_[j_, k_, 1]), taken_4s=int(CB_[j_, k_, 2]))
                                  for k_, v_ in enumerate(("in_view", "out_of_view"))} for j_, w_ in enumerate(("rl", "gl", "pg"))},
        )
    R_ = np.asarray(ag_.get("rail", np.zeros(15)), np.float64)
    RC_ = np.asarray(ag_.get("rail_chain", np.zeros(6)), np.float64)
    rmin_ = max(1e-9, R_[0] * 0.025 / 60.0) if len(R_) > 0 else 1e-9
    rail_ = dict(
        in_hand_share=round(float(R_[7:10].sum()) / max(1.0, R_[0]), 5) if len(R_) >= 10 else None,
        shots_min=round(float(R_[1:4].sum()) / rmin_, 4) if len(R_) >= 4 else None,
        far_hits_min=round(float(R_[5] + R_[6]) / rmin_, 4) if len(R_) >= 7 else None,
        far_pay_got=round(float(R_[13]), 4) if len(R_) >= 15 else None,
        far_pay_lost=round(float(R_[14]), 4) if len(R_) >= 15 else None,
        pickup_pays=int(RC_[0]), far_sightings=int(RC_[1]), far_sightings_rail_in_hand=int(RC_[2]),
        long_line_pay_net=round(float(RC_[3]), 5), long_line_pay_size=round(float(RC_[4]), 5),
    )
    PT_ = np.asarray(ag_.get("pay_terms", np.zeros((3, len(E_.PAY_TERMS)))), np.float64)
    terms_ = {}
    if PT_.ndim == 2 and PT_.shape[1] == len(E_.PAY_TERMS):
        tot_ = max(1e-12, float(PT_[2].sum()))
        for k_ in ("contest", "contest_sec", "rail_pick", "rail_line", "rail", "near_miss", "win_part", "dmg_dealt", "item_MH", "item_RA", "item_YA"):
            if k_ in E_.PAY_TERMS:
                j_ = list(E_.PAY_TERMS).index(k_)
                terms_[k_] = dict(sum=round(float(PT_[0, j_]), 4), size=round(float(PT_[2, j_]), 4), share=round(float(PT_[2, j_]) / tot_, 5))
    nm_ = np.asarray(ag_.get("near_miss", np.zeros(6)), np.float64)
    rw_ = None
    if "rail_would" in ag_:
        RW_ = np.asarray(ag_["rail_would"], np.float64).reshape(4, 2, 3)
        rw_ = {b_: {o_: dict(windows=int(RW_[j_, k_, 0]), rail_possible=round(float(RW_[j_, k_, 1]), 1), dealt=round(float(RW_[j_, k_, 2]), 1))
                    for k_, o_ in enumerate(("no_rail", "rail_owned"))}
               for j_, b_ in enumerate(("under_500", "d500_768", "d768_1200", "over_1200"))}
    fs_ = None
    if "free_see" in ag_:
        FS_ = np.asarray(ag_["free_see"], np.float64)
        fs_ = dict(with_line=int(FS_[0]), with_line_distance=round(float(FS_[1] / max(1.0, FS_[0])), 1),
                   without_line=int(FS_[2]), without_line_distance=round(float(FS_[3] / max(1.0, FS_[2])), 1), dead=int(FS_[4]))
    out_ = dict(
        played=dict(FGR["dials"], h2_wadd=float(ctx.pol.head2.wadd)),
        lever=dict(by_state=by_, sizes=sizes_), play=play_, contest=con_, rail=rail_, pay_terms=terms_,
        projectiles=proj_, near_miss=dict(bursts_near_unhurt=int(nm_[0]), paid=int(nm_[1]), pay_sum=round(float(nm_[3]), 5)),
        nonfinite=FGR["nonfinite"], lesson=ctx.FG_ST[0], tracker_pass=(ctx.O22_ST[0] or {}).get("pass"),
    )
    if rw_ is not None:
        out_["rail_would"] = rw_
    if fs_ is not None:
        out_["free_see"] = fs_
    ls_ = (ctx.FG_ST[0] or {}).get("sizes") or {}
    out_["flags"] = [k_ for k_ in ("lever_abs", "lever_max", "l1", "l3") if float(ls_.get(k_, 0.0) or 0.0) > 40.0] + \
        [k_ for k_ in ("items", "lever_abs", "lever_max") if float(sizes_.get(k_, 0.0) or 0.0) > 40.0]
    ws_ = (ctx.FG_ST[0] or {}).get("win_scale") or {}
    out_["win_scale_below_flat"] = [k_ for k_ in ("fight_ratio", "items_ratio") if ws_.get(k_) is not None and ws_[k_] < 1.0]
    return out_


def fg_record(ctx, FGR, agg):
    return fg_record_lever(ctx, FGR, agg)
