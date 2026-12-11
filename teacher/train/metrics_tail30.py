"""The update's record, last part: the movement part's, the rocket jump's, whole games, openings, item floor, ways,
legs, awareness, rail, pre-aim, schedules, overlap and 3.0d's readouts. Reads ctx and u."""
import numpy as np
import torch

from teacher import legs_unify as LU_
from teacher.train import aux_labels30 as AL_
from teacher.train import aux_track30 as AT_
from teacher.train import ctx30


def _add_agg_game_rec(ctx, u, rec):
    agg, agg_map, T, DT_MIN, NP, E_ = u.agg, u.agg_map, ctx.T, ctx30.DT_MIN, ctx.NP, ctx.E_
    if "qhand" in agg:
        QH_ = np.asarray(agg["qhand"], np.float64).reshape(3, 4, -1)
        QM_, QS_ = np.asarray(agg["qhand_meet"], np.float64), np.asarray(agg["qhand_sw"], np.float64)
        QO_, QP_ = (np.asarray(agg[k_], np.float64).reshape(2, 4, -1) for k_ in ("qhand_on", "qhand_pro"))
        WI_ = {w_: i_ for i_, w_ in enumerate(ctx.WEAPONS)}
        sh_ = lambda x_, ws_=None, d_=4: (round(float(sum(x_[WI_[w_]] for w_ in ws_) / x_.sum()), d_) if ws_ else
                                          {w_: round(float(x_[i_] / x_.sum()), d_) for w_, i_ in WI_.items() if x_[i_] > 0}) if x_.sum() > 0 else None
        tv_ = lambda a_, b_: round(float(0.5 * np.abs(a_ / a_.sum() - b_ / b_.sum()).sum()), 4) if a_.sum() > 0 and b_.sum() > 0 else None
        rec["hand_teach"] = dict(
            on=False, redraw_s=float(getattr(E_, "HAND_TEACH_REDRAW", 0.0)), loss=None, kl=None, labelled=None, read=None, p_change=None,
            unseen_min=round(float(QH_.sum() * DT_MIN), 2),
            time=dict(travelling=round(float(QH_[0].sum() / max(1.0, QH_.sum())), 4),
                      holding=round(float(QH_[1].sum() / max(1.0, QH_.sum())), 4),
                      neither=round(float(QH_[2].sum() / max(1.0, QH_.sum())), 4)),
            humming=[sh_(QH_[:, b_].sum(0), ("rg", "lg")) for b_ in range(4)],
            humming_travelling=[sh_(QH_[0, b_], ("rg", "lg")) for b_ in range(4)],
            rockets=dict(travelling=sh_(QH_[0].sum(0), ("rl",)), holding=sh_(QH_[1].sum(0), ("rl",)), neither=sh_(QH_[2].sum(0), ("rl",))),
            in_hand=sh_(QH_.sum((0, 1))), meet=sh_(QM_), meets=int(QM_.sum()),
            changes_a_minute=round(float(QS_[0] / max(1e-9, QS_[1] * DT_MIN)), 2),
            on_label=dict(frames=int(QO_.sum()), share=round(float(QO_.sum() / max(1.0, QH_.sum())), 4),
                          his=dict(travelling=sh_(QO_[0].sum(0)), holding=sh_(QO_[1].sum(0))),
                          pros=dict(travelling=sh_(QP_[0].sum(0)), holding=sh_(QP_[1].sum(0))),
                          gap=dict(travelling=tv_(QO_[0].sum(0), QP_[0].sum(0)), holding=tv_(QO_[1].sum(0), QP_[1].sum(0)))),
        )
    if "hop_pay" in agg:
        pm_ = max(1e-9, NP * T * DT_MIN)
        rec["hop"] = dict(pay_per_player_min=round(float(agg["hop_pay"] / pm_), 4), paying_per_min=round(float(agg.get("hop_n", 0) / pm_), 2),
                          takeoffs_per_min=round(float(agg.get("hop_takeoffs", 0) / pm_), 2), chains_per_min=round(float(agg.get("hop_chains", 0) / pm_), 2))
    if "big_seq" in agg:
        bs_ = np.atleast_1d(agg["big_seq"]).astype(np.float64)
        pm_ = max(1e-9, NP * T * DT_MIN)
        rec["big_seq"] = dict(sizes=list(getattr(E_, "BIG_PICK_SEQ", ())),
                              pickups_per_player_min=[round(float(x_ / pm_), 4) for x_ in bs_[:3]],
                              pay_per_player_min=round(float(bs_[3:].sum() / pm_), 4),
                              pay_by_order_per_player_min=[round(float(x_ / pm_), 4) for x_ in bs_[3:]])
    if "jump_every" in agg:
        je_ = np.atleast_1d(agg["jump_every"]).astype(np.float64)
        pm_ = max(1e-9, NP * T * DT_MIN)
        rec["jump_every"] = dict(presses_per_min=round(float((je_[1] + je_[2]) / pm_), 2),
                                 presses_between=round(float(je_[1] / max(1.0, je_[1] + je_[2])), 3),
                                 releases_between=round(float(je_[3] / max(1.0, je_[3] + je_[4])), 3))
    if "key_sets" in agg:
        ksa_ = np.asarray(agg["key_sets"], np.float64).reshape(len(ctx.KS_HEADS), 3)
        rec["key_sets"] = {nm_: dict(free=round(float(x_[0] / max(1.0, x_[2])), 4), locked=round(float(x_[1] / max(1.0, x_[2])), 4),
                                     partly=round(float((x_[2] - x_[0] - x_[1]) / max(1.0, x_[2])), 4), frames=int(x_[2]))
                           for nm_, x_ in zip(("forward", "strafe", "vertical", "fire", "weapon", "walk"), ksa_)}
    if "games" in agg:
        g_ = np.atleast_1d(agg["games"]).astype(np.float64)
        n_, l_ = max(1.0, g_[0] + g_[1]), max(1.0, g_[4])
        rec["games"] = dict(
            whole=int(g_[0]), late=int(g_[1]), begun=int(g_[15]), level_at_the_limit=int(g_[2]),
            frags_a_whole_game=round(float(g_[3] / max(1.0, g_[0])), 1),
            time_share=dict(whole=round(float(g_[13] / max(1.0, T * ctx.n_groups)), 4),
                            late=round(float(g_[14] / max(1.0, T * ctx.n_groups)), 4)),
            league=dict(games=int(g_[4]), won=int(g_[5]), drawn=int(g_[6]), lost=int(g_[7]),
                        frag_diff=round(float(g_[8] / l_), 2), win_pay_a_game=round(float(g_[9] / l_), 3),
                        flat_pay_a_game=round(float(g_[10] / l_), 3),
                        opponent_now=("fixed, without lightning and plasma" if (u.R_SN and u.R_VN) else "anchor" if (u.R_SN and u.R_VA)
                                      else "snapshot" if u.R_SN else "himself")),
            pay_size=dict(win=round(float(g_[11] / n_), 3), flat=round(float(g_[12] / n_), 3)),
            by_map={m_: [int(x_) for x_ in np.atleast_1d(v_["games"])[[0, 1, 4, 5, 6, 7]]]
                    for m_, v_ in agg_map.items() if "games" in v_ and float(np.atleast_1d(v_["games"])[[0, 1]].sum()) > 0},
        )
    if "pay_terms" in agg and hasattr(E_, "PAY_TERMS"):
        PT_ = np.asarray(agg["pay_terms"], np.float64).reshape(3, -1)
        pmh_ = max(1e-9, 0.5 * NP * T * DT_MIN)
        sz_ = max(1e-12, float(PT_[2].sum()))
        rec["pay_terms"] = dict(
            per_player_min={k_: round(float(PT_[0, i_] / pmh_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[2, i_] > 0},
            games={k_: round(float(PT_[1, i_] / pmh_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[1, i_] != 0},
            size_share={k_: round(float(PT_[2, i_] / sz_), 4) for i_, k_ in enumerate(E_.PAY_TERMS) if PT_[2, i_] > 0},
            total_per_player_min=round(float(PT_[0].sum() / pmh_), 4),
        )
    if "win_shadow" in agg:
        WS_ = np.atleast_1d(agg["win_shadow"]).astype(np.float64)
        wm_ = max(1e-9, float(WS_[4]) * DT_MIN)
        rec["win_shadow"] = dict(minutes=round(float(WS_[4]) * DT_MIN, 1), win_per_player_min=round(float(WS_[0] / wm_), 4),
                                 win_size_per_player_min=round(float(WS_[1] / wm_), 4), flat_per_player_min=round(float(WS_[2] / wm_), 4),
                                 flat_size_per_player_min=round(float(WS_[3] / wm_), 4),
                                 size_ratio_win_to_flat=round(float(WS_[1] / max(1e-9, WS_[3])), 4))
    if "win_blend" in agg:
        WB_ = np.atleast_1d(agg["win_blend"]).astype(np.float64)
        bm_ = max(1e-9, float(WB_[0]) * DT_MIN)
        rec["win_blend"] = dict(minutes=round(float(WB_[0]) * DT_MIN, 1), win_g1_per_player_min=round(float(WB_[1] / bm_), 4),
                                win_g1_size=round(float(WB_[2] / bm_), 4), combat_per_player_min=round(float(WB_[3] / bm_), 4),
                                combat_size=round(float(WB_[4] / bm_), 4), other_size=round(float(WB_[5] / bm_), 4),
                                paid_size=round(float(WB_[6] / bm_), 4), blend_frames=int(WB_[7]),
                                combat_to_win_g1=round(float(WB_[4] / max(1e-9, WB_[2])), 3))
    if "win_end" in agg:
        WE_ = np.atleast_1d(agg["win_end"]).astype(np.float64)
        rec["win_end"] = dict(games=int(WE_[0]), term_mean_abs=round(float(WE_[1] / max(1.0, WE_[0])), 4),
                              over_tenth=round(float(WE_[2] / max(1.0, WE_[0])), 4))
    if "open" in agg:
        def open_(o_):
            o_ = np.atleast_1d(o_).astype(np.float64)
            at_ = max(1.0, o_[1] + o_[2])
            return dict(
                lives=int(o_[0]), with_opening=round(float((o_[1] + o_[2]) / max(1.0, o_[0])), 4),
                general_rule=round(float(o_[2] / at_), 4), avoid_changed=round(float(o_[3] / at_), 4),
                avoid_left_none=round(float(o_[4] / at_), 4), label_readings=int(o_[5]),
                agree=round(float(o_[6] / max(1.0, o_[5])), 4), first_taken=round(float(o_[7] / at_), 4),
                second_taken=round(float(o_[8] / at_), 4), first_big_s=round(float(o_[9] / max(1.0, o_[10])), 2),
                lives_with_a_big_pickup=round(float(o_[10] / max(1.0, o_[0])), 4),
            )
        rec["openings"] = dict(open_(agg["open"]), by_map={m_: open_(v_["open"]) for m_, v_ in agg_map.items() if "open" in v_})
    if "pro_start" in agg:
        ps_ = np.atleast_1d(agg["pro_start"]).astype(np.float64)
        def ps_rec(x_):
            return dict(
                begun=int(x_[0]), ended=int(x_[1]), time_share=round(float(x_[2] / max(1.0, T * ctx.n_groups)), 4),
                early_share=round(float(x_[3] / max(1.0, T * ctx.n_groups)), 4), frags=int(x_[8]),
                frags_counted=int(x_[9]), big_pickups=int(x_[10]), big_pickups_counted=int(x_[11]), pickups=int(x_[12]),
                start_lead=round(float(x_[13] / max(1.0, x_[0])), 2), start_clock=round(float(x_[16] / max(1.0, x_[0])), 1),
                counted_seats=int(x_[14]), worked_out_stack=round(float(x_[15] / max(1.0, x_[14])), 3),
                frag_share_counted=round(float(x_[17] / max(1.0, x_[18])), 3),
                league=dict(games=int(x_[4]), won=int(x_[5]), drawn=int(x_[6]), lost=int(x_[7])),
            )
        rec["pro_start"] = dict(ps_rec(ps_), p=float(getattr(E_, "PRO_START_P", 0.0)), secs=float(getattr(E_, "PRO_START_LEN", 0.0)),
                                by_map={k_: ps_rec(np.atleast_1d(v_["pro_start"]).astype(np.float64))
                                        for k_, v_ in agg_map.items() if "pro_start" in v_})
    if "run_item" in agg:
        ri_ = np.atleast_1d(agg["run_item"]).astype(np.float64)
        rec["run_item"] = dict(begun=int(ri_[0]), weighted=int(getattr(E_, "RUN_TARGET_W", 0)),
                               targets={E_.INTENTS[j_]: int(ri_[1 + j_]) for j_ in range(len(E_.INTENTS)) if ri_[1 + j_] > 0},
                               by_map={k_: int(np.atleast_1d(v_["run_item"])[0]) for k_, v_ in agg_map.items() if "run_item" in v_})
    if "overtime" in agg:
        ot_ = np.atleast_1d(agg["overtime"]).astype(np.float64)
        rec["overtime"] = dict(games=int(ot_[0]), periods=int(ot_[1]), ended_with_a_lead=int(ot_[2]), level_at_the_cap=int(ot_[3]),
                               time_share=round(float(ot_[4] / max(1.0, T * ctx.n_groups)), 4),
                               league=dict(games=int(ot_[5]), won=int(ot_[6]), drawn=int(ot_[7]), lost=int(ot_[8])),
                               by_map={k_: [int(x_) for x_ in np.atleast_1d(v_["overtime"])[[0, 1, 3]]]
                                       for k_, v_ in agg_map.items() if "overtime" in v_})


def add_unify_and_tail_rec(ctx, u, rec, t_end):
    """Populate unify, rj_teach, item_floor, ways, legs, aware, rail, preaim, schedule, overlap, d30."""
    a, pol, dev, agg = ctx.a, ctx.pol, ctx.dev, u.agg
    T, DT_MIN, NP, E_ = ctx.T, ctx30.DT_MIN, ctx.NP, ctx.E_
    with torch.no_grad():
        rec_u = dict(first_err=u.ug_first[0])
        xs_ = u.b_obs[:2048, T - 1].to(dev).float()
        e_ = pol.enc(xs_) + (pol.attn(xs_) if pol.attn is not None else 0.0)
        xl_ = u.b_lx[T - 1, :2048].to(dev)
        d_ = pol.uni_parts(xl_)[0]
        vd_, vt_ = float(d_.var(0).sum()), float((e_ + d_).var(0).sum())
        rec_u.update(door_norm=round(float(pol.legs_door.weight.norm()), 6),
                     door_bias=round(float(pol.legs_door.bias.norm()), 6),
                     door_share=round(vd_ / max(vt_, 1e-12), 6), way=round(float(LU_.t_way(xl_).mean()), 4))
        rec_u["moved"] = round(max(float((p_ - ctx.UNI_W0[n_]).abs().max()) for n_, p_ in pol.named_parameters() if n_ in ctx.UNI_W0), 7)
        rec["unify"] = rec_u
    tr_n_, ov_n_ = float(np.sum(agg.get("rj_tries", 0))), float(np.sum(agg.get("rj_over", 0)))
    ra_ = u.rj_acc.cpu().numpy()
    rn_ = np.asarray(agg["rj_near"], np.float64) if np.size(agg.get("rj_near", 0)) == 7 else np.zeros(7)
    rec["rj_teach"] = dict(
        labelled=int(ra_[0]),
        jump=dict(read=int(ra_[1]), p=round(float(ra_[2] / max(1.0, ra_[1])), 4),
                  chose=round(float(ra_[3] / max(1.0, ra_[1])), 4), loss=round(float(ra_[4] / max(1.0, ra_[1])), 4)),
        fire=dict(read=int(ra_[5]), p=round(float(ra_[6] / max(1.0, ra_[5])), 4),
                  chose=round(float(ra_[7] / max(1.0, ra_[5])), 4), loss=round(float(ra_[8] / max(1.0, ra_[5])), 4)),
        both=round(float(ra_[9] / max(1.0, ra_[10])), 4), tries=int(tr_n_), over=round(ov_n_ / max(1.0, tr_n_), 3),
        shots=int(agg.get("rj_shots", 0)),
        near=dict(zip(("frames", "floor_edge", "floor_reach", "ready", "labelled"), (int(x_) for x_ in rn_[:5]))),
        pitch_reach=round(float(rn_[5] / max(1.0, rn_[2])), 1), pitch_edge=round(float(rn_[6] / max(1.0, rn_[1])), 1),
    )
    _add_agg_game_rec(ctx, u, rec)
    ia_, ic_ = u.IF_ACC.cpu().numpy(), u.IF_CNT.cpu().numpy()
    by_ = {m_: {E_.INTENTS[k_]: round(float(ia_[j_, k_] / ic_[j_]), 4) for k_ in np.nonzero(ctx.IF_OK[j_])[0]}
           for j_, m_ in enumerate(ctx.IF_MAPS) if ic_[j_] > 0}
    ls_ = u.IF_LS.cpu().numpy()
    rec["item_floor"] = dict(by_map=by_, term=round(float(ls_[0]), 5),
                             grad_floor=round(float(ls_[1]), 6), grad_bonus=round(float(ls_[2]), 6), grad_pg=round(float(ls_[3]), 6))
    wa_ = u.wy_acc.cpu().numpy()
    WR_, WD_, WF_ = (np.atleast_1d(agg.get(k_, np.zeros(z_))).astype(np.float64) for k_, z_ in (("way_reads", 3), ("way_done", 3), ("way_frames", 4)))
    wm_ = AL_.way_measure(ctx.WAY_STORE, ctx.WAY_KEEP, ctx.WAY_MIN)
    rec["ways"] = dict(
        on=False, reads=[round(float(x_), 4) for x_ in wa_[5:8] / max(1.0, wa_[0])],
        p=[round(float(x_), 4) for x_ in wa_[2:5] / max(1.0, wa_[0])],
        entropy=round(float(wa_[1] / max(1.0, wa_[0])), 4),
        read_frames=round(float(wa_[0] / max(1.0, float(u.b_w.sum()))), 5),
        reads_sim=[round(float(x_), 4) for x_ in WR_ / max(1.0, WR_.sum())],
        trips=[round(float(x_), 4) for x_ in WD_ / max(1.0, WD_.sum())],
        time=[round(float(x_), 4) for x_ in WF_[:3] / max(1.0, WF_[:3].sum())],
        differs=round(float(WF_[3] / max(1.0, WF_[1] + WF_[2])), 4),
        changes_per_player_min=round(float(agg.get("way_changes", 0)) / max(1e-9, NP * T * DT_MIN), 3),
        pay_per_player_min=[round(float(x_) / max(1e-9, NP * T * DT_MIN), 4) for x_ in np.atleast_1d(agg.get("way_pay", np.zeros(2)))],
        commonest=round(float(np.mean([v_["commonest"] for v_ in wm_.values()])), 1) if wm_ else None,
        by_map={m_: v_["commonest"] for m_, v_ in wm_.items()},
        pairs=sum(v_["pairs"] for v_ in wm_.values()), counted=sum(v_["trips"] for v_ in wm_.values()),
        trips_per_player_min=round(float(agg.get("way_trips_n", 0)) / max(1e-9, NP * T * DT_MIN), 3),
    )
    la_, lf_ = u.lt_acc.cpu().numpy(), u.lt_fr.cpu().numpy()
    KP_ = np.asarray(agg.get("legs_keep", np.zeros((2, 7))), np.float64).reshape(2, 7)
    kp_ = lambda r_: dict(stretches=int(KP_[r_, 0]), frames=int(KP_[r_, 1]), fast=round(float(KP_[r_, 2] / max(1.0, KP_[r_, 1])), 4),
                          speed=int(KP_[r_, 3] / max(1.0, KP_[r_, 1])), runs=int(KP_[r_, 4]), runs_2s=int(KP_[r_, 5]),
                          gain_2s=round(float(KP_[r_, 6] / max(1.0, KP_[r_, 5])), 1))
    rec["legs_teach"] = dict(
        loss=round(float((la_[:, 1] / np.maximum(1.0, la_[:, 0])).sum()), 4),
        loss_by=[round(float(x_), 4) for x_ in la_[:, 1] / np.maximum(1.0, la_[:, 0])],
        labelled=round(float(lf_[1] / max(1.0, lf_[0])), 4),
        agree=[round(float(x_), 4) for x_ in la_[:, 2] / np.maximum(1.0, la_[:, 0])],
        p_label=[round(float(x_), 4) for x_ in la_[:, 3] / np.maximum(1.0, la_[:, 0])],
        withheld=round(float(lf_[2] / max(1.0, lf_[1])), 4),
        agree_withheld=[round(float(x_), 4) for x_ in la_[:, 5] / np.maximum(1.0, la_[:, 4])] if lf_[2] > 0 else None,
        carried=kp_(0), held=kp_(1),
    )
    with torch.no_grad():
        mv_ = [float((p_ - p0_).abs().max()) for p_, p0_ in zip(pol.legs.parameters(), ctx.LEGS_W0)]
        mr_ = float(sum(float((p_ - p0_).abs().sum()) for p_, p0_ in zip(pol.legs.parameters(), ctx.LEGS_W0))
                    / max(1e-12, sum(float(p0_.abs().sum()) for p0_ in ctx.LEGS_W0)))
    rec["legs_learn"] = dict(
        rate=a.legs_learn, lr=ctx.opt.param_groups[ctx.LEGS_GROUP]["lr"], lr_rest=ctx.opt.param_groups[0]["lr"],
        share=round(float(u.ll_acc[1] / max(1.0, float(u.ll_acc[0]))), 4),
        kl=round(float(u.ll_acc[2] / max(1.0, float(u.ll_acc[3]))), 6), first_err=float(u.ll_acc[4]),
        entropy=round(float(u.ll_acc[5] / max(1.0, float(u.ll_acc[1]))), 4),
        grad=round(float(u.ll_acc[6] / max(1.0, float(u.ll_acc[7]))), 4),
        moved_max=round(max(mv_), 7), moved_rel=round(mr_, 8),
    )
    SO_ = np.atleast_1d(agg.get("solo", np.zeros(2)))
    rec["solo"] = dict(
        frames=int(SO_[0]), speed=round(float(SO_[1] / SO_[0]), 1) if SO_[0] > 0 else None,
        switch_games=round(float(np.atleast_1d(agg.get("legs", np.zeros(8)))[4] / max(1.0, float(np.atleast_1d(agg.get("legs", np.zeros(8)))[5]))), 4),
        fade=round(ctx.FADE[0], 3), fade_next=round(ctx.FADE[0], 3),
    )
    if "aw_bel" in agg and float(np.atleast_1d(agg["aw_bel"])[0]) > 0:
        B_, U_, V_, O_, S_ = (np.atleast_1d(agg[k_]) for k_ in ("aw_bel", "aw_tru", "aw_speed", "aw_off", "aw_snd"))
        ns_ = float(S_[:21].sum())
        med_ = (float(np.searchsorted(np.cumsum(S_[:21]), ns_ / 2.0)) + 0.5) * 0.1 if ns_ > 0 else None
        M_ = np.atleast_1d(agg.get("aw_emg", np.zeros(4)))
        rec["aware"] = dict(
            look_on_belief=round(float(B_[1] / max(1.0, B_[0])), 4), look_on_truth=round(float(U_[1] / max(1.0, U_[0])), 4),
            look_on_emergence=dict(share=round(float(M_[1] / max(1.0, M_[0])), 4), frames=int(M_[0]), no_way=int(M_[2]),
                                   at_belief=round(float(M_[3] / max(1.0, M_[0])), 3)),
            sound_turn=dict(n=int(ns_), median_s=(round(med_, 2) if med_ is not None and med_ <= 2.0 else "never"),
                            within_1s=round(float(S_[:10].sum() / max(1.0, ns_)), 4), never=round(float(S_[20] / max(1.0, ns_)), 4),
                            already_facing=int(S_[21])),
            speed=dict(in_view=int(V_[1] / max(1.0, V_[0])), unseen_near=int(V_[3] / max(1.0, V_[2])), unseen_far=int(V_[5] / max(1.0, V_[4]))),
            share=dict(in_view=round(float(V_[0] / max(1.0, V_[0] + V_[2] + V_[4])), 3), unseen_near=round(float(V_[2] / max(1.0, V_[0] + V_[2] + V_[4])), 3)),
            takeoffs_per_min=dict(in_view=round(float(O_[0] / max(1e-9, V_[0] * DT_MIN)), 1),
                                  unseen_near=round(float(O_[1] / max(1e-9, V_[2] * DT_MIN)), 1),
                                  unseen_far=round(float(O_[2] / max(1e-9, V_[4] * DT_MIN)), 1)),
        )
    if "rail" in agg and float(np.atleast_1d(agg["rail"])[0]) > 0:
        RR_ = np.atleast_1d(agg["rail"]).astype(np.float64)
        lm_, bd_ = max(1e-9, float(RR_[0]) * DT_MIN), ("near", "mid", "far")
        rec["rail"] = dict(
            pay=float(getattr(E_, "RAIL_FAR_PAY", 0.0)), band=[float(getattr(E_, "RAIL_FAR_LO", 600.0)), float(getattr(E_, "RAIL_FAR_HI", 900.0))],
            minutes=round(float(RR_[0]) * DT_MIN, 1), shots={b_: int(RR_[1 + k_]) for k_, b_ in enumerate(bd_)},
            hits={b_: int(RR_[4 + k_]) for k_, b_ in enumerate(bd_)},
            hit_rate={b_: round(float(RR_[4 + k_] / max(1.0, RR_[1 + k_])), 3) for k_, b_ in enumerate(bd_)},
            shots_per_min=round(float(RR_[1:4].sum() / lm_), 3),
            in_hand={b_: round(float(RR_[7 + k_] / max(1.0, RR_[0])), 4) for k_, b_ in enumerate(bd_)},
            in_hand_in_view={b_: round(float(RR_[10 + k_] / max(1.0, RR_[0])), 4) for k_, b_ in enumerate(bd_)},
            pay_got_per_min=round(float(RR_[13] / lm_), 4), pay_lost_per_min=round(float(RR_[14] / lm_), 4),
        )
    if "preaim" in agg and "preaim_x" in agg:
        PA_, PX_ = np.asarray(agg["preaim"], np.float64).reshape(4, -1), np.atleast_1d(agg["preaim_x"]).astype(np.float64)
        wn_ = [(w_, k_) for k_, w_ in enumerate(E_.WEAPONS) if w_ != "hmg"]
        pa_ = lambda r_, k_=None: float(PA_[r_].sum() if k_ is None else PA_[r_, k_])
        rec["preaim"] = dict(
            pay=float(getattr(E_, "PREAIM_PAY", 0.0)), minutes=round(float(PX_[0]) * DT_MIN, 1),
            per_min=round(pa_(0) / max(1e-9, float(PX_[0]) * DT_MIN), 3),
            n=dict({w_: int(pa_(0, k_)) for w_, k_ in wn_}, all=int(pa_(0))),
            err_mean=dict({w_: round(pa_(1, k_) / max(1.0, pa_(0, k_)), 2) for w_, k_ in wn_}, all=round(pa_(1) / max(1.0, pa_(0)), 2)),
            within15=dict({w_: round(pa_(2, k_) / max(1.0, pa_(0, k_)), 3) for w_, k_ in wn_}, all=round(pa_(2) / max(1.0, pa_(0)), 3)),
            q_mean=dict({w_: round(pa_(3, k_) / max(1.0, pa_(0, k_)), 3) for w_, k_ in wn_}, all=round(pa_(3) / max(1.0, pa_(0)), 3)),
            pay_sum=round(float(PX_[1]), 6), pay_got_per_min=round(float(PX_[2]) / max(1e-9, float(PX_[0]) * DT_MIN), 4),
        )
    if "stagger" in agg:
        SG_ = np.atleast_1d(agg["stagger"]).astype(np.float64)
        rec["stagger"] = dict(games=int(SG_[0]), start_s_mean=round(float(SG_[1] / max(1.0, SG_[0])), 1))
    with torch.no_grad():
        rec["gate"] = {n_: round(float(sum(p_.abs().max() for p_ in getattr(pol, n_).parameters())), 6) for n_ in ("legs_gate", "legs_motor")}
    mva_ = dict(door=(rec.get("unify") or {}).get("door_norm"),
                gate=(rec.get("gate") or {}).get("legs_gate"), motor=(rec.get("gate") or {}).get("legs_motor"))
    rec["mvadd"] = dict(mva_, flags=[k_ for k_, v_ in mva_.items() if v_ is not None and v_ > 40.0])
    for k_ in rec["mvadd"]["flags"]:
        print("FLAG (rule 13): the movement network's add, {} = {:.2f}, is over 40.0".format(k_, mva_[k_]), flush=True)
    rec["run_update"] = ctx.RU0 + u.update - 1
    if ctx.RUN["schedules"]:
        rec["schedule"] = {k_: getattr(a, k_) for k_ in u.LIVE_REC}
        assert rec["schedule"] == u.LIVE_REC, ("the learning read other scheduled values than its rollout played", rec["schedule"], u.LIVE_REC)
    ow_ = max(1.0, float(u.OV_[0])) if u.OV_ is not None else 1.0
    rec["overlap"] = dict(
        kl_stale=round(float(u.OV_[1]) / ow_, 6), clip_stale=round(float(u.OV_[2]) / ow_, 4),
        ratio_dev=round(float(u.OV_[3]) / ow_, 4), ratio_mean=round(float(u.OV_[5]) / ow_, 4),
        v_stale=round(float(u.OV_[4]) / ow_, 4), frames=int(u.OV_[0]),
        wait=round(u.ovl_wait, 1), update_s=round(t_end - u.t_prev, 1) if u.t_prev is not None else None,
        switch_ms=a.overlap_switch_ms, next_in_flight=u.PEND is not None,
        is_mean=round(u.IS_[0], 4), is_max=round(u.IS_[1], 3), is_capped=round(u.IS_[2], 4),
        is_low=round(u.IS_[3], 4), is_cap=a.overlap_is_cap, prox_s=round(u.IS_[4], 1),
        kl_played=round(u.OVK_[0] / max(1, u.kl_n), 5),
    )
    mfr_ = float(u.MA_ACC[7]) if ctx.MA_ON else 0.0
    rec["d30"] = dict(
        AT_.d30_record(u.D30_R[0], [round(float(np.sqrt(float(u.MA_ACC[i_]) / mfr_)), 6) for i_ in (2, 3, 4, 8, 9)] if mfr_ > 0 else None,
                       weapon_layers=u.B_WPN is not None),
        aim_dice_memory_ms=u.D30_R[1][0], aim_dice_memory_ms_league=u.D30_R[1][1], h2_cpay=u.D30_R[2],
        move_aim=ctx.MA_ON, hold_targets=ctx.HOLD_T,
        move_aim_cost=round(float(u.MA_ACC[0]) / max(1.0, float(u.MA_ACC[1])), 8) if ctx.MA_ON else None,
        move_aim_grad=round(float(u.MA_ACC[5]) / max(1.0, float(u.MA_ACC[6])), 6) if ctx.MA_ON else None,
        played_vs_learner_logp=u.LOGP_ERR,                   # (3.0e, card 18: the whole action's log-probability, stored vs recomputed)
    )
    rec["d30e"] = d30e_record(u.agg.get("wsplit"), ctx.WEAPONS, u.RM, u.R.get("wkeep"),
                              {m_: v_["wsplit"] for m_, v_ in u.agg_map.items() if "wsplit" in v_})


def d30e_record(ws, weapons, RM, wkeep=None, by_map=None):
    """(3.0e) the weapon readouts of his seats by kind of round (the game's stats["wsplit"]: game/lgpg.py WS_*), this update's chance of
    a round without lightning and plasma and lightning's damage pay, and whether the league's opponent was a fixed one without them.
    Diagnostic only, never paid"""
    import lgpg as LP
    out = dict(no_lgpg_p=RM.get("no_lgpg_p"), lg_dmg_pay=RM.get("lg_dmg_pay"), vs_fixed_without=bool(RM.get("vs_nolgpg")))
    if wkeep is not None:                                    # (his weapon key: p(keep) + p(the key of the weapon in hand), by kind of round)
        wk_ = np.asarray(wkeep, np.float64)
        out["weapon_key_no_switch"] = {nm_: (round(float(wk_[k_, 0] / wk_[k_, 1]), 4) if wk_[k_, 1] > 0 else None)
                                       for k_, nm_ in enumerate(("real game", "without lightning and plasma"))}
    if ws is None:
        return out
    out.update(LP.weapon_split_record(np.asarray(ws, np.float64), weapons))
    if by_map:
        out["rail_by_map"] = LP.rail_by_map(by_map)
    return out
