"""384-frame rollout loop with ShmPool shared-memory worker reads and SNAP_IDX opp optimization."""
import time

import numpy as np
import torch

from teacher import btoken as btoken_
from teacher import change_kinds as chgk_
from teacher import control as control_
from teacher import fight22 as fight22_
from teacher import fightnet as fightnet_
from teacher import slowplan as slowplan_
from teacher import torch_policy as TP
from teacher import tracker as tracker_
from teacher.train import aux_track30 as AT_
from teacher.train import pre_rollout30 as PR_
from teacher.train.rollout_step30 import init_rollout_state, run_net_and_draw_step
from teacher.train.setup_layout30 import head_masks, legs_cat
from teacher.train.worker30 import Fingers


def _gather_shm_steps(ctx, res):
    """Assemble obs, legs_x, rew, done, teach, aux from ShmPool slots (falling back to pipe payloads)."""
    slots = ctx.shm_pool.slots
    obs_list = [slots[w]["obs"] if r[0] is None else r[0] for w, r in enumerate(res)]
    obs = np.concatenate(obs_list)
    legs_x = legs_cat(
        [(slots[w]["legs_x"] if r[15] is None else r[15], obs_list[w]) for w, r in enumerate(res)],
        ctx.LEGS_D,
    )
    rew = np.concatenate([slots[w]["rew"] if r[1] is None else r[1] for w, r in enumerate(res)])
    done = np.concatenate([slots[w]["done"] if r[2] is None else r[2] for w, r in enumerate(res)]).astype(np.float32)
    teach = np.concatenate([slots[w]["teach"] if r[5] is None else r[5] for w, r in enumerate(res)])
    aux_list = [
        slots[w]["aux"] if r[12] is None else (r[12] if isinstance(r[12], np.ndarray) else np.zeros((len(obs_list[w]), 0), np.float32))
        for w, r in enumerate(res)
    ]
    aux = np.concatenate(aux_list)
    return obs, legs_x, rew, done, teach, aux


def _update_fight_and_practice(ctx, rs, res, pay4_, fd_, t):
    dev, E_ = ctx.dev, ctx.E_
    st_f = rs.FG_["st"]
    mv_ = rs.MINE_F & (st_f[:, 5] > 0)
    rs.FC_[8] += float(mv_.sum())
    rs.FC_[9:13] += torch.bincount(st_f[:, 0].long()[mv_].clamp(0, 4), minlength=5)[1:5].double()
    rs.FC_[13] += float((mv_ & rs.FG_["prac"]).sum())
    outv_ = mv_ & (st_f[:, 2] <= 0)
    kk_ = st_f[:, 0].long().clamp(0, 4)
    rs.FCW_.index_put_((kk_[outv_].clamp(max=3), (st_f[:, 6].long()[outv_] + 1).clamp(0, ctx.HAND_D - 1)),
                       torch.ones(int(outv_.sum()), dtype=torch.float64, device=dev), accumulate=True)
    pr_ = rs.FG_["prac"]
    if bool(pr_.any()):
        rs.FG_["pt"] = torch.where(pr_, rs.FG_["pt"] + 1, rs.FG_["pt"])
        vis_n = st_f[:, 2] > 0
        rs.FG_["met"] = rs.FG_["met"] | (pr_ & vis_n & rs.FG_["pout"])
        rs.FG_["pout"] = rs.FG_["pout"] | (pr_ & ~vis_n)
        arr_n = pr_ & (st_f[:, 1] > 0) & (st_f[:, 0].long() == rs.FG_["pk"] + 1)
        ang_ = pr_ & (rs.FG_["pk"] == 2)
        na_ = ang_ & arr_n & ~rs.FG_["parr"] & ~rs.FG_["met"]
        rs.FC_[52] += float((na_ & rs.MINE_F).sum())
        rs.FG_["ph"] = torch.where(ang_ & rs.FG_["parr"] & ~rs.FG_["met"], rs.FG_["ph"] + 1, rs.FG_["ph"])
        rs.FG_["parr"] = rs.FG_["parr"] | na_
        arr_n = arr_n & ~ang_
        died_n = pr_ & ((fd_ > 0) | (st_f[:, 5] <= 0))
        to_n = pr_ & (rs.FG_["pt"] >= rs.PFR_F)
        end_n = (arr_n | rs.FG_["met"] | died_n | to_n) & pr_
        mn_ = rs.MINE_F & pr_
        rs.FC_[14] += float((mn_ & (pay4_[:, 4] > 0)).sum())
        rs.FC_[15] += float(pay4_[:, 4][mn_].sum())
        rs.FC_[16] += float(pay4_[:, 5][mn_].sum())
        rs.FC_[17] += float(mn_.sum())
        if bool(end_n.any()):
            me_ = end_n & rs.MINE_F
            mt_e = rs.FG_["met"] & pr_
            for o_, m_e in ((20, arr_n & ~mt_e), (24, mt_e), (28, died_n & ~arr_n & ~mt_e), (32, to_n & ~arr_n & ~mt_e & ~died_n)):
                rs.FC_[o_:o_ + 4] += torch.bincount(rs.FG_["pk"][me_ & m_e], minlength=4)[:4].double()
            rs.FC_[36:40] += torch.bincount(rs.FG_["pk"][me_ & (st_f[:, 3] > 0)], minlength=4)[:4].double()
            ae_ = me_ & (rs.FG_["pk"] == 2)
            rs.FC_[53] += float(rs.FG_["ph"][ae_].sum())
            rs.FC_[54] += float((ae_ & rs.FG_["parr"] & mt_e).sum())
            rs.FC_[55] += float((ae_ & rs.FG_["parr"] & ~mt_e).sum())
            rs.FG_["prac"] = rs.FG_["prac"] & ~end_n
            rs.FG_["met"] = rs.FG_["met"] & ~end_n
            rs.FG_["pw"] = torch.where(end_n, torch.full_like(rs.FG_["pw"], -1), rs.FG_["pw"])
            rs.FG_["pend"] = end_n
        else:
            rs.FG_["pend"] = torch.zeros_like(pr_)
    else:
        rs.FG_["pend"] = torch.zeros_like(pr_)
    mo_ = rs.MINE_F & ~rs.FG_["prac"]
    rs.FC_[18] += float(pay4_[:, 4][mo_].sum())
    rs.FC_[19] += float(pay4_[:, 5][mo_].sum())
    rs.FC_[44] += float(mo_.sum())
    rs.FC_[45] += float(pay4_[:, 6][rs.MINE_F].sum())
    if rs.b_hrc is not None:
        rs.b_hrc[t] = float(rs.h2cpg_) * pay4_[:, 1].float()
        rs.b_hr[t] = pay4_[:, 0].float() + rs.b_hrc[t] + float(ctx.a.win_scale_items) * pay4_[:, 2].float()
    else:
        rs.b_hr[t] = pay4_[:, 0].float() + float(ctx.a.win_scale_items) * pay4_[:, 2].float()


def _update_held_and_plan_post(ctx, rs, res, live, d, has_snaps, t):
    dev = ctx.dev
    if not ctx.HELD:
        rs.b_live[t] = live
        return
    kf_n = torch.from_numpy((np.concatenate([r[23] for r in res])).astype(np.float32)).to(dev)
    chg_ = kf_n[:, 2] != rs.HD_["kf"][:, 2]
    rs.b_hchg[t] = chg_ & ~rs.b_hfr[t]
    dec_h = rs.b_hfr[t] | chg_
    mine_h = (~ctx.snap_players) if has_snaps else torch.ones(ctx.N, dtype=torch.bool, device=dev)
    rs.HD_CNT += torch.stack([
        mine_h.sum(), (mine_h & rs.b_hon[t]).sum(), (mine_h & rs.b_hon[t] & (live > 0)).sum(),
        (mine_h & rs.b_hon[t] & (live > 0) & rs.b_hfr[t]).sum(), (mine_h & rs.b_hon[t] & (live > 0) & chg_ & ~rs.b_hfr[t]).sum(),
    ]).float()
    if ctx.PLAN is not None and not ctx.PLAN_OFF[0]:
        try:
            tg_n = kf_n[:, 2].long().clamp(0, rs.NI_H - 1)
            if len(rs.PBK_["seat"]):
                al_ = rs.PBK_["alive"]
                cut_ = rs.b_hfr[t][rs.PBK_["seat"]]
                bk_ = al_ & ~cut_ & (tg_n[rs.PBK_["seat"]] == rs.PBK_["old"])
                rs.PBK_["back"] = rs.PBK_["back"] | bk_
                rs.PBK_["alive"] = al_ & ~cut_ & ~bk_ & ((t - rs.PBK_["t0"]) < 80)
            ev_p = mine_h & rs.b_hon[t] & (live > 0) & chg_ & ~rs.b_hfr[t]
            if ev_p.any():
                se_ = torch.nonzero(ev_p, as_tuple=True)[0]
                old_ = rs.HD_["kf"][se_, 2].long().clamp(0, rs.NI_H - 1)
                kfo_ = rs.HD_["kf"][se_]
                nws_ = (kfo_[:, 1] > 0) | (kfo_[:, 5] < 1.0) | (kfo_[:, 6] < 1.0)
                agp_ = rs.PL_[se_, 0].gather(1, tg_n[se_][:, None]).squeeze(1) < rs.PL_[se_, 0].gather(1, old_[:, None]).squeeze(1)
                rs.PCH_ += torch.stack([torch.tensor(float(len(se_)), device=dev), nws_.sum().float(), agp_.sum().float(), torch.zeros((), device=dev)])
                rs.PBK_ = dict(
                    seat=torch.cat([rs.PBK_["seat"], se_]), old=torch.cat([rs.PBK_["old"], old_]),
                    t0=torch.cat([rs.PBK_["t0"], torch.full_like(se_, t)]),
                    back=torch.cat([rs.PBK_["back"], torch.zeros_like(se_, dtype=torch.bool)]),
                    alive=torch.cat([rs.PBK_["alive"], torch.ones_like(se_, dtype=torch.bool)]),
                )
        except Exception:
            ctx.plan_fail()
        if not ctx.PLAN_OFF[0] and not ctx.CK_OFF[0]:
            try:
                rs.CK_S = chgk_.frame(rs.CK_S, rs.CK_NB, rs.PBK_, t, t % ctx.BK == 0, rs.HD_["kf"],
                                      kf_n[:, 2].long().clamp(0, rs.NI_H - 1),
                                      mine_h & rs.b_hon[t] & (live > 0) & chg_ & ~rs.b_hfr[t],
                                      mine_h & rs.b_hon[t] & (live > 0) & ~rs.b_hfr[t],
                                      lambda s_: chgk_.plan_top(rs.PL_[s_, 0], None, 0.0, 0.0))
            except Exception:
                ctx.ck_fail()
    ev_f = rs.b_hon[t] & (live > 0) & dec_h & rs.MINE_F & ~rs.b_rdx[t]
    if bool(ev_f.any()):
        em_ = torch.nonzero(ev_f, as_tuple=True)[0]
        la_e = rs.FG_["levadd"][em_]
        it_e = rs.FG_["it"][em_].float().clone()
        it_e[:, int(ctx.E_.EN_INTENT)] = it_e[:, int(ctx.E_.EN_INTENT)] - la_e
        rs.FEV_.append(dict(t=t, i=em_, pick=rs.b_act[t, em_, ctx.I_HEAD].long(), lp=rs.b_lpi[t][em_].float(),
                            it=it_e, la=la_e, g=torch.full((len(em_),), rs.LV_G, device=dev), draw=rs.b_hfr[t][em_]))
    live = torch.where(rs.b_hon[t], live * dec_h.float(), live)
    live = torch.where(rs.b_fpr[t], torch.zeros_like(live), live)
    rs.HD_["kf"] = kf_n
    rs.HD_["te"] = torch.from_numpy(np.concatenate([r[3]["trip_end"][0] for r in res])).to(dev) | rs.FG_["pend"]
    rs.b_live[t] = live


def _finalize_logp_and_masks(ctx, rs, res, act, ds, lps, has_snaps, t):
    dev = ctx.dev
    ks_ = torch.from_numpy((np.concatenate([r[3]["key_set"][0] for r in res])).astype(np.int64)).to(dev)
    dec, live, ll, lo = rs.b_dec[t], rs.b_live[t], rs.b_ll[t], rs.b_lo[t]
    jcode = rs._jcode
    av_ = TP.jump_only(act[:, ctx.V_HEAD], jcode)
    rs.b_act[t, :, ctx.V_HEAD] = av_.to(rs.b_act.device)
    lps[ctx.V_HEAD] = ds[ctx.V_HEAD].log_prob(av_)
    for c_, j_ in enumerate(ctx.KS_HEADS):
        v_ = rs.b_act[t, :, j_].to(dev)
        if j_ == ctx.V_HEAD:
            rs.KS_BAD[1] += (jcode != 1).sum()
        one_ = ks_[:, c_] == (torch.ones_like(v_) << v_.clamp(0, ctx.ACTION_DIMS[j_] - 1))
        rs.KS_BAD[0] += (((ks_[:, c_] >> v_.clamp(0, ctx.ACTION_DIMS[j_] - 1)) & 1) == 0).sum()
        cv_ = torch.where(one_, v_, TP.KS_CODE + ks_[:, c_])
        rs.b_act[t, :, j_] = cv_.to(rs.b_act.device)
        lps[j_] = ds[j_].log_prob(cv_)
        lm_ = (~ctx.snap_players) if has_snaps else torch.ones_like(one_)
        rs.KS_N[c_] += torch.stack([(lm_ & one_).sum(), (lm_ & (ks_[:, c_] == (1 << ctx.ACTION_DIMS[j_]) - 1)).sum(), lm_.sum()]).double()
    if ctx.WCR:
        rs.b_lpw[t] = lps[ctx.HAND_HEAD]
    if ctx.FCR:
        rs.b_lpf[t] = lps[5]
    _rd_t0 = rs.b_rdr[t].float() if rs.b_rdr is not None else None
    _rd_hm = (_rd_t0, rs.b_rce[t].float(), rs.b_rcr[t].float()) if ctx.MOVE25_ON else _rd_t0
    rs.b_logp[t] = sum(
        lp_ if m_ is None else lp_ * m_
        for lp_, m_ in zip(lps, head_masks(ctx, dec, live, ll, lo, act, rs.b_so[t], lt=live, wl=None, wd=None, rd=_rd_hm))
    )
    rs.b_lr[t] = torch.from_numpy(np.concatenate([r[16] for r in res])).to(dev)
    with torch.no_grad():
        rs.b_llp[t] = TP.legs_lp(rs._lgl, rs.b_lr[t], dec, lo)[0]
    rs.b_logp[t] = rs.b_logp[t] + rs.b_llp[t]


def rollout(ctx, net, onet, C, upd, keep_raw, has_snaps, opp_ns, stop=None, opp_vg=0.0):
    """Run one T-frame rollout, mutating `C` carry in place and returning rollout buffers/metrics."""
    dev, pipes, T, BK, E_ = ctx.dev, ctx.pipes, ctx.T, ctx.BK, ctx.E_
    SNAP_IDX = ctx.SNAP_IDX
    rs = init_rollout_state(ctx, net, onet, C, upd, has_snaps, opp_ns)
    t_roll = time.time()
    for t in range(T):
        if stop is not None and stop.is_set():
            return None
        tp0_ = time.perf_counter()
        act, ds, lps, tpay_, an, bt_ = run_net_and_draw_step(ctx, rs, net, onet, upd, t, keep_raw, has_snaps, opp_ns)
        tp1_ = time.perf_counter()
        rs.RP_["net"] += tp1_ - tp0_
        fsn_ = torch.nn.functional.pad(rs.FG_["levadd"].clamp(-5.0, 5.0)[:, None], (0, 3)).cpu().numpy() if t % BK == 0 else None
        with torch.no_grad():
            xl_ = torch.from_numpy(rs.legs_x).to(dev)
            lgl_ = TP.legs_fwd(net, xl_) if getattr(net, "legs", None) is not None else torch.zeros((ctx.N, 17), dtype=torch.float32, device=dev)
            if has_snaps and len(SNAP_IDX) > 0 and getattr(onet, "legs", None) is not None:
                lgl_ = lgl_.clone()
                lgl_[SNAP_IDX] = TP.legs_fwd(onet, xl_[SNAP_IDX])
        rs._lgl = lgl_
        rs.b_lx[t] = torch.from_numpy(rs.legs_x)
        lgn_ = lgl_.float().cpu().numpy()
        tp2_ = time.perf_counter()
        rs.RP_["legs_net"] += tp2_ - tp1_
        for w_, p in enumerate(pipes):
            w0, w1 = ctx.w_off[w_], ctx.w_off[w_ + 1]
            p.send(("step", (an[w0:w1], lgn_[w0:w1], rs.TOK_.answer_rows(w0, w1), (t + 1) % BK == 0,
                             fsn_[w0:w1] if fsn_ is not None else None)))
        tp3_ = time.perf_counter()
        rs.RP_["send"] += tp3_ - tp2_
        res = [p.recv() for p in pipes]
        tp4_ = time.perf_counter()
        rs.RP_["wait"] += tp4_ - tp3_
        rs.obs, rs.legs_x, rew_np, done_np, rs.teach, rs.aux = _gather_shm_steps(ctx, res)
        rs.rdr_np = np.concatenate([r[3]["rdr"][0] for r in res]).astype(np.int8)
        if ctx.W24_ON:
            rs.w24_np = np.concatenate([r[3]["w24"][0] for r in res]) if "w24" in res[0][3] else np.zeros((ctx.N, ctx.W24_N), np.float16)
        rs.b_rew[t] = torch.from_numpy(rew_np).to(dev)
        rs.FG_["st"] = torch.from_numpy(np.concatenate([r[3]["fg"][0] for r in res])).to(dev)
        pay4_ = torch.from_numpy(np.concatenate([r[3]["pay4"][0] for r in res])).to(dev)
        rs.FPAY_[t] = pay4_[rs.MI_F][:, :3]
        rs.LVF_[2] += float(pay4_[rs.MI_F][:, 4].sum())
        if "fgf" in res[0][3]:
            rs.FG_["F"] = fight22_.cat([r[3]["fgf"][0] for r in res])
            rs.FG_["has"] = torch.from_numpy(rs.FG_["F"]["has"][:, :9]).to(dev)
        rs.O22_NOW = np.concatenate([r[3]["o22"][0] for r in res])
        fd_ = torch.from_numpy(done_np).to(dev)
        rs.FDN_[t] = fd_[rs.MI_F]
        _update_fight_and_practice(ctx, rs, res, pay4_, fd_, t)
        if tpay_ is not None:
            rs.b_rew[t] += tpay_
        rs.b_rl[t] = torch.from_numpy(np.concatenate([r[11] for r in res])).to(dev)
        d = fd_
        rs.b_done[t] = d
        rs.FING_ = Fingers([r[3]["fingers"][0] for r in res])
        rs.DRES_ = (d > 0) | (rs.FG_["st"][:, 5] <= 0)
        wp_ = torch.from_numpy(np.concatenate([r[20] if r[20] is not None else np.zeros((len(r[2]), 3), np.float32) for r in res]))
        ctx.WV_ST[0].frame(wp_[:, 0], wp_[:, 1], wp_[:, 2] > 0)
        live = torch.from_numpy((np.concatenate([r[6] for r in res])).astype(np.float32)).to(dev)
        _update_held_and_plan_post(ctx, rs, res, live, d, has_snaps, t)
        rs.b_iteach[t] = torch.from_numpy(np.concatenate([r[7] for r in res])).to(dev)
        jcode = torch.from_numpy((np.concatenate([r[8] for r in res])).astype(np.float32)).to(dev).long()
        rs._jcode = jcode
        rs.b_dec[t] = (jcode == 1).float()
        rs.b_ll[t] = torch.from_numpy((np.concatenate([r[9] for r in res])).astype(np.float32)).to(dev)
        rs.b_lo[t] = torch.from_numpy((np.concatenate([r[10] for r in res])).astype(np.float32)).to(dev)
        rs.b_so[t] = torch.from_numpy((np.concatenate([r[17] for r in res])).astype(np.float32)).to(dev)
        rs.b_lab[t] = torch.from_numpy(np.concatenate([r[13] for r in res])).to(dev)
        _finalize_logp_and_masks(ctx, rs, res, act, ds, lps, has_snaps, t)
        rs.scr = torch.from_numpy((np.concatenate([r[4] for r in res])).astype(np.float32)).to(dev)
        rs.rjl = np.concatenate([r[18] if r[18] is not None else np.zeros(len(r[2]), np.int8) for r in res]).astype(np.int8)
        fr_l = torch.from_numpy(np.ascontiguousarray(rs.aux[:, list(E_.AUX_COLS).index("frag")] > 0.5)).to(dev)
        rs.FG_["fsince"] = torch.where(fr_l, torch.zeros_like(rs.FG_["fsince"]), rs.FG_["fsince"] + 1.0)
        rs.LVF_[0] += float((rs.MINE_F & (rs.FG_["st"][:, 5] > 0)).sum())
        rs.LVF_[1] += float((rs.MINE_F & fr_l).sum())
        rs.LVF_[3] += float((rs.MINE_F & (rs.FG_["st"][:, 5] > 0) & (rs.HD_["kf"][:, 2].long() == int(E_.EN_INTENT))).sum())
        rs.h = rs.h * (1.0 - d)[:, None]
        rs.h_opp = rs.h_opp * (1.0 - d)[:, None]
        if rs.BS_ is not None:
            rs.BS_.reset(d)
        if rs.TOK_ is not None:
            rs.TOK_.reset(d.cpu().numpy())
        if ctx.H2S is not None:
            ctx.H2S.reset(d)
            ctx.H2O.reset(d)
        if rs.PIH_PLAY:
            rs.PL_ = torch.where((d > 0)[:, None, None], rs.PU_, rs.PL_)
        for w_, r in enumerate(res):
            for k, v in r[3].items():
                if isinstance(v, list):
                    continue
                if not ctx.w_move[w_]:
                    rs.agg[k] = rs.agg.get(k, 0) + v
                if k in ctx.MAP_KEYS:
                    am_ = rs.agg_map.setdefault(ctx.w_map[w_], {})
                    am_[k] = am_.get(k, 0) + v
            for tr_ in r[3].get("way_trips", ()):
                rs.trips.append((ctx.w_map[w_], int(tr_[0]), int(tr_[1]), tr_[2:]))
            for mk, ek in zip(r[3]["match_of_kill"], r[3]["even_kill"]):
                if mk >= ctx.w_match[w_] // 2:
                    rs.lk[0 if ek else 1] += 1
        rs.RP_["gather"] += time.perf_counter() - tp4_
    for p in pipes:
        p.send(("times", None))
    tw_all_ = [p.recv() for p in pipes]
    RP_ = {k_: round(v_, 2) for k_, v_ in rs.RP_.items()}
    for k_ in ("step", "legs_prep", "send", "idle"):
        v_ = [float(x_.get(k_, 0.0)) for x_ in tw_all_]
        RP_["worker_" + k_] = [round(float(np.mean(v_)), 2), round(float(np.max(v_)), 2)] if v_ else None
    with torch.no_grad():
        btT_ = None
        if rs.TOK_ is not None:
            st_ = rs.TOK_.state()
            rs.TOK_.see(rs.obs)
            btT_ = torch.from_numpy(rs.TOK_.features(*btoken_.pose_from_aux(rs.aux, rs.AUXC_))).to(dev).float()
            rs.TOK_.load(st_)
        xT_ = torch.from_numpy(PR_.norm(ctx, rs.obs)).to(dev)
        lgT_, vT_, hT_ = net.step(xT_, rs.h, xl=torch.from_numpy(rs.legs_x).to(dev) if ctx.UNI_ON else None,
                                  bt=btT_, g2=ctx.H2S.adds(net.head2) if ctx.H2 else None)
        if rs.FG_["F"] is not None:
            htr_f = net.head2.trk.trunk(tracker_.inp(ctx.TRK_L, rs.BS_.s, xT_))
            xr_f = fightnet_.raw_lever(ctx.FL, rs.BS_.s, tracker_.readable(net.head2.trk.l3(htr_f)), xT_,
                                       torch.log_softmax(lgT_[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float(), -1),
                                       ctx.H2S.s, hT_[:, :ctx.H], rs.HD_["kf"][:, 2].long(), rs.HD_["kf"][:, 0], torch)
            rs.FV_[rs.J_F] = ctx.FN_ACT(fightnet_.norm_in(ctx.FL, xr_f, torch))[1][rs.MI_F].float()
        else:
            rs.FV_[rs.J_F] = rs.FV_[rs.J_F - 1]
        if ctx.H2:
            from teacher import head2 as head2_
            rs.b_vh[T] = head2_.value(net.head2, ctx.H2S.s, hT_)
        if ctx.MOVE25_ON:
            rT_ = torch.from_numpy((np.asarray(rs.rdr_np) == 3) | (np.asarray(rs.rdr_np) == 4)).to(dev)
            vT_ = torch.where(rT_, net.vr(net.zl).squeeze(-1), vT_)
        rs.b_val[T] = vT_
        rs.b_val2[T] = net.v2(net.zl)
    rs.b_aux[T] = torch.from_numpy(rs.aux)
    rs.b_bel[T] = torch.from_numpy(np.ascontiguousarray(rs.obs[:, ctx.BEL_IX], dtype=np.float32))
    ctx.TRK_G[0] = ctx.TRK_G0[upd] + T
    TRK_NB = TRK_CB = TRK_CT = None
    if not ctx.O22_OFF[0]:
        try:
            TRK_NB, TRK_CB, TRK_CT = AT_.o22_tracker_rows(ctx, ctx.TRK_G0[upd], rs.b_aux, rs.b_done, T, rs.O22_IX)
        except Exception:
            ctx.o22_fail()
    ctx.TRK_G0.pop(upd, None)
    C["o22now"] = rs.O22_NOW
    ctl_b = None
    if ctx.CTL_ON:
        ctx.CTL_G[0] = ctx.CTL_G0[upd] + T
        ctl_b = control_.batch(ctx.CTL_RING[0], ctx.CTL_G0[upd], rs.b_aux, ctx.TRK_IX, int(ctx.CTL_L["horizon"]))
        ctx.CTL_G0.pop(upd, None)
    t_done = time.time()
    C.update(obs=rs.obs, teach=rs.teach, hand=rs.hand, aux=rs.aux, legs_x=rs.legs_x, scr=rs.scr, h=rs.h, h_opp=rs.h_opp,
             rjl=rs.rjl, rjc=rs.rjc, fing=rs.FING_, dice_z=rs.DZ_, dice_reset=rs.DRES_, rdr=rs.rdr_np)
    if ctx.W24_ON:
        C["w24"] = rs.w24_np
    HELD_R = (rs.HG_PLAY, [float(x_) for x_ in rs.HD_CNT.cpu()]) if ctx.HELD else None
    if ctx.HELD:
        C["hd"] = rs.HD_
    PULL_R = PLAN_ROWS = PLAN_R = None
    if rs.PIH_PLAY:
        C["pl"], C["pj"] = rs.PL_, rs.PJ0_ + T // BK
        PULL_R = dict(g=rs.PG_PLAY, h=rs.PH_, g_opp=rs.PG_OPP, floor=rs.PFL_)
    if rs.PIH_PLAY and not ctx.PLAN_OFF[0]:
        try:
            t_pl = time.time()
            with torch.no_grad():
                lab_p = slowplan_.labels(rs.b_pf, rs.b_done[:T], rs.b_prow, ctx.PLAN_L["horizons"], BK)
            S_l, P_l, Y_l, H_l = [], [], [], []
            for h_i, (jj_p, ii_p, yy_p) in enumerate(lab_p):
                S_l.append(rs.b_ps[jj_p, ii_p].half().cpu())
                P_l.append(rs.b_pf[jj_p, ii_p].half().cpu())
                Y_l.append(yy_p.half().cpu())
                H_l.append(torch.full((len(yy_p),), h_i, dtype=torch.int8))
            PLAN_ROWS = dict(S=torch.cat(S_l), P=torch.cat(P_l), Y=torch.cat(Y_l), H=torch.cat(H_l), secs=time.time() - t_pl)
            sm_p = float(rs.HD_CNT[1]) / 2400.0
            full_ = rs.PBK_["t0"] <= (T - 1 - 80)
            PLAN_R = dict(
                hz={}, loss=None, rows=int(len(PLAN_ROWS["Y"])), secs=None,
                pull_changes_min={str(k_p): round(float(rs.PCF_N[k_i]) / max(sm_p, 1e-9), 3) if sm_p > 0 else None for k_i, k_p in enumerate(rs.PK_)},
                held_min=round(sm_p, 3),
                changes=dict(n=int(rs.PCH_[0]), back_2s=round(float((rs.PBK_["back"] & full_).sum()) / max(1.0, float(full_.sum())), 4),
                             n_2s=int(full_.sum()), news=round(float(rs.PCH_[1]) / max(1.0, float(rs.PCH_[0])), 4),
                             against_plan=round(float(rs.PCH_[2]) / max(1.0, float(rs.PCH_[0])), 4)),
            )
            if not ctx.CK_OFF[0]:
                try:
                    PLAN_R["changes"].update(chgk_.summary(rs.CK_S, rs.CK_NB, rs.PBK_, rs.PCH_, T, BK, sm_p, "fast"))
                except Exception:
                    ctx.ck_fail()
                    PLAN_R["changes"]["kinds_off"] = True
            else:
                PLAN_R["changes"]["kinds_off"] = True
        except Exception:
            ctx.plan_fail()
    rs.agg["key_sets"] = rs.KS_N.cpu().numpy().reshape(-1)
    kb_ = rs.KS_BAD.cpu().numpy()
    assert kb_[0] == 0 and kb_[1] == 0, "--key-sets: {} key sets without his own draw, {} frames not a reading of the left hand".format(*kb_)
    FGR_ = dict(
        X=rs.FX_, V=rs.FV_.cpu(), pay=rs.FPAY_.cpu(), done=rs.FDN_.cpu(),
        ev=({k_: (torch.cat([torch.full((len(e_["i"]),), e_["t"], dtype=torch.long) for e_ in rs.FEV_]) if k_ == "t" else torch.cat([e_[k_] for e_ in rs.FEV_]).cpu()) for k_ in rs.FEV_[0]} | {"seat": rs.SI_F[torch.cat([e_["i"] for e_ in rs.FEV_])].cpu()}) if rs.FEV_ else {},
        mine=rs.MI_F.cpu(), nm=rs.NM_F, lever=True, rdr=rs.FRD_,
        pas={k_: (torch.cat(v_) if v_ else None) for k_, v_ in rs.FPS_.items()}, cnt=rs.FC_.cpu().numpy(), sz=rs.FSZ_.cpu().numpy(),
        lvc=rs.LVC_.cpu().numpy(), lvf=rs.LVF_.cpu().numpy(), lvmax=float(rs.LVMAX_),
        dials=dict(LEV_G=rs.LV_G, league_fight=bool(rs.FGO_), league_lev_g=float(ctx.FN_OPP_D[0]) if rs.FGO_ else 0.0), b_lev=rs.b_lev,
    )
    return dict(
        b_hr=rs.b_hr, b_obs=rs.b_obs, b_hq=rs.b_hq, b_rl=rs.b_rl, b_val2=rs.b_val2, b_act=rs.b_act, b_logp=rs.b_logp,
        b_val=rs.b_val, b_rew=rs.b_rew, b_done=rs.b_done, b_w=rs.b_w, b_live=rs.b_live, b_dec=rs.b_dec, b_ll=rs.b_ll,
        b_so=rs.b_so, b_lo=rs.b_lo, b_lx=rs.b_lx, b_lr=rs.b_lr, b_rdr=rs.b_rdr, b_rce=rs.b_rce, b_rcr=rs.b_rcr,
        b_llp=rs.b_llp, b_lab=rs.b_lab, b_iteach=rs.b_iteach, b_teach=rs.b_teach, b_aux=rs.b_aux, b_ht=rs.b_ht,
        b_bel=rs.b_bel, b_ev=None, b_wg=None, b_wb=None, b_hand=rs.b_hand, b_rj=rs.b_rj, b_rjc=rs.b_rjc, ctl_b=ctl_b,
        fod_b=None, spr_b=None, h0=rs.h0, raw=rs.raw, agg=rs.agg, agg_map=rs.agg_map, lk=rs.lk, trips=rs.trips,
        b_wd=None, keep_raw=keep_raw, t_roll=t_roll, t_done=t_done, RP=RP_, trk=AT_.trk_stats_end(ctx, rs.TS_, rs.TK_),
        bs0=rs.bs0, b_btok=rs.b_btok, btg=rs.btg_, rfg=rs.rfg_, sfg=float(C.get("sfg", 0.0)), bfg=rs.bfg_,
        b_u2=rs.b_u2, b_vh=rs.b_vh, b_lpi=rs.b_lpi, h2s0=rs.h2s0, b_lpw=rs.b_lpw, b_lpf=rs.b_lpf,
        h2g=float(net.head2.gate) if ctx.H2 else 0.0, h2m=float(net.head2.mix) if ctx.H2 else 0.0, wv=ctx.WV_ST[0].take(),
        plan=PLAN_R, held=HELD_R, b_pull=rs.b_pull, pull=PULL_R, plan_rows=PLAN_ROWS, b_xp=rs.b_xp,
        trk_nb=TRK_NB, trk_cb=TRK_CB, trk_ct=TRK_CT, b_hfr=rs.b_hfr if ctx.HELD else None,
        b_hchg=rs.b_hchg if ctx.HELD else None, b_prf=rs.b_prf, fg=FGR_, b_hrc=rs.b_hrc, b_w24=rs.b_w24,
        cfg=rs.cfg_, w24g=rs.w24g_, lyg=rs.lyg_, lygg=rs.lygg_, llf=rs.llfg_, h2cpg=rs.h2cpg_,
        h2a=float(net.head2.add) if ctx.H2 else 1.0, mbl=float(C.get("mbl", 0.0)), uf=float(C.get("uf", 0.0)),
        lpy=float(C.get("lpy", 0.0)), lsf=float(C.get("lsf", 0.0)), tmg=float(C.get("tmg", 1.0)),
        lsm=float(C.get("lsm", 0.0)), dtf=C.get("dtf"), b_kp=rs.b_kp, d30=rs.D30_, dice_ms=rs.DMEM_, h2_cpay=rs.h2cpg_,
    )
