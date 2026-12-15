"""The item picker's tracker: its rows from the rings (o22_tracker_rows) and its lesson; the brain readouts' per-frame
stats (trk_frame); 3.0d's per-frame readouts (d30_frame). Reads ctx and the rollout's buffers."""
import sys
import time

import numpy as np
import torch

from teacher import track as track_
from teacher import track_z as trz_
from teacher import tracker as tracker_


def _zonemap():
    from game import zonemap as zonemap_                    # (the game's own: one module, game/zonemap.py)
    return zonemap_

TRK_BINS = ("in_view", "0-2s", "2-5s", "5-10s", "10s+", "unseen_since_spawn")
TRZ_FAR = 600.0
TRZ_RB = 10
EB_EDGES = np.array([-75.0, -25.0, 25.0, 75.0])


def o22_edge_bin(o22, foe):
    h_, a_ = np.maximum(o22[:, 0], 0.0), np.maximum(o22[:, 1], 0.0)
    eff_ = np.minimum(h_ + a_, 3.0 * h_)
    return np.digitize(eff_ - eff_[foe], EB_EDGES).astype(np.int64)


def o22_tracker_rows(ctx, g0, b_aux_, b_done_, T_, IX):
    """(2.2a/b) gather completed near-window and in-control tracker rows."""
    H_, W_, N = ctx.TRK_HIST[0], int(ctx.TRK_L["width"]), ctx.N
    foe_ = torch.from_numpy(np.arange(N) ^ 1)
    dn_ = b_done_[:T_].cpu() > 0
    died_ = b_aux_[1:T_ + 1, :, IX["died"]].float() > 0.5
    con_ = b_aux_[1:T_ + 1, :, IX["en_in_view"]].float() > 0.5
    ev_ = died_.to(torch.uint8) | (died_[:, foe_].to(torch.uint8) << 1) | (con_.to(torch.uint8) << 2) | ((dn_ & ~died_).to(torch.uint8) << 3)
    fo_ = torch.stack([b_aux_[:T_, :, IX["fo_win"]], b_aux_[:T_, :, IX["fo_lose"]]], -1).float().round().clamp(-1, 1).to(torch.int8)
    ct_ = b_aux_[:T_, :, IX["ctl_lab"]].half()
    for t_ in range(T_):
        H_.put(g0 + t_, ev_[t_], fo_[t_], ct_[t_])
    hn_ = int(ctx.TRK_L["h_near"])
    X_, Y_, M_, RU_, SE_, Q_, I_ = [], [], [], [], [], [], []
    for q_ in range(g0 - hn_, g0 + T_ - hn_):
        if not ctx.TRK_RING[0].kept(q_) or q_ < 0 or not H_.has(q_, q_ + hn_):
            continue
        row_ = ctx.TRK_RING[0].get(q_)
        if row_ is None:
            continue
        row_ = row_.float()
        yb_, mb_ = tracker_.near_labels(H_, q_, ctx.TRK_L["win_f"], int(ctx.TRK_L["fight_d"]))
        me_al_, en_al_ = row_[:, W_ + 5] > 0.5, row_[:, W_ + 6] > 0.5
        y_ = torch.zeros(N, len(tracker_.OUTS))
        m_ = torch.zeros(N, len(tracker_.OUTS), dtype=torch.bool)
        y_[:, :tracker_.NB], m_[:, :tracker_.NB] = yb_, mb_ & me_al_[:, None]
        y_[:, tracker_.ENH], y_[:, tracker_.ENA] = row_[:, W_:W_ + 1], row_[:, W_ + 1:W_ + 2]
        m_[:, tracker_.ENH] = (me_al_ & en_al_)[:, None]
        m_[:, tracker_.ENA] = (me_al_ & en_al_)[:, None]
        k_ = m_.any(1)
        if getattr(ctx, "G30_REAL_S", None) is not None:      # (3.0g H1) the tracker's rows of real matches' seats only
            k_ = k_ & ctx.G30_REAL_S.cpu()
        if not bool(k_.any()):
            continue
        X_.append(row_[k_, :W_].half())
        Y_.append(y_[k_])
        M_.append(m_[k_])
        RU_.append(row_[k_, W_ + 2:W_ + 4])
        SE_.append(row_[k_, W_ + 4])
        Q_.append(torch.full((int(k_.sum()),), q_, dtype=torch.long))
        I_.append(torch.nonzero(k_, as_tuple=True)[0])
    nb_ = dict(X=torch.cat(X_), Y=torch.cat(Y_), M=torch.cat(M_), rule=torch.cat(RU_),
               seen=torch.cat(SE_), q=torch.cat(Q_), i=torch.cat(I_)) if X_ else None
    cd_ = int(ctx.TRK_L["ctl_d"])
    XC_, YC_, MC_, ctt_ = [], [], [], {}
    for t_ in range(T_):
        g_ = g0 + t_ - cd_
        if g_ < 0:
            continue
        if ctx.TRK_RING[0].kept(g_):
            ctt_[g_] = b_aux_[t_, :, IX["ctl_lab"]].half().clone()
        oc_ = ctx.TRKC_RING[0].get(g_)
        br_ = ctx.CTL_RING[0].get(g_) if ctx.CTL_RING[0] is not None else None
        if oc_ is None or br_ is None:
            continue
        yc_ = torch.stack([b_aux_[t_, :, IX[c_]] for c_ in ("ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")], -1).float()
        k_ = (yc_ >= 0).any(1)
        if not bool(k_.any()):
            continue
        y_ = torch.zeros(N, len(tracker_.OUTS))
        m_ = torch.zeros(N, len(tracker_.OUTS), dtype=torch.bool)
        y_[:, tracker_.CTL], m_[:, tracker_.CTL] = yc_.clamp(min=0.0), yc_ >= 0
        XC_.append(torch.cat([br_[k_, :int(ctx.TRK_L["bel"])].float(), oc_[k_].float()], 1).half())
        YC_.append(y_[k_])
        MC_.append(m_[k_])
    cb_ = dict(X=torch.cat(XC_), Y=torch.cat(YC_), M=torch.cat(MC_)) if XC_ else None
    return nb_, cb_, ctt_


# ---- (3.0f S4b) the tracker's new readouts' labels (teacher/tracker.py OUTS30F): those of the moment kept per ring row when the row is
# kept (trk30f_put_now, by the rollout at the row's frame: its aux row), those of the next 5 s from a ring of frames (ctx.TRK30F_HIST, a
# tracker.History30f as long as the near ring, h_near + 1 frames), made for the rows o22_tracker_rows gives (trk30f_rows). The frame g of the
# ring is the frame read at g (the rollout's aux row t, g = g0 + t); its round's end is the done of the step into it


def trk30f_put_now(ctx, g, aux_row):
    """at a kept tracker row's frame g: the labels of the moment from that frame's aux rows [N, C] (numpy)"""
    Y_, M_ = tracker_.now30f(aux_row, ctx.TRK_IX)
    ctx.TRK30F_NOW[int(g)] = (torch.from_numpy(Y_).half(), torch.from_numpy(M_))


def trk30f_rows(ctx, g0, b_aux_, b_done_, T_, nb_):
    """this rollout's frames into the ring, and the new readouts' labels of the rows nb_ (o22_tracker_rows' near rows: q, i) ->
    (Y30 [R, len(OUTS30F)] float32, M30 bool) or None"""
    H_ = ctx.TRK30F_HIST
    dprev_ = ctx.TRK30F_LASTDONE if ctx.TRK30F_LASTDONE is not None else torch.zeros(ctx.N, dtype=torch.bool)
    for t_ in range(T_):
        H_.put(g0 + t_, b_aux_[t_], ctx.TRK_IX, dprev_)
        dprev_ = b_done_[t_].cpu() > 0
    ctx.TRK30F_LASTDONE = dprev_
    if nb_ is None:
        return None
    Rn_ = len(nb_["q"])
    Y_ = torch.zeros(Rn_, len(tracker_.OUTS30F))
    M_ = torch.zeros(Rn_, len(tracker_.OUTS30F), dtype=torch.bool)
    W_ = int(tracker_.FIGHT_W)
    for q_ in torch.unique(nb_["q"]).tolist():
        s_ = torch.nonzero(nb_["q"] == q_, as_tuple=True)[0]
        i_ = nb_["i"][s_]
        now_ = ctx.TRK30F_NOW.get(int(q_))
        if now_ is not None:
            Y_[s_], M_[s_] = now_[0][i_].float(), now_[1][i_]
        if H_.has(q_, q_ + W_ + 1):
            yn_, mn_ = tracker_.near30f(H_, q_, W_)
            for j_ in (tracker_.X_DEALT, tracker_.X_TAKEN, tracker_.X_MARGIN):
                Y_[s_, j_], M_[s_, j_] = yn_[i_, j_], mn_[i_, j_]
    for g_ in [g_ for g_ in ctx.TRK30F_NOW if g_ < g0 - 2 * ctx.T - int(ctx.TRK_L["h_near"])]:
        del ctx.TRK30F_NOW[g_]
    return Y_, M_


def o22_part(ctx, name):
    e_ = sys.exc_info()[1]
    if isinstance(e_, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e_).lower():
        ctx.O22_PARTOFF.add(name)
        if ctx.dev.type == "cuda":
            torch.cuda.empty_cache()
        print("MAJOR PROBLEM: OUT OF MEMORY in 2.2a's {}: {}".format(name, str(e_)[:300]), flush=True)
    else:
        ctx.o22_fail()


def o22_tracker_learn(ctx, R):
    """(2.2a/b) score and train head2.trk."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    t0_ = time.time()
    st_ = ctx.O22_ST[0] if ctx.O22_ST[0] is not None else {}
    nb_, cb_, ct_ = R.get("trk_nb"), R.get("trk_cb"), R.get("trk_ct")
    acc_ = tracker_.Acc()
    if ct_:
        ctx.TRK_CTLT.update(ct_)
    Xs_, Ys_, Ms_ = [], [], []

    def add_q(split_, P_, Y_, M_, RU_, SE_):
        for wh_, c_, sl_ in (("health", 0, tracker_.ENH), ("armor", 1, tracker_.ENA)):
            m_ = M_[:, sl_.start]
            if bool(m_.any()):
                acc_.add_q(split_, wh_, P_[m_][:, sl_].numpy(), Y_[m_, sl_.start].numpy(), RU_[m_, c_].numpy(), SE_[m_].numpy())

    if nb_ is not None:
        P_ = tracker_.predict(pol.head2.trk, nb_["X"], dev)
        acc_.add_b("all", P_[:, :tracker_.NB].numpy(), nb_["Y"][:, :tracker_.NB].numpy(), nb_["M"][:, :tracker_.NB].numpy())
        add_q("all", P_, nb_["Y"], nb_["M"], nb_["rule"], nb_["seen"])
        for q_ in torch.unique(nb_["q"]).tolist():
            s_ = nb_["q"] == q_
            ctx.TRK_PEND[int(q_)] = dict(i=nb_["i"][s_], P=P_[s_].half(), Y=nb_["Y"][s_].half(),
                                         M=nb_["M"][s_], rule=nb_["rule"][s_].half(), seen=nb_["seen"][s_].half())
        Xs_.append(nb_["X"])
        Ys_.append(nb_["Y"])
        Ms_.append(nb_["M"])
    if cb_ is not None:
        P_ = tracker_.predict(pol.head2.trk, cb_["X"], dev)
        acc_.add_b("all", P_[:, :tracker_.NB].numpy(), cb_["Y"][:, :tracker_.NB].numpy(), cb_["M"][:, :tracker_.NB].numpy())
        kn_ = cb_["M"][:, 0]
        for sp_, m_ in (("in", kn_ & (cb_["Y"][:, 0] > 0.5)), ("out", kn_ & (cb_["Y"][:, 0] < 0.5))):
            acc_.add_b(sp_, P_[m_, :tracker_.NB].numpy(), cb_["Y"][m_, :tracker_.NB].numpy(), cb_["M"][m_, :tracker_.NB].numpy())
        Xs_.append(cb_["X"])
        Ys_.append(cb_["Y"])
        Ms_.append(cb_["M"])
    res_, gone_ = 0, 0
    top_ = max(ctx.TRK_CTLT) if ctx.TRK_CTLT else None
    for q_ in sorted(ctx.TRK_PEND):
        pd_ = ctx.TRK_PEND[q_]
        if q_ in ctx.TRK_CTLT:
            lab_ = ctx.TRK_CTLT[q_][pd_["i"]].float()
            kn_ = lab_ >= 0
            for sp_, m_ in (("in", kn_ & (lab_ > 0.5)), ("out", kn_ & (lab_ < 0.5))):
                if bool(m_.any()):
                    acc_.add_b(sp_, pd_["P"][m_, :tracker_.NB].float().numpy(), pd_["Y"][m_, :tracker_.NB].float().numpy(), pd_["M"][m_, :tracker_.NB].numpy())
                    add_q(sp_, pd_["P"][m_].float(), pd_["Y"][m_].float(), pd_["M"][m_], pd_["rule"][m_].float(), pd_["seen"][m_].float())
            del ctx.TRK_PEND[q_]
            res_ += 1
        elif top_ is not None and q_ < top_ - 2 * ctx.T:
            del ctx.TRK_PEND[q_]
            gone_ += 1
    lo_ = min(ctx.TRK_PEND) if ctx.TRK_PEND else (top_ + 1 if top_ is not None else None)
    for g_ in [g_ for g_ in ctx.TRK_CTLT if lo_ is not None and g_ < lo_]:
        del ctx.TRK_CTLT[g_]
    loss_ = None
    y30_, m30_ = None, None
    if hasattr(pol.head2.trk, "x30f"):                       # (3.0f S4b) the new readouts' labels on the near rows (none on the control rows)
        t30_ = R.get("trk30f")
        if t30_ is None and nb_ is not None:                 # (3.0f, stage S5: no near rows this rollout, no labels: none asked)
            raise ValueError("the tracker has the new readouts: the rollout must give their labels (R['trk30f'], trk30f_rows)")
        nc_ = int(len(cb_["X"])) if cb_ is not None else 0
        y30_ = torch.cat([t30_[0], torch.zeros(nc_, len(tracker_.OUTS30F))]) if nb_ is not None else torch.zeros(nc_, len(tracker_.OUTS30F))
        m30_ = torch.cat([t30_[1], torch.zeros(nc_, len(tracker_.OUTS30F), dtype=torch.bool)]) if nb_ is not None else \
            torch.zeros(nc_, len(tracker_.OUTS30F), dtype=torch.bool)
        if nb_ is not None:
            with torch.no_grad():
                P30_ = tracker_.readable30f(pol.head2.trk.both(nb_["X"].to(dev).float())[1]).cpu()
            k30_ = t30_[1].float()
            st_["tracker30f"] = {nm_: dict(n=int(k30_[:, j_].sum()), mean_label=round(float((t30_[0][:, j_] * k30_[:, j_]).sum() / k30_[:, j_].sum().clamp(min=1.0)), 4),
                                           mean_readout=round(float((P30_[:, j_] * k30_[:, j_]).sum() / k30_[:, j_].sum().clamp(min=1.0)), 4))
                                 for j_, nm_ in enumerate(tracker_.OUTS30F)}
    if Xs_ and (ctx.H2FZ is None or not ctx.H2FZ.own_adam_frozen("trk.")):
        with ctx.PLAN_LOCK:
            loss_ = tracker_.learn(pol.head2.trk, ctx.TRK_OPT, torch.cat(Xs_), torch.cat(Ys_), torch.cat(Ms_), a.out22_lr, dev, ctx.TRK_GEN,
                                   Y30=y30_, M30=m30_)
            if hasattr(pol.head2.trk, "x30f"):               # (3.0f, card 3f; PRINCIPLES 6.3) the new readouts' last layer: a plain decay
                with torch.no_grad():
                    pol.head2.trk.x30f.weight.mul_(1.0 - float(a.out22_lr) * float(a.f30_readout_decay))
        for p_ in pol.head2.trk.parameters():
            p_.grad = None
    st_["tracker"] = dict(acc_.record(), rows_near=int(len(nb_["X"])) if nb_ is not None else 0,
                          rows_ctl=int(len(cb_["X"])) if cb_ is not None else 0, pending=len(ctx.TRK_PEND),
                          split_resolved=res_, split_dropped=gone_, loss=round(loss_, 5) if loss_ is not None else None,
                          l3=round(float(pol.head2.trk.l3.weight.norm()), 5), secs=round(time.time() - t0_, 3))
    ctx.O22_ST[0] = st_


def trk_stats_new(ctx):
    nb_ = len(TRK_BINS)
    return dict(err=[[] for _ in range(nb_)], bel=[[] for _ in range(nb_)], n=np.zeros(nb_), ll=np.zeros((nb_, len(track_.PARTS))),
                band=np.zeros(nb_), hand=np.zeros(nb_), own=np.zeros(nb_), sd=np.zeros(nb_), bel_ok=np.zeros(nb_), score=np.zeros(nb_),
                scorings=0, seats=0, pairs_on=0,
                z=trz_stats_new(nb_) if ctx.TRZ_ON else None)


def trz_stats_new(nb_):
    nm_ = len(_zonemap().MAPS)
    Z_ = {k_: np.zeros(nb_) for k_ in ("nv", "spd_nll", "polar", "vel_old", "vel_old_win", "dir_nll", "dir_n",
                                        "n", "top1", "top2", "nll", "pt", "seen", "seen_n", "pr1", "prnll", "far_n", "far_top2", "far_pt")}
    Z_.update(spd_err=[[] for _ in range(nb_)], dir_err=[[] for _ in range(nb_)],
              rel_n=np.zeros((nb_, TRZ_RB)), rel_p=np.zeros((nb_, TRZ_RB)), rel_hit=np.zeros((nb_, TRZ_RB)),
              map={k_: np.zeros(nm_) for k_ in ("n", "top1", "top2", "nll", "pt", "seen", "seen_n", "pr1", "prnll")})
    return Z_


def trz_frame(ctx, TS, net, z, aux_np, ix_, b_, mu_, er_):
    Z_ = TS["z"]
    with torch.no_grad():
        iz_ = torch.from_numpy(ix_).to(z.device)
        o_ = net.trackz(z.float()[iz_]).float()
        y_ = torch.from_numpy(np.ascontiguousarray(aux_np[ix_][:, ctx.TRZ_TC], dtype=np.float32)).to(o_.device)
        ll_, _, hz_ = trz_.parts(o_, y_)
        pz_, sp_, _, ang_, _ = trz_.readable(o_, y_[:, 1].round().long())
        ll_, hz_, pz_, sp_, ang_ = (x_.cpu().numpy() for x_ in (ll_, hz_, pz_, sp_, ang_))
        yo_ = torch.from_numpy(np.ascontiguousarray(aux_np[ix_][:, ctx.TRK_TC], dtype=np.float32)).to(o_.device)
        to_ = net.track(z.float()[iz_]).float()
        v_old = track_.loglik(to_, yo_, floor=False)[:, 1].cpu().numpy()
        yw_ = yo_.clone()
        yw_[:, 3:5] = y_[:, 3:5]
        v_win = track_.loglik(to_, yw_, floor=False)[:, 1].cpu().numpy()
    A_ = aux_np[ix_].astype(np.float64)
    zt_ = np.round(A_[:, ctx.TRZ_TC[0]]).astype(np.int64)
    zm_ = np.round(A_[:, ctx.TRK_IX["zone_map"]]).astype(np.int64)
    zs_ = np.round(A_[:, ctx.TRK_IX["zone_seen"]]).astype(np.int64)
    yr_ = np.radians(A_[:, ctx.TRK_IX["yaw"]])
    c_, s_ = np.cos(yr_), np.sin(yr_)
    wx_, wy_, wz_ = A_[:, ctx.TRK_IX["x"]] + c_ * mu_[:, 0] - s_ * mu_[:, 1], A_[:, ctx.TRK_IX["y"]] + s_ * mu_[:, 0] + c_ * mu_[:, 1], A_[:, ctx.TRK_IX["z"]] + mu_[:, 2]
    top_ = np.argsort(-pz_, 1)[:, :2]
    spd_, mv_ = A_[:, ctx.TRZ_TC[2]], A_[:, [ctx.TRZ_TC[3], ctx.TRZ_TC[4]]]
    mn_ = np.linalg.norm(mv_, axis=1)
    dth_ = np.degrees(np.abs((ang_ - np.arctan2(mv_[:, 1], mv_[:, 0]) + np.pi) % (2 * np.pi) - np.pi))
    polar_ = -(ll_[:, 1] + ll_[:, 2]) + np.log(np.maximum(spd_, 10.0))
    nb_ = len(TRK_BINS)
    ad_ = lambda k_, m_, v_: np.add.at(Z_[k_], b_[m_], v_)
    al_ = np.ones(len(ix_), bool)
    ad_("nv", al_, 1.0)
    ad_("spd_nll", al_, -ll_[:, 1])
    ad_("polar", al_, polar_)
    ad_("vel_old", al_, -v_old)
    ad_("vel_old_win", al_, -v_win)
    dm_ = mn_ >= 160.0
    ad_("dir_nll", dm_, -ll_[dm_, 2])
    ad_("dir_n", dm_, 1.0)
    se_ = np.abs(sp_ - spd_)
    for j_ in range(nb_):
        if (b_ == j_).any():
            Z_["spd_err"][j_].append(se_[b_ == j_].astype(np.float32))
        if (dm_ & (b_ == j_)).any():
            Z_["dir_err"][j_].append(dth_[dm_ & (b_ == j_)].astype(np.float32))
    zk_ = hz_.astype(bool) & (zm_ >= 0)
    pt_, pr1_, prn_, zn_ = np.zeros(len(ix_), bool), np.zeros(len(ix_), bool), np.zeros(len(ix_)), np.zeros(len(ix_), np.int64)
    for q_ in np.unique(zm_[zk_]):
        mq_ = zk_ & (zm_ == q_)
        zonemap_ = _zonemap()
        Zm_ = zonemap_.load(zonemap_.MAPS[q_])
        if Zm_ is None:
            zk_ &= ~mq_
            continue
        zn_[mq_] = Zm_.k
        pt_[mq_] = Zm_.locate(np.stack([wx_[mq_], wy_[mq_], wz_[mq_]], 1)) == zt_[mq_]
        cnt_ = ctx.TRZ_PRIOR[q_, :Zm_.k]
        pr1_[mq_] = (int(cnt_.argmax()) == zt_[mq_]) & (cnt_.sum() > 0)
        prn_[mq_] = -np.log((cnt_[np.minimum(zt_[mq_], Zm_.k - 1)] + 1.0) / (cnt_.sum() + Zm_.k))
    t1_, t2_ = (top_[:, 0] == zt_).astype(np.float64), ((top_[:, 0] == zt_) | (top_[:, 1] == zt_)).astype(np.float64)
    sk_, sh_ = zk_ & (zs_ >= 0), (zs_ == zt_).astype(np.float64)
    for k_, m_, v_ in (("n", zk_, 1.0), ("top1", zk_, t1_[zk_]), ("top2", zk_, t2_[zk_]), ("nll", zk_, -ll_[zk_, 0]),
                       ("pt", zk_, pt_[zk_].astype(np.float64)), ("seen_n", sk_, 1.0), ("seen", sk_, sh_[sk_]),
                       ("pr1", zk_, pr1_[zk_].astype(np.float64)), ("prnll", zk_, prn_[zk_])):
        ad_(k_, m_, v_)
        np.add.at(Z_["map"][k_], zm_[m_], v_)
    fk_ = zk_ & (er_ >= TRZ_FAR)
    ad_("far_n", fk_, 1.0)
    ad_("far_top2", fk_, t2_[fk_])
    ad_("far_pt", fk_, pt_[fk_].astype(np.float64))
    if zk_.any():
        P_ = pz_[zk_]
        live_ = np.arange(trz_.MAX_Z)[None, :] < zn_[zk_][:, None]
        hit_ = (np.arange(trz_.MAX_Z)[None, :] == zt_[zk_][:, None]).astype(np.float64)
        rb_ = np.minimum((P_ * TRZ_RB).astype(np.int64), TRZ_RB - 1)
        bb_ = np.broadcast_to(b_[zk_][:, None], P_.shape)
        np.add.at(Z_["rel_n"], (bb_[live_], rb_[live_]), 1.0)
        np.add.at(Z_["rel_p"], (bb_[live_], rb_[live_]), P_[live_])
        np.add.at(Z_["rel_hit"], (bb_[live_], rb_[live_]), hit_[live_])
    np.add.at(ctx.TRZ_PRIOR, (zm_[zk_], zt_[zk_]), 1.0)


def trz_stats_end(Z_):
    r3 = lambda x_, d_=4: round(float(x_), d_)
    out_ = {}
    for j_, nm_ in enumerate(TRK_BINS):
        n_, nv_ = Z_["n"][j_], Z_["nv"][j_]
        if nv_ <= 0:
            continue
        r_ = dict(frames=int(nv_), spd_err_med=r3(np.median(np.concatenate(Z_["spd_err"][j_])), 1),
                  spd_nll=r3(Z_["spd_nll"][j_] / nv_, 3), polar_nll=r3(Z_["polar"][j_] / nv_, 3),
                  vel_old_nll=r3(Z_["vel_old"][j_] / nv_, 3), vel_old_nll_win=r3(Z_["vel_old_win"][j_] / nv_, 3))
        if Z_["dir_n"][j_] > 0:
            r_.update(dir_err_med=r3(np.median(np.concatenate(Z_["dir_err"][j_])), 1),
                      dir_nll=r3(Z_["dir_nll"][j_] / Z_["dir_n"][j_], 3), dir_frames=int(Z_["dir_n"][j_]))
        if n_ > 0:
            rn_ = Z_["rel_n"][j_]
            r_.update(zone_frames=int(n_), zone_top1=r3(Z_["top1"][j_] / n_), zone_top2=r3(Z_["top2"][j_] / n_),
                      zone_nll=r3(Z_["nll"][j_] / n_, 3), point_zone=r3(Z_["pt"][j_] / n_),
                      seen_zone=r3(Z_["seen"][j_] / max(1.0, Z_["seen_n"][j_])), seen_frames=int(Z_["seen_n"][j_]),
                      prior_top1=r3(Z_["pr1"][j_] / n_), prior_nll=r3(Z_["prnll"][j_] / n_, 3),
                      calib_gap=r3((np.abs(Z_["rel_p"][j_] - Z_["rel_hit"][j_])).sum() / max(1.0, rn_.sum())))
            if Z_["far_n"][j_] > 0:
                r_.update(far_frames=int(Z_["far_n"][j_]), far_top2=r3(Z_["far_top2"][j_] / Z_["far_n"][j_]),
                          far_point_zone=r3(Z_["far_pt"][j_] / Z_["far_n"][j_]))
        out_[nm_] = r_
    rn_, rp_, rh_ = Z_["rel_n"].sum(0), Z_["rel_p"].sum(0), Z_["rel_hit"].sum(0)
    out_["calib"] = dict(n=[int(x_) for x_ in rn_], p=[r3(p_ / max(1.0, n_)) for p_, n_ in zip(rp_, rn_)],
                         hit=[r3(h_ / max(1.0, n_)) for h_, n_ in zip(rh_, rn_)], gap=r3(np.abs(rp_ - rh_).sum() / max(1.0, rn_.sum())))
    M_ = Z_["map"]
    zonemap_ = _zonemap()
    out_["by_map"] = {zonemap_.MAPS[q_]: dict(frames=int(M_["n"][q_]), top1=r3(M_["top1"][q_] / M_["n"][q_]), top2=r3(M_["top2"][q_] / M_["n"][q_]),
                                              nll=r3(M_["nll"][q_] / M_["n"][q_], 3), point_zone=r3(M_["pt"][q_] / M_["n"][q_]),
                                              seen_zone=r3(M_["seen"][q_] / max(1.0, M_["seen_n"][q_])), prior_top1=r3(M_["pr1"][q_] / M_["n"][q_]),
                                              prior_nll=r3(M_["prnll"][q_] / M_["n"][q_], 3))
                      for q_ in range(len(zonemap_.MAPS)) if M_["n"][q_] > 0}
    return out_


def trk_frame(ctx, net, aux_np, w_t, TS, z=None):
    with torch.no_grad():
        o_ = net.track((net.zl if z is None else z).float()).float()
        y_ = torch.from_numpy(np.ascontiguousarray(aux_np[:, ctx.TRK_TC], dtype=np.float32)).to(o_.device)
        on_np = aux_np[:, ctx.TRK_IX["trk_on"]] > 0.5
        ll_ = track_.loglik(o_, y_, floor=True)
        sc_ = (ll_ * track_.wvec(ctx.TRK_PARTS, o_)).sum(-1)
        llp_ = track_.loglik(o_, y_, floor=False).cpu().numpy()
        mu_, sd_, bd_, hd_, ow_ = (x_.cpu().numpy() for x_ in track_.readable(o_))
    sc_, en_ = sc_.cpu().numpy(), np.arange(len(on_np)) ^ 1
    both_ = on_np & on_np[en_]
    me_ = both_ & (w_t.cpu().numpy() > 0)
    TS["scorings"] += 1
    TS["pairs_on"] += int(both_.sum()) // 2
    TS["seats"] += int(me_.sum())
    if not me_.any():
        return
    ix_ = np.nonzero(me_)[0]
    A_ = aux_np[ix_]
    us_ = A_[:, ctx.TRK_IX["unseen_s"]]
    b_ = np.where(A_[:, ctx.TRK_IX["en_in_view"]] > 0.5, 0, np.where(us_ >= ctx.E_.TRACK_UNSEEN_CAP - 1e-3, 5, 1 + np.digitize(us_, (2.0, 5.0, 10.0))))
    tr_ = A_[:, [ctx.TRK_IX["en_fwd"], ctx.TRK_IX["en_left"], ctx.TRK_IX["en_up"]]].astype(np.float64)
    er_ = np.linalg.norm(mu_[ix_] - tr_, axis=1)
    bok_ = A_[:, ctx.TRK_IX["bel_ok"]] > 0.5
    bp_ = np.where(bok_[:, None], A_[:, [ctx.TRK_IX["bel_fwd"], ctx.TRK_IX["bel_left"], ctx.TRK_IX["bel_up"]]], 0.0)
    be_ = np.linalg.norm(bp_ - tr_, axis=1)
    y_ = A_[:, ctx.TRK_TC]
    own_t = y_[:, 7:7 + len(track_.OWN)] > 0.5
    for j_ in range(len(TRK_BINS)):
        m_ = b_ == j_
        if not m_.any():
            continue
        TS["err"][j_].append(er_[m_].astype(np.float32))
        TS["bel"][j_].append(be_[m_].astype(np.float32))
        TS["n"][j_] += m_.sum()
        TS["ll"][j_] += llp_[ix_][m_].sum(0)
        TS["band"][j_] += (bd_[ix_][m_] == np.round(y_[m_, 5])).sum()
        TS["hand"][j_] += (hd_[ix_][m_] == np.round(y_[m_, 6])).sum()
        TS["own"][j_] += ((ow_[ix_][m_] > 0.5) == own_t[m_]).all(1).sum()
        TS["sd"][j_] += sd_[ix_][m_, 0].sum()
        TS["bel_ok"][j_] += bok_[m_].sum()
        TS["score"][j_] += sc_[ix_][m_].sum()
    if TS.get("z") is not None and z is not None:
        trz_frame(ctx, TS, net, z, aux_np, ix_, b_, mu_[ix_], er_)


def trk_stats_end(ctx, TS):
    if TS is None:
        return None
    mins_ = TS["seats"] * ctx.TRK_EVERY * ctx.E_.DT / 60.0
    out_ = dict(scorings=TS["scorings"], seat_minutes=round(mins_, 1), by=dict())
    for j_, nm_ in enumerate(TRK_BINS):
        n_ = TS["n"][j_]
        if n_ <= 0:
            continue
        e_, be_ = np.concatenate(TS["err"][j_]), np.concatenate(TS["bel"][j_])
        out_["by"][nm_] = dict(
            share=round(float(n_ / max(1.0, TS["n"].sum())), 4), err_med=round(float(np.median(e_)), 1),
            bel_med=round(float(np.median(be_)), 1), nearer=round(float((e_ < be_).mean()), 4),
            bel_ok=round(float(TS["bel_ok"][j_] / n_), 4), sd_xy=round(float(TS["sd"][j_] / n_), 1),
            nll={p_: round(float(-TS["ll"][j_, i_] / n_), 3) for i_, p_ in enumerate(track_.PARTS)},
            band_right=round(float(TS["band"][j_] / n_), 4), hand_right=round(float(TS["hand"][j_] / n_), 4),
            own_right=round(float(TS["own"][j_] / n_), 4), score=round(float(TS["score"][j_] / n_), 3),
        )
    if TS.get("z") is not None:
        out_["z"] = trz_stats_end(TS["z"])
    return out_


def turn_mean(ctx, lg):
    return torch.softmax(lg[:, ctx.OFFS[3]:ctx.OFFS[4]].double(), -1) @ ctx.TURN_CL


def d30_frame(ctx, D, lg, prev, res, mine, FG, o22, HD, g2, b_pull_t, b_lev_t, t):
    dev, E_ = ctx.dev, ctx.E_
    EN_T, HOLD0_ = int(E_.EN_INTENT), int(E_.HOLD_INTENT)
    with torch.no_grad():
        al_ = mine & (FG["st"][:, 5] > 0)
        vw_ = al_ & (FG["st"][:, 2] > 0)
        p_ = torch.softmax(lg[:, ctx.OFFS[3]:ctx.OFFS[4]].double(), -1)
        mu_ = p_ @ ctx.TURN_CL
        sd_ = (p_ @ ctx.TURN_CL ** 2 - mu_ ** 2).clamp(min=0.0).sqrt()
        two_ = ((p_[:, ctx.TURN_CL < 0].sum(-1) >= 0.1) & (p_[:, ctx.TURN_CL > 0].sum(-1) >= 0.1)).double()
        fst_ = (ctx.TURN_T[p_.argmax(-1)].abs() >= 29.99).double()
        for o_, m_ in ((0, al_), (4, vw_)):
            m_ = m_.double()
            D[o_] += m_.sum()
            D[o_ + 1] += (sd_ * m_).sum()
            D[o_ + 2] += (two_ * m_).sum()
            D[o_ + 3] += (fst_ * m_).sum()
        if prev is not None:
            ok_ = (al_ & ~res).double()
            x_, y_ = prev[1], mu_ - prev[0]
            D[8:14] += torch.stack([ok_.sum(), (x_ * ok_).sum(), (y_ * ok_).sum(), (x_ * y_ * ok_).sum(), (x_ * x_ * ok_).sum(), (y_ * y_ * ok_).sum()])
        tg_ = HD["kf"][:, 2].long() if HD is not None else None
        if tg_ is not None:
            ct_ = al_ & torch.from_numpy(np.asarray(o22[:, 4] < 2.0)).to(dev) if o22 is not None else al_ & (FG["st"][:, 2] > 0)
            D[14] += ((tg_ == EN_T) & al_).double().sum()
            D[15] += ct_.double().sum()
            D[16] += ((tg_ == EN_T) & ct_).double().sum()
            D[17] += ((tg_ >= HOLD0_) & al_).double().sum()
        if g2 is not None and t % ctx.BK == 0:
            own_ = (g2[2] + g2[4]) * g2[3] + g2[1]
            kept_ = torch.ones(own_.shape[-1], dtype=torch.bool, device=dev)
            if not ctx.HOLD_T:
                kept_[HOLD0_:] = False
            ipc_ = own_[:, EN_T] - own_[:, kept_].mean(-1)
            m_ = al_.double()
            D[18] += m_.sum()
            D[19] += (ipc_.double() * m_).sum()
            if b_lev_t is not None:
                D[20] += (b_lev_t.double() * m_).sum()
            if b_pull_t is not None:
                D[21] += (b_pull_t[:, EN_T].double() * m_).sum()


def d30_record(D, ma_sizes=None, weapon_layers=False):
    d_ = [float(v_) for v_ in D.cpu()]
    f_ = lambda a_, b_: round(a_ / b_, 4) if b_ > 0 else None  # noqa: E731
    n_, sx_, sy_, sxy_, sxx_, syy_ = d_[8:14]
    cov_ = sxy_ / n_ - (sx_ / n_) * (sy_ / n_) if n_ > 1 else 0.0
    vx_ = sxx_ / n_ - (sx_ / n_) ** 2 if n_ > 1 else 0.0
    vy_ = syy_ / n_ - (sy_ / n_) ** 2 if n_ > 1 else 0.0
    out_ = dict(
        turn_sd=f_(d_[1], d_[0]), two_sided=f_(d_[2], d_[0]), fastest=f_(d_[3], d_[0]), frames=int(d_[0]),
        turn_sd_view=f_(d_[5], d_[4]), two_sided_view=f_(d_[6], d_[4]), fastest_view=f_(d_[7], d_[4]), frames_view=int(d_[4]),
        lean_link=round(float(cov_ / np.sqrt(vx_ * vy_)), 4) if vx_ > 0 and vy_ > 0 else None, lean_pairs=int(n_),
        en_share=f_(d_[14], d_[0]), en_share_contact=f_(d_[16], d_[15]), hold_share=f_(d_[17], d_[0]),
        en_item_picker=f_(d_[19], d_[18]), en_lever=f_(d_[20], d_[18]), en_pull=f_(d_[21], d_[18]), readings=int(d_[18]),
    )
    if ma_sizes is not None:
        out_["move_aim_rms"] = dict(keys=ma_sizes[0], aim=ma_sizes[1], fire=ma_sizes[2])
        if weapon_layers:                                    # (3.0e, card 18) the aim's and the fire's per-weapon layers' own adds (in aim, fire)
            out_["move_aim_rms"].update(aim_weapon=ma_sizes[3], fire_weapon=ma_sizes[4])
    return out_
