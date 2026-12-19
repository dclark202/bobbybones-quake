"""After the epochs: the side lessons that learn from the rollout's rows (the slow plan, the fight lever, the tracker,
the control, the win value; post_epoch_learners), then the update's record into metrics.jsonl, a save on the clock and a check every
check_every updates (emit_metrics). Reads ctx and u."""
import json
import os
import time

import torch

from teacher import control as control_
from teacher import slowplan as slowplan_
from teacher import win_value as wv_
from teacher.train import aux_fight30 as AF_
from teacher.train import aux_track30 as AT_
from teacher.train.metrics_build30 import add_aux_and_track_rec, add_head2_pull_rec, build_base_rec
from teacher.train import metrics_30f as M30F_
from teacher.train import metrics_30g as M30G_
from teacher.train import metrics_rr30 as MRR_
from teacher.train import metrics_ex302 as MX302_
from teacher.train import metrics_ex303 as MX303_
from teacher.train.metrics_tail30 import add_unify_and_tail_rec
from teacher.train.pre_rollout30 import run_check
from teacher.train.setup_league30 import save_checkpoint


def post_epoch_learners(ctx, u):
    """Run post-epoch auxiliary learners, transfer accumulators to host, and restore pol dials."""
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    if ctx.PIH and ctx.PLAN is not None and not ctx.PLAN_OFF[0] and u.R.get("plan_rows") is not None:
        try:
            t_pl = time.time()
            pr_ = u.R["plan_rows"]
            S_a, P_a, Y_a = pr_["S"].to(dev).float(), pr_["P"].to(dev).float(), pr_["Y"].to(dev).float()
            H_a = pr_["H"].to(dev).long()
            hz_p = {}
            for h_i in range(len(ctx.PLAN_L["horizons"])):
                m_ = H_a == h_i
                hz_p[int(ctx.PLAN_L["horizons"][h_i])] = slowplan_.readouts(ctx.PLAN, S_a[m_], P_a[m_], Y_a[m_], h_i)
            with ctx.PLAN_LOCK, torch.enable_grad():
                if ctx.H2FZ is None or not ctx.H2FZ.own_adam_frozen("plan."):
                    slowplan_.learn(ctx.PLAN, ctx.PLAN_OPT, S_a, Y_a, H_a, epochs=2, mb=1024,
                                    gen=ctx.PLAN_GEN, clip=1.0, decay=a.h2_l2)
                loss_p = slowplan_.loss_of(ctx.PLAN, S_a, Y_a, H_a)
            for p_ in ctx.PLAN.parameters():
                p_.grad = None
            if ctx.PLAN_ST[0] is not None:
                ctx.PLAN_ST[0] = dict(ctx.PLAN_ST[0], hz=hz_p, loss=round(loss_p, 5) if loss_p is not None else None,
                                      secs=round(time.time() - t_pl + float(pr_.get("secs") or 0.0), 3))
        except Exception:
            ctx.plan_fail()
    ctx.O22_ST[0] = {}
    ctx.FG_ST[0] = AF_.fg_learn(ctx, u.FGR, u.update)
    if not ctx.O22_OFF[0] and ctx.PART_PASS not in ctx.O22_PARTOFF:
        try:
            AF_.fg_pass_learn(ctx, u.FGR, u.b_aux, u.b_done, ctx.T)
        except Exception:
            ctx.o22_fail()
    if not ctx.O22_OFF[0] and ctx.PART_TRK not in ctx.O22_PARTOFF:
        try:
            AT_.o22_tracker_learn(ctx, u.R)
        except Exception:
            AT_.o22_part(ctx, ctx.PART_TRK)
    ctx.CHK_[:] = [None, None]
    ctx.XL_[:] = [None, None]
    u.kl_sum, u.cf_sum, u.OVK_[0] = float(u.kl_sum), float(u.cf_sum), float(u.OVK_[0])
    u.klh = u.klh.cpu().numpy()
    u.ll_acc = u.ll_acc.cpu()
    if torch.is_tensor(u.ug_first[0]):
        u.ug_first[0] = float(u.ug_first[0])
    if u.trk_w > 0:
        u.tk_acc = u.tk_acc.cpu()
    if u.trz_w > 0:
        u.tz_acc = u.tz_acc.cpu()
    u.ax_s, u.ax_n, u.ax_w = u.ax_s.cpu(), u.ax_n.cpu(), float(u.ax_w)
    u.mb_s = u.mb_s.cpu()
    if ctx.AUX_NEAR:
        u.nx_s, u.nx_n, u.nx_h = u.nx_s.cpu(), u.nx_n.cpu(), [x_.cpu() for x_ in u.nx_h]
    u.CTL_REC = None
    if ctx.CTL_ON:
        t_ctl = time.time()
        cw_ = a.control_w * float(a.control) * min(1.0, max(0.0, u.mins - ctx.CTL_T0) / a.control_warm)
        if u.CTL_B is not None:
            u.CTL_REC = control_.record(
                control_.learn(pol.control, ctx.CTL_OPT, ctx.CTL_L, *u.CTL_B, lr=a.control_lr * cw_, dev=dev, gen=ctx.CTL_GEN),
                cw_, ctx.CTL_L, ring_gb=ctx.CTL_RING[0].nbytes() / 1e9 if ctx.CTL_RING[0] is not None else None,
            )
        else:
            u.CTL_REC = dict(w=round(float(cw_), 4), frames=0)
        u.CTL_REC["secs"] = round(time.time() - t_ctl, 3)
        u.CTL_B = None
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    u.WV_REC = None
    if u.WV_B is not None:
        t_wv = time.time()
        wvw_ = a.win_value_w * float(a.win_value) * min(1.0, max(0.0, u.mins - ctx.WV_T0) / a.win_value_warm)
        td_ = wv_.learn(ctx.WV, ctx.WV_OPT, ctx.WV_L, ctx.WV_PREV[0], u.WV_B, lr=a.win_value_lr * wvw_, dev=dev, gen=ctx.WV_GEN)
        u.WV_REC = wv_.record(td_, u.WV_B["cal"], wvw_, ctx.WV_L,
                              gb=(u.WV_B["X"].numel() * 2 / 1e9) if u.WV_B["X"] is not None else None)
        u.WV_REC["secs"] = round(time.time() - t_wv, 3)
        ctx.WV_PREV[0] = dict(u.WV_B, cal=None)
        u.WV_B = None


def emit_metrics(ctx, u):
    """Build telemetry dict, append metrics.jsonl, log summary, and handle periodic saves/checks."""
    a = ctx.a
    t_end = time.time()
    ctx.total += ctx.T * ctx.N
    rec = build_base_rec(ctx, u, t_end)
    add_head2_pull_rec(ctx, u, rec)
    add_aux_and_track_rec(ctx, u, rec)
    add_unify_and_tail_rec(ctx, u, rec, t_end)
    M30F_.record(ctx, u, rec)                                # (3.0f, stage S5) the 3.0f network's readouts, rec["d30f"]
    M30G_.record(ctx, u, rec)                                # (3.0g, stage G0) 3.0g's own bounds' readouts, rec["d30g"]
    MRR_.record(ctx, u, rec)                                 # (3.0d-rr) the fight readouts by side, rec["d30rr"]
    MX302_.record(ctx, u, rec)                               # (ex_3.0_2) its own parts' readouts, rec["ex302"]
    MX303_.record(ctx, u, rec)                               # (ex_3.0_3) the same, rec["ex303"]
    ctx.log.write(json.dumps(rec) + "\n")
    ctx.log.flush()
    print("update {} done: run-update {}{}".format(
        u.update, rec["run_update"], "".join(", {} = {!r}".format(k_, v_) for k_, v_ in (u.LIVE_REC or {}).items())), flush=True)
    if u.update % 5 == 1:
        print(" ".join("{}={}".format(k, v) for k, v in rec.items()), flush=True)
    save_checkpoint(ctx, os.path.join(ctx.out, "policy.pt"), u.mins, run_updates=ctx.RU0 + u.update)   # (every update, after its
    ru_ = ctx.RU0 + u.update
    early_ = ctx.RUN.get("checks", {}).get("early") or []   # (3.0g G4) the run file's early checks ([checks] early, early_games a map)
    if ru_ % a.check_every == 0:                             # record: a stop loses at most the update in flight; settings30.run_clock)
        run_check(ctx, u.update)
    elif ru_ in early_:
        run_check(ctx, u.update, games=int(ctx.RUN["checks"]["early_games"]))
    return t_end
