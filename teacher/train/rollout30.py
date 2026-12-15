"""One rollout of T frames (rollout()), in its own thread while the last update learns: every frame the networks step
(rollout_step30.run_net_and_draw_step), the actions go to the workers, their replies are gathered (_gather) and booked into the
rollout's buffers; at the end the bootstrap values, the side lessons' rows, and the carry for the next rollout.

Reads ctx (the network copies, the league, the rings, the gates), C (the carry; see ctx30) and rs (made by init_rollout_state).
Writes C (the carry for the next rollout: inputs, memories, held draw, plan, fight part, fingers and leans) and returns R (see ctx30)."""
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
from teacher.train.setup_layout30 import head_masks
from teacher.train.worker30 import Fingers
from teacher.train import game30 as _game30  # noqa: E402,F401  (puts game/ on the path)
from dice import SeatDice  # noqa: E402  (3.0g G1a: game/dice.py, the seats' dice)


SHM_FIELDS = ("obs", "wrows", "waim", "tabsent", "legs_x", "rew", "done", "aux", "truth")   # (truth, 3.0g G3: the critic's)   # (each worker's large arrays: in its shared-memory
#                                                              slot; wrows, waim: 3.0e's weapon rows and aim points, game/weapon_rows.py;
#                                                              tabsent: the targets that lead nowhere, change 19, the game's target_absent)
REPLY_FIELDS = ("script", "intent_live", "intent_teach", "key_dec", "legs_on", "r_long", "legs_lab", "legs_raw",
                "rj_lab", "win_pack", "keep_feat", "f30_lost", "dice", "shot", "trip_pick")   # (f30_lost, 3.0f: a fight he lost closed on the step; dice, 3.0g G1a:
#                                                              each seat's key, frame count and side, game/game_dice.py seat_dice)                    # (each worker's small arrays: in its pipe reply, worker30.worker)
DELTA_FIELDS = ("fg", "pay4", "o22", "trip_end", "key_set")  # (the per-seat lists of its record of the frame, "delta")


def _gather(ctx, res):
    """This frame's per-seat arrays of every worker, joined in seat order: {name: array [N, ...]}. The large ones are read from the
    workers' shared-memory slots (copied out, as the workers write the next frame there), the rest from their pipe replies."""
    slots = ctx.shm_pool.slots
    g = {k_: np.concatenate([s_[k_] for s_ in slots]) for k_ in SHM_FIELDS + tuple(ctx.SHM_F30)}   # (3.0f: worker30.F30_SHM when made)
    g.update({k_: np.concatenate([r_[k_] for r_ in res]) for k_ in REPLY_FIELDS})
    g.update({k_: np.concatenate([r_["delta"][k_][0] for r_ in res]) for k_ in DELTA_FIELDS})
    return g


def _item_picker_pay(ctx, rs, pay4_, t):
    """the item picker's pay this frame (its own value learns it): the items' part, h2_cpay x the fight part, win_scale_items x the
    win part (pay4_: the workers' pay parts a seat)"""
    rs.b_hrc[t] = float(rs.h2cpg_) * pay4_[:, 1].float()
    rs.b_hr[t] = pay4_[:, 0].float() + rs.b_hrc[t] + float(ctx.a.win_scale_items) * pay4_[:, 2].float()


def _update_held_and_plan_post(ctx, rs, g, live, has_snaps, t):
    dev = ctx.dev
    if not ctx.HELD:
        rs.b_live[t] = live
        return
    kf_n = torch.from_numpy(g["keep_feat"].astype(np.float32)).to(dev)
    chg_ = kf_n[:, 2] != rs.HD_["kf"][:, 2]
    lnd_ = getattr(rs, "G30_LANDED", None)                   # (3.0g G3) a copy landed in this step: the slot's records of the frame are not
    if lnd_ is not None and lnd_.any():                      # its own (no change of target, no lever row counted there)
        chg_ = chg_ & ~torch.from_numpy(lnd_).to(dev)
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
    ev_f = rs.b_hon[t] & (live > 0) & dec_h & rs.MINE_F
    if getattr(ctx, "G30_REAL_S", None) is not None:         # (3.0g H1) the fight lever's events on real matches' seats only
        ev_f = ev_f & ctx.G30_REAL_S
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
    rs.HD_["te"] = torch.from_numpy(g["trip_end"]).to(dev)
    rs.b_live[t] = live


def _finalize_logp_and_masks(ctx, rs, g, act, ds, lps, has_snaps, t):
    dev = ctx.dev
    ks_ = torch.from_numpy(g["key_set"].astype(np.int64)).to(dev)
    lnd_ = getattr(rs, "G30_LANDED", None)                   # (3.0g G3) a copy landed in this step: the slot's key sets are the copy's, not
    okl_ = None if (lnd_ is None or not lnd_.any()) else ~torch.from_numpy(lnd_).to(dev)   # its own last frame's (not checked there)
    dec, live, lo = rs.b_dec[t], rs.b_live[t], rs.b_lo[t]
    jcode = rs._jcode
    av_ = TP.jump_only(act[:, ctx.V_HEAD], jcode)
    rs.b_act[t, :, ctx.V_HEAD] = av_.to(rs.b_act.device)
    lps[ctx.V_HEAD] = ds[ctx.V_HEAD].log_prob(av_)
    for c_, j_ in enumerate(ctx.KS_HEADS):
        v_ = rs.b_act[t, :, j_].to(dev)
        if j_ == ctx.V_HEAD:
            rs.KS_BAD[1] += ((jcode != 1) if okl_ is None else (jcode != 1) & okl_).sum()
        one_ = ks_[:, c_] == (torch.ones_like(v_) << v_.clamp(0, ctx.ACTION_DIMS[j_] - 1))
        bad_ = ((ks_[:, c_] >> v_.clamp(0, ctx.ACTION_DIMS[j_] - 1)) & 1) == 0
        rs.KS_BAD[0] += (bad_ if okl_ is None else bad_ & okl_).sum()
        cv_ = torch.where(one_, v_, TP.KS_CODE + ks_[:, c_])
        rs.b_act[t, :, j_] = cv_.to(rs.b_act.device)
        lps[j_] = ds[j_].log_prob(cv_)
        lm_ = (~ctx.snap_players) if has_snaps else torch.ones_like(one_)
        rs.KS_N[c_] += torch.stack([(lm_ & one_).sum(), (lm_ & (ks_[:, c_] == (1 << ctx.ACTION_DIMS[j_]) - 1)).sum(), lm_.sum()]).double()
    hm_ = head_masks(ctx, dec, live, lo, act)
    rs.b_logp[t] = sum(
        lp_ if m_ is None else lp_ * m_
        for lp_, m_ in zip(lps, hm_)
    )
    if getattr(ctx, "G30", None) is not None:                # (3.0g G3) the given or concerned output's own term: the learner leaves it out
        ctx.G30.after_logp(rs, t, lps, hm_)
    rs.b_lr[t] = torch.from_numpy(g["legs_raw"]).to(dev)
    with torch.no_grad():
        rs.b_llp[t] = TP.legs_lp(rs._lgl, rs.b_lr[t], dec, lo)[0]
    rs.b_logp[t] = rs.b_logp[t] + rs.b_llp[t]


def f30_labels(ctx, T):
    """(3.0f, stage S5; 3.0g G0) the rollout's finished aim labels from every worker (worker30.f30_labels), joined in seat order as the
    learner keeps them: cfa_ok [T, N] and the judged rows (t, seat, the grid, the errors, the weapon). A frame whose label is not finished
    is not ok and teaches nothing (the last two frames of the rollout among them)"""
    for p in ctx.pipes:
        p.send(("cf_labels", T))
    res = [p.recv() for p in ctx.pipes]
    if any(r_ is None for r_ in res):
        return None
    out = dict(cfa_ok=torch.from_numpy(np.ascontiguousarray(np.swapaxes(np.concatenate([r_["cfa_ok"] for r_ in res], 0), 0, 1))))
    parts = [(w_, r_["cfa_rows"]) for w_, r_ in enumerate(res) if r_["cfa_rows"] is not None]
    if not parts:
        out["cfa_rows"] = None
        return out
    d_ = {k_: np.concatenate([p_[k_] for _, p_ in parts]) for k_ in parts[0][1]}
    d_["seat"] = np.concatenate([p_["seat"].astype(np.int64) + ctx.w_off[w_] for w_, p_ in parts])
    d_["t"] = d_["t"].astype(np.int64)
    out["cfa_rows"] = {k_: torch.from_numpy(np.ascontiguousarray(v_)) for k_, v_ in d_.items()}
    return out


def rollout(ctx, net, onet, C, upd, has_snaps, opp_ns, stop=None):
    """Run one T-frame rollout, mutating `C` carry in place and returning rollout buffers/metrics."""
    dev, pipes, T, BK, E_ = ctx.dev, ctx.pipes, ctx.T, ctx.BK, ctx.E_
    SNAP_IDX = ctx.SNAP_IDX
    rs = init_rollout_state(ctx, net, onet, C, upd, has_snaps, opp_ns)
    t_roll = time.time()
    G30 = getattr(ctx, "G30", None)
    for t in range(T):
        if stop is not None and stop.is_set():
            return None
        if G30 is not None:                                  # (3.0g G2) moments sampled, copies landed between frames
            G30.before_frame(ctx, rs, t)
        tp0_ = time.perf_counter()
        act, ds, lps, an, bt_ = run_net_and_draw_step(ctx, rs, net, onet, upd, t, has_snaps, opp_ns)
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
        g30m_ = G30.step_message(ctx, rs, rs.LG_PLAY) if G30 is not None else None   # (3.0g G3) the next frame's moments' part
        for w_, p in enumerate(pipes):
            w0, w1 = ctx.w_off[w_], ctx.w_off[w_ + 1]
            p.send(("step", (an[w0:w1], lgn_[w0:w1], rs.TOK_.answer_rows(w0, w1), (t + 1) % BK == 0,
                             fsn_[w0:w1] if fsn_ is not None else None, g30m_[w_] if g30m_ is not None else None)))
        tp3_ = time.perf_counter()
        rs.RP_["send"] += tp3_ - tp2_
        res = [p.recv() for p in pipes]
        tp4_ = time.perf_counter()
        rs.RP_["wait"] += tp4_ - tp3_
        g = _gather(ctx, res)
        if G30 is not None:                                  # (3.0g G3) the moments the workers landed inside this step
            G30.after_reply(ctx, rs, res)
        rs.obs, rs.wrows, rs.waim, rs.legs_x, rs.aux = g["obs"], g["wrows"], g["waim"], g["legs_x"], g["aux"]
        rs.truth = g["truth"]                                # (3.0g G3) the next frame's truth the critic reads
        rs.tabsent = g["tabsent"]                            # (3.0e, change 19) the next frame's targets that lead nowhere
        if ctx.SHM_F30:                                      # (3.0f, stage S5) the next frame's side tables, perceived shots; the lost fights
            rs.f30_arr = {k_: g[k_] for k_ in ctx.SHM_F30}
            rs.F30_LOST = np.asarray(g["f30_lost"], bool)
        rs.b_rew[t] = torch.from_numpy(g["rew"]).to(dev)
        rs.FG_["st"] = torch.from_numpy(g["fg"]).to(dev)
        pay4_ = torch.from_numpy(g["pay4"]).to(dev)
        rs.FPAY_[t] = pay4_[rs.MI_F][:, :3]
        rs.LVF_[2] += pay4_[rs.MI_F][:, 4].sum()
        if "fgf" in res[0]["delta"]:
            rs.FG_["F"] = fight22_.cat([r["delta"]["fgf"][0] for r in res])
        rs.O22_NOW = g["o22"]
        fd_ = torch.from_numpy(g["done"].astype(np.float32)).to(dev)
        rs.FDN_[t] = fd_[rs.MI_F]
        _item_picker_pay(ctx, rs, pay4_, t)
        rs.b_rl[t] = torch.from_numpy(g["r_long"]).to(dev)
        d = fd_
        rs.b_done[t] = d
        rs.FING_ = Fingers([r["delta"]["fingers"][0] for r in res])
        rs.DICE_ = SeatDice.of(g["dice"], device=dev)        # (3.0g G1a) the next frame's draws: each seat's match's dice
        rs.SHOT_ = np.asarray(g["shot"], np.int64)           # (3.0g H2) the weapon each seat's shot of this step left from (-1 none)
        if rs.F30:                                           # (3.0g H3) a main weapon he lacked taken this step (0 rl, 1 rg, 2 lg; -1 none)
            rs.f_pick[t] = torch.from_numpy(np.asarray(g["trip_pick"], np.int8))
        rs.DRES_ = (d > 0) | (rs.FG_["st"][:, 5] <= 0)
        if G30 is not None:                                  # (3.0g G2) the copies age and end, their slots free
            G30.after_frame(ctx, rs, t, d, rs.aux[:, rs.AUXI_["died"]] > 0.5)
        wp_ = torch.from_numpy(g["win_pack"])
        ctx.WV_ST[0].frame(wp_[:, 0], wp_[:, 1], wp_[:, 2] > 0)
        live = torch.from_numpy(g["intent_live"].astype(np.float32)).to(dev)
        _update_held_and_plan_post(ctx, rs, g, live, has_snaps, t)
        rs.b_iteach[t] = torch.from_numpy(g["intent_teach"]).to(dev)
        jcode = torch.from_numpy(g["key_dec"].astype(np.int64)).to(dev)
        rs._jcode = jcode
        rs.b_dec[t] = (jcode == 1).float()
        rs.b_lo[t] = torch.from_numpy(g["legs_on"].astype(np.float32)).to(dev)
        rs.b_lab[t] = torch.from_numpy(g["legs_lab"]).to(dev)
        if rs.F30:                                           # (3.0f) a game's start (the price's and the stack's reset), a life's end
            rs.F30_GS = g["done"] > 0.5
            rs.FS.end_life(rs.F30_GS | (rs.aux[:, rs.AUXI_["died"]] > 0.5))
        _finalize_logp_and_masks(ctx, rs, g, act, ds, lps, has_snaps, t)
        rs.scr = torch.from_numpy(g["script"].astype(np.float32)).to(dev)
        rs.rjl = g["rj_lab"]
        fr_l = torch.from_numpy(np.ascontiguousarray(rs.aux[:, list(E_.AUX_COLS).index("frag")] > 0.5)).to(dev)
        rs.FG_["fsince"] = torch.where(fr_l, torch.zeros_like(rs.FG_["fsince"]), rs.FG_["fsince"] + 1.0)
        rs.LVF_[0] += (rs.MINE_F & (rs.FG_["st"][:, 5] > 0)).sum()
        rs.LVF_[1] += (rs.MINE_F & fr_l).sum()
        rs.LVF_[3] += (rs.MINE_F & (rs.FG_["st"][:, 5] > 0) & (rs.HD_["kf"][:, 2].long() == int(E_.EN_INTENT))).sum()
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
            for k, v in r["delta"].items():
                if isinstance(v, list):
                    continue
                rs.agg[k] = rs.agg.get(k, 0) + v
                if k in ctx.MAP_KEYS:
                    am_ = rs.agg_map.setdefault(ctx.w_map[w_], {})
                    am_[k] = am_.get(k, 0) + v
            for tr_ in r["delta"].get("way_trips", ()):
                rs.trips.append((ctx.w_map[w_], int(tr_[0]), int(tr_[1]), tr_[2:]))
            for mk, ek in zip(r["delta"]["match_of_kill"], r["delta"]["even_kill"]):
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
        sT_ = None
        if rs.F30:                                           # (3.0f) the bootstrap's step reads the tables too (nothing stored)
            pkT_ = rs.FS.tables(dict(rs.f30_arr, wrows=rs.wrows), rs.aux[:, rs.AUXI_["yaw"]], rs.aux[:, rs.AUXI_["pitch"]],
                                net.side.cfg["tables"], x=xT_.cpu().numpy() if rs.F30_TOWN else None,
                                x_names=ctx.INPUT_NAMES_CK if rs.F30_TOWN else None)
            sT_ = tuple(torch.from_numpy(np.ascontiguousarray(a_)).to(dev) for a_ in pkT_)
        lgT_, vT_, hT_ = net.step(xT_, rs.h, xl=torch.from_numpy(rs.legs_x).to(dev),
                                  bt=btT_, g2=ctx.H2S.adds(net.head2) if ctx.H2 else None, absent=torch.from_numpy(rs.tabsent).to(dev),
                                  side=sT_)
        if rs.FG_["F"] is not None:
            htr_f = net.head2.trk.trunk(tracker_.inp(ctx.TRK_L, rs.BS_.s, xT_))
            xr_f = fightnet_.raw_lever(ctx.FL, rs.BS_.s, tracker_.readable(net.head2.trk.l3(htr_f)), xT_,
                                       torch.log_softmax(lgT_[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float(), -1),
                                       ctx.H2S.s, hT_[:, :ctx.H], rs.HD_["kf"][:, 2].long(), rs.HD_["kf"][:, 0], torch)
            xnT_ = fightnet_.norm_in(ctx.FL, xr_f, torch)
            if fightnet_.x30f_width(ctx.FL):
                sfT_ = rs.FS.lever_seat() if rs.F30 else np.zeros((ctx.N, len(ctx.FL["x30f"]["seat"])), np.float32)
                rs.FV_[rs.J_F] = ctx.FN_ACT(xnT_, fightnet_.lever_x30f(ctx.FL, xT_, torch.from_numpy(sfT_)))[1][rs.MI_F].float()
            else:
                rs.FV_[rs.J_F] = ctx.FN_ACT(xnT_)[1][rs.MI_F].float()
        else:
            rs.FV_[rs.J_F] = rs.FV_[rs.J_F - 1]
        if ctx.H2:
            from teacher import head2 as head2_
            rs.b_vh[T] = head2_.value(net.head2, ctx.H2S.s, hT_)
        rs.b_val[T] = vT_
        rs.b_val2[T] = net.v2(net.zl)
    rs.b_aux[T] = torch.from_numpy(rs.aux)
    if getattr(rs, "b_truth", None) is not None:
        rs.b_truth[T] = torch.from_numpy(rs.truth).half()
    rs.b_bel[T] = torch.from_numpy(np.ascontiguousarray(rs.obs[:, ctx.BEL_IX], dtype=np.float32))
    ctx.TRK_G[0] = ctx.TRK_G0[upd] + T
    TRK_NB = TRK_CB = TRK_CT = TRK30_ = None
    if not ctx.O22_OFF[0]:
        try:
            TRK_NB, TRK_CB, TRK_CT = AT_.o22_tracker_rows(ctx, ctx.TRK_G0[upd], rs.b_aux, rs.b_done, T, rs.O22_IX)
            if hasattr(net.head2.trk, "x30f"):               # (3.0f S4b) the tracker's new readouts' labels of the near rows
                TRK30_ = AT_.trk30f_rows(ctx, ctx.TRK_G0[upd], rs.b_aux, rs.b_done, T, TRK_NB)
        except Exception:
            ctx.o22_fail()
    ctx.TRK_G0.pop(upd, None)
    C["o22now"] = rs.O22_NOW
    C["fg"] = rs.FG_
    ctl_b = None
    if ctx.CTL_ON:
        ctx.CTL_G[0] = ctx.CTL_G0[upd] + T
        ctl_b = control_.batch(ctx.CTL_RING[0], ctx.CTL_G0[upd], rs.b_aux, ctx.TRK_IX, int(ctx.CTL_L["horizon"]),
                               seats=(ctx.G30_REAL_S.cpu() if getattr(ctx, "G30_REAL_S", None) is not None else None))   # (3.0g H1)
        ctx.CTL_G0.pop(upd, None)
    t_done = time.time()
    G30R_ = G30.end_rollout(ctx, rs, T) if G30 is not None else None   # (3.0g G2) the credited moments, the copies' starts, the counts
    C.update(obs=rs.obs, wrows=rs.wrows, waim=rs.waim, tabsent=rs.tabsent, aux=rs.aux, legs_x=rs.legs_x, scr=rs.scr, h=rs.h, h_opp=rs.h_opp,
             truth=rs.truth,
             rjl=rs.rjl, fing=rs.FING_, dice=rs.DICE_, dice_z=rs.DZ_, dice_reset=rs.DRES_, f30=rs.f30_arr, f30_lost=rs.F30_LOST)
    F30R_ = None
    if rs.F30:                                               # (3.0f, stage S5) what the learner reads of the 3.0f network's frames
        import time as time_
        t_lb = time_.perf_counter()
        C["f30_gs"] = rs.F30_GS
        F30R_ = dict(trow=rs.f_trow, terow=rs.f_terow, tsit=rs.f_tsit, known=rs.f_known, nv=rs.F30_NV, efp=rs.f_efp, shot=rs.f_shot,
                     ready=rs.f_ready, kind=rs.f_kind, mask=rs.f_mask, price=rs.f_price, pick=rs.f_pick,
                     town=rs.F30_TOWN, x30=rs.FX30_,
                     lab=f30_labels(ctx, T), secs=dict(rs.F30_SECS))
        F30R_["secs"]["labels"] = time_.perf_counter() - t_lb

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
            rsp_ = getattr(ctx, "G30_REAL_S", None)          # (3.0g H1: the slow plan learns on real matches' seats only)
            for h_i, (jj_p, ii_p, yy_p) in enumerate(lab_p):
                if rsp_ is not None:
                    kp_ = rsp_[ii_p.to(rsp_.device)].to(ii_p.device)
                    jj_p, ii_p, yy_p = jj_p[kp_], ii_p[kp_], yy_p[kp_]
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
        mine=rs.MI_F.cpu(), nm=rs.NM_F, lever=True,
        real=(ctx.G30_REAL_S[rs.MI_F].cpu() if getattr(ctx, "G30_REAL_S", None) is not None else None),   # (3.0g H1: its rows' seats)
        pas={k_: (torch.cat(v_) if v_ else None) for k_, v_ in rs.FPS_.items()}, nonfinite=int(rs.FC_[46]), sz=rs.FSZ_.cpu().numpy(),
        lvc=rs.LVC_.cpu().numpy(), lvf=rs.LVF_.cpu().numpy(), lvmax=float(rs.LVMAX_),
        dials=dict(LEV_G=rs.LV_G, league_fight=bool(rs.FGO_), league_lev_g=float(ctx.FN_OPP_D[0]) if rs.FGO_ else 0.0), b_lev=rs.b_lev,
        X30=(rs.FX30_ if rs.F30 else None),
    )
    return dict(
        b_hr=rs.b_hr, b_obs=rs.b_obs, b_rl=rs.b_rl, b_val2=rs.b_val2, b_act=rs.b_act, b_logp=rs.b_logp,
        b_val=rs.b_val, b_rew=rs.b_rew, b_done=rs.b_done, b_w=rs.b_w, b_live=rs.b_live, b_dec=rs.b_dec,
        b_lo=rs.b_lo, b_lx=rs.b_lx, b_lr=rs.b_lr,
        b_llp=rs.b_llp, b_lab=rs.b_lab, b_iteach=rs.b_iteach, b_aux=rs.b_aux, b_ht=rs.b_ht,
        b_bel=rs.b_bel, b_rj=rs.b_rj, ctl_b=ctl_b, h0=rs.h0, agg=rs.agg, agg_map=rs.agg_map, lk=rs.lk, trips=rs.trips,
        t_roll=t_roll, t_done=t_done, RP=RP_, trk=AT_.trk_stats_end(ctx, rs.TS_),
        bs0=rs.bs0, b_btok=rs.b_btok, btg=rs.btg_, rfg=rs.rfg_,
        b_u2=rs.b_u2, b_vh=rs.b_vh, b_lpi=rs.b_lpi, h2s0=rs.h2s0,
        wv=ctx.WV_ST[0].take(),
        plan=PLAN_R, held=HELD_R, b_pull=rs.b_pull, pull=PULL_R, plan_rows=PLAN_ROWS, b_xp=rs.b_xp,
        trk_nb=TRK_NB, trk_cb=TRK_CB, trk_ct=TRK_CT, b_hfr=rs.b_hfr if ctx.HELD else None,
        b_hchg=rs.b_hchg if ctx.HELD else None, b_prf=rs.b_prf, fg=FGR_, b_hrc=rs.b_hrc,
        tmg=float(C.get("tmg", 1.0)), b_kp=rs.b_kp, b_tabs=rs.b_tabs, b_wpn=rs.b_wpn, b_wrow=rs.b_wrow, b_waft=rs.b_waft, d30=rs.D30_, dice_ms=rs.DMEM_, h2_cpay=rs.h2cpg_, wkeep=rs.WKEEP_.cpu().numpy(),
        f30=F30R_, trk30f=TRK30_,
        g30=G30R_, b_gst=getattr(rs, "b_gst", None), b_gmark=getattr(rs, "b_gmark", None), b_gout=getattr(rs, "b_gout", None),
        b_dgame=getattr(rs, "b_dgame", None), b_truth=getattr(rs, "b_truth", None), b_glp=getattr(rs, "b_glp", None),
    )
