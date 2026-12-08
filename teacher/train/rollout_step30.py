"""Rollout state initialization and per-frame step helpers (shared memory + SNAP_IDX opp optimization)."""
from types import SimpleNamespace

import numpy as np
import torch

from teacher import belief as belief_
from teacher import change_kinds as chgk_
from teacher import control as control_
from teacher import fightnet as fightnet_
from teacher import head2 as head2_
from teacher import slowplan as slowplan_
from teacher import torch_policy as TP
from teacher import tracker as tracker_
from teacher import win_value as wv_
from teacher.train import aux_track30 as AT_
from teacher.train import ctx30
from teacher.train import draw30 as DRAW30_
from teacher.train import pre_rollout30 as PR_
from teacher.train.setup_layout30 import bel_check, head_masks, legs_cat
from teacher.train.worker30 import Fingers


def _ensure_trk_rings(ctx, upd):
    ctx.TRK_G0[upd] = ctx.TRK_G[0]
    if ctx.TRK_RING[0] is None:
        N, T, BK = ctx.N, ctx.T, ctx.BK
        ctx.TRK_RING[0] = control_.Ring(dict(tick=BK, every=int(ctx.TRK_L["every_near"]), horizon=int(ctx.TRK_L["h_near"]),
                                             width=int(ctx.TRK_L["width"]) + 7), N, T)
        ctx.TRKC_RING[0] = control_.Ring(dict(tick=BK, every=int(ctx.CTL_L["every"]), horizon=int(ctx.CTL_L["horizon"]),
                                              width=len(ctx.TRK_L["obs_cols"])), N, T)
        ctx.TRK_HIST[0] = tracker_.History(N, int(ctx.TRK_L["h_near"]) + T + 4 * BK)
        print("2.2b tracker: the near ring {} slots x {} x {} ({:.2f} GB), the in-control ring's own columns {} slots x {} ({:.2f} GB), "
              "the history {} frames ({:.2f} GB), on the host".format(
                  ctx.TRK_RING[0].S, N, ctx.TRK_RING[0].L["width"], ctx.TRK_RING[0].nbytes() / 1e9,
                  ctx.TRKC_RING[0].S, ctx.TRKC_RING[0].L["width"], ctx.TRKC_RING[0].nbytes() / 1e9,
                  ctx.TRK_HIST[0].F, ctx.TRK_HIST[0].nbytes() / 1e9), flush=True)


def init_rollout_state(ctx, net, onet, C, upd, has_snaps, opp_ns):
    """Allocate all per-rollout device/host buffers and extract carry state into a SimpleNamespace."""
    a, dev, N, T, BK, E_ = ctx.a, ctx.dev, ctx.N, ctx.T, ctx.BK, ctx.E_
    rs = SimpleNamespace()
    rs.obs, rs.teach, rs.hand, rs.aux, rs.legs_x, rs.scr, rs.h, rs.h_opp = (
        C[k_] for k_ in ("obs", "teach", "hand", "aux", "legs_x", "scr", "h", "h_opp")
    )
    rs.rdr_np = C.get("rdr") if C.get("rdr") is not None else np.zeros(N, np.int8)
    rs.b_rdr = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.b_rdx = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.b_rce = torch.zeros(T, N, dtype=torch.bool, device=dev) if ctx.MOVE25_ON else None
    rs.b_rcr = torch.zeros(T, N, dtype=torch.bool, device=dev) if ctx.MOVE25_ON else None
    rs.b_hand = torch.zeros_like(ctx.B_HAND) if ctx.B_HAND is not None else None
    rs.rjl, rs.b_rj, rs.rjc, rs.b_rjc = C.get("rjl"), torch.zeros(T, N, dtype=torch.int8, device=dev), C.get("rjc"), None
    rs.b_obs = ctx.OBS_POOL[upd % 2]
    if rs.b_obs is None:
        rs.b_obs = ctx.OBS_POOL[upd % 2] = torch.empty(N, T, ctx.OBS_DIM, dtype=torch.float16)
    rs.b_hq = torch.zeros(T, N, ctx.H, dtype=torch.float16) if ctx.ATT_MEM else None
    rs.TOK_ = C.get("tok")
    rs.b_btok, rs.btg_ = None, float(C.get("btg", 0.0))
    rs.rfg_, rs.cfg_, rs.w24g_ = float(C.get("rfg", 0.0)), float(C.get("cfg", 0.0)), float(C.get("w24g", 0.0))
    rs.lyg_, rs.lygg_, rs.llfg_ = float(C.get("lyg", 1.0)), float(C.get("lygg", 0.0)), float(C.get("llf", 0.0))
    rs.w24_np = C.get("w24")
    rs.b_w24 = torch.zeros(T, N, ctx.W24_N, dtype=torch.float16, device=dev) if ctx.W24_ON else None
    if ctx.RF:
        net.rfg = rs.rfg_
    net.turn_mid_g = float(C.get("tmg", 1.0))
    rs.bfg_ = float(C.get("bfg", 0.0))
    if ctx.BF:
        net.belief.fade_g = rs.bfg_
    if rs.TOK_ is not None:
        net.attn.bgate = rs.btg_
        rs.b_btok = torch.zeros(N, T, ctx.BTOK_L["dim"], dtype=torch.float16)
        rs.AUXC_ = tuple(E_.AUX_COLS)
    rs.b_rl = torch.zeros(T, N, device=dev)
    rs.b_val2 = torch.zeros(T + 1, N, 2, device=dev)
    rs.b_act = torch.zeros(T, N, len(ctx.ACTION_DIMS), dtype=torch.long, device=dev)
    rs.KS_N = torch.zeros(len(ctx.KS_HEADS), 3, dtype=torch.float64, device=dev)
    rs.KS_BAD = torch.zeros(2, dtype=torch.long, device=dev)
    rs.b_logp = torch.zeros(T, N, device=dev)
    rs.b_val = torch.zeros(T + 1, N, device=dev)
    rs.b_rew = torch.zeros(T, N, device=dev)
    rs.b_hr = torch.zeros(T, N, device=dev)
    rs.b_hrc = torch.zeros(T, N, device=dev)
    rs.b_done = torch.zeros(T, N, device=dev)
    rs.b_w = torch.zeros(T, N, device=dev)
    rs.b_live = torch.zeros(T, N, device=dev)
    rs.b_dec = torch.zeros(T, N, device=dev)
    rs.b_ll = torch.zeros(T, N, device=dev)
    rs.b_so = torch.zeros(T, N, device=dev)
    rs.b_lo = torch.zeros(T, N, device=dev)
    rs.b_lx = torch.zeros(T, N, ctx.LEGS_D)
    rs.b_lr = torch.full((T, N, 4), -1, dtype=torch.int8, device=dev)
    rs.b_llp = torch.zeros(T, N, device=dev)
    rs.b_lab = torch.full((T, N, 5), -1, dtype=torch.int8, device=dev)
    rs.b_iteach = torch.zeros(T, N, dtype=torch.long, device=dev)
    rs.b_teach = torch.zeros(T, N, 5, dtype=torch.long, device=dev)
    rs.b_aux = torch.zeros(T + 1, N, len(ctx.AUX_COLS), dtype=torch.float16)
    rs.TS_ = AT_.trk_stats_new(ctx) if ctx.TRK_ON else None
    rs.TK_ = float(ctx.TRK_K[0]) if ctx.TRK_ON else 0.0
    rs.b_ht = torch.zeros(ctx.AUX_TW, N, ctx.H, dtype=torch.float16) if ctx.AUX_TW else None
    rs.b_bel = torch.zeros(T + 1, N, 5)
    rs.h0 = rs.h.clone()
    rs.b_lpw = torch.zeros(T, N, device=dev) if ctx.WCR else None
    rs.b_lpf = torch.zeros(T, N, device=dev) if ctx.FCR else None
    rs.b_u2 = rs.b_vh = rs.b_lpi = rs.h2s0 = None
    if ctx.H2:
        rs.b_u2 = torch.zeros(T // BK, N, head2_.u_width(ctx.H2L), dtype=torch.float16)
        rs.b_vh = torch.zeros(T + 1, N, device=dev)
        rs.b_lpi = torch.zeros(T, N, device=dev)
        ctx.H2S.refresh(net.head2)
        if has_snaps and onet.h2_open:
            ctx.H2O.refresh(onet.head2)
        rs.h2s0 = ctx.H2S.snap()
    NI_H = ctx.ACTION_DIMS[ctx.I_HEAD]
    rs.NI_H = NI_H
    rs.HD_ = C.get("hd")
    if rs.HD_ is None:
        rs.HD_ = dict(
            g=-torch.log(-torch.log(torch.rand(N, NI_H, generator=ctx.HGEN, device=dev).clamp(1e-12, 1.0 - 1e-7))),
            on=torch.zeros(N, dtype=torch.bool, device=dev),
            te=torch.ones(N, dtype=torch.bool, device=dev),
            kf=torch.zeros(N, head2_.KEEP_FEAT, device=dev),
        )
    rs.HG_PLAY = float(net.head2.held_g)
    rs.HG_OPP = float(onet.head2.held_g) if (has_snaps and not ctx.HEADL and onet.h2_open) else 0.0
    rs.b_hfr = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.b_hchg = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.b_hon = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.HD_CNT = torch.zeros(5, device=dev)
    rs.PIH_PLAY = bool(ctx.PIH and ctx.PLAN is not None)
    rs.b_prf = rs.b_pull = rs.TL0_ = rs.b_xp = None
    if rs.PIH_PLAY:
        rs.NHP_, rs.PEV_, rs.PJ0_ = len(ctx.PLAN_L["horizons"]), int(ctx.PLAN_L["every"]), int(C.get("pj", 0))
        rs.PU_ = torch.full((N, rs.NHP_, NI_H), 1.0 / NI_H, device=dev)
        rs.PL_ = C.get("pl") if C.get("pl") is not None else rs.PU_.clone()
        rs.PREF_ = torch.zeros(N, dtype=torch.bool, device=dev)
        rs.PO_ON = bool(has_snaps and onet.h2_open and head2_.has_plan(onet.head2))
        rs.PG_PLAY = float(net.head2.pull_g)
        rs.PG_OPP = float(onet.head2.pull_g) if rs.PO_ON else 0.0
        rs.PH_ = int(round(float(net.head2.pull_h)))
        rs.PHO_ = int(round(float(onet.head2.pull_h))) if rs.PO_ON else 0
        rs.PFL_ = float(ctx.H2L["slowplan"]["floor"])
        if has_snaps:
            rs.PL_ = torch.where(ctx.snap_players[:, None, None], head2_.plan_odds(onet.head2, ctx.H2O.s) if rs.PO_ON else rs.PU_, rs.PL_)
        rs.MINE_P = ((~ctx.snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)).float()
        rs.PGS_ = (rs.MINE_P * rs.PG_PLAY + (1.0 - rs.MINE_P) * rs.PG_OPP)[:, None]
        rs.PHS_ = torch.where(rs.MINE_P > 0, torch.full((N,), rs.PH_, dtype=torch.long, device=dev),
                              torch.full((N,), rs.PHO_, dtype=torch.long, device=dev))
        rs.b_pull = torch.zeros(T, N, NI_H, dtype=torch.float16, device=dev)
        rs.PRF_ = torch.arange(0, N, max(1, a.minibatches), device=dev)
        rs.b_xp = torch.zeros(T, len(rs.PRF_), ctx.OBS_DIM, device=dev)
    rs.O22_NOW = C.get("o22now") if C.get("o22now") is not None else np.zeros((N, len(tracker_.O22)), np.float32)
    rs.O22_IX = {c_: list(E_.AUX_COLS).index(c_) for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "ctl_one", "ctl_mh", "ctl_ra")}
    rs.FOE_ = np.arange(N) ^ 1
    _ensure_trk_rings(ctx, upd)
    rs.MINE_F = (~ctx.snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)
    rs.MI_F = torch.nonzero(rs.MINE_F, as_tuple=True)[0]
    rs.NM_F = int(len(rs.MI_F))
    rs.SI_F = torch.full((N,), -1, dtype=torch.long, device=dev)
    rs.SI_F[rs.MI_F] = torch.arange(rs.NM_F, device=dev)
    rs.FGO_ = bool(has_snaps and ctx.FN_OPP_ON[0])
    rs.FG_ = C.get("fg")
    if rs.FG_ is None:
        rs.FG_ = dict(
            S=torch.zeros(N, 4, device=dev), W=torch.zeros(N, ctx.HAND_D, device=dev), V=torch.zeros(N, 2, device=dev),
            valid=torch.zeros(N, 4, dtype=torch.bool, device=dev), cand=torch.zeros(N, dtype=torch.long, device=dev),
            gf=-torch.log(-torch.log(torch.rand(N, 4, generator=ctx.FGEN, device=dev).clamp(1e-12, 1.0 - 1e-7))),
            on=torch.zeros(N, dtype=torch.bool, device=dev), prac=torch.zeros(N, dtype=torch.bool, device=dev),
            pk=torch.zeros(N, dtype=torch.long, device=dev), pc=torch.zeros(N, dtype=torch.long, device=dev),
            pt=torch.zeros(N, dtype=torch.long, device=dev), pw=torch.full((N,), -1, dtype=torch.long, device=dev),
            pout=torch.zeros(N, dtype=torch.bool, device=dev), met=torch.zeros(N, dtype=torch.bool, device=dev),
            st=torch.zeros(N, 7, device=dev), F=None, japp=torch.full((N,), -1, dtype=torch.long, device=dev),
            pe=torch.full((N,), -1, dtype=torch.long, device=dev), has=torch.zeros(N, 9, dtype=torch.bool, device=dev),
            pvp=torch.zeros(N, 4, dtype=torch.bool, device=dev), parr=torch.zeros(N, dtype=torch.bool, device=dev),
            ph=torch.zeros(N, dtype=torch.long, device=dev),
        )
    if rs.FG_.get("lev") is None:
        rs.FG_["lev"] = torch.zeros(N, device=dev)
        rs.FG_["levadd"] = torch.zeros(N, device=dev)
        rs.FG_["fsince"] = torch.full((N,), 1e9, device=dev)
    rs.PFR_F = int(round(a.practice_secs / 0.025))
    rs.J_F = T // BK
    rs.FX_ = torch.zeros(rs.J_F, rs.NM_F, int(ctx.FL["width"]), dtype=torch.float16)
    rs.FV_ = torch.zeros(rs.J_F + 1, rs.NM_F, 2, device=dev)
    rs.FPAY_ = torch.zeros(T, rs.NM_F, 3, device=dev)
    rs.FDN_ = torch.zeros(T, rs.NM_F, device=dev)
    rs.FRD_ = torch.zeros(rs.J_F, rs.NM_F, dtype=torch.bool)
    rs.FEV_ = []
    rs.FPS_ = dict(t=[], i=[], tin=[], G=[], pts=[], ok=[])
    rs.b_fpr = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.FC_ = torch.zeros(64, dtype=torch.float64, device=dev)
    rs.FCW_ = torch.zeros(4, ctx.HAND_D, dtype=torch.float64, device=dev)
    rs.FSZ_ = torch.zeros(8, dtype=torch.float64, device=dev)
    rs.b_lev = torch.zeros(T, N, dtype=torch.float16, device=dev)
    rs.LV_G = float(ctx.LEV_GV[0]) if (ctx.UPD_DONE0 + upd) > int(a.lev_from) else 0.0
    rs.LVC_ = torch.zeros(5, 6, dtype=torch.float64, device=dev)
    rs.LVF_ = torch.zeros(4, dtype=torch.float64, device=dev)
    rs.LVMAX_ = torch.zeros((), dtype=torch.float64, device=dev)
    if ctx.PLAN is not None and not ctx.PLAN_OFF[0]:
        try:
            JP_ = T // BK
            rs.b_ps = torch.zeros(JP_, N, int(ctx.PLAN_L["head"]), device=dev)
            rs.b_pf = torch.zeros(JP_, N, NI_H, device=dev)
            rs.b_prow = torch.zeros(JP_, N, dtype=torch.bool, device=dev)
            rs.PK_ = (0.0, 0.5, 1.0, 2.0)
            rs.PCF_ = torch.full((len(rs.PK_), N), -1, dtype=torch.long, device=dev)
            rs.PCF_ON = torch.zeros(N, dtype=torch.bool, device=dev)
            rs.PROLL_ = torch.zeros(N, dtype=torch.bool, device=dev)
            rs.PCF_N = torch.zeros(len(rs.PK_), device=dev)
            rs.PCH_ = torch.zeros(4, device=dev)
            rs.PBK_ = dict(seat=torch.zeros(0, dtype=torch.long, device=dev), old=torch.zeros(0, dtype=torch.long, device=dev),
                           t0=torch.zeros(0, dtype=torch.long, device=dev), back=torch.zeros(0, dtype=torch.bool, device=dev),
                           alive=torch.zeros(0, dtype=torch.bool, device=dev))
        except Exception:
            ctx.plan_fail()
        if not ctx.CK_OFF[0]:
            try:
                rs.CK_S, rs.CK_NB = chgk_.new_state(dev)
            except Exception:
                ctx.ck_fail()
    rs.BS_ = C.get("bs")
    if ctx.WV_ST[0] is None:
        rs.WV_ST = ctx.WV_ST[0] = wv_.Stream(ctx.WV_L, N, "cpu", group=2)
    if ctx.CTL_ON:
        ctx.CTL_G0[upd] = ctx.CTL_G[0]
        if ctx.CTL_RING[0] is None:
            ctx.CTL_RING[0] = control_.Ring(ctx.CTL_L, N, T)
            print("control: the ring of states, {} slots of {} x {} ({:.2f} GB on the host)".format(
                ctx.CTL_RING[0].S, N, ctx.CTL_L["width"], ctx.CTL_RING[0].nbytes() / 1e9), flush=True)
    rs.bs0 = rs.BS_.s.clone() if rs.BS_ is not None else None
    if rs.BS_ is not None:
        assert float(rs.BS_.cnt.abs().max()) == 0.0, "the belief's rollout must start on a tick's boundary"
    rs.raw, rs.agg, rs.agg_map, rs.trips, rs.lk = [], {}, {}, [], [0, 0]
    rs.RP_ = dict(net=0.0, legs_net=0.0, send=0.0, wait=0.0, gather=0.0)
    rs.FING_, rs.DZ_, rs.DRES_ = C["fing"], C["dice_z"], C["dice_reset"]
    rs.DMEM_ = (float(a.aim_dice_memory_ms), float(ctx.OPP_DICE[0]) if has_snaps else 0.0)
    rs.DR_ = (ctx.AD_.keep_share(rs.DMEM_[0]), ctx.AD_.keep_share(rs.DMEM_[1]))
    rs.OPP_PART_R = bool(ctx.OPP_PART[0]) if has_snaps else False
    rs.h2cpg_ = float(a.h2_cpay)
    rs.b_kp = torch.zeros(T, N, 4, dtype=torch.int8, device=dev) if ctx.MA_ON else None
    rs.D30_ = torch.zeros(24, dtype=torch.float64, device=dev)
    rs.TMU_ = None
    rs.ALLN_ = torch.arange(N, device=dev)
    rs.ALLT_ = torch.ones(N, dtype=torch.bool, device=dev)
    return rs


def run_net_and_draw_step(ctx, rs, net, onet, upd, t, keep_raw, has_snaps, opp_ns):
    """Run learner/opponent networks, tracker/lever, frame draw, and held-draw selection for frame `t`."""
    a, dev, N, BK, E_ = ctx.a, ctx.dev, ctx.N, ctx.BK, ctx.E_
    SNAP_IDX = ctx.SNAP_IDX
    if keep_raw:
        rs.raw.append(rs.obs if ctx.obs_count < 2e9 else rs.obs[np.random.rand(len(rs.obs)) < 0.005].copy())
    xc_ = torch.from_numpy(PR_.norm(ctx, rs.obs))
    x = xc_.to(dev)
    w24_t = torch.from_numpy(rs.w24_np).to(dev) if (ctx.W24_ON and rs.w24_np is not None) else None
    if rs.b_w24 is not None and w24_t is not None:
        rs.b_w24[t] = w24_t.half()
    rdh_ = np.asarray(rs.rdr_np) == 1
    rs.b_rdx[t] = torch.from_numpy(np.asarray(rs.rdr_np) > 0).to(dev)
    rs.b_rdr[t] = torch.from_numpy(rdh_).to(dev)
    rd_t = rs.b_rdr[t].float() if bool(rdh_.any()) else None
    if ctx.MOVE25_ON:
        rs.b_rce[t] = torch.from_numpy((np.asarray(rs.rdr_np) == 3) | (np.asarray(rs.rdr_np) == 4)).to(dev)
        rs.b_rcr[t] = torch.from_numpy(np.asarray(rs.rdr_np) == 4).to(dev)
    if ctx.ATT_MEM:
        rs.b_hq[t] = rs.h.half().cpu()
    bt_t = None
    if rs.TOK_ is not None:
        from teacher import btoken as btoken_
        pose_, zm_ = btoken_.pose_from_aux(rs.aux, rs.AUXC_)
        rs.TOK_.see(rs.obs)
        bt16_ = torch.from_numpy(rs.TOK_.features(pose_, zm_))
        rs.b_btok[:, t] = bt16_
        bt_t = bt16_.to(dev).float()
    xlu_ = torch.from_numpy(rs.legs_x).to(dev) if ctx.UNI_ON else None
    xlu_o_ = xlu_ if xlu_ is not None else (torch.from_numpy(rs.legs_x).to(dev) if (has_snaps and getattr(onet, "_uni_on", False) and rs.legs_x is not None) else None)
    O22_FR = rs.O22_NOW
    with torch.no_grad():
        logits, val, rs.h = net.step(x, rs.h, xl=xlu_, bt=bt_t, g2=ctx.H2S.adds(net.head2) if ctx.H2 else None, rd=rd_t)
        if ctx.MOVE25_ON:
            val = torch.where(rs.b_rce[t], net.vr(net.zl).squeeze(-1), val)
        s_keep_ = s_keep_o_ = None
        if ctx.H2:
            rs.b_vh[t] = head2_.value(net.head2, ctx.H2S.s, rs.h)
            s_keep_, s_keep_o_ = ctx.H2S.s, ctx.H2O.s
        bt_ = rs.BS_ is not None and rs.BS_.frame(net.belief, x, (t + 1) % BK == 0)
        if bt_ and not ctx.O22_OFF[0]:
            try:
                if ctx.TRK_RING[0].kept(ctx.TRK_G0[upd] + t):
                    o_f_ = torch.from_numpy(O22_FR)
                    al_ = torch.from_numpy(np.asarray(rs.aux[:, rs.O22_IX["en_alive"]], np.float32))
                    tr_ = torch.stack([o_f_[rs.FOE_, 0] / 100.0, o_f_[rs.FOE_, 1] / 100.0, o_f_[:, 2] / 100.0,
                                       o_f_[:, 3] / 100.0, o_f_[:, 4], al_[rs.FOE_], al_], 1)
                    if bool(rs.b_rdx[t].any()):
                        tr_[rs.b_rdx[t].cpu(), 5:7] = 0.0
                    ctx.TRK_RING[0].push(ctx.TRK_G0[upd] + t, torch.cat([tracker_.inp(ctx.TRK_L, rs.BS_.s, x).cpu(), tr_], 1))
                if ctx.TRKC_RING[0].kept(ctx.TRK_G0[upd] + t):
                    ctx.TRKC_RING[0].push(ctx.TRK_G0[upd] + t, x[:, torch.as_tensor(ctx.TRK_L["obs_cols"], dtype=torch.long, device=dev)])
            except Exception:
                ctx.o22_fail()
        if bt_ and ctx.CTL_ON and ctx.CTL_RING[0].kept(ctx.CTL_G0[upd] + t):
            ctx.CTL_RING[0].push(ctx.CTL_G0[upd] + t, rs.BS_.s if int(ctx.CTL_L["mem"]) == 0 else torch.cat([rs.BS_.s.float(), rs.h[:, :ctx.H].float()], 1))
        if ctx.H2 and bt_:
            sb_ = rs.BS_.s
            rd_ = dict(brain=sb_, trk=net.track(sb_), trz=net.trackz(sb_) if ctx.TRZ else None,
                       ahead=net.ahead(sb_) if ctx.AH else None, obs=x)
            GU_ = head2_.goal_u(ctx.H2L, rs.HD_["kf"], rs.HD_["on"]) if (ctx.HELD and head2_.has_goal(ctx.H2L)) else None
            u2_ = head2_.feats(ctx.H2L, hands=rs.h, ctrl=head2_.control_t(net, sb_, rs.h, head2_.ctrl_src(ctx.H2L)),
                               fight=head2_.fight_t(net, sb_, rs.h, ctx.H2L), ins=None,
                               wv=head2_.wv_t(ctx.WV_ACT if ctx.WV_ACT is not None else ctx.WV, sb_, rs.h, ctx.H2L),
                               goal=GU_, slowback=None, **rd_)
            rs.b_u2[t // BK] = u2_.half().cpu()
            ctx.H2S.tick(net.head2, u2_)
            if has_snaps and onet.h2_open:
                ctx.H2O.tick(onet.head2, head2_.feats(ctx.H2L, hands=rs.h_opp,
                                                      ctrl=head2_.control_t(net, sb_, rs.h_opp, head2_.ctrl_src(ctx.H2L)),
                                                      fight=head2_.fight_t(onet, sb_, rs.h_opp, ctx.H2L),
                                                      goal=GU_, slowback=None, **rd_))
        if bt_ and rs.TOK_ is not None:
            rs.TOK_.answer(None, net.track(rs.BS_.s).float().cpu().numpy(),
                           net.trackz(rs.BS_.s).float().cpu().numpy() if ctx.TRZ else None, pose_, zm_)
            if ctx.BA_SEND:
                rs.TOK_.answer_fut(net.ahead(rs.BS_.s).float().cpu().numpy(), pose_)
        PVO_ = None
        if rs.PIH_PLAY:
            fr_pre_ = rs.HD_["te"] | ((rs.HD_["kf"][:, 2].long() == 0) & (t % 40 == 0))
            rfp_ = fr_pre_ | bool(t % BK == 0 and (rs.PJ0_ + t // BK) % rs.PEV_ == 0)
            if rs.b_prf is None:
                rs.b_prf = torch.zeros(ctx.T, N, dtype=torch.bool, device=dev)
            rs.b_prf[t] = rfp_
            if bool(rfp_.any()):
                od_ = head2_.plan_odds(net.head2, s_keep_)
                if has_snaps:
                    od_ = torch.where(ctx.snap_players[:, None, None], head2_.plan_odds(onet.head2, s_keep_o_) if rs.PO_ON else rs.PU_, od_)
                rs.PL_ = torch.where(rfp_[:, None, None], od_, rs.PL_)
            rs.PREF_ = rs.PREF_ | rfp_
            rs.TL0_ = logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float().clone()
            pv_ = head2_.pull_vec(rs.PL_.gather(1, rs.PHS_[:, None, None].expand(-1, 1, rs.NI_H)).squeeze(1), rs.PGS_, rs.PFL_)
            logits = head2_.add_bias(logits, pv_ * rs.MINE_P[:, None], ctx.HD_I0)
            rs.b_pull[t] = (pv_ * rs.MINE_P[:, None]).half()
            rs.b_xp[t] = x[rs.PRF_].float()
            PVO_ = pv_ * (1.0 - rs.MINE_P)[:, None]
        if t % BK == 0 and rs.FG_["F"] is not None:
            j_f = t // BK
            Fd_ = {k_: torch.from_numpy(np.asarray(v_)).to(dev) for k_, v_ in rs.FG_["F"].items()}
            tin_f = tracker_.inp(ctx.TRK_L, rs.BS_.s, x)
            htr_f = net.head2.trk.trunk(tin_f)
            trr_f = tracker_.readable(net.head2.trk.l3(htr_f))
            kfp_ = rs.HD_["kf"]
            xr_f = fightnet_.raw_lever(ctx.FL, rs.BS_.s, trr_f, x, torch.log_softmax(rs.TL0_, -1), s_keep_,
                                       rs.h[:, :ctx.H], kfp_[:, 2].long(), kfp_[:, 0], torch)
            xn_f = fightnet_.norm_in(ctx.FL, xr_f, torch)
            L_f, V_f = ctx.FN_ACT(xn_f)
            rs.FC_[46] += float((~torch.isfinite(L_f)).sum() + (~torch.isfinite(V_f)).sum())
            if not bool(torch.isfinite(L_f).all()):
                print("MAJOR PROBLEM: the lever is not finite on {} seats".format(int((~torch.isfinite(L_f)).sum())), flush=True)
                L_f, V_f = torch.nan_to_num(L_f), torch.nan_to_num(V_f)
            rs.FG_["lev"] = torch.where(rs.MINE_F, L_f.float(), torch.zeros_like(rs.FG_["lev"]))
            rs.FG_["V"] = V_f.float()
            rs.FG_["xo"] = (xr_f, None, None, trr_f)
            rs.FX_[j_f] = xn_f[rs.MI_F].half().cpu()
            rs.FV_[j_f] = V_f[rs.MI_F].float()
            pe_f = rs.MI_F[(torch.arange(rs.NM_F, device=dev) % max(1, int(a.fight_pass_every))) == (j_f % max(1, int(a.fight_pass_every)))]
            rs.FRD_[j_f] = rs.b_rdx[t][rs.MI_F].cpu()
            if bool(rs.b_rdx[t].any()):
                pe_f = pe_f[~rs.b_rdx[t][pe_f]]
            if len(pe_f):
                rs.FPS_["t"].append(torch.full((len(pe_f),), t, dtype=torch.int16))
                rs.FPS_["i"].append(pe_f.int().cpu())
                rs.FPS_["tin"].append(tin_f[pe_f].half().cpu())
                rs.FPS_["G"].append(fightnet_.pass_in(ctx.FL, Fd_["Xc"][pe_f], torch).half().cpu())
                rs.FPS_["pts"].append(Fd_["Pc"][pe_f].half().cpu())
                rs.FPS_["ok"].append(Fd_["vc"][pe_f].cpu())
            lr_ = rs.MINE_F & (rs.FG_["st"][:, 5] > 0)
            if bool(lr_.any()) and rs.O22_NOW is not None:
                eb_l = torch.from_numpy(AT_.o22_edge_bin(rs.O22_NOW, rs.FOE_)).to(dev)
                st_l = torch.stack([eb_l >= 3, eb_l == 2, eb_l <= 1, rs.FG_["fsince"] <= 200, torch.ones_like(lr_)], 0) & lr_[None, :]
                en_l = (kfp_[:, 2].long() == int(E_.EN_INTENT)).double()
                ad_l = rs.LV_G * L_f.double()
                for s_l in range(5):
                    m_l = st_l[s_l]
                    rs.LVC_[s_l] += torch.stack([m_l.sum().double(), (L_f.double() * m_l).sum(), (L_f.double().abs() * m_l).sum(),
                                                 (en_l * m_l).sum(), (ad_l * m_l).sum(), (ad_l.abs() * m_l).sum()])
        rs.FG_["levadd"] = torch.where(rs.MINE_F, fightnet_.lever_add(rs.FG_["lev"], rs.LV_G, torch), rs.FG_["levadd"])
        lva_ = rs.FG_["levadd"] * rs.MINE_F.float()
        logits = head2_.add_bias(logits, fightnet_.lever_vec(lva_, ctx.ACTION_DIMS[ctx.I_HEAD], torch), ctx.HD_I0)
        rs.b_lev[t] = lva_.half()
        if t % BK == 0:
            sm_ = rs.MINE_F & (rs.FG_["st"][:, 5] > 0)
            if bool(sm_.any()):
                cz_ = lambda z_: (z_.float() - z_.float().mean(-1, keepdim=True)).norm(dim=-1)[sm_].sum().double()
                rs.FSZ_ += torch.stack([cz_(logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H]), lva_[sm_].abs().sum().double(),
                                        torch.zeros((), dtype=torch.float64, device=dev), torch.zeros((), dtype=torch.float64, device=dev),
                                        sm_.sum().double(), rs.FG_["lev"][sm_].abs().sum().double(),
                                        torch.zeros((), dtype=torch.float64, device=dev), rs.FG_["lev"][sm_].sum().double()])
                rs.LVMAX_ = torch.maximum(rs.LVMAX_, rs.FG_["lev"][sm_].abs().max().double())
        rs.b_val2[t] = net.v2(net.zl)
        assert not ctx.ORDER and not ctx.HEADL, "the frame's draw (teacher/train/draw30.py) is 3.0c's network's: no ordered outputs, no v0.4 head"
        lo_s = None
        if has_snaps and len(SNAP_IDX) > 0:
            g2_o_ = tuple(t_[SNAP_IDX] if t_ is not None else None for t_ in ctx.H2O.adds(onet.head2)) if (ctx.H2 and onet.h2_open) else None
            lo_s, _, h_o_ = onet.step(x[SNAP_IDX], rs.h_opp[SNAP_IDX],
                                      xl=(xlu_o_[SNAP_IDX] if xlu_o_ is not None else None),
                                      bt=(bt_t[SNAP_IDX] if bt_t is not None else None), g2=g2_o_)
            rs.h_opp[SNAP_IDX] = h_o_
            if rs.PIH_PLAY and rs.PO_ON:
                lo_s = head2_.add_bias(lo_s, PVO_[SNAP_IDX], ctx.HD_I0)
            if rs.FGO_ and t % BK == 0 and rs.FG_.get("xo") is not None:
                xr_o = rs.FG_["xo"][0][SNAP_IDX].clone()
                NT_ = ctx.ACTION_DIMS[ctx.I_HEAD]
                o0_ = sum(w_ for k_, w_ in ctx.FL["parts"][:3])
                xr_o[:, o0_:o0_ + NT_] = torch.log_softmax(
                    lo_s[:, ctx.HD_I0:ctx.HD_I0 + NT_].float() - (PVO_[SNAP_IDX] if rs.PO_ON else 0.0), -1)
                o1_ = o0_ + NT_
                xr_o[:, o1_:o1_ + int(ctx.H2L["size"])] = s_keep_o_[SNAP_IDX].float()
                o2_ = o1_ + int(ctx.H2L["size"])
                xr_o[:, o2_:o2_ + ctx.H] = rs.h_opp[SNAP_IDX, :ctx.H].float()
                Lo_, _ = ctx.FN_OPP(fightnet_.norm_in(ctx.FL, xr_o, torch))
                rs.FG_["lev"][SNAP_IDX] = torch.nan_to_num(Lo_.float())
            elif not rs.FGO_:
                rs.FG_["lev"][SNAP_IDX] = 0.0
            rs.FG_["levadd"][SNAP_IDX] = fightnet_.lever_add(rs.FG_["lev"][SNAP_IDX], float(ctx.FN_OPP_D[0]) if rs.FGO_ else 0.0, torch)
            lo_s = head2_.add_bias(lo_s, fightnet_.lever_vec(rs.FG_["levadd"][SNAP_IDX], ctx.ACTION_DIMS[ctx.I_HEAD], torch), ctx.HD_I0)
        G30_ = [DRAW30_.Group(logits, net.zl, net.move_aim if ctx.MA_ON else None, rs.ALLN_, ~ctx.snap_players if has_snaps else rs.ALLT_, rs.DR_[0])]
        if has_snaps and len(SNAP_IDX) > 0:
            G30_.append(DRAW30_.Group(lo_s, onet.zl, onet.move_aim if (ctx.MA_ON and rs.OPP_PART_R) else None, SNAP_IDX,
                                      torch.ones(len(SNAP_IDX), dtype=torch.bool, device=dev), rs.DR_[1]))
        D30O_ = DRAW30_.frame(G30_, rs.FING_, np.asarray(rs.FING_.script) == 0, rs.DZ_, rs.DRES_, ctx.DGEN, ctx.TURN_T, ctx.PITCH_T)
        act, rs.DZ_ = D30O_["act"], D30O_["lean"]
        if ctx.MA_ON:
            rs.b_kp[t] = torch.from_numpy(D30O_["keys"]).to(device=dev, dtype=torch.int8)
        logits, ds, lps = G30_[0].logits, G30_[0].ds, G30_[0].lps
        if has_snaps and len(SNAP_IDX) > 0:
            lo_s = G30_[1].logits
        if ctx.H2:
            rs.b_lpi[t] = lps[ctx.I_HEAD]
        if ctx.WCR:
            rs.b_lpw[t] = lps[ctx.HAND_HEAD]
        if ctx.FCR:
            rs.b_lpf[t] = lps[5]
        AT_.d30_frame(ctx, rs.D30_, logits, rs.TMU_, rs.DRES_, rs.MINE_F, rs.FG_, rs.O22_NOW, rs.HD_ if ctx.HELD else None,
                      ctx.H2S.adds(net.head2) if (ctx.H2 and t % BK == 0) else None,
                      rs.b_pull[t] if rs.b_pull is not None else None, rs.b_lev[t] if rs.b_lev is not None else None, t)
        rs.TMU_ = (AT_.turn_mean(ctx, logits), rs.DZ_[:, 0].clone(), rs.DRES_.clone())
        kcol_ = None
        if ctx.HELD:
            cur_h = rs.HD_["kf"][:, 2].long()
            fr_ = rs.HD_["te"] | ((cur_h == 0) & (t % 40 == 0))
            if fr_.any():
                gn_ = -torch.log(-torch.log(torch.rand(N, rs.NI_H, generator=ctx.HGEN, device=dev).clamp(1e-12, 1.0 - 1e-7)))
                cn_h = torch.rand(N, generator=ctx.HGEN, device=dev) < ((ctx.snap_players.float() * rs.HG_OPP + (~ctx.snap_players).float() * rs.HG_PLAY) if has_snaps else rs.HG_PLAY)
                rs.HD_["g"] = torch.where(fr_[:, None], gn_, rs.HD_["g"])
                rs.HD_["on"] = torch.where(fr_, cn_h, rs.HD_["on"])
            li_ = logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float()
            if has_snaps and len(SNAP_IDX) > 0:
                li_ = li_.clone()
                li_[SNAP_IDX] = lo_s[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float()
            ah_ = (torch.log_softmax(li_, -1) + rs.HD_["g"]).argmax(-1)
            rs.FG_["it"] = li_
            act[:, ctx.I_HEAD] = torch.where(rs.HD_["on"], ah_, act[:, ctx.I_HEAD])
            lps[ctx.I_HEAD] = ds[ctx.I_HEAD].log_prob(act[:, ctx.I_HEAD])
            if ctx.H2:
                rs.b_lpi[t] = lps[ctx.I_HEAD]
            rs.b_hfr[t], rs.b_hon[t] = fr_, rs.HD_["on"]
            kcol_ = rs.HD_["on"].long() * 3 + 4 * int(t % BK == 0)
            if ctx.PLAN is not None and not ctx.PLAN_OFF[0]:
                try:
                    mine_p = (~ctx.snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)
                    rs.PROLL_ |= rs.b_hfr[t]
                    if t % BK == 0:
                        j_p = t // BK
                        lsm_p = torch.log_softmax(rs.TL0_ if ctx.PIH else logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float(), -1)
                        rs.b_ps[j_p], rs.b_pf[j_p] = s_keep_.float(), lsm_p.exp()
                        rs.b_prow[j_p] = mine_p & rs.PREF_ & ~rs.b_rdx[t]
                        rs.PREF_ = torch.zeros_like(rs.PREF_)
                        on_p = rs.HD_["on"] & mine_p
                        lpl_p = torch.log(rs.PL_[:, 0].clamp(min=1e-6))
                        for k_i, k_p in enumerate(rs.PK_):
                            pk_p = (lsm_p + rs.HD_["g"] + k_p * lpl_p).argmax(-1)
                            rs.PCF_N[k_i] += (on_p & rs.PCF_ON & ~rs.PROLL_ & (rs.PCF_[k_i] >= 0) & (pk_p != rs.PCF_[k_i])).sum().float()
                            rs.PCF_[k_i] = torch.where(on_p, pk_p, torch.full_like(pk_p, -1))
                        rs.PCF_ON = on_p
                        rs.PROLL_ = torch.zeros_like(rs.PROLL_)
                except Exception:
                    ctx.plan_fail()
        if bt_ and wv_.kept(ctx.WV_L, t):
            hm_ = torch.where(ctx.snap_players[:, None], rs.h_opp, rs.h) if has_snaps else rs.h
            wx_ = torch.cat([rs.BS_.s.float(), hm_[:, :ctx.H].float()], 1).half()
            ctx.WV_ST[0].keep(wx_, ctx.WV_ACT(wx_.float()).squeeze(-1))
    act[:, ctx.L_HEAD] = torch.where(ctx.snap_players & has_snaps & (not opp_ns), act[:, ctx.L_HEAD], torch.zeros_like(act[:, ctx.L_HEAD]))
    rs.b_obs[:, t] = xc_
    rs.b_act[t], rs.b_val[t] = act, val
    if ctx.AUX_TW and t >= ctx.T - ctx.AUX_TW:
        rs.b_ht[t - (ctx.T - ctx.AUX_TW)] = net.zl.half().cpu()
    rs.b_bel[t] = torch.from_numpy(np.ascontiguousarray(rs.obs[:, ctx.BEL_IX], dtype=np.float32))
    if upd == 1:
        bel_check(ctx, rs.obs)
    rs.b_w[t] = ctx.learn * (1.0 - rs.scr)
    rs.b_teach[t] = torch.from_numpy(rs.teach).to(dev)
    rs.b_rj[t] = torch.from_numpy(rs.rjl).to(dev)
    rs.b_aux[t] = torch.from_numpy(rs.aux)
    tpay_ = AT_.trk_frame(ctx, net, rs.aux, rs.b_w[t], rs.TS_, rs.TK_, z=rs.BS_.s if rs.BS_ is not None else None) if (rs.TS_ is not None and bt_) else None
    an = act.cpu().numpy()
    if ctx.HELD:
        an = np.concatenate([an, kcol_.cpu().numpy()[:, None].astype(an.dtype)], 1)
    return act, ds, lps, tpay_, an, bt_
