"""A rollout's state (init_rollout_state: its buffers, the carry unpacked into rs) and its frame's network half
(run_net_and_draw_step): his network and the league's on their own seats, the brain's tick, the item picker's tick, the plan's pull,
the fight part's lever, the draw (draw30.frame), the held draw of his target, the rows the side lessons keep.

Reads ctx and C; writes rs (and the rings on ctx: the tracker's, the control's, the win value's stream)."""
from types import SimpleNamespace

import numpy as np
import torch

from teacher import change_kinds as chgk_
from teacher import control as control_
from teacher import fightnet as fightnet_
from teacher import fill30f as fill30f_
from teacher import head2 as head2_
from teacher import head2_train as h2t_
from teacher import side30f as side30f_
from teacher import torch_policy as TP
from teacher import tracker as tracker_
from teacher import win_value as wv_
from teacher.train import aux_track30 as AT_
from teacher.train import draw30 as DRAW30_
from teacher.train import pre_rollout30 as PR_
from teacher.train.setup_layout30 import bel_check


# ---- (3.0f, stage S5) THE SEAT'S SIDE OF THE SIDE TABLES, one frame at a time (the card's sections 1, 3d, 3e; teacher/fill30f.py). Written as
# the one seat runner's frame (BUILD.md S4/S6: teacher/seat30f.py, called by the trainer, the checks and the server alike, rule 9): it reads
# only the game's arrays and the network's answers, and holds per seat the brain's answers of its last tick, the price of a missing weapon,
# the stack he was short by. Stage S6 moves it to teacher/seat30f.py and has checks/torch_seats.py and server/seat.py call it.
class Side30f:
    """per seat: the brain's last answers (fill30f.answers / tracker_answers), whether they are known in this life, his yaw at that tick,
    the price's fading average [n, 3] and its input as read, the stack he was short by [n]. map_has [n, 3]: the map has the rocket launcher,
    railgun, lightning gun"""

    def __init__(self, n, map_has):
        self.n = int(n)
        self.map_has = np.asarray(map_has, bool)
        self.price = np.zeros((self.n, 3))
        self.price_in = np.zeros((self.n, 3))
        self.short = np.zeros(self.n)
        self.known = np.zeros(self.n, bool)
        self.yaw_tick = np.zeros(self.n)
        self.ans = None
        self.trk = np.zeros((self.n, len(tracker_.OUTS)))
        self.trk_x = np.zeros((self.n, len(tracker_.OUTS30F)))
        self.sit = self.sit_known = None

    def end_life(self, gone):
        """a death or a round's end: the brain's answers are no longer known in this life"""
        self.known &= ~np.asarray(gone, bool)

    def tables(self, A, yaw_now, pitch_now, tables, x=None, x_names=None):
        """the frame's tables as the network reads them (side30f.pack), the brain's placeholders filled from its last answers
        (fill30f.fill) on copies of the game's arrays A (wrows, wrows_add, wrows_known, erows, erows_known, sit, sit_known)"""
        import situation as SI_                              # (the game's: the trainer has game/ on its path)
        sit, sk = np.array(A["sit"], np.float64), np.array(A["sit_known"], np.float64)
        er, ek = np.array(A["erows"], np.float64), np.array(A["erows_known"], np.float64)
        if self.ans is not None:
            seen = sit[:, SI_.IX["the enemy seen now"]] > 0.5
            fill30f_.fill(sit, sk, er, ek, self.ans, self.known, seen, yaw_now, pitch_now, self.yaw_tick)
        self.sit, self.sit_known = sit.astype(np.float32), sk.astype(np.float32)
        src = SimpleNamespace(wrows=A["wrows"], wrows_add=A["wrows_add"], wrows_known=A["wrows_known"], erows=er.astype(np.float32),
                              erows_known=ek.astype(np.float32), sit=self.sit, sit_known=self.sit_known)
        return side30f_.pack(src, tables, x=x, x_names=x_names)

    def tick(self, net, sb, tin, ah_L, yaw, trk_mod):
        """the brain ticked: its answers held for the fill until the next tick"""
        ans = fill30f_.answers(net, sb, ah_L)
        self.trk, self.trk_x = fill30f_.tracker_answers(trk_mod, tin)
        ans.update(trk=self.trk, trk_x=self.trk_x)
        self.ans = ans
        self.yaw_tick = np.asarray(yaw, np.float64).copy()
        self.known[:] = True

    def after_step(self, efp_r, trow, owned_ix, ammo_ix, alive, in_view, game_start, lost_now):
        """after the network's step: the price fed by the every-frame part's worth (damage points), faded; the stack short. trow [n, 9, cols]
        his rows as read (owned and ammo by their columns: a weapon with an ammo share of 0 he lacks)"""
        has = np.asarray(trow[:, :, owned_ix]) > 0.5
        ammo = (np.asarray(trow[:, :, ammo_ix]) > 0.0).astype(np.float64)
        est = np.asarray(efp_r[..., 0], np.float64) * 100.0
        self.price = fill30f_.price_step(self.price, est, has, ammo, alive, in_view, game_start)
        self.price_in = fill30f_.price_input(self.price, has, ammo, self.map_has)
        self.short = fill30f_.short_step(self.short, lost_now, self.trk_x[:, tracker_.X_MARGIN] * tracker_.STACK_U, alive, game_start)

    def h2_seat(self):
        return fill30f_.h2_seat(self.price_in, self.short, self.trk, self.trk_x)

    def lever_seat(self):
        return fill30f_.lever_seat(self.price_in, self.short, self.sit, self.sit_known, self.trk_x)


def f30_pack_known(trow, terow, tsit, nv):
    """the stored form of the tables (the learner reads them back to the bit): the values in half precision (pack already rounded them) and
    every known flag (0 or 1) packed in bits. nv: the values' widths (row, erow, sit) -> (row values, erow values, sit values, bits)"""
    kn = np.concatenate([trow[..., nv[0]:].reshape(len(trow), -1), terow[..., nv[1]:].reshape(len(terow), -1), tsit[..., nv[2]:]], 1)
    if not np.isin(kn, (0.0, 1.0)).all():
        raise ValueError("a known flag of the side tables is not 0 or 1: the stored bits would not be what the network read")
    return (trow[..., :nv[0]].astype(np.float16), terow[..., :nv[1]].astype(np.float16), tsit[..., :nv[2]].astype(np.float16),
            np.packbits(kn.astype(bool), axis=1))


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
    rs.obs, rs.aux, rs.legs_x, rs.scr, rs.h, rs.h_opp = (
        C[k_] for k_ in ("obs", "aux", "legs_x", "scr", "h", "h_opp")
    )
    rs.wrows, rs.waim = C["wrows"], C["waim"]                # (3.0e, card 18) every seat's nine weapon rows and aim points, this frame's
    rs.tabsent = C["tabsent"]                                # (3.0e, change 19) every seat's targets that lead nowhere this round, this frame's
    rs.rjl, rs.b_rj = C["rjl"], torch.zeros(T, N, dtype=torch.int8, device=dev)
    rs.b_obs = ctx.OBS_POOL[upd % 2]
    if rs.b_obs is None:
        rs.b_obs = ctx.OBS_POOL[upd % 2] = torch.empty(N, T, ctx.OBS_DIM, dtype=torch.float16)
    rs.TOK_ = C.get("tok")
    rs.b_btok, rs.btg_ = None, float(C.get("btg", 0.0))
    rs.rfg_ = float(C.get("rfg", 0.0))
    if ctx.RF:
        net.rfg = rs.rfg_
    net.turn_mid_g = float(C.get("tmg", 1.0))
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
    rs.b_lo = torch.zeros(T, N, device=dev)
    rs.b_lx = torch.zeros(T, N, ctx.LEGS_D)
    rs.b_lr = torch.full((T, N, 4), -1, dtype=torch.int8, device=dev)
    rs.b_llp = torch.zeros(T, N, device=dev)
    rs.b_lab = torch.full((T, N, 5), -1, dtype=torch.int8, device=dev)
    rs.b_iteach = torch.zeros(T, N, dtype=torch.long, device=dev)
    rs.b_aux = torch.zeros(T + 1, N, len(ctx.AUX_COLS), dtype=torch.float16)
    rs.TS_ = AT_.trk_stats_new(ctx) if ctx.TRK_ON else None
    rs.b_ht = torch.zeros(ctx.AUX_TW, N, ctx.H, dtype=torch.float16) if ctx.AUX_TW else None
    rs.b_bel = torch.zeros(T + 1, N, 5)
    rs.h0 = rs.h.clone()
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
    rs.b_tabs = torch.zeros(T, N, NI_H, dtype=torch.bool)    # (3.0e, change 19) the targets that lead nowhere as each frame's draw read
    #                                                          them (on the host, as b_lx): the learner's recomputation masks the same
    rs.KEPT_H = torch.ones(NI_H, dtype=torch.bool, device=dev)   # (the item picker's targets his network can play; the readout
    if not ctx.HOLD_T:                                           # fight.lever.sizes.items reads only these: the holding places,
        rs.KEPT_H[int(E_.HOLD_INTENT):int(E_.HOLD_INTENT) + int(E_.HOLD_SLOTS)] = False   # held at HOLD_OUT, are left out)
    rs.HD_ = C.get("hd")
    if rs.HD_ is None:
        rs.HD_ = dict(
            g=-torch.log(-torch.log(torch.rand(N, NI_H, generator=ctx.HGEN, device=dev).clamp(1e-12, 1.0 - 1e-7))),
            on=torch.zeros(N, dtype=torch.bool, device=dev),
            te=torch.ones(N, dtype=torch.bool, device=dev),
            kf=torch.zeros(N, head2_.KEEP_FEAT, device=dev),
        )
    rs.HG_PLAY = float(net.head2.held_g)
    rs.HG_OPP = float(onet.head2.held_g) if (has_snaps and onet.h2_open) else 0.0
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
        rs.PFL_ = float(ctx.H2L["slowplan"]["floor"])       # (his: the trainer's pull_floor; 3.0e: each league file its own, PFLS_)
        if has_snaps:
            rs.PL_ = torch.where(ctx.snap_players[:, None, None], head2_.plan_odds(onet.head2, ctx.H2O.s) if rs.PO_ON else rs.PU_, rs.PL_)
        rs.MINE_P = ((~ctx.snap_players) if has_snaps else torch.ones(N, dtype=torch.bool, device=dev)).float()
        rs.PGS_ = (rs.MINE_P * rs.PG_PLAY + (1.0 - rs.MINE_P) * rs.PG_OPP)[:, None]
        rs.PFLO_ = float(ctx.OPP_FLOOR[0]) if has_snaps else rs.PFL_
        rs.PFLS_ = (rs.PFL_ if rs.PFLO_ == rs.PFL_       # (one floor for every seat: the number, as before, bit for bit)
                    else (rs.MINE_P * rs.PFL_ + (1.0 - rs.MINE_P) * rs.PFLO_)[:, None])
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
        rs.FG_ = dict(st=torch.zeros(N, 7, device=dev), F=None)   # (the fight part's seat state: the game's fight numbers, its features)
    if rs.FG_.get("lev") is None:
        rs.FG_["lev"] = torch.zeros(N, device=dev)
        rs.FG_["levadd"] = torch.zeros(N, device=dev)
        rs.FG_["fsince"] = torch.full((N,), 1e9, device=dev)
    rs.J_F = T // BK
    rs.FX_ = torch.zeros(rs.J_F, rs.NM_F, int(ctx.FL["width"]), dtype=torch.float16)
    rs.FV_ = torch.zeros(rs.J_F + 1, rs.NM_F, 2, device=dev)
    rs.FPAY_ = torch.zeros(T, rs.NM_F, 3, device=dev)
    rs.FDN_ = torch.zeros(T, rs.NM_F, device=dev)
    rs.FEV_ = []
    rs.FPS_ = dict(t=[], i=[], tin=[], G=[], pts=[], ok=[])
    rs.b_fpr = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.FC_ = torch.zeros(64, dtype=torch.float64, device=dev)
    rs.FSZ_ = torch.zeros(8, dtype=torch.float64, device=dev)
    rs.b_lev = torch.zeros(T, N, dtype=torch.float16, device=dev)
    rs.LV_G = float(ctx.LEV_GV[0])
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
        ctx.WV_ST[0] = wv_.Stream(ctx.WV_L, N, "cpu", group=2)
    if ctx.CTL_ON:
        ctx.CTL_G0[upd] = ctx.CTL_G[0]
        if ctx.CTL_RING[0] is None:
            ctx.CTL_RING[0] = control_.Ring(ctx.CTL_L, N, T)
            print("control: the ring of states, {} slots of {} x {} ({:.2f} GB on the host)".format(
                ctx.CTL_RING[0].S, N, ctx.CTL_L["width"], ctx.CTL_RING[0].nbytes() / 1e9), flush=True)
    rs.bs0 = rs.BS_.s.clone() if rs.BS_ is not None else None
    if rs.BS_ is not None:
        assert float(rs.BS_.cnt.abs().max()) == 0.0, "the belief's rollout must start on a tick's boundary"
    rs.agg, rs.agg_map, rs.trips, rs.lk = {}, {}, [], [0, 0]
    rs.RP_ = dict(net=0.0, legs_net=0.0, send=0.0, wait=0.0, gather=0.0)
    rs.FING_, rs.DZ_, rs.DRES_ = C["fing"], C["dice_z"], C["dice_reset"]
    rs.DMEM_ = (float(a.aim_dice_memory_ms), float(ctx.OPP_DICE[0]) if has_snaps else 0.0)
    rs.DR_ = (ctx.AD_.keep_share(rs.DMEM_[0]), ctx.AD_.keep_share(rs.DMEM_[1]))
    rs.OPP_PART_R = bool(ctx.OPP_PART[0]) if has_snaps else False
    rs.h2cpg_ = float(a.h2_cpay)
    rs.b_kp = torch.zeros(T, N, 4, dtype=torch.int8, device=dev) if ctx.MA_ON else None
    rs.MA_V2 = bool(ctx.MA_ON and net.move_aim.reads_row)   # (3.0f: the part reads the weapon row: version 2 or 3)
    rs.AFTER_W = len(net.move_aim.after_cols) if rs.MA_V2 else 0
    rs.b_wpn = torch.zeros(T, N, dtype=torch.int8, device=dev) if rs.MA_V2 else None    # (3.0e, card 18) the weapon that played, and its
    rs.b_wrow = torch.zeros(T, N, rs.wrows.shape[-1], dtype=torch.float16) if rs.MA_V2 else None   # row as read (on the host, as b_lx),
    rs.b_waft = torch.zeros(T, N, rs.AFTER_W, dtype=torch.float16) if rs.MA_V2 else None    # and the trigger's facts after the turn (W-128)
    rs.f30_arr = C.get("f30")                                # (3.0f, stage S5) the game's side tables and perceived shots of this frame
    rs.AUXI_ = {c_: i_ for i_, c_ in enumerate(E_.AUX_COLS)}
    rs.F30_LOST = C.get("f30_lost") if C.get("f30_lost") is not None else np.zeros(N, bool)
    rs.F30 = bool(net.plays_f30())                           # (3.0f, stage S5) his network's side part plays: the tables, the labels, the signals
    if rs.F30:
        _init_f30(ctx, rs, net, C, T, N, dev)
    rs.D30_ = torch.zeros(24, dtype=torch.float64, device=dev)
    rs.WKEEP_ = torch.zeros(2, 2, dtype=torch.float64, device=dev)   # (3.0e, a readout) the weapon key's p(no switch), by kind of round
    rs.TMU_ = None
    rs.ALLN_ = torch.arange(N, device=dev)
    rs.ALLT_ = torch.ones(N, dtype=torch.bool, device=dev)
    return rs


def _init_f30(ctx, rs, net, C, T, N, dev):
    """(3.0f, stage S5) a rollout's buffers of the side tables as read, the every-frame part's answers as read, the brain's shot counts, the
    trigger's facts (fire_ready, the trigger played, the fire's mask), the weapon finger free; the seat runner from the carry"""
    rs.f30_arr = C["f30"]
    rs.FS = C.get("f30_seats")
    if rs.FS is None:
        rs.FS = C["f30_seats"] = Side30f(N, C["f30_map_has"])
    cfg = net.side.cfg
    tb = cfg["tables"]
    rs.F30_NV = (len(tb["row"]), len(tb["erow"]), len(tb["sit"]))
    rs.F30_KB = (9 * rs.F30_NV[0] + 9 * rs.F30_NV[1] + rs.F30_NV[2] + 7) // 8
    rs.F30_OWN = list(tb["row"]).index("owned")
    rs.F30_AMMO = list(tb["row"]).index("ammo")
    rs.F30_TOWN = tb.get("town") is not None
    net.side.wfade.fill_(float(ctx.a.wfade))                 # (ANSWERS 5) the old weapon scores' share this rollout plays (the run's clock)
    rs.f_trow = torch.zeros(T, N, 9, rs.F30_NV[0], dtype=torch.float16)
    rs.f_terow = torch.zeros(T, N, 9, rs.F30_NV[1], dtype=torch.float16)
    rs.f_tsit = torch.zeros(T, N, rs.F30_NV[2], dtype=torch.float16)
    rs.f_known = torch.zeros(T, N, rs.F30_KB, dtype=torch.uint8)
    rs.f_efp = torch.zeros(T, N, 9, 2, dtype=torch.float16)
    rs.f_shot = torch.zeros(T, N, 9, dtype=torch.int8)
    rs.f_ready = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.f_kind = torch.zeros(T, N, dtype=torch.int8, device=dev)
    rs.f_mask = torch.ones(T, N, dtype=torch.bool, device=dev)
    rs.f_wfree = torch.zeros(T, N, dtype=torch.bool, device=dev)
    rs.f_price = torch.zeros(T, N, 3, dtype=torch.float16)
    rs.f_owned = torch.zeros(T, N, 9, dtype=torch.bool)
    rs.FX30_ = torch.zeros(T // ctx.BK, rs.NM_F, fightnet_.x30f_width(ctx.FL), dtype=torch.float16) if fightnet_.x30f_width(ctx.FL) else None
    rs.F30_LT = torch.zeros(6, dtype=torch.float64, device=dev)   # (the movement part's add on threat frames: n, body, all; off threat: n, body, all)
    rs.F30_GS = np.ones(N, bool)                             # (a game's start: the price's and the stack's reset; the carry's first frame counts)
    if C.get("f30_gs") is not None:
        rs.F30_GS = C["f30_gs"]
    rs.F30_SECS = dict(tables=0.0, seat=0.0)


def _f30_tables(ctx, rs, net, xc_np, t):
    """(3.0f, stage S5) this frame's tables, filled and packed (the seat runner), stored; -> the network's side tuple on the card"""
    import time as time_
    t0_ = time_.perf_counter()
    yaw_ = rs.aux[:, rs.AUXI_["yaw"]]
    pit_ = rs.aux[:, rs.AUXI_["pitch"]]
    tb = net.side.cfg["tables"]
    pk = rs.FS.tables(dict(rs.f30_arr, wrows=rs.wrows), yaw_, pit_, tb,
                      x=xc_np if rs.F30_TOWN else None, x_names=ctx.INPUT_NAMES_CK if rs.F30_TOWN else None)
    rv, ev, sv, kb = f30_pack_known(pk[0], pk[1], pk[2], rs.F30_NV)
    rs.f_trow[t], rs.f_terow[t], rs.f_tsit[t] = torch.from_numpy(rv), torch.from_numpy(ev), torch.from_numpy(sv)
    rs.f_known[t] = torch.from_numpy(kb)
    rs.f_shot[t] = torch.from_numpy(np.asarray(rs.f30_arr["fr_shot"]) > 0.5).to(torch.int8)
    rs.f_owned[t] = torch.from_numpy(pk[0][:, :, rs.F30_OWN] > 0.5)
    rs.F30_PK = pk
    rs.F30_SECS["tables"] += time_.perf_counter() - t0_
    return tuple(torch.from_numpy(np.ascontiguousarray(a_)).to(ctx.dev) for a_ in pk)


def run_net_and_draw_step(ctx, rs, net, onet, upd, t, has_snaps, opp_ns):
    """Run learner/opponent networks, tracker/lever, frame draw, and held-draw selection for frame `t`."""
    a, dev, N, BK, E_ = ctx.a, ctx.dev, ctx.N, ctx.BK, ctx.E_
    SNAP_IDX = ctx.SNAP_IDX
    xc_ = torch.from_numpy(PR_.norm(ctx, rs.obs))
    x = xc_.to(dev)
    bt_t = None
    if rs.TOK_ is not None:
        from teacher import btoken as btoken_
        pose_, zm_ = btoken_.pose_from_aux(rs.aux, rs.AUXC_)
        rs.TOK_.see(rs.obs)
        bt16_ = torch.from_numpy(rs.TOK_.features(pose_, zm_))
        rs.b_btok[:, t] = bt16_
        bt_t = bt16_.to(dev).float()
    xlu_ = torch.from_numpy(rs.legs_x).to(dev)
    tab_h_ = torch.from_numpy(np.ascontiguousarray(rs.tabsent, dtype=bool))   # (3.0e, change 19) the frame's targets that lead nowhere
    rs.b_tabs[t] = tab_h_
    tab_ = tab_h_.to(dev)
    O22_FR = rs.O22_NOW
    side_ = _f30_tables(ctx, rs, net, xc_.numpy(), t) if rs.F30 else None   # (3.0f, stage S5) the side tables as the network reads them
    with torch.no_grad():
        logits, val, rs.h = net.step(x, rs.h, xl=xlu_, bt=bt_t, g2=ctx.H2S.adds(net.head2) if ctx.H2 else None, absent=tab_, side=side_)
        f30n_ = net.f30 if rs.F30 else None
        if rs.F30:                                           # (3.0f) the every-frame part's answers as read; the price, the stack short
            import time as time_
            t1_ = time_.perf_counter()
            efp_np = f30n_["efp_r"].float().cpu().numpy()
            rs.f_efp[t] = torch.from_numpy(efp_np).half()
            al_np = (rs.FG_["st"][:, 5] > 0).cpu().numpy()
            rs.FS.after_step(efp_np, rs.F30_PK[0], rs.F30_OWN, rs.F30_AMMO, al_np, rs.aux[:, rs.AUXI_["en_in_view"]] > 0.5, rs.F30_GS,
                             rs.F30_LOST)
            rs.f_price[t] = torch.from_numpy(rs.FS.price_in).half()
            rs.F30_SECS["seat"] += time_.perf_counter() - t1_
            if net.legs_add is not None:                     # (the dodge's readout, card 2e: the movement part's add on threat frames)
                la_ = net.legs_add.float()
                sit_np = rs.FS.sit
                import situation as SI_
                shell_ = (rs.FS.sit_known[:, SI_.IX["the nearest enemy shell: seconds to its closest pass"]] > 0.5) & (
                    sit_np[:, SI_.IX["the nearest enemy shell: seconds to its closest pass"]] * 2.0 < 0.3)
                thr_ = torch.from_numpy((rs.aux[:, rs.AUXI_["en_in_view"]] > 0.5) | shell_).to(ctx.dev) & rs.MINE_F & (rs.FG_["st"][:, 5] > 0)
                oth_ = ~thr_ & rs.MINE_F & (rs.FG_["st"][:, 5] > 0)
                bn_, an_ = la_[:, :9].norm(dim=-1).double(), la_.norm(dim=-1).double()
                rs.F30_LT += torch.stack([thr_.sum().double(), (bn_ * thr_).sum(), (an_ * thr_).sum(),
                                          oth_.sum().double(), (bn_ * oth_).sum(), (an_ * oth_).sum()])
        s_keep_ = s_keep_o_ = None
        if ctx.H2:
            rs.b_vh[t] = head2_.value(net.head2, ctx.H2S.s, rs.h)
            s_keep_, s_keep_o_ = ctx.H2S.s, ctx.H2O.s
        shots_ = (torch.from_numpy(np.asarray(rs.f30_arr["fr_shot"], np.float32)).to(dev)   # (3.0f S4b: the brain's shot count)
                  if (rs.f30_arr is not None and hasattr(net.belief, "shots")) else None)
        bt_ = rs.BS_ is not None and rs.BS_.frame(net.belief, x, (t + 1) % BK == 0, shots=shots_)
        if bt_ and rs.F30:                                   # (3.0f) the brain ticked: its answers held for the block's fill
            rs.FS.tick(net, rs.BS_.s, tracker_.inp(ctx.TRK_L, rs.BS_.s, x), ctx.AH_L, rs.aux[:, rs.AUXI_["yaw"]], net.head2.trk)
        if bt_ and not ctx.O22_OFF[0]:
            try:
                if ctx.TRK_RING[0].kept(ctx.TRK_G0[upd] + t):
                    o_f_ = torch.from_numpy(O22_FR)
                    al_ = torch.from_numpy(np.asarray(rs.aux[:, rs.O22_IX["en_alive"]], np.float32))
                    tr_ = torch.stack([o_f_[rs.FOE_, 0] / 100.0, o_f_[rs.FOE_, 1] / 100.0, o_f_[:, 2] / 100.0,
                                       o_f_[:, 3] / 100.0, o_f_[:, 4], al_[rs.FOE_], al_], 1)
                    ctx.TRK_RING[0].push(ctx.TRK_G0[upd] + t, torch.cat([tracker_.inp(ctx.TRK_L, rs.BS_.s, x).cpu(), tr_], 1))
                    if hasattr(net.head2.trk, "x30f"):       # (3.0f S4b) the new readouts' labels of the moment, at the kept row's frame
                        AT_.trk30f_put_now(ctx, ctx.TRK_G0[upd] + t, rs.aux)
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
            x30h_ = (torch.from_numpy(rs.FS.h2_seat()).to(dev) if (rs.F30 and head2_.has_x30f(net.head2)) else None)   # (3.0f) the item facts
            u2_ = head2_.feats(ctx.H2L, hands=rs.h, ctrl=head2_.control_t(net, sb_, head2_.ctrl_src(ctx.H2L)), goal=GU_, x30f=x30h_, **rd_)
            rs.b_u2[t // BK] = u2_.half().cpu()
            ctx.H2S.tick(net.head2, u2_)
            if has_snaps and onet.h2_open:
                ctx.H2O.tick(onet.head2, head2_.feats(ctx.H2L, hands=rs.h_opp, ctrl=head2_.control_t(net, sb_, head2_.ctrl_src(ctx.H2L)),
                                                      goal=GU_, x30f=x30h_, **rd_))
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
            fl_ = rs.PFLS_
            if rs.F30:                                       # (3.0f, card 3e) the rail target's floor where his rail price is above zero
                prg_ = torch.from_numpy(rs.FS.price_in[:, 1].astype(np.float32)).to(dev) * rs.MINE_P
                fl_ = h2t_.target_floor(rs.PFLS_ if torch.is_tensor(rs.PFLS_) else float(rs.PFLS_), prg_, rs.NI_H).to(dev)
            pv_ = head2_.pull_vec(rs.PL_.gather(1, rs.PHS_[:, None, None].expand(-1, 1, rs.NI_H)).squeeze(1), rs.PGS_, fl_)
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
            x30_f = None
            if fightnet_.x30f_width(ctx.FL):                 # (3.0f) the fight facts (the league's lever reads them through its own layer)
                seat_f = rs.FS.lever_seat() if rs.F30 else np.zeros((N, len(ctx.FL["x30f"]["seat"])), np.float32)
                x30_f = fightnet_.lever_x30f(ctx.FL, x, torch.from_numpy(seat_f))
                if rs.F30:
                    rs.FX30_[j_f] = x30_f[rs.MI_F].half().cpu()
            L_f, V_f = ctx.FN_ACT(xn_f, x30_f) if x30_f is not None else ctx.FN_ACT(xn_f)
            rs.FC_[46] += (~torch.isfinite(L_f)).sum() + (~torch.isfinite(V_f)).sum()
            if not bool(torch.isfinite(L_f).all()):
                print("MAJOR PROBLEM: the lever is not finite on {} seats".format(int((~torch.isfinite(L_f)).sum())), flush=True)
                L_f, V_f = torch.nan_to_num(L_f), torch.nan_to_num(V_f)
            rs.FG_["lev"] = torch.where(rs.MINE_F, L_f.float(), torch.zeros_like(rs.FG_["lev"]))
            rs.FG_["xo"] = (xr_f, None, None, trr_f)
            rs.FG_["x30"] = x30_f
            rs.FX_[j_f] = xn_f[rs.MI_F].half().cpu()
            rs.FV_[j_f] = V_f[rs.MI_F].float()
            pe_f = rs.MI_F[(torch.arange(rs.NM_F, device=dev) % max(1, int(a.fight_pass_every))) == (j_f % max(1, int(a.fight_pass_every)))]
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
                if net.absent_on:                            # (3.0e, change 19) each seat's targets left out where they lead nowhere
                    kp_ = (rs.KEPT_H[None, :] & ~tab_).float()   # this round (held at ABSENT_OUT): the centred size over his playable ones
                    zf_ = logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H].float() * kp_
                    zc_ = (zf_ - zf_.sum(-1, keepdim=True) / kp_.sum(-1, keepdim=True).clamp(min=1.0)) * kp_
                    cz_items_ = zc_.norm(dim=-1)[sm_].sum().double()
                else:
                    cz_items_ = cz_(logits[:, ctx.HD_I0:ctx.HD_I0 + rs.NI_H][:, rs.KEPT_H])
                rs.FSZ_ += torch.stack([cz_items_, lva_[sm_].abs().sum().double(),
                                        torch.zeros((), dtype=torch.float64, device=dev), torch.zeros((), dtype=torch.float64, device=dev),
                                        sm_.sum().double(), rs.FG_["lev"][sm_].abs().sum().double(),
                                        torch.zeros((), dtype=torch.float64, device=dev), rs.FG_["lev"][sm_].sum().double()])
                rs.LVMAX_ = torch.maximum(rs.LVMAX_, rs.FG_["lev"][sm_].abs().max().double())
        rs.b_val2[t] = net.v2(net.zl)
        lo_s = None
        if has_snaps and len(SNAP_IDX) > 0:
            g2_o_ = tuple(t_[SNAP_IDX] if t_ is not None else None for t_ in ctx.H2O.adds(onet.head2)) if (ctx.H2 and onet.h2_open) else None
            so_ = tuple(a_[SNAP_IDX] for a_ in side_) if (side_ is not None and onet.plays_f30()) else None   # (3.0f: a league file
            lo_s, _, h_o_ = onet.step(x[SNAP_IDX], rs.h_opp[SNAP_IDX],                               # of 3.0f's shape reads the tables too)
                                      xl=xlu_[SNAP_IDX],
                                      bt=(bt_t[SNAP_IDX] if bt_t is not None else None), g2=g2_o_, absent=tab_[SNAP_IDX], side=so_)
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
                xo30_ = rs.FG_.get("x30")
                Lo_, _ = (ctx.FN_OPP(fightnet_.norm_in(ctx.FL, xr_o, torch), xo30_[SNAP_IDX]) if xo30_ is not None
                          else ctx.FN_OPP(fightnet_.norm_in(ctx.FL, xr_o, torch)))
                rs.FG_["lev"][SNAP_IDX] = torch.nan_to_num(Lo_.float())
            elif not rs.FGO_:
                rs.FG_["lev"][SNAP_IDX] = 0.0
            rs.FG_["levadd"][SNAP_IDX] = fightnet_.lever_add(rs.FG_["lev"][SNAP_IDX], float(ctx.FN_OPP_D[0]) if rs.FGO_ else 0.0, torch)
            lo_s = head2_.add_bias(lo_s, fightnet_.lever_vec(rs.FG_["levadd"][SNAP_IDX], ctx.ACTION_DIMS[ctx.I_HEAD], torch), ctx.HD_I0)
        G30_ = [DRAW30_.Group(logits, net.zl, net.move_aim if ctx.MA_ON else None, rs.ALLN_, ~ctx.snap_players if has_snaps else rs.ALLT_, rs.DR_[0],
                              f30=f30n_)]
        if has_snaps and len(SNAP_IDX) > 0:
            G30_.append(DRAW30_.Group(lo_s, onet.zl, onet.move_aim if (ctx.MA_ON and rs.OPP_PART_R) else None, SNAP_IDX,
                                      torch.ones(len(SNAP_IDX), dtype=torch.bool, device=dev), rs.DR_[1],
                                      f30=onet.f30 if (so_ is not None) else None))
        if rs.F30:                                           # (3.0f, card 3a) the weapon finger free: a weapon key can be pressed this frame
            wkh_ = rs.FING_.wkey_hold                        # (none yet: every finger free, as game/game_keys.py starts it at 4)
            rs.f_wfree[t] = (torch.ones(N, dtype=torch.bool, device=dev) if wkh_ is None
                             else torch.from_numpy(np.asarray(wkh_) + 1 >= 4).to(dev))
        D30O_ = DRAW30_.frame(G30_, rs.FING_, np.asarray(rs.FING_.script) == 0, rs.DZ_, rs.DRES_, ctx.DGEN, ctx.TURN_T, ctx.PITCH_T,
                              rows=rs.wrows, aims=rs.waim, trow=(rs.F30_PK[0] if rs.F30 else None),
                              body_gen=(ctx.BGEN if rs.F30 else None))
        if rs.F30 and D30O_["ready"] is not None:           # (3.0f, card 3c) the trigger's facts as played
            rs.f_ready[t] = torch.from_numpy(np.asarray(D30O_["ready"], bool)).to(dev)
            rs.f_kind[t] = D30O_["fire_kind"].to(dev)
            rs.f_mask[t] = D30O_["fire_mask"].to(dev)
        act, rs.DZ_ = D30O_["act"], D30O_["lean"]
        if ctx.MA_ON:
            rs.b_kp[t] = torch.from_numpy(D30O_["keys"]).to(device=dev, dtype=torch.int8)
        if rs.MA_V2:
            rs.b_wpn[t] = torch.from_numpy(D30O_["wpn"]).to(device=dev, dtype=torch.int8)
            rs.b_wrow[t] = D30O_["row"].half().cpu()
            rs.b_waft[t] = D30O_["after"].half().cpu()
        logits, ds, lps = G30_[0].logits, G30_[0].ds, G30_[0].lps
        if has_snaps and len(SNAP_IDX) > 0:
            lo_s = G30_[1].logits
        if ctx.H2:
            rs.b_lpi[t] = lps[ctx.I_HEAD]
        AT_.d30_frame(ctx, rs.D30_, logits, rs.TMU_, rs.DRES_, rs.MINE_F, rs.FG_, rs.O22_NOW, rs.HD_ if ctx.HELD else None,
                      ctx.H2S.adds(net.head2) if (ctx.H2 and t % BK == 0) else None,
                      rs.b_pull[t] if rs.b_pull is not None else None, rs.b_lev[t] if rs.b_lev is not None else None, t)
        rs.TMU_ = (AT_.turn_mean(ctx, logits), rs.DZ_[:, 0].clone(), rs.DRES_.clone())
        rs.WKEEP_ += TP.wkey_keep_frame(logits, x, ctx.WKEY_RULE, rs.MINE_F)   # (3.0e) his seats' p(keep) + p(the key in hand)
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
                        rs.b_prow[j_p] = mine_p & rs.PREF_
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
    rs.b_rj[t] = torch.from_numpy(rs.rjl).to(dev)
    rs.b_aux[t] = torch.from_numpy(rs.aux)
    if rs.TS_ is not None and bt_:
        AT_.trk_frame(ctx, net, rs.aux, rs.b_w[t], rs.TS_, z=rs.BS_.s if rs.BS_ is not None else None)
    an = act.cpu().numpy()
    if ctx.HELD:
        an = np.concatenate([an, kcol_.cpu().numpy()[:, None].astype(an.dtype)], 1)
    return act, ds, lps, an, bt_
