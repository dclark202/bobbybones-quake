"""Setup of auxiliary heads/optimizers: win_value, control, slowplan, fight22 lever, head2 state, gates, and overlap."""
import copy
import json
import os
import sys
import threading
import time

import numpy as np
import torch

from teacher import belief as belief_
from teacher import btoken as btoken_
from teacher import fightnet as fightnet_
from teacher import h2freeze as h2frz_
from teacher import head2 as head2_
from teacher import slowplan as slowplan_
from teacher import tracker as tracker_
from teacher import win_value as wv_
from teacher.train import settings30
from teacher.train.ctx30 import require
from teacher.train.worker30 import Fingers


def _setup_win_value_and_rings(ctx):
    a, pol, dev = ctx.a, ctx.pol, ctx.dev
    ctx.CTL_GEN = torch.Generator().manual_seed(4046)
    ctx.CTL_RING, ctx.CTL_G, ctx.CTL_G0 = [None], [0], {}
    ctx.CTL_T0 = float(a.control_start)
    ctx.FOD_GEN, ctx.FOD_RING, ctx.FOD_G, ctx.FOD_G0 = torch.Generator().manual_seed(4048), [None], [0], {}
    ctx.FOD_OPT = torch.optim.Adam(pol.fight.parameters(), lr=a.fight_lr) if ctx.FOD_ON else None
    ctx.SPR_GEN, ctx.SPR_RING, ctx.SPR_G, ctx.SPR_G0 = torch.Generator().manual_seed(4052), [None], [0], {}
    ctx.R24 = ctx.R24_OPT = ctx.R24_L = ctx.R24_IX = None
    ctx.R24_RING, ctx.R24_HIST, ctx.R24_G, ctx.R24_G0 = [None], [None], [0], {}
    require(ctx.BEL and set(ctx.groups) == {2}, "the win value reads the brain's state, in duels only (group 2)")
    require(a.steps % (ctx.BK * a.win_value_every) == 0, "steps {} is not a whole number of the win value's kept ticks ({} x {})".format(
        a.steps, ctx.BK, a.win_value_every))
    ctx.WV_L = (ctx.WV_CK["layout"] if ctx.WV_CK is not None
                else wv_.layout(bel=int(ctx.BEL_L["hid"]), mem=ctx.H, hid=a.win_value_hid, every=a.win_value_every,
                                tick=ctx.BK, gamma=a.win_value_gamma, lam=a.win_value_lam, cal_every=a.win_value_cal_every))
    ctx.WV = wv_.make_module(ctx.WV_L).to(dev)
    if ctx.WV_CK is not None:
        ctx.WV.load_state_dict(ctx.WV_CK["model"])
    ctx.WV_ACT = copy.deepcopy(ctx.WV)
    ctx.WV_OPT = torch.optim.Adam(ctx.WV.parameters(), lr=a.win_value_lr)
    ctx.WV_GEN = torch.Generator().manual_seed(4048)
    ctx.WV_T0 = float(a.win_value_start)
    ctx.WV_PREV, ctx.WV_ST = [None], [None]
    ctx.MS = ctx.MS_OPT = ctx.MS_L = ctx.APR = ctx.APR_OPT = ctx.APR_L = None
    ctx.STAY = ctx.STAY_OPT = ctx.STAY_L = None
    ctx.STAY_ACT = [None]
    ctx.KN = ctx.KN_OPT = ctx.KN_L = ctx.SPW = ctx.SPW_OPT = ctx.SPW_L = None
    ctx.HW_IX, ctx.HW_G = -1, 1.0


def _setup_slowplan_and_fight(ctx):
    a, pol, dev, out = ctx.a, ctx.pol, ctx.dev, ctx.out
    ctx.PLAN = ctx.PLAN_OPT = ctx.PLAN_L = ctx.PLAN_GEN = None
    ctx.PLAN_ST, ctx.PLAN_LOCK = [None], threading.Lock()
    ctx.PIH = bool(ctx.H2 and head2_.has_slowplan(ctx.H2L))
    ctx.PULL_GV, ctx.PLAY_SD = [0.0], {}
    require(a.plan and ctx.HELD and ctx.PIH, "the pull needs the slow plan inside the head (plan 1, held 1, a head with its plan)")
    ctx.H2L["slowplan"] = dict(ctx.H2L["slowplan"], every=int(a.plan_every), floor=float(a.pull_floor))
    ctx.PLAN_L = head2_.slowplan_layout(ctx.H2L)
    ctx.PLAN = pol.head2.plan
    ctx.PLAN_OPT = torch.optim.Adam(ctx.PLAN.parameters(), lr=a.plan_lr, eps=1e-8)
    if ctx.PLAN_OPT_CK is not None:
        ctx.PLAN_OPT.load_state_dict(ctx.PLAN_OPT_CK)
    ctx.PLAN_GEN = slowplan_.generator()
    with torch.no_grad():
        pol.head2.pull_g.fill_(min(5.0, float(a.pull_g)))
        pol.head2.pull_h.fill_(float(a.pull_h))
    ctx.PULL_GV[0] = float(pol.head2.pull_g)
    assert 0 <= int(round(float(pol.head2.pull_h))) < len(ctx.PLAN_L["horizons"])
    ctx.PLAN_OFF, ctx.CK_OFF, ctx.SH_OFF, ctx.OUT_OFF, ctx.O22_OFF = [False], [False], [False], [False], [False]
    ctx.O22_PARTOFF = set()
    ctx.PART_TRK, ctx.PART_PASS = "the tracker", "the pass odds"
    ctx.O22_ST, ctx.TRK_RING, ctx.TRKC_RING, ctx.TRK_HIST, ctx.TRK_G, ctx.TRK_G0 = [None], [None], [None], [None], [0], {}
    ctx.TRK_PEND, ctx.TRK_CTLT = {}, {}

    def plan_fail():
        import traceback
        ctx.PLAN_OFF[0] = True
        print("MAJOR PROBLEM: slow plan failed: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def ck_fail():
        import traceback
        ctx.CK_OFF[0] = True
        print("PROBLEM: change_kinds failed: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def o22_fail():
        import traceback
        ctx.O22_OFF[0] = True
        print("MAJOR PROBLEM: 2.2a failed: " + traceback.format_exc().replace(chr(10), " | ")[-1500:], flush=True)

    def plan_save():
        with ctx.PLAN_LOCK:
            return copy.deepcopy(ctx.PLAN_OPT.state_dict())

    ctx.plan_fail, ctx.ck_fail, ctx.o22_fail, ctx.plan_save = plan_fail, ck_fail, o22_fail, plan_save
    ctx.SH_HAS, ctx.OUT_HAS, ctx.O22_HAS = False, False, False
    ctx.FN_OPP_ON, ctx.FN_OPP_D, ctx.SNAP_FN = [False], [0.0, 0.0], {}
    ctx.FGT_GV, ctx.FGT_WV, ctx.PRACT_V, ctx.H2_WADD_V, ctx.FGT_GATE_V = [0.0], [0.0], [0.0], [1.0], [-30.0]
    ctx.FGT_BIAS_APPLIED, ctx.FG_ST = [None], [None]
    ctx.LEV_GV = [float(a.lev_g)]
    require(ctx.FG_CK is not None and ctx.FG_CK["layout"].get("norm") is not None,
            "the save has no fight network with its measured norm (fight22)")
    require(ctx.HELD and ctx.H2 and ctx.BEL and ctx.BTOK_ON and ctx.PIH,
            "the fight network needs held 1, the pull, the strategy head, the brain and its token")
    require(bool(ctx.H2L.get("trk22")) and bool(ctx.H2L["trk22"].get("pass")), "the save's head has no tracker with its pass odds (trk22)")
    require(set(ctx.groups) == {2} and ctx.CTL_ON, "the fight network needs duels and the control lesson (its rows ride on its ring)")
    miss_ = [c_ for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "x", "y", "z", "yaw", "en_fwd", "en_left",
                           "en_up", "frag", "fragged", "trk_on") if c_ not in ctx.E_.AUX_COLS]
    require(not miss_, "the game's truth lacks {} (FIGHT_TRUTH, CONTROL_TRUTH, TRACK_TRUTH)".format(miss_))
    assert not (a.demo_coef > 0) and not (a.head2_copy > 0)
    FL = ctx.FG_CK["layout"]
    ctx.FL = FL
    assert fightnet_.is_lever(FL), "--lever {} with non-lever layout {}".format(int(a.lever), FL.get("version"))
    FN = fightnet_.make_module(FL).to(dev)
    FN.load_state_dict({k_: torch.as_tensor(np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_))
                        for k_, v_ in ctx.FG_CK["model"].items()})
    ctx.FN = FN
    ctx.FN_ACT, ctx.FN_OPP = copy.deepcopy(FN).eval(), copy.deepcopy(FN).eval()
    ctx.FN_OPT = torch.optim.Adam(FN.parameters(), lr=a.fight22_lr, eps=1e-8)
    if ctx.FG_CK.get("opt") is not None:
        ctx.FN_OPT.load_state_dict(ctx.FG_CK["opt"])
    ctx.FGEN = torch.Generator(device=dev).manual_seed(2222)
    ctx.H2_WADD_V[0] = a.h2_wadd
    ctx.FGT_GATE_V[0] = float(a.fgt_gate)
    ctx.FGT_BIAS_APPLIED[0] = ctx.FG_CK.get("applied_bias")
    SHUT_ = torch.zeros(ctx.ACTION_DIMS[ctx.I_HEAD], dtype=torch.bool, device=dev)
    SHUT_[int(ctx.E_.EN_INTENT)] = True
    SHUT_[int(ctx.E_.HOLD_INTENT):] = True
    ctx.SHUT_ = SHUT_
    ctx.TRK_L = ctx.H2L["trk22"]
    ctx.TRK_OPT = torch.optim.Adam(pol.head2.trk.parameters(), lr=a.out22_lr)
    if ctx.TRK22_OPT_CK is not None:
        ctx.TRK_OPT.load_state_dict(ctx.TRK22_OPT_CK)
    ctx.TRK_GEN = torch.Generator().manual_seed(2203)
    for sd_ in ctx.snaps + ctx.anchors:
        nm_ = ctx.LG_NAME.get(id(sd_))
        if not nm_:
            continue
        f_ = os.path.join(out, "snapshots", os.path.basename(nm_))
        fk_ = torch.load(f_, weights_only=False, map_location="cpu").get("fight22") if os.path.exists(f_) else None
        if fk_ is not None and fk_.get("model") is not None and fightnet_.is_lever(fk_.get("layout")):
            dl_ = fk_.get("dials") or {}
            ctx.SNAP_FN[id(sd_)] = (
                {k_: torch.as_tensor(np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_)).to(dev)
                 for k_, v_ in fk_["model"].items()},
                float(dl_.get("LEV_G", 0.0)),
                float(dl_.get("FGT_W", 0.0)),
            )


def _setup_h2_gates_and_carry(ctx):
    a, pol, dev, out = ctx.a, ctx.pol, ctx.dev, ctx.out
    ctx.KEEPQ_GV, ctx.CMB_GV, ctx.FADD_V, ctx.PADD_V = [0.0], [0.0], [0.0], [0.0]
    ctx.H2HS_ON, ctx.H2_HS = False, [1.0]
    ctx.H2S, ctx.H2O = head2_.State(ctx.N, ctx.H2L, dev), head2_.State(ctx.N, ctx.H2L, dev)
    ctx.H2_G[0] = float(a.head2_gate)
    with torch.no_grad():
        pol.head2.gate.fill_(min(ctx.H2_G[0], a.head2_cap))
    ctx.H2_G[0], ctx.H2_M[0] = float(pol.head2.gate), float(pol.head2.mix)
    with torch.no_grad():
        pol.head2.held_g.fill_(min(1.0, float(a.held_g)))
    ctx.HELD_GV[0] = float(pol.head2.held_g)
    ctx.HGEN = torch.Generator(device=dev).manual_seed(2121)
    ctx.H2HS_ON = a.h2_hscale >= 0.0
    if ctx.H2HS_ON:
        ctx.H2_HS[0] = (min(1.0, max(0.0, 1.0 - float(pol.head2.mix)))
                        if (os.path.exists(os.path.join(out, "policy.pt")) and float(pol.head2.mix) > 0.0)
                        else min(1.0, max(0.0, float(a.h2_hscale))))
        with torch.no_grad():
            pol.head2.mix.fill_(1.0 - ctx.H2_HS[0])
            pol.head2.add.fill_(ctx.H2_HS[0])
        ctx.H2_M[0] = float(pol.head2.mix)
    else:
        with torch.no_grad():
            pol.head2.add.fill_(1.0)
    ctx.H2_T0 = float(ctx.elapsed0)
    ctx.scr = torch.zeros(ctx.N, device=dev)
    ctx.T, ctx.B_HAND = a.steps, None
    ctx.gamma, ctx.lam, ctx.clip, ctx.ent_coef = a.gamma, a.lam, 0.2, a.ent_coef
    ctx.ent_heads = [float(x) for x in a.ent_heads.split(",")]
    ctx.ent_heads += [1.0] * (len(ctx.ACTION_DIMS) - len(ctx.ent_heads))
    ctx.t_start, ctx.total, ctx.update = time.time(), 0, 0
    ctx.RUN_MINUTES = settings30.minutes_to(ctx.RUN["run"]["until"])
    ctx.dump = []
    try:
        with open(os.path.join(out, "metrics.jsonl"), encoding="utf-8") as f_:
            ctx.UPD_DONE0 = sum(1 for x_ in f_ if x_.strip())
    except OSError:
        ctx.UPD_DONE0 = 0
    ctx.H2FZ = h2frz_.Freeze(pol.head2, window=a.h2_choice_warm, done0=ctx.UPD_DONE0, freeze=bool(a.h2_freeze),
                             wfreeze=bool(a.h2_wsc_freeze), seed=4057) if (ctx.H2 and (a.h2_freeze or a.h2_wsc_freeze)) else None
    ctx.log = open(os.path.join(out, "metrics.jsonl"), "a", encoding="utf-8")
    ctx.fade0 = a.fade_start
    ctx.GATE_M, ctx.DEAD_ROWS = None, []
    if pol.attn is not None and getattr(pol.attn, "gate", None) is not None:
        ctx.GATE_M = pol.attn.gate < 0
        r_d_ = 0
        for k_ in ctx.ATT["kinds"]:
            nr_d_ = len(k_["idx"])
            if k_["name"] in ("emerge", "prefire"):
                ctx.DEAD_ROWS.extend(range(r_d_, r_d_ + nr_d_))
            r_d_ += nr_d_
        if ctx.DEAD_ROWS:
            ctx.GATE_M[ctx.DEAD_ROWS] = False
    ctx.DEAD_ROWS_T = torch.tensor(ctx.DEAD_ROWS, dtype=torch.long, device=dev) if ctx.DEAD_ROWS else None
    ctx.ORD_M = ctx.INSG_M = ctx.FGTK_M = ctx.DGT_M = None
    for attr_name, kind_name in (("ORD_M", "order"), ("INSG_M", "instr"), ("FGTK_M", "fight22"), ("DGT_M", "dodge")):
        if ctx.GATE_M is not None and any(k_["name"] == kind_name for k_ in ctx.ATT["kinds"]):
            m_ = torch.zeros_like(ctx.GATE_M)
            r_ = 0
            for k_ in ctx.ATT["kinds"]:
                if k_["name"] == kind_name:
                    m_[r_:r_ + len(k_["idx"])] = True
                r_ += len(k_["idx"])
            ctx.GATE_M = ctx.GATE_M & ~m_
            setattr(ctx, attr_name, m_)
    ctx.WAY_STORE, ctx.WAY_KEEP, ctx.WAY_MIN = {}, 50, int(a.way_trips_min)
    ctx.MAP_KEYS = ("players", "visible", "frags", "suicides", "pick_wp", "pick_mega", "pick_ra", "pick_ar", "stack_frames",
                    "stack_bare", "stack_big", "stack_over", "first_wp", "fire_frames", "play_frames",
                    "jump_tries", "jump_over", "jump_short", "jump_far", "jump_frames", "move_frames", "move_arrive", "move_speed", "move_fast",
                    "rj_tries", "rj_over", "rj_frames", "rj_shots", "hurt_dmg", "legs", "games", "open", "overtime", "pro_start", "run_item")
    ctx.OBS_POOL = [None, None]
    sys.setswitchinterval(max(1e-5, a.overlap_switch_ms / 1000.0))
    ctx.ACT = copy.deepcopy(pol)
    ctx.ACT.requires_grad_(False)
    ctx.RS = torch.cuda.Stream(priority=-1) if dev.type == "cuda" else None
    ctx.STOP = threading.Event()
    ctx.CHK_, ctx.XL_, ctx.PIN, ctx.ADEV = [None, None], [None, None], (dev.type == "cuda"), dev
    ctx.ISO_CACHE, ctx.COMPILED = {}, {}
    ctx.IF_PMT = torch.from_numpy(ctx.IF_PM).to(dev)
    ctx.IF_OKT = torch.from_numpy(ctx.IF_OK).to(dev)
    ctx.IF_ONE = torch.nn.functional.one_hot(ctx.IF_PMT, len(ctx.IF_MAPS)).float()
    ctx.AH_T0, ctx.BTOK_T0, ctx.BTOK_LAST = float(a.ahead_start), float(a.btoken_start), [None]
    ctx.H2_SKIP, ctx.TRK_T0, ctx.RJ_T0 = [0], float(ctx.elapsed0), [None]
    ctx.LEGS_W0 = [p_.detach().clone() for p_ in pol.legs.parameters()]
    ctx.UNI_W0 = {n_: p_.detach().clone() for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)}
    ctx.TURN_T = torch.tensor(np.asarray(ctx.E_.TURN, np.float32), device=dev)
    ctx.PITCH_T = torch.tensor(np.asarray(ctx.E_.PITCH, np.float32), device=dev)
    ctx.TURN_CL = ctx.TURN_T.double().clamp(-30.0, 30.0)
    ctx.DGEN = torch.Generator().manual_seed(int(a.seed) + 3005)
    ctx.OPP_DICE, ctx.OPP_PART = [0.0], [False]
    ctx.OPP_BLOCK_SENT, ctx.OPP_BLOCK_TOLD = [None], set()
    ctx.RF_T0, ctx.RF_LAST, ctx.RF_OPP = float(a.rule_fade_start), [None], [0.0]
    ctx.CHECKED = set()
    ctx.CARRY = dict(obs=ctx.obs, teach=ctx.teach, hand=ctx.hand, aux=ctx.aux, legs_x=ctx.legs_x, scr=ctx.scr,
                     h=ctx.h, h_opp=ctx.h_opp, rjl=ctx.rjl, rjc=ctx.rjc,
                     fing=Fingers([f_["fingers"] for f_ in ctx.first]),
                     dice_z=torch.zeros(ctx.N, 2, dtype=torch.float64, device=dev),
                     dice_reset=torch.ones(ctx.N, dtype=torch.bool, device=dev),
                     tok=btoken_.Token(ctx.N, ctx.BTOK_L), btg=ctx.BTOK_G[0], rfg=ctx.RF_G[0],
                     sfg=a.sfade, cfg=a.clean_fade, bfg=ctx.BF_G[0],
                     lyg=ctx.LEGS_YAW_G[0], lygg=ctx.LEGS_YAW_GATE_G[0], llf=ctx.LEGS_LOOK_FADE_G[0],
                     tmg=ctx.TURN_MID_G[0], lsm=ctx.LEGS_SMOOTH_M[0], mbl=ctx.MID_BIAS_LEVEL_G[0],
                     uf=ctx.UNMAP_FADE_G[0], lpy=ctx.LEGS_POS_YAW_G[0], lsf=ctx.LEGS_SOFT_FLOOR_G[0],
                     bs=belief_.State(ctx.N, ctx.BEL_L, dev))
    if ctx.W24_ON:
        ctx.CARRY.update(w24=ctx.w24_np, w24g=ctx.W24_GV[0])


def setup_heads(ctx):
    _setup_win_value_and_rings(ctx)
    _setup_slowplan_and_fight(ctx)
    _setup_h2_gates_and_carry(ctx)
