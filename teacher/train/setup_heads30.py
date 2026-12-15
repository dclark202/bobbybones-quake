"""The trainer's start, last part (setup_heads): the win value and the control's rings, the slow plan and its pull, the
fight lever and the tracker inside the item picker, the item picker's state streams and held draw, the freeze of its weapon scores, the
overlap's stream and copies, and the first carry C. Writes ctx."""
import copy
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
from teacher import win_value as wv_
from teacher.train import settings30
from teacher.train.ctx30 import require
from teacher.train.worker30 import Fingers
from teacher.train import game30 as _game30  # noqa: E402,F401  (puts game/ on the path)
from dice import SeatDice  # noqa: E402  (3.0g G1a: game/dice.py, the seats' dice)


def _opt_new_last(mod, pfx, make, saved):
    """(3.0f, stage S5) an Adam over mod's parameters whose 3.0f tensors (names starting pfx: the lever's fight facts' layer, the tracker's
    new readouts) learn in a group of their own after the old one, so an optimizer state saved before 3.0f (one group) loads as it is and the
    new tensors start with zero moments; a state saved with both groups loads whole"""
    old_ = [p_ for n_, p_ in mod.named_parameters() if not n_.startswith(pfx)]
    new_ = [p_ for n_, p_ in mod.named_parameters() if n_.startswith(pfx)]
    opt = make(old_)
    n_saved = len(saved["param_groups"]) if saved is not None else None
    if new_ and n_saved != 1:
        opt.add_param_group({"params": new_})
    if saved is not None:
        opt.load_state_dict(saved)
    if new_ and n_saved == 1:
        opt.add_param_group({"params": new_})
    return opt


def _setup_win_value_and_rings(ctx):
    a, dev = ctx.a, ctx.dev
    ctx.CTL_GEN = torch.Generator().manual_seed(4046)
    ctx.CTL_RING, ctx.CTL_G, ctx.CTL_G0 = [None], [0], {}
    ctx.CTL_T0 = float(a.control_start)
    require(ctx.BEL and set(ctx.groups) == {2}, "the win value reads the brain's state, in duels only (group 2)")
    require(a.steps % (ctx.BK * a.win_value_every) == 0, "steps {} is not a whole number of the win value's kept ticks ({} x {})".format(
        a.steps, ctx.BK, a.win_value_every))
    ctx.WV_L = ctx.WV_CK["layout"]                          # (the save's: setup_layout30 refuses a save without it)
    require(int(ctx.WV_L["every"]) == int(a.win_value_every), "NOT STARTED: the save's win value keeps a tick every {}, the settings say {}".format(
        ctx.WV_L["every"], a.win_value_every))
    ctx.WV = wv_.make_module(ctx.WV_L).to(dev)
    ctx.WV.load_state_dict(ctx.WV_CK["model"])
    ctx.WV_ACT = copy.deepcopy(ctx.WV)
    ctx.WV_OPT = torch.optim.Adam(ctx.WV.parameters(), lr=a.win_value_lr)
    ctx.WV_GEN = torch.Generator().manual_seed(4048)
    ctx.WV_T0 = float(a.win_value_start)
    ctx.WV_PREV, ctx.WV_ST = [None], [None]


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
    ctx.PLAN_OFF, ctx.CK_OFF, ctx.O22_OFF = [False], [False], [False]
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
    ctx.FN_OPP_ON, ctx.FN_OPP_D, ctx.SNAP_FN = [False], [0.0], {}
    ctx.FG_ST = [None]
    ctx.LEV_GV = [float(a.lev_g)]
    require(ctx.LEV_GV[0] > 0, "NOT STARTED: lev_g {}: the fight lever plays and learns at a strength above 0 only".format(a.lev_g))
    require(ctx.FG_CK is not None and ctx.FG_CK["layout"].get("norm") is not None,
            "the save has no fight network with its measured norm (fight22)")
    require(ctx.HELD and ctx.H2 and ctx.BEL and ctx.BTOK_ON and ctx.PIH,
            "the fight network needs held 1, the pull, the strategy head, the brain and its token")
    require(bool(ctx.H2L.get("trk22")) and bool(ctx.H2L["trk22"].get("pass")), "the save's head has no tracker with its pass odds (trk22)")
    require(set(ctx.groups) == {2} and ctx.CTL_ON, "the fight network needs duels and the control lesson (its rows ride on its ring)")
    miss_ = [c_ for c_ in ("died", "en_in_view", "en_alive", "fo_win", "fo_lose", "ctl_lab", "x", "y", "z", "yaw", "en_fwd", "en_left",
                           "en_up", "frag", "fragged", "trk_on") if c_ not in ctx.E_.AUX_COLS]
    require(not miss_, "the game's truth lacks {} (FIGHT_TRUTH, CONTROL_TRUTH, TRACK_TRUTH)".format(miss_))
    FL = ctx.FG_CK["layout"]
    ctx.FL = FL
    require(fightnet_.is_lever(FL), "the save's fight network is not the lever (layout version {})".format(FL.get("version")))
    FN = fightnet_.make_module(FL).to(dev)
    fightnet_.load_lever(FN, {k_: torch.as_tensor(np.asarray(v_.detach().cpu().numpy() if hasattr(v_, "detach") else v_))
                              for k_, v_ in ctx.FG_CK["model"].items()})   # (3.0f S4b: a file without the fight facts' layer: it at zero)
    ctx.FN = FN
    ctx.FN_ACT, ctx.FN_OPP = copy.deepcopy(FN).eval(), copy.deepcopy(FN).eval()
    ctx.FN_OPT = _opt_new_last(FN, "xin.", lambda ps_: torch.optim.Adam(ps_, lr=a.fight22_lr, eps=1e-8), ctx.FG_CK.get("opt"))
    require(float(ctx.E_.DODGE_G) == 1.0, "NOT STARTED: DODGE_G {} (settings/game.toml): the dodge token's gate is the save's (0, open), "
            "set for DODGE_G 1 only".format(ctx.E_.DODGE_G))
    ctx.TRK_L = ctx.H2L["trk22"]
    ctx.TRK_OPT = _opt_new_last(pol.head2.trk, "x30f.", lambda ps_: torch.optim.Adam(ps_, lr=a.out22_lr), ctx.TRK22_OPT_CK)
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
            )


def _setup_h2_gates_and_carry(ctx):
    a, pol, dev, out = ctx.a, ctx.pol, ctx.dev, ctx.out
    ctx.H2S, ctx.H2O = head2_.State(ctx.N, ctx.H2L, dev), head2_.State(ctx.N, ctx.H2L, dev)
    with torch.no_grad():
        pol.head2.held_g.fill_(min(1.0, float(a.held_g)))
    ctx.HELD_GV[0] = float(pol.head2.held_g)
    ctx.scr = torch.zeros(ctx.N, device=dev)
    ctx.T = a.steps
    ctx.gamma, ctx.lam, ctx.clip, ctx.ent_coef = a.gamma, a.lam, 0.2, a.ent_coef
    ctx.ent_heads = [float(x) for x in a.ent_heads.split(",")]
    ctx.ent_heads += [1.0] * (len(ctx.ACTION_DIMS) - len(ctx.ent_heads))
    ctx.t_start, ctx.total, ctx.update = time.time(), 0, 0
    ctx.RUN_MINUTES = settings30.minutes_to(ctx.RUN["run"]["until"])
    ctx.UPD_DONE0 = settings30.start_records(out) + ctx.RU0  # (the network's updates in all, its start's and this run's: the save's clock)
    ctx.H2FZ = h2frz_.Freeze(pol.head2, window=a.h2_choice_warm, done0=ctx.UPD_DONE0, freeze=bool(a.h2_freeze),
                             wfreeze=True, seed=4057)        # (the head's weapon scores held for good: their add, head2.wadd, is 0)
    ctx.log = open(os.path.join(out, "metrics.jsonl"), "a", encoding="utf-8")
    ctx.WAY_STORE, ctx.WAY_KEEP, ctx.WAY_MIN = {}, 50, int(a.way_trips_min)
    ctx.MAP_KEYS = ("players", "visible", "frags", "suicides", "pick_wp", "pick_mega", "pick_ra", "pick_ar", "stack_frames",
                    "stack_bare", "stack_big", "stack_over", "first_wp", "fire_frames", "play_frames",
                    "jump_tries", "jump_over", "jump_short", "jump_far", "jump_frames", "move_frames", "move_arrive", "move_speed", "move_fast",
                    "rj_tries", "rj_over", "rj_frames", "rj_shots", "hurt_dmg", "legs", "games", "open", "overtime", "pro_start", "run_item",
                    "wsplit")                                # (3.0e: the weapon readouts by kind of round, by map too)
    ctx.OBS_POOL = [None, None]
    sys.setswitchinterval(max(1e-5, a.overlap_switch_ms / 1000.0))
    ctx.ACT = copy.deepcopy(pol)
    ctx.ACT.requires_grad_(False)
    ctx.RS = torch.cuda.Stream(priority=-1) if dev.type == "cuda" else None
    ctx.STOP = threading.Event()
    ctx.CHK_, ctx.XL_, ctx.PIN, ctx.ADEV = [None, None], [None, None], (dev.type == "cuda"), dev
    ctx.ISO_CACHE = {}
    ctx.IF_PMT = torch.from_numpy(ctx.IF_PM).to(dev)
    ctx.IF_ONE = torch.nn.functional.one_hot(ctx.IF_PMT, len(ctx.IF_MAPS)).float()
    ctx.AH_T0, ctx.BTOK_T0, ctx.BTOK_LAST = float(a.ahead_start), float(a.btoken_start), [None]
    ctx.H2_SKIP = [0]
    ctx.LEGS_W0 = [p_.detach().clone() for p_ in pol.legs.parameters()]
    ctx.UNI_W0 = {n_: p_.detach().clone() for n_, p_ in pol.named_parameters() if n_.startswith(ctx.UNI_PFX)}
    ctx.TURN_T = torch.tensor(np.asarray(ctx.E_.TURN, np.float32), device=dev)
    ctx.PITCH_T = torch.tensor(np.asarray(ctx.E_.PITCH, np.float32), device=dev)
    ctx.TURN_CL = ctx.TURN_T.double().clamp(-30.0, 30.0)
    ctx.OPP_DICE, ctx.OPP_PART = [0.0], [False]
    ctx.OPP_FLOOR = [float(ctx.H2L["slowplan"]["floor"])]   # (3.0e) the league opponent's own pull floor
    ctx.OPP_BLOCK_SENT, ctx.OPP_BLOCK_TOLD = [None], set()
    ctx.RF_T0, ctx.RF_LAST, ctx.RF_OPP = float(a.rule_fade_start), [None], [0.0]
    ctx.CHECKED = set()
    ctx.CARRY = dict(obs=ctx.obs, wrows=ctx.wrows, waim=ctx.waim, tabsent=ctx.tabsent, aux=ctx.aux, legs_x=ctx.legs_x, scr=ctx.scr,
                     truth=ctx.truth,
                     h=ctx.h, h_opp=ctx.h_opp, rjl=ctx.rjl,
                     fing=Fingers([f_["fingers"] for f_ in ctx.first]),
                     dice=SeatDice.of(np.concatenate([f_["dice"] for f_ in ctx.first]), device=dev),   # (3.0g G1a: the seats' dice)
                     dice_z=torch.zeros(ctx.N, 2, dtype=torch.float64, device=dev),
                     dice_reset=torch.ones(ctx.N, dtype=torch.bool, device=dev),
                     tok=btoken_.Token(ctx.N, ctx.BTOK_L), btg=ctx.BTOK_G[0], rfg=ctx.RF_G[0],
                     tmg=ctx.TURN_MID_G[0],
                     bs=belief_.State(ctx.N, ctx.BEL_L, dev),
                     f30=ctx.f30, f30_map_has=ctx.f30_map_has)       # (3.0f, stage S5: the side tables of the first frame; the maps' weapons)
    if hasattr(pol.head2.trk, "x30f"):                      # (3.0f S4b) the tracker's new readouts: the frames of their 5 s windows
        from teacher import tracker as tracker_
        ctx.TRK30F_HIST = tracker_.History30f(ctx.N, int(ctx.H2L["trk22"]["h_near"]) + 2 * ctx.T + tracker_.FIGHT_W + 4 * ctx.BK)
        ctx.TRK30F_NOW, ctx.TRK30F_LASTDONE = {}, None


def setup_heads(ctx):
    _setup_win_value_and_rings(ctx)
    _setup_slowplan_and_fight(ctx)
    _setup_h2_gates_and_carry(ctx)
    from teacher.train import copies30g                      # (3.0g G2) the copy slots marked in the workers, the copies' manager
    copies30g.setup(ctx)
    from teacher.train import critic30g                      # (3.0g G3) the critic that sees the truth (training only), where copies play
    critic30g.setup(ctx)
    from teacher.train import credit30g                      # (3.0g H3) the gift copies' measure of the main weapons' worth (the trip's pay)
    credit30g.trip_setup(ctx)
