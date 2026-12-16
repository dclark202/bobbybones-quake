"""Between two updates: the schedules and gates of the coming rollout, the curriculum sent to the workers, a league
snapshot on the clock, the league opponent drawn (pre_rollout); the rollout started in its thread (launch) and joined (join); a check
started (run_check). Reads and writes ctx (the brain token's and the rule fade's gates, the league's network) and C's gates."""
import os
import threading
import time

import numpy as np
import torch

from teacher import btoken as btoken_
from teacher import fightnet as fightnet_
from teacher.train import settings30
from teacher.train.setup_league30 import export_sd, learner_block, save_checkpoint


def trz_lesson_w(ctx, mins):
    return ctx.a.track_z_w if ctx.TRZ_ON else 0.0


def ah_lesson_w(ctx, mins):
    if not ctx.AH_ON:
        return 0.0
    return ctx.a.ahead_w * min(1.0, max(0.0, mins - ctx.AH_T0) / ctx.a.ahead_warm)


def trk_lesson_w(ctx, mins):
    if not ctx.TRK_ON or ctx.a.track <= 0:
        return 0.0
    return float(ctx.a.track)


def norm(ctx, o):
    return np.clip((o - ctx.obs_mean) / np.sqrt(ctx.obs_var + 1e-8), -10, 10).astype(np.float16).astype(np.float32)


def pre_rollout(ctx, upd):
    """Apply run-update schedules, step gates, send curriculum, snapshot & select opponent."""
    a, pol, S = ctx.a, ctx.pol, ctx.S
    mins = ctx.elapsed0 + (time.time() - ctx.t_start) / 60
    LIVE_REC = settings30.apply_schedules(a, ctx.RUN, ctx.RU0 + upd - 1)
    if ctx.BTOK_ON:
        ctx.BTOK_G[0] = btoken_.gate_step(ctx.BTOK_G[0], mins, ctx.BTOK_LAST[0], ctx.BTOK_T0, a.btoken_delay, a.btoken_open, a.btoken_cap)
        ctx.BTOK_LAST[0] = mins
        pol.attn.bgate = ctx.BTOK_G[0]
        ctx.CARRY["btg"] = ctx.BTOK_G[0]
    with torch.no_grad():                                    # (the head's gate, mix and weapon add stay the save's 0: save30.check_config)
        pol.head2.held_g.fill_(ctx.HELD_GV[0])
        pol.head2.pull_g.fill_(ctx.PULL_GV[0])
    if ctx.RF_ON:
        ctx.RF_G[0] = btoken_.gate_step(ctx.RF_G[0], mins, ctx.RF_LAST[0], ctx.RF_T0, a.rule_fade_delay, a.rule_fade_open, a.rule_fade_cap)
        ctx.RF_LAST[0] = mins
        pol.rfg = ctx.RF_G[0]
        ctx.CARRY["rfg"] = ctx.RF_G[0]
    ctx.CARRY["tmg"] = ctx.TURN_MID_G[0]
    pol.turn_mid_g = ctx.TURN_MID_G[0]
    with torch.no_grad():
        for p_, q_ in zip(ctx.FN_ACT.parameters(), ctx.FN.parameters()):
            p_.copy_(q_)
    close_p, round_len, dmg_reward = S.CLOSE_P, S.ROUND_LEN, S.DMG_REWARD
    for p in ctx.pipes:
        p.send(("curriculum", (close_p, round_len, dmg_reward)))
    for p in ctx.pipes:
        p.recv()
    if time.time() - ctx.last_snap > a.snapshot_min * 60:
        ctx.last_snap = time.time()
        sd_new = export_sd(ctx, pol, to_cpu=False)
        ctx.snaps.append(sd_new)
        k_new = id(sd_new)
        ctx.SNAP_G[k_new] = float(ctx.BTOK_G[0])
        ctx.SNAP_FG[k_new] = float(ctx.RF_G[0])
        ctx.SNAP_TMG[k_new] = float(ctx.TURN_MID_G[0])
        ctx.SNAP_DICE[k_new], ctx.SNAP_HOLD[k_new] = float(ctx.DICE_IN_FORCE[0]), ctx.HOLD_T
        ctx.SNAP_WMASK[k_new] = ctx.WKEY_MASK
        ctx.SNAP_ABSENT[k_new] = ctx.ABSENT_ON
        ctx.SNAP_FLOOR[k_new] = float(ctx.H2L["slowplan"]["floor"])
        ctx.SNAP_BLOCK[k_new], ctx.SNAP_PART[k_new] = learner_block(ctx), ctx.MA_ON
        ctx.SNAP_NS[k_new] = True
        ctx.SNAP_FN[k_new] = ({k_: v_.detach().clone() for k_, v_ in ctx.FN.state_dict().items()}, float(ctx.LEV_GV[0]))
        ctx.snaps = ctx.snaps[-8:]
        snap_name = "snap_{:04d}.pt".format(int(mins))
        save_checkpoint(ctx, os.path.join(ctx.out, "snapshots", snap_name), mins)
        ctx.LG_NAME[k_new] = ctx.RUN["run"]["name"] + "/" + snap_name
    drawn_, vs_ = league_draw(len(ctx.snaps), len(ctx.anchors), a.anchor_p, np.random.random)
    if drawn_:
        ctx.vs_anchor = vs_
        pool_ = ctx.anchors if ctx.vs_anchor else ctx.snaps
        sd_o_ = pool_[np.random.randint(len(pool_))]
        k_ = id(sd_o_)
        ctx.OPP_NAME[0] = ctx.LG_NAME.get(k_)
        _opp_t = ctx.opp
        ctx.OPP_CUR[0] = _opp_t
        ctx.load_net(_opp_t, sd_o_)
        if ctx.BTOK:
            _opp_t.attn.bgate = float(ctx.SNAP_G.get(k_, 0.0)) if ctx.BTOK_ON else 0.0
        if ctx.RF:
            _opp_t.rfg = ctx.RF_OPP[0] = float(ctx.SNAP_FG.get(k_, 0.0)) if ctx.RF_ON else 0.0
        _opp_t.turn_mid_g = float(ctx.SNAP_TMG.get(k_, 0.0))
        _opp_t.hold_targets = bool(ctx.SNAP_HOLD.get(k_, True))
        _opp_t.wkey_rule = ctx.WKEY_RULE if ctx.SNAP_WMASK.get(k_, False) else None    # (3.0e) its own weapon keys' mask, on the rollout's norm
        _opp_t.absent_on = bool(ctx.SNAP_ABSENT.get(k_, False))   # (3.0e, change 19) its own mask of the targets that lead nowhere
        ctx.OPP_DICE[0] = float(ctx.SNAP_DICE.get(k_, 0.0))
        ctx.OPP_FLOOR[0] = float(ctx.SNAP_FLOOR.get(k_, ctx.H2L["slowplan"]["floor"]))   # (3.0e) its own pull floor
        ctx.OPP_PART[0] = bool(ctx.SNAP_PART.get(k_, False))
        blk_o_ = ctx.SNAP_BLOCK[k_]
        if blk_o_ != ctx.OPP_BLOCK_SENT[0]:
            for w_, p in enumerate(ctx.pipes):
                p.send(("seat_block", (np.nonzero((ctx.league & ctx.is_odd)[ctx.w_off[w_]:ctx.w_off[w_ + 1]])[0], blk_o_)))
            alike_ = [p.recv() for p in ctx.pipes][0]
            ctx.OPP_BLOCK_SENT[0] = blk_o_
            nw_ = {kn_: vn_ for kn_, vn_ in alike_.items() if hasattr(S, kn_) and vn_ != getattr(S, kn_)}
            if nw_ and ctx.OPP_NAME[0] not in ctx.OPP_BLOCK_TOLD:
                ctx.OPP_BLOCK_TOLD.add(ctx.OPP_NAME[0])
                print("the league's {}: block values shared across seats: {}".format(
                    ctx.OPP_NAME[0], {kn_: [getattr(S, kn_), vn_] for kn_, vn_ in nw_.items()}), flush=True)
        ctx.OPP_NS[0] = bool(ctx.SNAP_NS.get(k_, False))
        fo_ = ctx.SNAP_FN.get(k_)
        ctx.FN_OPP_ON[0] = fo_ is not None
        if fo_ is not None:
            fightnet_.load_lever(ctx.FN_OPP, fo_[0])          # (3.0f S4b: a league lever without the fight facts' layer: it at zero)
            ctx.FN_OPP_D[0] = fo_[1]
        else:
            ctx.FN_OPP_D[0] = 0.0
        if not float(_opp_t.attn.door.weight.abs().sum()) > 0:
            raise SystemExit("the league's {}: attention door is shut".format(ctx.OPP_NAME[0]))
    gs_ = np.where(ctx.league & ctx.is_odd, ctx.RF_OPP[0] if drawn_ else ctx.RF_G[0], ctx.RF_G[0]).astype(np.float32)
    for w_, p in enumerate(ctx.pipes):
        p.send(("brain_g", gs_[ctx.w_off[w_]:ctx.w_off[w_ + 1]]))
    for p in ctx.pipes:
        p.recv()
    return dict(mins=mins, live_rec=LIVE_REC, close_p=close_p, vs_anchor=ctx.vs_anchor,
                has_snaps=drawn_, n_snaps=len(ctx.snaps), opp_ns=bool(ctx.OPP_NS[0]),     # (has_snaps: an opponent was drawn)
                opp_name=ctx.OPP_NAME[0], opp_net=ctx.OPP_CUR[0], lg_shares=None)


def league_draw(n_snaps, n_anchors, anchor_p, rand):
    """(3.0d-rr) whether the league's opponent is drawn this rollout, and whether from the anchors -> (drawn, vs_anchor): drawn when the
    league holds an opponent, a snapshot or an anchor (before 3.0d-rr only once a snapshot existed: until then his league seats played
    him); from the anchors with chance anchor_p when both exist, always when only anchors do, never when none does. rand() -> [0, 1): one
    draw when both exist, none otherwise (as before)"""
    if not (n_snaps or n_anchors):
        return False, False
    return True, bool(n_anchors) and (not n_snaps or rand() < anchor_p)


def launch(ctx, upd):
    """Prepare next rollout and launch its worker/network thread."""
    from teacher.train.rollout30 import rollout
    a, pol = ctx.a, ctx.pol
    RM_ = pre_rollout(ctx, upd)
    with torch.no_grad():
        sp_ = pol.state_dict()
        for k_, v_ in ctx.ACT.state_dict().items():
            v_.copy_(sp_[k_])
        ctx.PLAY_SD[upd] = {k_: v_.detach().to("cpu", copy=True) for k_, v_ in ctx.ACT.state_dict().items()}
        for k_ in [k_ for k_ in ctx.PLAY_SD if k_ < upd - 2]:
            ctx.PLAY_SD.pop(k_, None)
    ctx.ACT.turn_mid_g = pol.turn_mid_g
    if ctx.WV_ACT is not ctx.WV:
        with torch.no_grad():
            for p_, q_ in zip(ctx.WV_ACT.parameters(), ctx.WV.parameters()):
                p_.copy_(q_)
    if ctx.dev.type == "cuda":
        torch.cuda.synchronize()
    box = dict(meta=RM_, R=None, err=None, upd=upd)

    def run_():
        settings30.in_force(a, RM_["live_rec"])
        try:
            if ctx.RS is not None:
                with torch.cuda.stream(ctx.RS):
                    box["R"] = rollout(ctx, ctx.ACT, RM_.get("opp_net", ctx.opp), ctx.CARRY, upd, RM_["has_snaps"], RM_["opp_ns"], ctx.STOP)
                    ctx.RS.synchronize()
            else:
                box["R"] = rollout(ctx, ctx.ACT, RM_.get("opp_net", ctx.opp), ctx.CARRY, upd, RM_["has_snaps"], RM_["opp_ns"], ctx.STOP)
        except BaseException:  # noqa: BLE001
            import traceback
            box["err"] = traceback.format_exc()

    box["th"] = threading.Thread(target=run_, name="rollout {}".format(upd), daemon=True)
    box["th"].start()
    return box


def join(box):
    box["th"].join()
    if box["err"] is not None:
        raise RuntimeError("the rollout's thread (update {}) failed:\n{}".format(box["upd"], box["err"]))
    return box["R"]


def run_check(ctx, upd, games=None):
    """the check of this update's save (checks/trainer_entry.py); games: games a map for this check (an early one), else checks.json's"""
    ru_ = ctx.UPD_DONE0 + upd
    pid_ = ctx.checks_entry.start(run_dir=ctx.out, save=os.path.join(ctx.out, "policy.pt"), update=ru_, games=games)
    ctx.CHECKED.add(upd)
    print("check of update {} (the run's {}) started (pid {}): {}".format(
        upd, ru_, pid_, os.path.join(ctx.out, "checks", "u{}".format(ru_))), flush=True)
