"""The league (setup_league: which seats the league plays, its snapshots and anchors with their own gates and turn's
opening, each refused at load if it holds a part 3.0c's network does not play) and the save (save_checkpoint: policy.pt with every layout
and gate, opt.pt beside it). Reads and writes ctx."""
import copy
import glob
import os
import re as re_
import time

import numpy as np
import torch

from teacher import torch_policy as TP
from teacher.train.aux_fight30 import fg_save, trk22_save
from teacher.train.ctx30 import require


def export_sd(ctx, net, to_cpu=True):
    sd_ = {k_: (v_.detach().cpu().clone() if to_cpu else v_.detach().clone()) for k_, v_ in net.state_dict().items()}
    if ctx.MID_IDX_T is not None and ctx.TURN_MID_G[0] < 1.0 and "pi.bias" in sd_:
        idx_ = ctx.MID_IDX_T.cpu() if to_cpu else ctx.MID_IDX_T
        sd_["pi.bias"] = sd_["pi.bias"].clone()
        sd_["pi.bias"][idx_] += float(np.log(max(ctx.TURN_MID_G[0], 1e-13)))
    return sd_


def learner_block(ctx):
    """(3.0d) per-player [player] block in force for the learner."""
    S = ctx.S
    return dict(
        {k_: getattr(S, k_) for p_, ns_ in S.parts.items() if p_ == "player" or p_.startswith("player.") for k_ in ns_},
        AIM_DICE_MEMORY_MS=float(ctx.DICE_IN_FORCE[0]),
        HOLD_TARGETS=bool(ctx.HOLD_T),
        NO_LG=bool(ctx.a.no_lg),                           # (3.0d-rr) his seats' ban, the run's no_lg (laid over his seats: setup_league)
        DMG_W=str(ctx.a.dmg_w),                            # (ex_3.0_2) his pay by weapon, the run's dmg_w and unowned_in_pay (the same)
        UNOWNED_IN_PAY=str(ctx.a.unowned_in_pay),
        RAIL_FAR_PAY=float(ctx.a.rail_far_pay),            # (ex_3.0_3) his far-rail bonus, the run's rail_far_pay (the same)
        PREDICTS_ENEMY_RIGHT=bool(ctx.a.predicts_enemy_right),   # (ex_3.0_3) his predictions of the enemy, the run's predicts_enemy_right (the same)
        SEES_ENEMY_RIGHT=bool(ctx.a.sees_enemy_right),       # (ex_3.0_3) his senses and memory of the enemy, the run's sees_enemy_right (the same)
    )


def league_block(ck_, f_):
    """(3.0d) saved [player] block of a league checkpoint."""
    from teacher.train import save30 as save30_
    _, lst_ = save30_.statement_of(ck_, f_)
    return save30_.player_flat(save30_.player_block(save30_.record_of(ck_), lst_)[0])


def save_checkpoint(ctx, path, minutes, run_updates=None):
    """Save a network: policy.pt (and opt.pt beside it) or a league file. Each file is written whole and then put in place, so a stop
    never leaves half a file. run_updates: the run-updates the network has learnt (policy.pt; the clock a restart continues from,
    settings30.run_clock)."""
    a, pol = ctx.a, ctx.pol
    from teacher.train import move_aim as MA_
    torch.save(dict(
        model=export_sd(ctx, pol, to_cpu=True),
        obs_mean=ctx.obs_mean, obs_var=ctx.obs_var, obs_count=ctx.obs_count, map=a.map,
        obs_dim=ctx.OBS_DIM, action_dims=ctx.ACTION_DIMS, env="duel",
        arch="gru" if ctx.ATT is None else "gru+attn", attn=ctx.ATT, hidden=ctx.H, minutes=minutes,
        **ctx.H2_SAVE, **ctx.UNI_SAVE, **ctx.TRK_SAVE,
        **ctx.BEL_SAVE,
        **({"btoken": dict(ctx.BTOK_L, gate=float(ctx.BTOK_G[0]))} if ctx.BTOK else {}),
        **({"rule_fade": dict(ctx.RF_L, g=float(ctx.RF_G[0]))} if ctx.RF else {}),
        **({"win_value": dict(layout=ctx.WV_L, model={k_: v_.detach().cpu() for k_, v_ in ctx.WV.state_dict().items()})} if ctx.WV is not None
           else ({"win_value": ctx.WV_CK} if ctx.WV_CK is not None else {})),
        **({"fight22": fg_save(ctx), "trk22_opt": trk22_save(ctx)}),
        **({"plan_opt": ctx.plan_save()}),
        **({"rdr_opt": ctx.RDR_OPT_CK} if ctx.RDR_OPT_CK is not None else {}),
        turn_mid_g=float(ctx.TURN_MID_G[0]), turn_mid30=dict(g=float(ctx.TURN_MID_G[0]), fixed=False),
        group=ctx.groups[0], groups=ctx.groups,
        **({"inputs": ctx.INPUTS_CK, "input_names": ctx.INPUT_NAMES_CK} if ctx.INPUTS_CK else {}),
        react_ms=ctx.S.REACT_MS, acquire_ms=ctx.S.ACQUIRE_MS, no_walk=bool(ctx.S.NO_WALK),
        env_vars={"NO_SWITCH": "1"},
        player=learner_block(ctx),
        **({"move_aim": MA_.save(pol.move_aim)["config"]} if ctx.MA_ON else {}),
        **({"side": pol.layouts["SIDE"], "f30_anchor": {k_: v_.detach().cpu() for k_, v_ in getattr(ctx, "F30_ANCHOR", {}).items()}}
           if getattr(pol, "side", None) is not None else {}),   # (3.0f, stage S5: the side part's config; where the pulled parts started)
        statement=[list(x_) for x_ in ctx.E_.STATEMENT],
        round_secs=600.0, game_secs=float(getattr(ctx.E_, "GAME_LEN", 0.0)),
        cells=0, cell_dim=0, **ctx.AUX_SAVE,
        **({"schedules": ctx.RUN["schedules"]} if ctx.RUN["schedules"] else {}),
        **({"run_updates": int(run_updates)} if run_updates is not None else {}),
    ), path + ".tmp")
    if os.path.basename(path) == "policy.pt":
        osd_ = ctx.opt.state_dict()
        osd_["names"] = list(ctx.GROUP_NAMES)
        torch.save(osd_, os.path.join(os.path.dirname(path), "opt.pt.tmp"))
        os.replace(os.path.join(os.path.dirname(path), "opt.pt.tmp"), os.path.join(os.path.dirname(path), "opt.pt"))
    os.replace(path + ".tmp", path)


def _record_snap_meta(ctx, sd_, ck_, name, path_):
    k_ = id(sd_)
    ctx.LG_NAME[k_] = name
    ctx.SNAP_G[k_] = float((ck_.get("btoken") or {}).get("gate", 0.0)) if any(x_.startswith("attn.btok_") for x_ in sd_) else 0.0
    ctx.SNAP_FG[k_] = float((ck_.get("rule_fade") or {}).get("g", 0.0))
    rf_ = ck_.get("rule_fade") or {}                         # (parts 3.0c's network does not play: a league file holding one live is refused)
    require(not float((rf_.get("more") or {}).get("g", 0.0)) > 0 and not (rf_.get("clean") or {}).get("cols")
            and not float(((ck_.get("belief") or {}).get("fade") or {}).get("g", 0.0)) > 0 and not (ck_.get("attn") or {}).get("mem")
            and ck_.get("w24") is None and not any(str(x_).startswith(("w24_emb.", "w24_mot.")) for x_ in sd_),
            "the league's {}: a strategy or clean fade above 0, a brain fade, the attention's memory query or the weapon timing (w24): "
            "3.0c's network plays none of them".format(name))
    lu_ = ck_.get("legs_unify") or {}                        # (the legs' settings 3.0c's network plays at their neutral values only)
    dl_ = dict(legs_yaw_g=(float(ck_.get("legs_yaw_g", 1.0)), 1.0), legs_g=(float((ck_.get("meld") or {}).get("legs_g", 1.0)), 1.0),
               door_g=(float((ck_.get("meld") or {}).get("door_g", 1.0)), 1.0), legs_smooth_m=(float(ck_.get("legs_smooth_m", 0.0)), TP.LEGS_SMOOTH_M),
               **{k_d: (float(ck_.get(k_d, lu_.get(k_l, 0.0) if k_l else 0.0) or 0.0), 0.0)
                  for k_d, k_l in (("legs_yaw_gate", None), ("legs_look_fade", None), ("mid_bias_level", None), ("unmap_fade", "unmap_fade"),
                                   ("legs_pos_yaw", "pos_yaw"), ("legs_soft_floor", "soft_floor"))})
    bad_ = {k_d: v_[0] for k_d, v_ in dl_.items() if v_[0] != float(v_[1])}
    require(not bad_ and not lu_.get("guide") and not lu_.get("residual") and "via.v.weight" not in sd_,
            "the league's {}: the legs' settings {} (3.0c's network plays them neutral only), a legs guide or residual, or via points".format(name, bad_))
    ctx.SNAP_TMG[k_] = float((ck_.get("turn_mid30") or {}).get("g", 0.0))
    ps_ = TP.player_settings(ck_)
    ctx.SNAP_DICE[k_], ctx.SNAP_HOLD[k_] = ps_["aim_dice_memory_ms"], ps_["hold_targets"]
    ctx.SNAP_WMASK[k_] = ps_["wkey_mask"]                    # (3.0e) its own weapon keys' mask
    ctx.SNAP_ABSENT[k_] = ps_["absent_target_mask"]          # (3.0e, change 19) its own mask of the targets that lead nowhere
    if ck_.get("head2") is not None:                         # (3.0e) its own pull floor. (W-126) A file without the item picker (the
        ctx.SNAP_FLOOR[k_] = TP.pull_floor(ck_)              # anchors b11, b12d, v060_end) has no plan, so no pull and no floor of its own:
    #                                                          its seats' pull is 0 (_make_load_net sets its pull_g 0), whatever floor stands
    ctx.SNAP_BLOCK[k_], ctx.SNAP_PART[k_] = league_block(ck_, path_), TP.has_move_aim(sd_)
    ctx.SNAP_NS[k_] = str((ck_.get("env_vars") or {}).get("NO_SWITCH", "0")) not in ("0", "", "0.0")


def league_layout(w_group, w_match, share):
    """(3.0d-rr) which seats are league seats: the last round(matches x share) matches of each worker (share 0.5: the second half, the
    layout before 3.0d-rr) -> (w_off: each worker's first seat, is_odd [seats], league [seats], m0: each worker's first league match)"""
    if not 0.0 <= float(share) <= 1.0:
        raise SystemExit("NOT STARTED: league_share {} is not a share (0 to 1)".format(share))
    w_n = [g_ * m_ for g_, m_ in zip(w_group, w_match)]
    w_off = np.concatenate([[0], np.cumsum(w_n)]).astype(int)
    is_odd = np.concatenate([np.arange(n_) % g_ % 2 == 1 for n_, g_ in zip(w_n, w_group)])
    league = np.zeros(int(w_off[-1]), bool)
    m0 = []
    for w, (g_, m_) in enumerate(zip(w_group, w_match)):
        m0.append(int(m_) - int(round(int(m_) * float(share))))
        league[w_off[w] + m0[-1] * g_:w_off[w + 1]] = True
    return w_off, is_odd, league, m0


def his_values(ctx):
    """(3.0d-rr; ex_3.0_2) his seats' own per-player values the run names: NO_LG (no_lg), DMG_W (dmg_w), UNOWNED_IN_PAY (unowned_in_pay),
    (ex_3.0_3) RAIL_FAR_PAY (rail_far_pay), PREDICTS_ENEMY_RIGHT (predicts_enemy_right), SEES_ENEMY_RIGHT (sees_enemy_right)"""
    return dict(NO_LG=bool(ctx.a.no_lg), DMG_W=str(ctx.a.dmg_w), UNOWNED_IN_PAY=str(ctx.a.unowned_in_pay),
                RAIL_FAR_PAY=float(ctx.a.rail_far_pay), PREDICTS_ENEMY_RIGHT=bool(ctx.a.predicts_enemy_right),
                SEES_ENEMY_RIGHT=bool(ctx.a.sees_enemy_right))


def his_seats_no_lg(ctx):
    """(3.0d-rr; ex_3.0_2) the run's no_lg, dmg_w, unowned_in_pay and (ex_3.0_3) rail_far_pay, predicts_enemy_right and sees_enemy_right (his_values) laid over every
    seat of every worker (the league's odd seats then take their opponent's own block, which lays its own values over them,
    at the first draw: pre_rollout); the start save's own values must be the run's (a save keeps its own: CLAUDE.md rule 10), else the
    trainer refuses to start"""
    from teacher.train import save30 as save30_
    import weapon_tables as WT_
    ck_ = torch.load(os.path.join(ctx.out, "policy.pt"), weights_only=False, map_location="cpu")
    _, lst_ = save30_.statement_of(ck_, "policy.pt")
    own_ = save30_.player_flat(save30_.player_block(save30_.record_of(ck_), lst_)[0])
    want_ = his_values(ctx)
    for k_, v_ in want_.items():
        if not WT_.same_value(k_, own_[k_], v_):             # (a weapon table's row, a switch, a number: each as its own kind)
            raise SystemExit("NOT STARTED: the start save's {} is {!r} and the run's {} {!r}: a save plays its own values (rule 10); the run "
                             "file's [settings] {} names the save's".format(k_, own_[k_], k_.lower(), v_, k_.lower()))
    for w_, p in enumerate(ctx.pipes):
        p.send(("seat_values", (np.arange(ctx.w_off[w_ + 1] - ctx.w_off[w_]), want_)))
    for p in ctx.pipes:
        p.recv()


def lesson_weapons(a):
    """(ex_3.0_3) the weapons each lesson judges, the run's lesson_aim_weapons, lesson_click_weapons, lesson_preaim_weapons ("rl, sg": weapons'
    names, comma separated; "": none), and lesson_hidden_rockets -> (aim, click, preaim: lists of names; hidden: bool)"""
    return tuple([w.strip() for w in str(x).split(",") if w.strip()] for x in (a.lesson_aim_weapons, a.lesson_click_weapons,
                                                                              a.lesson_preaim_weapons)) + (bool(a.lesson_hidden_rockets),)


def send_lessons(ctx):
    """(ex_3.0_3) every worker's game told which weapons its lessons judge (game/cf_common.py set_lessons refuses a name a lesson cannot
    judge)"""
    for p in ctx.pipes:
        p.send(("lessons", lesson_weapons(ctx.a)))
    for p in ctx.pipes:
        p.recv()
    aim, click, pre, hidden = lesson_weapons(ctx.a)
    print("lessons: the aim lesson judges {}; the fire-now-or-wait lesson {}; the out-of-sight aim lesson {}; rockets at a hidden enemy in the first two: {}".format(
        *(", ".join(w) or "none" for w in (aim, click, pre)), "yes, level {}".format(ctx.a.lesson_hidden_level) if hidden else "no"), flush=True)


def setup_league(ctx):
    """Initialize league seats, load snapshots & anchors, validate dials, and create `opp`."""
    a, dev, out = ctx.a, ctx.dev, ctx.out
    w_off, is_odd, league, ctx.LEAGUE_M0 = league_layout(ctx.w_group[:a.workers], ctx.w_match[:a.workers], a.league_share)
    assert w_off[-1] == ctx.N, (w_off[-1], ctx.N)
    ctx.w_off, ctx.is_odd, ctx.league = w_off, is_odd, league
    print("league: {} of {} matches ({:.0%} of each worker's, league_share {}); his seats' NO_LG {}, DMG_W {!r}, UNOWNED_IN_PAY {!r}, RAIL_FAR_PAY {}, PREDICTS_ENEMY_RIGHT {}, SEES_ENEMY_RIGHT {}".format(
        int((league & is_odd).sum()), int(len(league) // 2), float((league & is_odd).sum()) / max(1, len(league) // 2), a.league_share,
        bool(a.no_lg), str(a.dmg_w), str(a.unowned_in_pay), float(a.rail_far_pay), bool(a.predicts_enemy_right), bool(a.sees_enemy_right)), flush=True)
    his_seats_no_lg(ctx)
    send_lessons(ctx)
    ctx.n_groups, ctx.NP = int(sum(ctx.w_match[:a.workers])), int(w_off[a.workers])
    ctx.snap_players = torch.from_numpy(league & is_odd).to(dev)
    ctx.SNAP_IDX = torch.nonzero(ctx.snap_players, as_tuple=True)[0]
    ctx.learn = (~ctx.snap_players).float()
    for name in ("snaps", "SNAP_G", "SNAP_FG", "SNAP_TMG", "SNAP_DICE", "SNAP_HOLD", "SNAP_WMASK", "SNAP_ABSENT", "SNAP_FLOOR", "SNAP_BLOCK", "SNAP_PART",
                 "SNAP_NS", "LG_NAME"):
        setattr(ctx, name, [] if name == "snaps" else {})
    ctx.OPP_NAME, ctx.OPP_NS = [None], [False]
    from teacher.train.setup_layout30 import TP_input_list
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "snap_*.pt")),
                    key=lambda f_: (int((re_.findall(r"\d+", os.path.basename(f_)) or ["0"])[0]), f_))[-8:]:
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        TP_input_list(ck_, f, ctx.E_)
        ctx.snaps.append(ck_["model"])
        _record_snap_meta(ctx, ctx.snaps[-1], ck_, ctx.RUN["run"]["name"] + "/" + os.path.basename(f), f)
    ctx.anchors, ctx.vs_anchor = [], False
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "anchor_*.pt"))):
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        TP_input_list(ck_, f, ctx.E_)
        ctx.anchors.append(ck_["model"])
        _record_snap_meta(ctx, ctx.anchors[-1], ck_, os.path.basename(f), f)
        assert "turn_mid30" in ck_, "--turn-mid30 1: a league file not converted: {}".format(f)
    print("league anchors: {} (in {:.0%} of the rollouts)".format(len(ctx.anchors), a.anchor_p), flush=True)
    for sd_l_ in ctx.snaps + ctx.anchors:
        k_ = id(sd_l_)
        if not float(sd_l_["attn.door.weight"].abs().sum()) > 0:
            raise SystemExit("the league's {}: its attention part's door is shut".format(ctx.LG_NAME.get(k_)))
    ctx.opp = copy.deepcopy(ctx.pol).eval()
    ctx.OPP_CUR = [ctx.opp]
    ctx.last_snap = time.time()
    ctx.h = torch.zeros(ctx.N, ctx.H, device=dev)
    ctx.h_opp = torch.zeros(ctx.N, ctx.H, device=dev)
    ctx.H2S = ctx.H2O = None
    ctx.HELD_GV = [0.0]
    ctx.HELD = bool(ctx.H2 and a.held)
    ctx.HELD_ST = [None]
