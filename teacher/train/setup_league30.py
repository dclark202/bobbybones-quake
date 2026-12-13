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


NOLGPG_PREFIX = "anchor_nolgpg_"                             # (3.0e, card 3) snapshots/anchor_nolgpg_u<run-update>.pt


def nolgpg_anchor_at(a):
    """(3.0e, card 3) the run-updates at whose end a fixed opponent without lightning and plasma is kept (the trainer's nolgpg_anchor_at)"""
    return sorted({int(x_) for x_ in str(a.nolgpg_anchor_at).split(",") if x_.strip()})


def keep_nolgpg_anchor(ctx, run_update, minutes):
    """(3.0e, card 3) at a run-update of nolgpg_anchor_at: his save as snapshots/anchor_nolgpg_u<n>.pt, its player block with
    LG_PG_IN_GAME false (it plays every seat it sits in without the two: game/lgpg.py), loaded into the league's own pool at once.
    Returns the file written, or None"""
    if int(run_update) not in nolgpg_anchor_at(ctx.a):
        return None
    path_ = os.path.join(ctx.out, "snapshots", "{}u{}.pt".format(NOLGPG_PREFIX, int(run_update)))
    if os.path.exists(path_):                                # (a restart past it: kept once)
        return None
    save_checkpoint(ctx, path_, minutes, player=dict(LG_PG_IN_GAME=False))
    ck_ = torch.load(path_, weights_only=False, map_location=ctx.dev)
    ctx.nolgpg_anchors.append(ck_["model"])
    _record_snap_meta(ctx, ctx.nolgpg_anchors[-1], ck_, os.path.basename(path_), path_)
    print("fixed opponent kept: {} (LG_PG_IN_GAME false; the league's pool without lightning and plasma: {})".format(
        path_, len(ctx.nolgpg_anchors)), flush=True)
    return path_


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
    )


def league_block(ck_, f_):
    """(3.0d) saved [player] block of a league checkpoint."""
    from teacher.train import save30 as save30_
    _, lst_ = save30_.statement_of(ck_, f_)
    return save30_.player_flat(save30_.player_block(save30_.record_of(ck_), lst_)[0])


def save_checkpoint(ctx, path, minutes, run_updates=None, player=None):
        **({"side": pol.layouts["SIDE"], "f30_anchor": {k_: v_.detach().cpu() for k_, v_ in getattr(ctx, "F30_ANCHOR", {}).items()}}
           if getattr(pol, "side", None) is not None else {}),   # (3.0f, stage S5: the side part's config; where the pulled parts started)
    """Save a network: policy.pt (and opt.pt beside it) or a league file. Each file is written whole and then put in place, so a stop
    never leaves half a file. run_updates: the run-updates the network has learnt (policy.pt; the clock a restart continues from,
    settings30.run_clock). player: names of the [player] block saved in place of his own (3.0e: a fixed opponent without lightning and
    plasma, LG_PG_IN_GAME false; nothing else of the save differs)."""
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
        player=dict(learner_block(ctx), **(player or {})),
        **({"move_aim": MA_.save(pol.move_aim)["config"]} if ctx.MA_ON else {}),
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


def setup_league(ctx):
    """Initialize league seats, load snapshots & anchors, validate dials, and create `opp`."""
    a, dev, out = ctx.a, ctx.dev, ctx.out
    w_n = [g_ * m_ for g_, m_ in zip(ctx.w_group, ctx.w_match)]
    w_off = np.concatenate([[0], np.cumsum(w_n)]).astype(int)
    assert w_off[-1] == ctx.N, (w_off[-1], ctx.N)
    is_odd = np.concatenate([np.arange(n_) % g_ % 2 == 1 for n_, g_ in zip(w_n, ctx.w_group)])
    league = np.zeros(ctx.N, bool)
    for w in range(a.workers):
        league[w_off[w] + w_n[w] // 2:w_off[w + 1]] = True
    ctx.w_off, ctx.is_odd, ctx.league = w_off, is_odd, league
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
    ctx.nolgpg_anchors, ctx.vs_nolgpg = [], False            # (3.0e, card 3) his saves kept as opponents that never take lightning or plasma
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "anchor_*.pt"))):
        ck_ = torch.load(f, weights_only=False, map_location=dev)
        TP_input_list(ck_, f, ctx.E_)
        pool_ = ctx.nolgpg_anchors if os.path.basename(f).startswith(NOLGPG_PREFIX) else ctx.anchors
        pool_.append(ck_["model"])
        _record_snap_meta(ctx, pool_[-1], ck_, os.path.basename(f), f)
        assert "turn_mid30" in ck_, "--turn-mid30 1: a league file not converted: {}".format(f)
        if pool_ is ctx.nolgpg_anchors:
            require(not bool((ck_.get("player") or {}).get("LG_PG_IN_GAME", True)),
                    "{}: a fixed opponent without lightning and plasma whose saved LG_PG_IN_GAME is not false".format(f))
    print("league anchors: {} (in {:.0%} of the rollouts); without lightning and plasma: {} (in {:.0%} once one is kept)".format(
        len(ctx.anchors), a.anchor_p, len(ctx.nolgpg_anchors), a.nolgpg_anchor_p), flush=True)
    for sd_l_ in ctx.snaps + ctx.anchors + ctx.nolgpg_anchors:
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
    ctx.HGEN, ctx.HELD_ST = None, [None]
