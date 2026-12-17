"""(3.0g, stage G0; docs/runs/3.0g/CARD.md section 4 and "What the monitoring session reads") The update's record of 3.0g's own bounds,
rec["d30g"], under stable names (PATHS). Readouts only: nothing here is paid or taught. (3.0g-nc: the copies', the credit term's, the
critic's, the trip's and the frozen rows' readouts deleted with their parts.)

  d30g.side_clip.{norm,bound_share,limit}      the side part's own gradient clip (ppo_epoch30._clip_and_step, g30_side_clip): its gradient
                                               norm before the clip, the mean over the update's minibatches, and the share of minibatches
                                               the clip bound
  d30g.aim_pull.{dist,start,rel,alarm}         the aim's shared layers (setup_net30.G30_AIM_PULL_PFX) after the update: their distance from
                                               where they started (the root of the summed squares of every weight's move), the size they
                                               started at (the same over the start's weights), the one over the other, and the alarm when
                                               that is over AIM_PULL_ALARM (also printed as a FLAG line)
(3.0g G3) the learner's readouts, each with its alarm line (ALARM; an alarm is True in the record and printed as a FLAG line):
  d30g.aim.{scale,measured,warm,stop_turn,stop_pitch,minibatches,move_turn,move_pitch,window,wmax_turn,wmax_pitch,mb_max_turn,
           mb_max_pitch,ran_share_turn,ran_share_pitch}   the aim label's bounds: the multiplier in force for the next update and this
                           update's whole measure (the warm update's sets it; it may only fall); the minibatch each output's budget
                           stopped the label at (None: not stopped) of the update's minibatches; (H1) the budget's weighted mean of the
                           output's move over its window of the last g30_aim_budget_window minibatches where it stopped or at the
                           update's end (move_*), the update's largest windowed mean (wmax_*), the largest one minibatch measured
                           (mb_max_*); the share of steps the
                           label pushed on each output (the aim pull runs on those steps only). Alarm: a budget stopped the label before
                           half the update's minibatches
  d30g.mem.aim.{cap,before,after,capped_share,minibatches}   (H1) the aim label's push on his memory over the usual pay's (means over the
                           minibatches' sums), before its cap and after it, its cap (g30_mem_cap), the share of minibatches the cap bound.
                           Alarm: the cap bound on over half of them
  d30g.click.{candidates,weapons.{rg,sg}.{frames,v_fire,v_hold,fire_better,hold_better,equal,ready_hit_frames,
             shots_a_minute_ready_hit},p_fire,not_asked,locked,cut,fired_check.{n,hits,max_err},level.{scale,measured,warm,
             minibatch_scale,ratio,capped_share,unscaled_share},mem.{cap,before,after,capped_share,minibatches}}   (3.0g-nc) the click
                           label (cf_loss30f.click_rows, click_loss): the rollout's click frames of the game (every seat; ex_3.0_2: the
                           near ones only, and no discount: v_hold less the damage taken while waiting); by weapon, his frames labelled, the
                           mean v_fire and v_hold (his pay's units / 100), the shares of
                           those with v_fire over, under and equal to v_hold, his frames ready with v_fire > 0 and his shots a minute on
                           them; his mean chance of "fire" on the labelled frames; his frames left out: the game's candidate not asked by
                           his click trigger as played (should be 0), the fire finger locked, the window cut by the rollout's end; on the
                           frames he fired (every seat) the shot the label works out against the damage the game booked: frames, hits,
                           the largest difference (0: the would-have-fired shot is the game's). Its level (Level "click": the
                           multiplier in force, this update's measure, the warm update; the minibatches' mean scale, its push after the
                           level over the usual pay's, the shares capped and left unscaled under f30_click_level_min_frames) and its push on
                           his memory over the usual pay's before and after its own cap (g30_mem_cap). Alarms: mem.click (the cap bound
                           on over half the minibatches), click.fired_check (a fired frame's shot off the game's by over 0.001)
  d30g.rows.{turn_pitch,fire_add,chooser}   (H1) the policy's turn and pitch rows' distance from where they started (pulled,
                           g30_pi_aim_pull), the hold trigger's fire add's (pulled, g30_fire_pull); (H2) the chooser's last layer's distance
                           from zero (where it started; pulled, g30_chooser_pull)
  d30g.keep_share          the share of his learnt frames he keeps the weapon in hand from the frame before. Alarm: under KEEP_ALARM
  d30g.chooser_spread      the chooser's scores' spread: its largest less its smallest score among the three main weapons, his learnt
                           frames' mean. Alarm: over SPREAD_ALARM (a weapon e^5 = 150 times another's odds from the chooser alone)
  d30g.aim_weapon_rms      d30.move_aim_rms.aim_weapon (the per-weapon aim layers' add, root mean square). Alarm: over 1.0 (3.0f: 25.12)
  d30g.en_contact          d30.en_share_contact (the enemy his target in contact). Alarm: under 0.1 (3.0f's G-11 4)
  d30g.weapons.*           his weapon in hand by distance, owning each of the three loaded, rail and rocket shots a minute owning them,
                           hit rates, lightning ticks a second in reach, owning lightning with no cells, damage taken a second with the
                           enemy's lightning on him (game/weapon_readouts.py; the same as d30f.weapons' keys)
  d30g.pad_belief.<w>.{accuracy,believed_up,up,frames}   (H3) by weapon (rl, rg, lg): his seats' "pad believed up" input against the
                           truth (the game's stats["pad_bel"]): the share of frames it is right, the shares believed up and truly up
  d30g.alarms              the names of this update's alarms
  d30g.alarm_count         how many there are (the monitoring session's alarm reads it)"""
import numpy as np
import torch

PATHS = tuple("d30g.side_clip." + k for k in ("norm", "bound_share", "limit")) + tuple(
    "d30g.aim_pull." + k for k in ("dist", "start", "rel", "alarm")) + (
    "d30g.aim", "d30g.mem", "d30g.click", "d30g.rows", "d30g.keep_share", "d30g.chooser_spread", "d30g.aim_weapon_rms", "d30g.en_contact", "d30g.weapons",
    "d30g.pad_belief", "d30g.alarms", "d30g.alarm_count")
PAD_W = ("rl", "rg", "lg")                                   # (3.0g H3: the big three's order in the game's stats["pad_bel"])
KEEP_ALARM = 0.97                                            # (the builder's value: a switch every 33 frames, under a second)
SPREAD_ALARM = 5.0                                           # (the builder's value)
AIM_PULL_ALARM = 1.0                                         # the shared layers moved as far from their start as their start's own size


def _r(x, d=5):
    return None if x is None else round(float(x), d)


def aim_pull(ctx):
    """dict(dist, start, rel) of the aim's shared layers against their anchors (ctx.F30_ANCHOR), or None where the network has none"""
    from teacher.train.setup_net30 import G30_AIM_PULL_PFX
    anc = getattr(ctx, "F30_ANCHOR", None) or {}
    d2 = s2 = 0.0
    n = 0
    with torch.no_grad():
        for n_, p_ in ctx.pol.named_parameters():
            if n_.startswith(G30_AIM_PULL_PFX) and n_ in anc:
                a_ = anc[n_].double()
                d2 += float(((p_.double() - a_) ** 2).sum())
                s2 += float((a_ ** 2).sum())
                n += 1
    if n == 0:
        return None
    dist, start = d2 ** 0.5, s2 ** 0.5
    return dict(dist=dist, start=start, rel=dist / start if start > 0 else None)


def rows_from_start(ctx):
    """(3.0g H1) how far from where they started (the root of the summed squares of the move): the policy's turn and pitch rows (pulled at
    g30_pi_aim_pull) and the hold trigger's fire add (move_aim.fire, wrow.fire_*: pulled at g30_fire_pull); (H2) the chooser's last layer
    from zero; None where the network has no anchors"""
    from teacher.train.setup_net30 import G30_CHOOSER_PFX, G30_FIRE_PULL_PFX, G30_PI_ANCHOR, PI_AIM_ROWS
    anc = getattr(ctx, "F30_ANCHOR", None) or {}
    pol = ctx.pol
    if G30_PI_ANCHOR["pi.weight"] not in anc:
        return None
    with torch.no_grad():
        def d2(x, y):
            return float(((x.double() - y.double()) ** 2).sum())
        pa = sum(d2(getattr(pol.pi, n.split(".")[1])[PI_AIM_ROWS], anc[G30_PI_ANCHOR[n]]) for n in ("pi.weight", "pi.bias"))
        fi = sum(d2(p_, anc[n_]) for n_, p_ in pol.named_parameters() if n_.startswith(G30_FIRE_PULL_PFX) and n_ in anc)
        ch = sum(float((p_.double() ** 2).sum()) for n_, p_ in pol.named_parameters() if n_.startswith(G30_CHOOSER_PFX))
    return dict(turn_pitch=_r(pa ** 0.5, 6), fire_add=_r(fi ** 0.5, 6), chooser=_r(ch ** 0.5, 6))


def click_record(ctx, u, lev):
    """(3.0g-nc) d30g.click (see the module's note), or None where the update made no click readouts"""
    rd = getattr(u, "CLICK_RD", None)
    if rd is None:
        return None
    e = lev.st["click"]
    pu = u.F30_PUSH.d["click"]
    n = max(pu["n"], 1)
    m_ = u.G30_MEM_CLICK
    ws = {k: {kk: (_r(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in rd.get("w", {}).items()}
    return dict(candidates=rd["n_cand"], weapons=ws,
                p_fire=(_r(rd["p_fire"] / rd["p_n"], 5) if rd.get("p_n") else None),
                not_asked=rd.get("not_asked"), locked=rd.get("locked"), cut=rd.get("cut"),
                fired_check=dict(n=rd.get("fired_n"), hits=rd.get("fired_hits"), max_err=rd.get("fired_max_err")),
                level=dict(scale=e["s"], measured=e["measured"], warm=bool(e["updates"] <= 1), minibatch_scale=_r(pu["scale"] / n, 4),
                           ratio=(_r(pu["levelled"] / pu["usual"], 4) if pu["usual"] > 0 else None),
                           capped_share=(_r(pu["capped"] / n, 4) if pu["n"] else None),
                           unscaled_share=(_r(pu["unscaled"] / n, 4) if pu["n"] else None), minibatches=int(pu["n"])),
                mem=dict(cap=float(ctx.a.g30_mem_cap), before=(_r(float(m_[0]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                         after=(_r(float(m_[1]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                         capped_share=(_r(float(m_[3]) / float(m_[4]), 4) if float(m_[4]) > 0 else None), minibatches=int(m_[4])))


def pad_belief(u):
    """(3.0g H3) his seats' "pad believed up" input against the truth by weapon (the game's stats["pad_bel"] summed over the rollout)"""
    pb = np.asarray(u.agg.get("pad_bel", np.zeros((3, 4))), np.float64).reshape(3, 4)
    return {w: (dict(accuracy=_r(pb[j, 1] / pb[j, 0], 4), believed_up=_r(pb[j, 2] / pb[j, 0], 4), up=_r(pb[j, 3] / pb[j, 0], 4),
                     frames=int(pb[j, 0])) if pb[j, 0] > 0 else None) for j, w in enumerate(PAD_W)}


def record(ctx, u, rec):
    """rec["d30g"] for an update that played a 3.0f-shaped network (nothing for another)"""
    sc = getattr(u, "G30_SIDE_CLIP", None)
    if sc is None or getattr(u, "F30_PUSH", None) is None:
        return
    out = dict(side_clip=(dict(norm=_r(sc[0] / sc[2]), bound_share=_r(sc[1] / sc[2], 4), limit=float(ctx.a.g30_side_clip))
                          if sc[2] > 0 else None))
    ap = aim_pull(ctx)
    if ap is not None:
        alarm = bool(ap["rel"] is not None and ap["rel"] > AIM_PULL_ALARM)
        out["aim_pull"] = dict(dist=_r(ap["dist"], 6), start=_r(ap["start"], 6), rel=_r(ap["rel"], 6), alarm=alarm)
        if alarm:
            print("FLAG (3.0g, the aim's pull): the aim's shared layers are {:.4f} from where they started, {:.3f} x their start's size "
                  "(alarm over {})".format(ap["dist"], ap["rel"], AIM_PULL_ALARM), flush=True)
    else:
        out["aim_pull"] = None
    alarms = []
    lev = getattr(ctx, "F30_LEVEL", None)
    if lev is not None and getattr(u, "AIM_STOP", None) is not None:
        e = lev.st["aim"]
        nm = max(int(u.MB_I), 1)
        out["aim"] = dict(scale=e["s"], measured=e["measured"], warm=bool(e["updates"] <= 1), stop_turn=u.AIM_STOP[0],
                          stop_pitch=u.AIM_STOP[1], minibatches=int(u.MB_I), move_turn=_r(u.AIM_MOVE[0], 6), move_pitch=_r(u.AIM_MOVE[1], 6),
                          window=int(ctx.a.g30_aim_budget_window), wmax_turn=_r(u.AIM_WMAX[0], 6), wmax_pitch=_r(u.AIM_WMAX[1], 6),
                          mb_max_turn=_r(u.AIM_MB_MAX[0], 6), mb_max_pitch=_r(u.AIM_MB_MAX[1], 6),
                          ran_share_turn=_r(u.AIM_RAN_N[0] / nm, 4), ran_share_pitch=_r(u.AIM_RAN_N[1] / nm, 4))
        if any(s_ is not None and s_ < nm / 2 for s_ in u.AIM_STOP):
            alarms.append("aim.budget")
        m_ = u.G30_MEM
        out["mem"] = dict(aim=dict(cap=float(ctx.a.g30_mem_cap), before=(_r(float(m_[0]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                                   after=(_r(float(m_[1]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                                   capped_share=(_r(float(m_[3]) / float(m_[4]), 4) if float(m_[4]) > 0 else None),
                                   minibatches=int(m_[4])))
        if (out["mem"]["aim"]["capped_share"] or 0.0) > 0.5:
            alarms.append("mem.aim")
        out["click"] = click_record(ctx, u, lev)
        if out["click"] is not None:
            if (out["click"]["mem"]["capped_share"] or 0.0) > 0.5:
                alarms.append("mem.click")
            fc = out["click"]["fired_check"]["max_err"]
            if fc is not None and fc > 1e-3:
                alarms.append("click.fired_check")
    out["rows"] = rows_from_start(ctx)
    wr = getattr(u, "G30_WR", None)
    if wr is not None:
        out["keep_share"] = _r(float(wr[0]) / float(wr[1]), 5) if float(wr[1]) > 0 else None
        out["chooser_spread"] = _r(float(wr[2]) / float(wr[3]), 5) if float(wr[3]) > 0 else None
        if out["keep_share"] is not None and out["keep_share"] < KEEP_ALARM:
            alarms.append("keep_share")
        if out["chooser_spread"] is not None and out["chooser_spread"] > SPREAD_ALARM:
            alarms.append("chooser_spread")
    d30 = rec.get("d30") or {}
    out["aim_weapon_rms"] = (d30.get("move_aim_rms") or {}).get("aim_weapon")
    if out["aim_weapon_rms"] is not None and out["aim_weapon_rms"] > 1.0:
        alarms.append("aim_weapon_rms")
    out["en_contact"] = d30.get("en_share_contact")
    if out["en_contact"] is not None and out["en_contact"] < 0.1:
        alarms.append("en_contact")
    wp = ((rec.get("d30f") or {}).get("weapons") or {})
    out["weapons"] = {k: wp.get(k) for k in ("in_hand_by_distance", "owning_loaded", "rail_shots_a_minute_owning_rail",
                                             "rocket_shots_a_minute_owning_rockets", "hit_rate", "lightning_ticks_a_second_in_reach",
                                             "owning_lightning_dry", "damage_taken_a_second_enemy_lightning", "enemy_lightning_frames")}
    out["pad_belief"] = pad_belief(u)                        # (3.0g H3) his belief of the big three's pads against the truth
    out["alarms"] = alarms
    out["alarm_count"] = len(alarms)
    for a_ in alarms:
        print("FLAG (3.0g): the alarm {} is on".format(a_), flush=True)
    rec["d30g"] = out
