"""(3.0g, stage G0; docs/runs/3.0g/CARD.md section 4 and "What the monitoring session reads") The update's record of 3.0g's own bounds,
rec["d30g"], under stable names (PATHS). Readouts only: nothing here is paid or taught. Stages G2 and G3 add the copies' and the credit
term's readouts here.

  d30g.side_clip.{norm,bound_share,limit}      the side part's own gradient clip (ppo_epoch30._clip_and_step, g30_side_clip): its gradient
                                               norm before the clip, the mean over the update's minibatches, and the share of minibatches
                                               the clip bound
  d30g.aim_pull.{dist,start,rel,alarm}         the aim's shared layers (setup_net30.G30_AIM_PULL_PFX) after the update: their distance from
                                               where they started (the root of the summed squares of every weight's move), the size they
                                               started at (the same over the start's weights), the one over the other, and the alarm when
                                               that is over AIM_PULL_ALARM (also printed as a FLAG line)
  d30g.copies.*            (3.0g G2; teacher/train/copies30g.py) the update's rollout's moments sampled, credited (every option's frames
                           inside the rollout) and cancelled (a copy the game would not play) by kind; spare weapon copies (the real match
                           played a main weapon); copy frames by kind, their shares, the shares the sampler planned (against
                           g30_cap_fire, g30_cap_strafe); the copy slots' frames that held no copy (free, spare, a copy's end valued);
                           weapon moments by the main weapons he owned and owned loaded (0 to 3); the options given and the gifts by
                           weapon; copies ended by kind, the shares ended early and ended by his death; the weapon copies that left the
                           given weapon within 1 s; his seats' copy frames by kind (what the learner takes from G3); the free slots' frames that
                           waited, by why (no moment eligible in the group; a weapon moment eligible but under three slots free; click
                           fire or strafe eligible but over its share); the trainer's own time on the copies a rollout, by part (secs); the played against the learner's log-chance of a frame's whole action (the learner's
                           recomputation with the weights that played, on every minibatches-th seat, ppo_prep30 _logp_err: max_err,
                           mean_err, frames) on his copy frames and on the frames he learns from

(3.0g G3) the learner's readouts, each with its alarm line (ALARM; an alarm is True in the record and printed as a FLAG line):
  d30g.credit.<kind>.{moments,pushed,gated,push,applied,usual,push_ratio,ratio,capped_share,gated_share,real_moved}   the credit term
                           (teacher/train/credit30g.py; G4: each played option's scores moved by its advantage itself) by kind: the
                           credited moments of the update's minibatches, those whose term pushed, those the gate stopped; its push on
                           the output's scores before and after the cap and the usual pay's on the same output (means a minibatch); the
                           push before the cap over the usual's, the applied push over the usual's; the share of minibatches the cap
                           bound; the share of moments the gate stopped; the real option's chance at the last epoch's pass over its
                           chance at the played weights (n, mean, p10, p90: how far an update moved it). Alarm: capped on over half the
                           minibatches, or pushing under 1% of the usual pay's (the card's "a kind's term stays under its alarm line")
  d30g.options.<kind>.{real,copies,critic_share,moments}   the credited options' mean values (pay units, the long share in): the real
                           match's, the copies'; the share of the values' size that is the critic's value at the end
  d30g.critic.{held_before,held_after,train_loss,frames,minibatches,secs}   the critic that sees the truth (teacher/train/critic30g.py):
                           its error on the held-out seats' frames before and after the update's lesson (mean squared error by output:
                           short, long's two; the share of the returns' variance explained). Alarm: the short value's share explained
                           after the lesson under 0 (worse than a constant)
  d30g.aim.{scale,measured,warm,stop_turn,stop_pitch,minibatches,move_turn,move_pitch,mem_ratio,mem_capped_share}   the aim label's
                           bounds: the multiplier in force for the next update and this update's whole measure (the warm update's sets
                           it; it may only fall); the minibatch each output's budget stopped the label at (None: not stopped) of the
                           update's minibatches, the largest move measured; the labels' push on his memory (the aim label's and the
                           credit terms') over the usual pay's (mean) and the share of minibatches the cap bound. Alarm: a budget
                           stopped the label before half the update's minibatches; the memory cap bound on over half of them
  d30g.keep_share          the share of his learnt frames he keeps the weapon in hand from the frame before. Alarm: under KEEP_ALARM
  d30g.chooser_spread      the chooser's scores' spread: its largest less its smallest score among the three main weapons, his learnt
                           frames' mean. Alarm: over SPREAD_ALARM (a weapon e^5 = 150 times another's odds from the chooser alone)
  d30g.aim_weapon_rms      d30.move_aim_rms.aim_weapon (the per-weapon aim layers' add, root mean square). Alarm: over 1.0 (3.0f: 25.12)
  d30g.en_contact          d30.en_share_contact (the enemy his target in contact). Alarm: under 0.1 (3.0f's G-11 4)
  d30g.weapons.*           his weapon in hand by distance, owning each of the three loaded, rail and rocket shots a minute owning them,
                           hit rates, lightning ticks a second in reach, owning lightning with no cells, damage taken a second with the
                           enemy's lightning on him (game/weapon_readouts.py; the same as d30f.weapons' keys)
  d30g.copies.weapon_left_by.{owned,gift}  the weapon copies that left the given weapon within 1 s, by a weapon he owned and a gift;
  d30g.copies.kept.{owned,gift}            the frames he kept the given weapon in hand before leaving it (quartiles; a copy that never
                           left counts its length). Alarm (the card's): over half of the weapon copies left within 1 s
  d30g.copies.refused.{moments,frames,paths}  (G4) the moments a worker did not land because its game held a piece of state of no kind
                           (game/match_copy.py UnknownState: the copy would not be exact), the worker-frames that happened on and the
                           paths (up to 20). The run goes on with no copy landed on those frames; a FLAG line in trainer.log. Alarm: any
  d30g.alarms              the names of this update's alarms
  d30g.alarm_count         how many there are (the monitoring session's alarm reads it)"""
import numpy as np
import torch

PATHS = tuple("d30g.side_clip." + k for k in ("norm", "bound_share", "limit")) + tuple(
    "d30g.aim_pull." + k for k in ("dist", "start", "rel", "alarm")) + tuple(
    "d30g.copies." + k for k in ("sampled", "credited", "cancelled", "spares", "copy_frames", "frame_share", "planned_share", "idle_share",
                                 "weapon_by_owned", "weapon_by_loaded", "given", "gifts", "ended", "early_share", "death_share",
                                 "weapon_left_1s", "his_copy_frames", "free_wait", "secs", "lp_copy", "lp_learnt", "weapon_left_by",
                                 "kept", "uncredited", "refused")) + (
    "d30g.credit", "d30g.options", "d30g.critic", "d30g.aim", "d30g.keep_share", "d30g.chooser_spread", "d30g.aim_weapon_rms",
    "d30g.en_contact", "d30g.weapons", "d30g.alarms", "d30g.alarm_count")
KEEP_ALARM = 0.97                                            # (the builder's value: a switch every 33 frames, under a second)
SPREAD_ALARM = 5.0                                           # (the builder's value)
CREDIT_CAPPED, CREDIT_LOW = 0.5, 0.01                        # (as 3.0f's f30_alarm_capped, f30_alarm_low)
KINDS = ("weapon", "fire", "strafe")
WEAPON_NAMES = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")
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


def copies(u):
    """(3.0g G2) the copies' readouts of the update's rollout (teacher/train/copies30g.py end_rollout's counts), or None without copies"""
    g = getattr(u, "G30", None)
    if g is None:
        return None
    c = g["counts"]
    by = lambda v: {k: int(x) for k, x in zip(KINDS, v)}    # noqa: E731
    cf = [int(x) for x in c["copy_frames"]]
    tot = max(1, sum(cf))
    pl = [float(x) for x in g["kf"]]
    lx = getattr(u, "G30_LPX", None)
    lg = getattr(u, "LOGP_ERR", None)
    ended = [int(x) for x in c["ended"]]
    return dict(
        sampled=by(c["sampled"]), credited=by(g["credited"]), cancelled=by(c["cancelled"]), spares=int(c["spare"]),
        copy_frames=by(cf), frame_share={k: round(x / tot, 4) for k, x in zip(KINDS, cf)},
        planned_share={k: round(x / max(1e-9, sum(pl)), 4) for k, x in zip(KINDS, pl)},
        idle_share=round(c["idle_frames"] / max(1, c["slot_frames"]), 4),
        weapon_by_owned=[int(x) for x in c["owned"]], weapon_by_loaded=[int(x) for x in c["loaded"]],
        given={WEAPON_NAMES[i]: int(x) for i, x in enumerate(c["given"]) if x}, gifts={WEAPON_NAMES[i]: int(x) for i, x in enumerate(c["gifts"]) if x},
        ended=by(ended), early_share={k: (round(e / n, 4) if n else None) for k, e, n in zip(KINDS, c["early"], ended)},
        death_share={k: (round(e / n, 4) if n else None) for k, e, n in zip(KINDS, c["death"], ended)},
        weapon_left_1s=(round(c["w_left_1s"] / c["w_copies"], 4) if c["w_copies"] else None), his_copy_frames=by(c["his_frames"]),
        refused=dict(moments=int(c.get("refused", 0)), frames=int(c.get("refused_frames", 0)), paths=list(c.get("refused_paths", []))),
        free_wait=dict(zip(("no_moment", "weapon_under_3_free", "over_share"), (int(x) for x in c["wait"]))),
        secs={k: round(float(v), 2) for k, v in c["secs"].items()},
        lp_copy=lx, lp_learnt=lg, uncredited=int(c.get("uncredited", 0)),
        weapon_left_by={nm: (round(c["w_by"][i][1] / c["w_by"][i][0], 4) if c["w_by"][i][0] else None) for i, nm in enumerate(("owned", "gift"))},
        kept={nm: _quart([k for g_, k, _n in c["kept"] if g_ == i]) for i, nm in enumerate(("owned", "gift"))})


def _quart(x):
    if not x:
        return None
    q = np.percentile(np.asarray(x, np.float64), [25, 50, 75])
    return dict(n=len(x), q25=float(q[0]), median=float(q[1]), q75=float(q[2]))


def _options(u):
    CR = getattr(u, "CR", None)
    if CR is None or CR.get("Q") is None:
        return None
    out = {}
    for kd, k in enumerate(KINDS):
        sel = CR["kind"] == kd
        if not bool(sel.any()):
            continue
        Q, op = CR["Q"][sel], CR["opt"][sel]
        ok = op >= 0
        V, d1 = CR["V"][sel][..., 0], CR["disc1"][sel]
        crit = (d1 * V).abs()[ok].sum()
        out[k] = dict(moments=int(sel.sum()), real=round(float(Q[:, 0].mean()), 5),
                      copies=(round(float(Q[:, 1:][ok[:, 1:]].mean()), 5) if bool(ok[:, 1:].any()) else None),
                      critic_share=round(float(crit / max(float(Q.abs()[ok].sum()), 1e-12)), 4))
    return out


def record(ctx, u, rec):
    """rec["d30g"] for an update that played a 3.0f-shaped network (nothing for another)"""
    cp = copies(u)
    if cp is not None:
        rec.setdefault("d30g", {})["copies"] = cp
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
    if cp is not None:
        out["copies"] = cp
    alarms = []
    acc = getattr(u, "CR_ACC", None)
    if acc is not None:
        out["credit"] = acc.record()
        for k, v in out["credit"].items():
            if v["moments"] and ((v["capped_share"] or 0.0) > CREDIT_CAPPED or (v["ratio"] is not None and v["ratio"] < CREDIT_LOW)):
                alarms.append("credit." + k)
    out["options"] = _options(u)
    out["critic"] = getattr(u, "CRITIC_R", None)
    cr = out["critic"]
    if cr and cr.get("held_after") and cr["held_after"]["explained"][0] < 0.0:
        alarms.append("critic")
    lev = getattr(ctx, "F30_LEVEL", None)
    if lev is not None and getattr(u, "AIM_STOP", None) is not None:
        e = lev.st["aim"]
        nm = max(int(u.MB_I), 1)
        mem = u.G30_MEM
        out["aim"] = dict(scale=e["s"], measured=e["measured"], warm=bool(e["updates"] <= 1), stop_turn=u.AIM_STOP[0],
                          stop_pitch=u.AIM_STOP[1], minibatches=int(u.MB_I), move_turn=_r(u.AIM_MOVE[0], 6), move_pitch=_r(u.AIM_MOVE[1], 6),
                          mem_ratio=(_r(float(mem[0]) / float(mem[1]), 4) if float(mem[1]) > 0 else None),
                          mem_capped_share=(_r(float(mem[2]) / float(mem[3]), 4) if float(mem[3]) > 0 else None))
        if any(s_ is not None and s_ < nm / 2 for s_ in u.AIM_STOP):
            alarms.append("aim.budget")
        if (out["aim"]["mem_capped_share"] or 0.0) > 0.5:
            alarms.append("aim.memory")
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
    if cp is not None and cp.get("weapon_left_1s") is not None and cp["weapon_left_1s"] > 0.5:
        alarms.append("weapon_left_1s")
    if cp is not None and cp["refused"]["frames"] > 0:       # (G4) a worker's game held state of no kind: no copy landed on those frames
        alarms.append("copies.refused")
    out["alarms"] = alarms
    out["alarm_count"] = len(alarms)
    for a_ in alarms:
        print("FLAG (3.0g): the alarm {} is on".format(a_), flush=True)
    rec["d30g"] = out
