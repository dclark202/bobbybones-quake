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
  d30g.credit.<kind>.{moments,pushed,push,applied,usual,push_ratio,ratio,capped_share,options,gated_share,floored_share,by_option,
           unrouted,real_moved}   the credit term (teacher/train/credit30g.py; H1: owned options only, centred, each option gated on its
                           own ratio both ways, a losing option faded below g30_credit_floor) by kind: the credited moments of the
                           update's minibatches, those whose term pushed on some option; its push on the output's scores before and after
                           the cap and the usual pay's on the same output (means a minibatch); the push before the cap over the usual's,
                           the applied push over the usual's; the share of minibatches the cap bound; the live options counted, the shares
                           the gate stopped and the floor faded, the same by option; the moments it could not route (fire off the click
                           trigger); each live option's chance at the last epoch's pass over its chance at the played weights, by option
                           (n, mean, p10, p90). Nothing is taught before the critic's mark (moments 0 then). Alarm: capped on over half
                           the minibatches, or pushing under 1% of the usual pay's (the card's "a kind's term stays under its alarm line")
  d30g.options.<kind>.{real,copies,critic_share,moments}   the credited options' mean values (pay units, the long share in): the real
                           match's, the copies'; the share of the values' size that is the critic's value at the end
  d30g.critic.{held_before,held_after,train_loss,frames,minibatches,secs,mark}   the critic that sees the truth
                           (teacher/train/critic30g.py): its error on the held-out matches' frames before and after the update's lesson
                           (mean squared error by output: short, long's two; the share of the returns' variance explained); (H1) its mark:
                           the level (g30_critic_mark), the run-update it was passed at (None: not yet; until then the credit terms wait
                           and the cuts are valued by his own value outputs), what valued this update's cuts. Alarm: the short value's
                           share explained after the lesson under 0 (worse than a constant)
  d30g.aim.{scale,measured,warm,stop_turn,stop_pitch,minibatches,move_turn,move_pitch,window,wmax_turn,wmax_pitch,mb_max_turn,
           mb_max_pitch,ran_share_turn,ran_share_pitch}   the aim label's bounds: the multiplier in force for the next update and this
                           update's whole measure (the warm update's sets it; it may only fall); the minibatch each output's budget
                           stopped the label at (None: not stopped) of the update's minibatches; (H1) the budget's weighted mean of the
                           output's move over its window of the last g30_aim_budget_window minibatches where it stopped or at the
                           update's end (move_*), the update's largest windowed mean (wmax_*), the largest one minibatch measured
                           (mb_max_*); the share of steps the
                           label pushed on each output (the aim pull runs on those steps only). Alarm: a budget stopped the label before
                           half the update's minibatches
  d30g.mem.{aim,credit}.{cap,before,after,capped_share,minibatches}   (H1; G3's d30g.aim.mem_ratio, which counted both together before
                           the cap) each label's push on his memory over the usual pay's (means over the minibatches' sums), before its
                           cap and after it, its cap (g30_mem_cap, g30_mem_cap_credit), the share of minibatches the cap bound. Alarm:
                           a cap bound on over half of them
  d30g.real_only.{target,item_picker,item_picker_value}.{copy_slot,real}, copy_slot_frames, lever_events_copy_slot, lever_rows_real,
           lever_rows   (H1) on the update's first minibatch the whole loss's gradient (summed in size) on the target output's scores,
                           the item picker's scores and its value over a copy slot's frames (0: they learn on real matches only) and over
                           the real matches' frames; the fight lever's events on a copy slot's seats (0) and its rows on real matches'
                           seats. Alarm: any of the copy slot's not 0
  d30g.rows.{weapon_key,turn_pitch,fire_add,chooser}   (H1) the policy's weapon key rows' distance from where they started (frozen: 0;
                           alarm otherwise), its turn and pitch rows' (pulled, g30_pi_aim_pull), the hold trigger's fire add's (pulled,
                           g30_fire_pull); (H2) the chooser's last layer's distance from zero (where it started; pulled, g30_chooser_pull)
  d30g.keep_share          the share of his learnt frames he keeps the weapon in hand from the frame before. Alarm: under KEEP_ALARM
  d30g.chooser_spread      the chooser's scores' spread: its largest less its smallest score among the three main weapons, his learnt
                           frames' mean. Alarm: over SPREAD_ALARM (a weapon e^5 = 150 times another's odds from the chooser alone)
  d30g.aim_weapon_rms      d30.move_aim_rms.aim_weapon (the per-weapon aim layers' add, root mean square). Alarm: over 1.0 (3.0f: 25.12)
  d30g.en_contact          d30.en_share_contact (the enemy his target in contact). Alarm: under 0.1 (3.0f's G-11 4)
  d30g.weapons.*           his weapon in hand by distance, owning each of the three loaded, rail and rocket shots a minute owning them,
                           hit rates, lightning ticks a second in reach, owning lightning with no cells, damage taken a second with the
                           enemy's lightning on him (game/weapon_readouts.py; the same as d30f.weapons' keys)
  d30g.copies.weapon_left_1s, weapon_left_by.{owned,gift}   (H2) of the weapon copies whose kept weapon was released before the copy's
                           end, the share that left the given weapon within 1 s after the release, all and by a weapon he owned and a gift
  d30g.copies.kept.{<weapon>.<owned|gift>, <weapon>}   (H2) the weapon copies' kept weapon (teacher/train/copies30g.py: from the given frame
                           to the release): n, the kept frames' median and 75th percentile (the given frame counted), the median in
                           seconds; the shares released by its first shot, by its being up, by the enemy out of his view g30_keep_sight
                           frames, lost (the game took it: out of his hand or ammo), at the copy's end; the mean shots of the given weapon in
                           its copy and the share of copies that fired it. Alarm (the card's): a weapon's median over KEPT_ALARM frames (1.5
                           s): set g30_weapon_keep to "up"
  d30g.copies.weapon_class.{before_contact,in_view_near,in_view_beyond}   (H2) the weapon moments sampled by class (moments30g)
  d30g.copies.keep_frames.{frames,replaced,not_held}   (H2) the kept frames, those where his own key would have left the weapon (replaced),
                           those where the weapon that will be in his hand was not the kept one (0)
  d30g.options.weapon.by_class.<class>.{moments,real,copies_less_real,owned_less_real,gift_less_real,<weapon>_less_real}   (H2) the credited
                           weapon moments by class: the real option's mean value, each copy's value less its real one's (all, owned, gifts,
                           by weapon)
  d30g.credit.weapon.kept.{rows,pushed,gated_share,push,applied,by_weapon}   (H2) the credit term on the kept frames (credit30g: a winning
                           owned copy's lesson spread over its kept frames): the kept frames of the minibatches, those pushed and the share
                           gated on their own ratio, the push before and after the weapon kind's cap (a minibatch's mean), by weapon
  d30g.copies.refused.{moments,frames,paths}  (G4) the moments a worker did not land because its game held a piece of state of no kind
                           (game/match_copy.py UnknownState: the copy would not be exact), the worker-frames that happened on and the
                           paths (up to 20). The run goes on with no copy landed on those frames; a FLAG line in trainer.log. Alarm: any
  d30g.trip.*              (H3; BUILD.md "The second build", H3: fetching the weapons he lacks) by weapon (rl, rg, lg):
                           price.<w>: the item picker's price input (teacher/fill30f.py) on his learnt real alive frames where he lacks
                             the weapon (the map has it), its mean and its median;
                           worth: the trainer's measure from the gift copies (credit30g.TripWorth: measure, the update's gift moments and
                             their mean value less the real option's, fed: the critic had passed its mark), and W in the game this rollout
                             (W_lacking: its mean on every seat-frame that lacked the weapon, alive in a normal round; W_at_pickup: its mean
                             at those pickups; the game's stats["trip"]);
                           pay_min.<w>.{toward,back,pickup}: the trip's pay a player-minute (every seat, as big_seq's): its rises, its
                             falls, and at the pickup (W less the potential held before it);
                           pickups_min.<w>.{all,first,second,third}: pickups a player-minute of the weapon while he lacked it, by his order;
                           by_price.<w>.{split,high,low,high_n,low_n}: his pickups of the weapon he lacked a minute of his learnt real alive
                             frames lacking it, those frames split at the median of the price (high: over it; low: at or under it);
                           pad_belief.<w>.{accuracy,believed_up,up,frames}: his seats' "pad believed up" input against the truth (the
                             game's stats["pad_bel"]): the share of frames it is right, the shares believed up and truly up
  d30g.alarms              the names of this update's alarms
  d30g.alarm_count         how many there are (the monitoring session's alarm reads it)"""
import numpy as np
import torch

PATHS = tuple("d30g.side_clip." + k for k in ("norm", "bound_share", "limit")) + tuple(
    "d30g.aim_pull." + k for k in ("dist", "start", "rel", "alarm")) + tuple(
    "d30g.copies." + k for k in ("sampled", "credited", "cancelled", "spares", "copy_frames", "frame_share", "planned_share", "idle_share",
                                 "weapon_by_owned", "weapon_by_loaded", "given", "gifts", "ended", "early_share", "death_share",
                                 "weapon_left_1s", "his_copy_frames", "free_wait", "secs", "lp_copy", "lp_learnt", "weapon_left_by",
                                 "kept", "uncredited", "refused", "weapon_class", "keep_frames")) + (
    "d30g.credit", "d30g.options", "d30g.critic", "d30g.aim", "d30g.mem", "d30g.rows", "d30g.real_only", "d30g.keep_share", "d30g.chooser_spread", "d30g.aim_weapon_rms",
    "d30g.en_contact", "d30g.weapons", "d30g.alarms", "d30g.alarm_count") + tuple(
    "d30g.trip." + k for k in ("price", "worth", "pay_min", "pickups_min", "by_price", "pad_belief"))
TRIP_W = ("rl", "rg", "lg")                                  # (3.0g H3: the price's order, teacher/fill30f.PRICE_W)
KEEP_ALARM = 0.97                                            # (the builder's value: a switch every 33 frames, under a second)
SPREAD_ALARM = 5.0                                           # (the builder's value)
CREDIT_CAPPED, CREDIT_LOW = 0.5, 0.01                        # (as 3.0f's f30_alarm_capped, f30_alarm_low)
KINDS = ("weapon", "fire", "strafe")
CLASSES = ("before_contact", "in_view_near", "in_view_beyond")   # (3.0g H2: a weapon moment's class, teacher/train/moments30g.py)
RELEASE = ("shot", "up", "sight", "lost", "end")             # (3.0g H2: why a kept weapon was released, teacher/train/copies30g.py)
KEPT_ALARM = 60                                              # (3.0g H2; the card's table) the median kept frames of a weapon over 1.5 s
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


def rows_from_start(ctx):
    """(3.0g H1) how far from where they started (the root of the summed squares of the move): the policy's weapon key rows (frozen: 0),
    its turn and pitch rows (pulled at g30_pi_aim_pull) and the hold trigger's fire add (move_aim.fire, wrow.fire_*: pulled at
    g30_fire_pull); None where the network has no anchors"""
    from teacher.train.setup_net30 import G30_CHOOSER_PFX, G30_FIRE_PULL_PFX, G30_PI_ANCHOR, G30_WKEY_ANCHOR, PI_AIM_ROWS, WKEY_ROWS
    anc = getattr(ctx, "F30_ANCHOR", None) or {}
    pol = ctx.pol
    if G30_WKEY_ANCHOR["pi.weight"] not in anc:
        return None
    with torch.no_grad():
        def d2(x, y):
            return float(((x.double() - y.double()) ** 2).sum())
        wk = sum(d2(getattr(pol.pi, n.split(".")[1])[WKEY_ROWS], anc[G30_WKEY_ANCHOR[n]]) for n in ("pi.weight", "pi.bias"))
        pa = sum(d2(getattr(pol.pi, n.split(".")[1])[PI_AIM_ROWS], anc[G30_PI_ANCHOR[n]]) for n in ("pi.weight", "pi.bias"))
        fi = sum(d2(p_, anc[n_]) for n_, p_ in pol.named_parameters() if n_.startswith(G30_FIRE_PULL_PFX) and n_ in anc)
        ch = sum(float((p_.double() ** 2).sum()) for n_, p_ in pol.named_parameters() if n_.startswith(G30_CHOOSER_PFX))
    return dict(weapon_key=wk ** 0.5, turn_pitch=_r(pa ** 0.5, 6), fire_add=_r(fi ** 0.5, 6), chooser=_r(ch ** 0.5, 6))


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
        kept=_kept(c["kept"]), weapon_class={nm: int(x) for nm, x in zip(CLASSES, c.get("wcls", [0, 0, 0]))},
        keep_frames=dict(frames=int(c.get("keep_frames", 0)), replaced=int(c.get("keep_replaced", 0)), not_held=int(c.get("keep_bad", 0))))


def _kept(rows):
    """(3.0g H2) the weapon copies' kept weapon, ended in the rollout: rows (weapon, gift, frames kept (the given frame and the kept frames),
    why released, shots of the given weapon in the copy, left it within 1 s after the release, released before the copy's end) -> by
    "<weapon>.<owned|gift>" and by weapon: n, the kept frames' median and 75th percentile (frames) and median in seconds, the shares released
    by each reason, the mean shots of the given weapon in its copy and the share of copies with one or more"""
    out = {}
    groups = {}
    for (w, gf, n, why, sh, lf, rel) in rows:
        groups.setdefault("{}.{}".format(WEAPON_NAMES[int(w)], ("owned", "gift")[int(gf)]), []).append((n, why, sh))
        groups.setdefault(WEAPON_NAMES[int(w)], []).append((n, why, sh))
    for k, v in sorted(groups.items()):
        x = np.asarray([r[0] for r in v], np.float64)
        sh = np.asarray([r[2] for r in v], np.float64)
        out[k] = dict(n=len(v), median=float(np.median(x)), q75=float(np.percentile(x, 75)), median_s=round(float(np.median(x)) * 0.025, 3),
                      released={r: round(sum(1 for q in v if q[1] == r) / len(v), 4) for r in RELEASE},
                      shots_mean=round(float(sh.mean()), 4), fired_share=round(float((sh > 0).mean()), 4))
    return out or None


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
        if kd == 0 and CR.get("cls") is not None:            # (3.0g H2) by the moment's class: each option's value against the real one's
            by = {}
            cl = CR["cls"][sel]
            for ci, nm in enumerate(CLASSES):
                m = cl == ci
                if not bool(m.any()):
                    continue
                Qc, oc, okc, own = Q[m], op[m], ok[m], CR["owned"][sel][m]
                d = (Qc[:, 1:] - Qc[:, :1])
                e = dict(moments=int(m.sum()), real=round(float(Qc[:, 0].mean()), 5),
                         copies_less_real=(round(float(d[okc[:, 1:]].mean()), 5) if bool(okc[:, 1:].any()) else None))
                for nm_o, sel_o in (("owned", own[:, 1:]), ("gift", ~own[:, 1:])):
                    s_ = okc[:, 1:] & sel_o
                    e[nm_o + "_less_real"] = round(float(d[s_].mean()), 5) if bool(s_.any()) else None
                for w in (2, 1, 0):
                    s_ = okc[:, 1:] & (oc[:, 1:] == w)
                    if bool(s_.any()):
                        e[WEAPON_NAMES[w] + "_less_real"] = round(float(d[s_].mean()), 5)
                by[nm] = e
            out[k]["by_class"] = by
    return out


def trip(ctx, u):
    """(3.0g H3) the readouts of fetching the weapons he lacks (see the module's note, d30g.trip), or None without the game's counters"""
    from teacher.train import ctx30
    agg = u.agg
    if "trip" not in agg:
        return None
    st = np.asarray(agg["trip"], np.float64).reshape(3, -1)
    pmin = max(1e-9, ctx.NP * ctx.T * ctx30.DT_MIN)
    out = dict(pay_min={}, pickups_min={}, worth={}, price={}, by_price={}, pad_belief={})
    for j, w in enumerate(TRIP_W):
        out["pay_min"][w] = dict(toward=_r(st[j, 0] / pmin), back=_r(st[j, 1] / pmin), pickup=_r(st[j, 2] / pmin))
        out["pickups_min"][w] = dict(all=_r(st[j, 3] / pmin, 4), first=_r(st[j, 4] / pmin, 4), second=_r(st[j, 5] / pmin, 4),
                                     third=_r(st[j, 6] / pmin, 4))
        out["worth"][w] = dict(W_lacking=(_r(st[j, 9] / st[j, 8]) if st[j, 8] > 0 else None),
                               W_at_pickup=(_r(st[j, 7] / st[j, 3]) if st[j, 3] > 0 else None))
    tr = getattr(u, "TRIP_R", None)
    if tr is not None:
        for j, w in enumerate(TRIP_W):
            out["worth"][w].update(measure=tr["measure"][j], gift_moments=int(tr["moments"][j]),
                                   gift_mean=(_r(tr["mean"][j]) if tr["mean"][j] is not None else None))
        out["worth"]["fed"] = bool(tr["fed"])
    pb = np.asarray(agg.get("pad_bel", np.zeros((3, 4))), np.float64).reshape(3, 4)
    for j, w in enumerate(TRIP_W):
        out["pad_belief"][w] = (dict(accuracy=_r(pb[j, 1] / pb[j, 0], 4), believed_up=_r(pb[j, 2] / pb[j, 0], 4),
                                     up=_r(pb[j, 3] / pb[j, 0], 4), frames=int(pb[j, 0])) if pb[j, 0] > 0 else None)
    F3 = getattr(u, "F30R", None)
    if F3 is not None and F3.get("pick") is not None:
        from teacher import seat30f
        mine = (u.b_w > 0).cpu()
        rs_ = getattr(ctx, "G30_REAL_S", None)
        real = rs_.cpu()[None, :].expand_as(mine) if rs_ is not None else torch.ones_like(mine)
        tb = ctx.pol.side.cfg["tables"] if hasattr(ctx.pol, "side") else None
        al = mine & real & (u.b_live.cpu() >= 0)
        pr = F3["price"].float()
        pk = F3["pick"].long()
        own = None
        if tb is not None:
            oi, _ = seat30f.owned_ammo_ix(tb)
            own = F3["trow"][:, :, :3, oi].float() > 0.5
        for j, w in enumerate(TRIP_W):
            lk = al & (pr[..., j] != 0.0) if own is None else al & ~own[..., j]
            x = pr[..., j][lk]
            if not len(x):
                out["price"][w] = None
                out["by_price"][w] = None
                continue
            med = float(x.median())
            out["price"][w] = dict(mean=_r(x.mean(), 4), median=_r(med, 4), frames=int(len(x)))
            got = (pk == j) & lk
            hi, lo = lk & (pr[..., j] > med), lk & (pr[..., j] <= med)
            mh, ml = float(hi.sum()) * ctx30.DT_MIN, float(lo.sum()) * ctx30.DT_MIN
            out["by_price"][w] = dict(split=_r(med, 4), high=(_r(float((got & hi).sum()) / mh, 4) if mh > 0 else None),
                                      low=(_r(float((got & lo).sum()) / ml, 4) if ml > 0 else None),
                                      high_n=int((got & hi).sum()), low_n=int((got & lo).sum()))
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
    out["critic"] = getattr(u, "CRITIC_R", None)       # (H1: with its mark: the level, the run-update it was passed at, what valued the cuts)
    cr = out["critic"]
    if cr and cr.get("held_after") and cr["held_after"]["explained"][0] < 0.0:
        alarms.append("critic")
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
        mem = u.G30_MEM
        out["mem"] = {}
        for i_, (k_, cap_) in enumerate((("aim", ctx.a.g30_mem_cap), ("credit", ctx.a.g30_mem_cap_credit))):
            m_ = mem[i_]
            out["mem"][k_] = dict(cap=float(cap_), before=(_r(float(m_[0]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                                  after=(_r(float(m_[1]) / float(m_[2]), 4) if float(m_[2]) > 0 else None),
                                  capped_share=(_r(float(m_[3]) / float(m_[4]), 4) if float(m_[4]) > 0 else None),
                                  minibatches=int(m_[4]))
            if (out["mem"][k_]["capped_share"] or 0.0) > 0.5:
                alarms.append("mem." + k_)
    rp = getattr(u, "G30_REAL_PROBE", None)                  # (H1) the head's gradient from a copy slot's frames; the lever's events there
    if rp is not None:
        lv = (getattr(ctx, "FG_ST", [None])[0] or {})
        out["real_only"] = dict(rp, lever_events_copy_slot=lv.get("events_copy_slot"), lever_rows_real=lv.get("rows_real"),
                                lever_rows=lv.get("rows"))
        if any(isinstance(v, dict) and v.get("copy_slot", 0.0) != 0.0 for v in rp.values()) or (lv.get("events_copy_slot") or 0) > 0:
            alarms.append("real_only")
    out["rows"] = rows_from_start(ctx)
    if out["rows"] is not None and out["rows"]["weapon_key"] != 0.0:
        alarms.append("rows.weapon_key")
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
    for w_ in ("lg", "rg", "rl"):                            # (3.0g H2; the card) the given weapon kept over 1.5 s at the median: he does not fire it
        kw = ((cp or {}).get("kept") or {}).get(w_)
        if kw is not None and kw["median"] > KEPT_ALARM:
            alarms.append("copies.kept." + w_)
    if cp is not None and cp["refused"]["frames"] > 0:       # (G4) a worker's game held state of no kind: no copy landed on those frames
        alarms.append("copies.refused")
    out["trip"] = trip(ctx, u)                               # (3.0g H3) fetching the weapons he lacks
    out["alarms"] = alarms
    out["alarm_count"] = len(alarms)
    for a_ in alarms:
        print("FLAG (3.0g): the alarm {} is on".format(a_), flush=True)
    rec["d30g"] = out
