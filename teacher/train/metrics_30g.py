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
                           mean_err, frames) on his copy frames and on the frames he learns from"""
import torch

PATHS = tuple("d30g.side_clip." + k for k in ("norm", "bound_share", "limit")) + tuple(
    "d30g.aim_pull." + k for k in ("dist", "start", "rel", "alarm")) + tuple(
    "d30g.copies." + k for k in ("sampled", "credited", "cancelled", "spares", "copy_frames", "frame_share", "planned_share", "idle_share",
                                 "weapon_by_owned", "weapon_by_loaded", "given", "gifts", "ended", "early_share", "death_share",
                                 "weapon_left_1s", "his_copy_frames", "free_wait", "secs", "lp_copy", "lp_learnt"))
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
        free_wait=dict(zip(("no_moment", "weapon_under_3_free", "over_share"), (int(x) for x in c["wait"]))),
        secs={k: round(float(v), 2) for k, v in c["secs"].items()},
        lp_copy=lx, lp_learnt=lg)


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
    rec["d30g"] = out
