"""(3.0g, stage G0; docs/runs/3.0g/CARD.md section 4 and "What the monitoring session reads") The update's record of 3.0g's own bounds,
rec["d30g"], under stable names (PATHS). Readouts only: nothing here is paid or taught. Stages G2 and G3 add the copies' and the credit
term's readouts here.

  d30g.side_clip.{norm,bound_share,limit}      the side part's own gradient clip (ppo_epoch30._clip_and_step, g30_side_clip): its gradient
                                               norm before the clip, the mean over the update's minibatches, and the share of minibatches
                                               the clip bound
  d30g.aim_pull.{dist,start,rel,alarm}         the aim's shared layers (setup_net30.G30_AIM_PULL_PFX) after the update: their distance from
                                               where they started (the root of the summed squares of every weight's move), the size they
                                               started at (the same over the start's weights), the one over the other, and the alarm when
                                               that is over AIM_PULL_ALARM (also printed as a FLAG line)"""
import torch

PATHS = tuple("d30g.side_clip." + k for k in ("norm", "bound_share", "limit")) + tuple(
    "d30g.aim_pull." + k for k in ("dist", "start", "rel", "alarm"))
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
    rec["d30g"] = out
