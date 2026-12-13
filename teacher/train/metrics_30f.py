"""(3.0f, stage S5; docs/runs/3.0f/CARD.md "What it should show", 2i; BUILD.md S5 "Readouts from update 1"; 3.0g G0: the readouts of the
deleted labels gone with them) The update's record of a 3.0f-shaped network, rec["d30f"], under stable names (the paths a run's tools.toml
reads: PATHS). Readouts only: nothing here is paid or taught.

  d30f.wfade                                   the old weapon scores' share the rollout played (ANSWERS 5)
  d30f.push.aim.{signal,levelled,usual,ratio,scale,capped_share,unscaled_share,frames,gated_share,alarm}   the aim signal's level and
                                               bounding rule (cf_loss30f.Pushes; owner 12-13: levelled = after the automatic scale, ratio =
                                               levelled / usual, scale its mean, unscaled_share the minibatches with too few frames); its
                                               gradient norm on turn and pitch before the cap, the usual pay's on the same, the share of
                                               minibatches scaled down, its frames a minibatch, the share of them its gate closed, the alarm
  d30f.alarms                                  the signals whose alarm is on (also printed as FLAG lines)
  d30f.alarm_count                             (S6) how many: a number the run tools' alarms compare
  d30f.aim_grad.{c2c,ppo,size}                 (G-11 1) the pushes on turn and pitch: the aim label's, the usual pay's, the size cost's
  d30f.speed_out_of_view                       (G-11 2) his speed with the enemy out of view (the game's own "aware" counters), alarm under 295
  d30f.hit_rate.{rl,pg}                        (G-11 3) the rocket's and plasma's hit rates (the weapon readouts)
  d30f.aim_err_before_ready.rg                 (G-11 3) the rail's settled aim error (degrees, the cell he played) on the frame before it is ready
  d30f.en_share_contact                        (G-11 4) "the enemy" as his target in contact (d30's), alarm under 0.10
  d30f.every_frame.hit_bce                     (G-11 5) the every-frame part's hit answer against the aim label's played cell
  d30f.shots_on_crossing.{rg,rl,sg}, d30f.trigger_off_the_point.{rg,rl,sg}   (G-11 5) from the weapon readouts
  d30f.labels.aim_rows                         the aim label's judged rows this rollout (a count)
  d30f.price.{rl,rg,lg}                        the price input's mean on his alive frames
  d30f.brain.{ahead30f,tracker30f}             the brain's new readouts' lessons (S4b): the readout ahead's half-second place and next
                                               appearance (loss, frames), the tracker's new readouts (each: frames, mean label, mean readout)
  d30f.memory.{usual,signals,ratio}.{gru,enc,attn}, d30f.memory.alarm   (owner 12-13) on one minibatch an update, the gradient norm on
                                               his memory's GRU, encoder and attention from the usual pay's PPO term and from the aim signal
                                               ("signals"), their ratio; the alarm when a ratio is over f30_cap (3)
  d30f.clip.{norm,bound_share}                 the main parameters' gradient norm before the trainer's clip (0.5), its mean over the
                                               minibatches, and the share of minibatches the clip bound
  d30f.secs.{tables,seat,labels,signals}       the seconds a update spent on each 3.0f part (the rollout's tables and seat runner, the
                                               labels' fetch, the learner's signal term)
  d30f.weapons                                 3.0e's weapon readouts (d30e), kept here as they are"""
import numpy as np
import torch

PATHS = ("d30f.wfade", "d30f.alarms", "d30f.alarm_count", "d30f.speed_out_of_view", "d30f.en_share_contact", "d30f.aim_err_before_ready.rg") + tuple(
    "d30f.push.aim.{}".format(k)
    for k in ("signal", "levelled", "usual", "ratio", "scale", "capped_share", "unscaled_share", "frames", "gated_share", "alarm")) + tuple(
    "d30f.aim_grad." + k for k in ("c2c", "ppo", "size")) + ("d30f.hit_rate.rl", "d30f.hit_rate.pg", "d30f.every_frame.hit_bce") + tuple(
    "d30f.{}.{}".format(g, w) for g in ("shots_on_crossing", "trigger_off_the_point") for w in ("rg", "rl", "sg")) + (
    "d30f.labels.aim_rows",) + tuple(
    "d30f.price." + k for k in ("rl", "rg", "lg")) + tuple(
    "d30f.secs." + k for k in ("tables", "seat", "labels", "signals")) + tuple(
    "d30f.memory.{}.{}".format(g, k) for g in ("usual", "signals", "ratio") for k in ("gru", "enc", "attn")) + (
    "d30f.memory.alarm", "d30f.clip.norm", "d30f.clip.bound_share") + ("d30f.brain.ahead30f", "d30f.brain.tracker30f")
RG = 1
SPEED_ALARM = 295.0                                          # (card G-11 2) his speed out of view: alarm under this
EN_ALARM = 0.10                                              # (card G-11 4) "the enemy" as his target in contact: alarm under this


def _r(x, d=4):
    return None if x is None else round(float(x), d)


def _aim_before_ready(u, F3, L):
    """the rail's settled error (the cell he played: the turn row's and the pitch row's errors as one length) on the judged frame before
    it is ready"""
    R_ = L.get("cfa_rows")
    if R_ is None:
        return None
    rd = F3["ready"].cpu()
    T = rd.shape[0]
    t_, s_ = R_["t"], R_["seat"]
    w_ = R_["weapon"].long()
    nxt = (t_ + 1).clamp(max=T - 1)
    k = (w_ == RG) & (t_ + 1 < T) & ~rd[t_, s_] & rd[nxt, s_] & (u.b_w.cpu()[t_, s_] > 0)
    if not bool(k.any()):
        return None
    A = u.b_act.cpu()
    at, ap = A[t_[k], s_[k], 3].long(), A[t_[k], s_[k], 4].long()
    et = R_["err_turn"][k].float().gather(1, at[:, None]).squeeze(1)
    ep = R_["err_pitch"][k].float().gather(1, ap[:, None]).squeeze(1)
    return _r(torch.hypot(et, ep).mean(), 3)


def record(ctx, u, rec):
    """rec["d30f"] for a 3.0f network's update (nothing for another)"""
    F3 = u.F30R
    if F3 is None or getattr(u, "F30_PUSH", None) is None:
        return
    a = ctx.a
    L = F3["lab"]
    out = dict(wfade=_r(F3["wfade"], 5))
    push, aim = u.F30_PUSH.record(float(a.f30_alarm_capped), float(a.f30_alarm_low))
    out["push"], out["aim_grad"] = push, aim
    out["alarms"] = [k for k, v in push.items() if v["alarm"]]
    out["alarm_count"] = len(out["alarms"])
    for k in out["alarms"]:
        print("FLAG (3.0f, the bounding rule): the {} signal's alarm: scaled down by the cap in {} of the minibatches, its push after the "
              "level {} (scale {}) against the usual pay's {}".format(k, push[k]["capped_share"], push[k]["levelled"], push[k]["scale"],
                                                                  push[k]["usual"]), flush=True)
    agg = u.agg
    if "aw_speed" in agg:
        V = np.atleast_1d(agg["aw_speed"]).astype(np.float64)
        n_ = V[2] + V[4]
        out["speed_out_of_view"] = _r((V[3] + V[5]) / n_, 1) if n_ > 0 else None
        if out["speed_out_of_view"] is not None and out["speed_out_of_view"] < SPEED_ALARM:
            print("FLAG (3.0f, G-11 2): his speed with the enemy out of view {} is under {}".format(out["speed_out_of_view"], SPEED_ALARM), flush=True)
    wr = rec.get("d30e") or {}
    hr = wr.get("hit_rate") or {}
    out["hit_rate"] = dict(rl=hr.get("rl"), pg=hr.get("pg"))
    out["shots_on_crossing"] = {w: (wr.get("shots_on_crossing") or {}).get(w) for w in ("rg", "rl", "sg")}
    out["trigger_off_the_point"] = {w: (wr.get("trigger_off_the_point") or {}).get(w) for w in ("rg", "rl", "sg")}
    out["weapons"] = wr
    out["aim_err_before_ready"] = dict(rg=_aim_before_ready(u, F3, L))
    ec = ((rec.get("d30") or {}).get("en_share_contact"))
    out["en_share_contact"] = ec
    if ec is not None and ec < EN_ALARM:
        print("FLAG (3.0f, G-11 4): the enemy as his target in contact {} is under {}".format(ec, EN_ALARM), flush=True)
    E = u.F30_EFP
    out["every_frame"] = dict(hit_bce=_r(E["hit_bce"] / max(E["hit_n"], 1.0)))
    mine = (u.b_w > 0).cpu()
    out["labels"] = dict(aim_rows=int(len(L["cfa_rows"]["t"])) if L.get("cfa_rows") is not None else 0)
    pr = F3["price"].float()
    al = mine & (u.b_live.cpu() >= 0)
    out["price"] = dict(rl=_r(pr[..., 0][al].mean(), 3), rg=_r(pr[..., 1][al].mean(), 3), lg=_r(pr[..., 2][al].mean(), 3))
    ah = getattr(u, "ah30_acc", None)                         # (the brain's new readouts' lessons: S4b's, wired here)
    out["brain"] = dict(
        ahead30f=(dict(fut05=_r(float(ah[0]) / max(float(ah[2]), 1.0)), next=_r(float(ah[1]) / max(float(ah[3]), 1.0)),
                       frames=[int(ah[2]), int(ah[3])]) if ah is not None else None),
        tracker30f=(ctx.O22_ST[0] or {}).get("tracker30f") if getattr(ctx, "O22_ST", None) else None)
    mem = getattr(u, "F30_MEM", None)                        # (owner 12-13: the signals reach his memory) one minibatch's memory gradients
    if mem is not None:
        cap_ = float(a.f30_cap)
        mem = dict(mem, alarm=bool(any((v_ or 0.0) > cap_ for v_ in mem["ratio"].values())))
        if mem["alarm"]:
            print("FLAG (3.0f, the memory): the signals' gradient on his memory is over {} x the usual pay's: {}".format(cap_, mem["ratio"]),
                  flush=True)
    out["memory"] = mem
    cl = getattr(u, "F30_CLIP", None)
    out["clip"] = (dict(norm=_r(cl[0] / cl[2], 5), bound_share=_r(cl[1] / cl[2]), limit=0.5) if cl and cl[2] > 0 else None)
    sc = dict(F3.get("secs") or {})
    out["secs"] = dict(tables=_r(sc.get("tables"), 2), seat=_r(sc.get("seat"), 2), labels=_r(sc.get("labels"), 2),
                       signals=_r(getattr(u, "F30_SECS", None), 2))
    rec["d30f"] = out
