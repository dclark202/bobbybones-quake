"""(3.0g G4, item B; feeds: whether the learner-against-played log-chance difference G3 read on the card (0.968 in update 1) is a bug
that must be fixed before the start) The trainer run in this process with ppo_prep30._logp_err wrapped: on every call it also writes where
the difference sits: the share of checked frames above 0.01 and 0.1; the worst frames (up to 12) with their seat, frame, each output's own
difference, the frame's copy marks (a copy slot's frame, a copy's first frame, the given frame), the seat's done flag, and both
log-chances; and each output's largest difference over all checked frames. Written to <run folder>/logp_probe.jsonl (one line a call).

    CUDA_VISIBLE_DEVICES=... python -m tests.g30.probe_logp_err <run file>

The run folder is made beforehand by teacher/train/start30.py as for any run. Reads and changes nothing of the trainer's numbers."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))


def install(out_path):
    import torch
    from teacher import torch_policy as TP
    from teacher.train import ppo_prep30 as P
    orig = P._logp_err
    calls = [0]

    def wrapped(ctx, u, lgp_, ch_d_, wpm_):
        res = orig(ctx, u, lgp_, ch_d_, wpm_)
        calls[0] += 1
        try:
            with torch.no_grad():
                hm_ = P.f30_masks(u, ch_d_, P.head_masks(ctx, u.b_dec[:, ch_d_], u.b_live[:, ch_d_], u.b_lo[:, ch_d_], u.b_act[:, ch_d_]))
                per = []
                for j, dd in enumerate(TP.dists(lgp_)):
                    per.append(dd.log_prob(u.b_act[:, ch_d_, j]) * (1.0 if hm_[j] is None else hm_[j]))
                from teacher.train import ctx30
                lgl_ = TP.legs_fwd(ctx.pol, ctx30.legs_x_of(ctx, u.b_lx, ch_d_))
                per.append(TP.legs_lp(lgl_, u.b_lr[:, ch_d_], u.b_dec[:, ch_d_], u.b_lo[:, ch_d_])[0])
                lp_ = sum(per)
                e_ = (lp_.float() - u.b_logp[:, ch_d_].float()).abs() * wpm_
                m_ = wpm_ > 0
                ev = e_[m_]
                R = u.R
                gst = R.get("b_gst")
                gmark = R.get("b_gmark")
                glp = R.get("b_glp")
                ch_h = ch_d_.cpu()
                rec = dict(call=calls[0], update=int(u.update), frames=int(m_.sum()), max=float(ev.max()) if len(ev) else None,
                           over_001=int((ev > 0.01).sum()), over_01=int((ev > 0.1).sum()), over_0001=int((ev > 0.001).sum()))
                outs = {}
                for j, pj in enumerate(per):
                    # each output's own log-chance is not stored; the joint is. Each output's spread across frames is shown at the worst ones
                    outs[j] = None
                flat = torch.argsort(e_.reshape(-1), descending=True)[:12]
                worst = []
                for f in flat.tolist():
                    t, s = f // e_.shape[1], f % e_.shape[1]
                    if float(e_[t, s]) <= 0:
                        break
                    i = int(ch_h[s])
                    w = dict(t=int(t), seat_col=int(s), seat=i, err=round(float(e_[t, s]), 6), lp_played=round(float(u.b_logp[t, i]), 5),
                             lp_learner=round(float(lp_[t, s]), 5),
                             outs=[round(float(p[t, s]), 5) for p in per],
                             act=[int(x) for x in u.b_act[t, i].tolist()],
                             done=float(u.b_done[t, i]), done_prev=(float(u.b_done[t - 1, i]) if t > 0 else None))
                    if gst is not None:
                        w["copy_slot_frame"] = int(gst[t, i])
                    if gmark is not None:
                        w["gmark"] = int(gmark[t, i])
                        w["gmark_prev"] = int(gmark[t - 1, i]) if t > 0 else None
                    if glp is not None:
                        w["glp"] = round(float(glp[t, i]), 5)
                    worst.append(w)
                rec["worst"] = worst
                if gst is not None:
                    cm = (gst[:, ch_h] == 1).to(e_.device) & m_
                    rm = (~(gst[:, ch_h] == 1)).to(e_.device) & m_
                    for nm, mm in (("copy", cm), ("real", rm)):
                        x = e_[mm]
                        rec[nm] = dict(frames=int(mm.sum()), max=(float(x.max()) if len(x) else None), over_001=int((x > 0.01).sum()),
                                       over_01=int((x > 0.1).sum()), over_0001=int((x > 0.001).sum()))
                # the worst frame's seat: the difference along its frames (memory drift?)
                if worst:
                    s = worst[0]["seat_col"]
                    rec["worst_seat_trace"] = [round(float(x), 6) for x in e_[:, s].tolist()]
                    i = worst[0]["seat"]
                    t0 = worst[0]["t"]
                    RS = getattr(u, "G30_RS", None)
                    if RS is not None:
                        sel = (RS["seat"] == i)
                        rec["worst_seat_restarts"] = [int(x) for x in RS["t"][sel].tolist()]
                    lo, hi = max(0, t0 - 40), min(e_.shape[0], t0 + 12)
                    ti = per[ctx.I_HEAD][:, s]
                    rec["worst_window"] = [dict(t=t, err=round(float(e_[t, s]), 5), gmark=(int(gmark[t, i]) if gmark is not None else None),
                                                gst=(int(gst[t, i]) if gst is not None else None), done=float(u.b_done[t, i]),
                                                head_lp=round(float(ti[t]), 4), head_lpi=round(float(R["b_lpi"][t, i]), 4),
                                                head_act=int(u.b_act[t, i, ctx.I_HEAD]))
                                           for t in range(lo, hi)]
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as ex:  # noqa: BLE001
            with open(out_path, "a") as fh:
                fh.write(json.dumps(dict(call=calls[0], error=repr(ex)[:500])) + "\n")
        return res
    P._logp_err = wrapped


def main(run_file):
    import tomllib
    R = tomllib.load(open(run_file, "rb"))
    out = os.path.join(ROOT, "data", "runs", R["run"]["name"], "logp_probe.jsonl")
    install(out)
    from teacher.train.train_loop30 import train
    train(run_file, None)


if __name__ == "__main__":
    main(sys.argv[1])
