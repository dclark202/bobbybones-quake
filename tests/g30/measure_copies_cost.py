"""(3.0g G2) The copies' cost at the full size's shape: one worker with the full size's match count (settings/train30.toml matches, 168),
the trainer's own rollout (tests/g30/copies_drive.py), copies on (the settings' shares) against off (g30_copy_share 0), each its own
process. Per rollout: its wall time, the rollout's own parts (rollout30 RP: the networks, sending, waiting for the worker, gathering), the
worker's own step time a frame, and the frames the learner can use by kind (real frames of his seats; copy frames by kind, which the
learner takes from stage G3). Feeds: what the copies cost a full-size update, before the start.

    python -m tests.g30.measure_copies_cost <run file> [--rollouts 3] [--card] [--out <json>]"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def _run(run, rollouts, on, card, out):
    from tests.g30 import copies_drive as D
    ctx = D.make(run, card=card, over=None if on else {"g30_copy_share": 0.0})
    rows = []
    t_ = [time.time()]

    def each(k, R):
        now = time.time()
        RP = R["RP"]
        T = ctx.T
        row = dict(rollout=k, wall_s=round(now - t_[0], 2), frames=T, ms_a_frame=round(1000.0 * (now - t_[0]) / T, 2),
                   parts_s={kk: RP[kk] for kk in ("net", "legs_net", "send", "wait", "gather")},
                   worker_step_s=RP.get("worker_step"), learn_frames=int((R["b_w"] > 0).sum()))
        if R.get("g30") is not None:
            c = R["g30"]["counts"]
            row.update(copies_secs=c["secs"], copy_frames=c["copy_frames"], his_by_kind=c["his_frames"], idle_share=round(c["idle_frames"] / max(1, c["slot_frames"]), 4),
                       credited=R["g30"]["credited"], sampled=c["sampled"],
                       his_copy_frames=int(((R["b_gst"] == 1).numpy() & (ctx.learn > 0).cpu().numpy()[None, :]).sum()))
        rows.append(row)
        print(json.dumps(row), flush=True)
        t_[0] = time.time()
    try:
        D.rollouts(ctx, rollouts, each)
    finally:
        D.close(ctx)
    json.dump(dict(on=on, rows=rows, N=ctx.N, matches=ctx.w_match, card=card), open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rollouts", type=int, default=3)
    ap.add_argument("--card", action="store_true")
    ap.add_argument("--part", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from tests.d30 import common as C
    C.setup()
    if a.card:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if a.part:
        _run(a.run, a.rollouts, a.part == "on", a.card, a.out)
        return
    folder = os.path.dirname(os.path.abspath(a.out)) if a.out else os.path.join(ROOT, "data", "runs", "duel_gru_3_0g_tiny_g2_cfg")
    res = {}
    for part in ("off", "on"):
        o = os.path.join(folder, "cost_{}.json".format(part))
        cmd = [sys.executable, "-m", "tests.g30.measure_copies_cost", a.run, "--rollouts", str(a.rollouts), "--part", part, "--out", o]
        if a.card:
            cmd.append("--card")
        subprocess.run(cmd, cwd=ROOT, check=True, creationflags=C.child_flags())
        res[part] = json.load(open(o))
    summ = {}
    for part, r in res.items():
        rr = r["rows"][1:] or r["rows"]                      # (the first rollout left out: the set-up's warm frames)
        summ[part] = dict(ms_a_frame=round(sum(x["ms_a_frame"] for x in rr) / len(rr), 2),
                          worker_step_ms_a_frame=round(1000.0 * sum(x["worker_step_s"][0] for x in rr) / sum(x["frames"] for x in rr), 2),
                          learn_frames=round(sum(x["learn_frames"] for x in rr) / len(rr)))
        if part == "on":
            summ[part].update(copy_frames=[round(sum(x["copy_frames"][i] for x in rr) / len(rr)) for i in range(3)],
                              his_by_kind=[round(sum(x["his_by_kind"][i] for x in rr) / len(rr)) for i in range(3)],
                              his_copy_frames=round(sum(x["his_copy_frames"] for x in rr) / len(rr)),
                              idle_share=round(sum(x["idle_share"] for x in rr) / len(rr), 4))
    print(json.dumps(summ, indent=1))
    if a.out:
        json.dump(dict(parts=res, summary=summ), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
