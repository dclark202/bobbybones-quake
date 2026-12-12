"""(3.0e, card 17; CLAUDE.md rule 8) The one-time lift of the railgun target in his start save (teacher/train/make_start_30e.py rg_lift):
after it, the railgun target's mean score before the pull equals the rocket launcher target's on the measured readings, and nothing else
of his save differs from the conversion; the control and the league files are not lifted. Feeds the decision: may 3.0e start from the
lifted save?

    python -m tests.e30.test_rg_lift

1. the start folder's record (start_record.json): the lift, the measurement it came from, the railgun's and the rocket launcher's mean
   scores before the pull; the railgun's mean plus the lift equals the rocket launcher's (to 1e-9), the lift's standard error beside it;
2. his policy.pt against 3.0d's end converted the same way without the lift (inputs_30e.start_from_30d, his block, card 18's part made
   version 2 by inputs_30e.part_v2_from_v1): every weight and
   every entry equal but pi.bias's row of the target "RG", raised by exactly the lift (to float32);
3. one step of both on 64 rows of a real game (list 30e, his norm): his target scores before the pull differ only in the railgun's
   column, by the lift; every other score, the value and the memory equal to the bit;
4. the control and a league file hold 3.0d's own pi.bias (not lifted)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

DST = os.path.join("data", "runs", "start_30e_from_30d")
END = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")


def main():
    main_root = C.setup()
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    import duel_env_ffa as E
    from teacher import torch_policy as TP
    from teacher.train import inputs_30e as I30E
    from teacher.train import make_start_30e as MS
    rec = json.load(open(os.path.join(main_root, DST, "start_record.json"), encoding="utf-8"))
    lift = rec["rg_lift"]
    C.check(abs(lift["rg_score_before_pull"] + lift["lift"] - lift["rl_score_before_pull"]) < 1e-3 and lift["readings"] > 1000,
            "the record: the railgun target's mean before the pull {:.4f} + the lift {:.4f} (standard error {:.4f}) = the rocket launcher's "
            "{:.4f}, on {} readings".format(lift["rg_score_before_pull"], lift["lift"], lift["standard_error"], lift["rl_score_before_pull"],
                                            lift["readings"]))
    pol = torch.load(os.path.join(main_root, DST, "policy.pt"), weights_only=False, map_location="cpu")
    end = torch.load(os.path.join(main_root, END), weights_only=False, map_location="cpu")
    ref = I30E.start_from_30d(end, I30E.measured_from_declarations())
    ref["player"] = MS.his_block(end, settings.game())
    ref.pop("run_updates", None)
    import weapon_rows as WR
    I30E.part_v2_from_v1(ref, WR.COLUMNS, WR.AFTER_COLUMNS)  # (card 18: his part made version 2, its new weights at zero, as the start's)
    row = TP.HD_I0 + E.INTENTS.index("RG")
    diff = [k for k in ref["model"] if not torch.equal(ref["model"][k], pol["model"][k])]
    d_b = (pol["model"]["pi.bias"] - ref["model"]["pi.bias"]).double()
    others = torch.cat([d_b[:row], d_b[row + 1:]])
    keys_same = all(k in pol for k in ref) and all(TP._eq(ref[k], pol[k]) for k in ref if k not in ("model", "obs_mean", "obs_var"))
    C.check(diff == ["pi.bias"] and float(others.abs().max()) == 0.0 and abs(float(d_b[row]) - lift["lift"]) < 1e-5 and keys_same
            and np.array_equal(ref["obs_mean"], pol["obs_mean"]),
            "his save against the conversion without the lift: only pi.bias's row {} (the target 'RG') differs, by {:.6f} (the lift {:.6f})".format(
                row, float(d_b[row]), lift["lift"]))
    env = E.new_game("bloodrun", 32, 9)
    g = env.observe()
    for k in range(30):
        g, *_ = env.step(np.stack([np.random.default_rng(k).integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    x = torch.from_numpy(np.clip((I30E.flatten(g) - pol["obs_mean"]) / np.sqrt(pol["obs_var"] + 1e-8), -10, 10).astype(np.float16).astype(np.float32))
    outs = []
    for ck in (ref, pol):
        net, _, _ = TP.load(ck)
        net.eval()
        with torch.no_grad():
            outs.append(net.step(x, torch.zeros(len(x), TP.H), absent=torch.from_numpy(np.asarray(env.tabsent, bool))))   # (change 19: the
            #                                                                         game's own targets that lead nowhere, read where the block masks)
    (l0, v0, h0), (l1, v1, h1) = outs
    dl = (l1 - l0).double()
    rest = torch.cat([dl[:, :row], dl[:, row + 1:]], 1)
    C.check(float(rest.abs().max()) == 0.0 and torch.equal(v0, v1) and torch.equal(h0, h1)
            and float((dl[:, row] - lift["lift"]).abs().max()) < 1e-4,
            "one step on {} real rows: the railgun target's score up by the lift ({:.6f} to {:.6f}), every other score, the value and the memory "
            "equal to the bit".format(len(x), float(dl[:, row].min()), float(dl[:, row].max())))
    ctl = torch.load(os.path.join(main_root, DST, "control_30d_end.pt"), weights_only=False, map_location="cpu")
    snap = sorted(f for f in os.listdir(os.path.join(main_root, DST, "snapshots")) if f.startswith("snap_"))[-1]
    sn = torch.load(os.path.join(main_root, DST, "snapshots", snap), weights_only=False, map_location="cpu")
    sn0 = torch.load(os.path.join(main_root, "data", "runs", "duel_gru_3_0d", "snapshots", snap), weights_only=False, map_location="cpu")
    C.check(torch.equal(ctl["model"]["pi.bias"], end["model"]["pi.bias"]) and torch.equal(sn["model"]["pi.bias"], sn0["model"]["pi.bias"]),
            "the control and the league ({}) keep 3.0d's own pi.bias: not lifted".format(snap))
    C.finish()


if __name__ == "__main__":
    main()
