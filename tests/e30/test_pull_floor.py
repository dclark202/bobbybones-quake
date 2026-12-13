"""(3.0e, card 15; CLAUDE.md rules 8 and 10) The pull's floor is each save's own, in every seat: the trainer's league seats, the checks and
the server. Feeds the decision: may 3.0e train and be checked with his floor at 0.1 while the control and the league keep their 0.01?

    python -m tests.e30.test_pull_floor

1. a check process loads him at floor 0.1 (the start's control with its floor set to 0.1, a stand-in for his first save) and the control
   at 0.01 (teacher/policy_check.set_layouts no longer refuses a second save whose layouts differ only by the floor), and each side's
   player reads its own (checks/torch_seats.py TorchSide.pull_floor); on the same plan odds each side's pull is pull_vec at its own floor;
2. pull_vec: a number as before, bit for bit; a floor a seat [B, 1] gives each row the number's own result at that row's floor, bit for
   bit (so the rollout's one floor for every seat, as before, is unchanged, and a league seat's own floor plays as its own number);
3. the trainer: the rollout's floor a seat (rollout_step30: his, the trainer's pull_floor; the league seats', the league file's own,
   kept by setup_league30 / pre_rollout30), and the run's pull_floor 0.1 (docs/runs/3.0e/run.toml [settings]; settings/train30.toml
   keeps 0.01, every run's default)."""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

CONTROL = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")


def main():
    main_root = C.setup()
    import copy
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "game"))
    from checks.torch_seats import TorchSide
    from teacher import head2 as head2_
    ck = torch.load(os.path.join(main_root, CONTROL), weights_only=False, map_location="cpu")
    his = copy.deepcopy(ck)
    his["head2"]["slowplan"]["floor"] = 0.1
    p = os.path.join(tempfile.mkdtemp(prefix="floor30e_"), "his.pt")
    torch.save(his, p)
    try:
        a = TorchSide(p, 1)
        b = TorchSide(os.path.join(main_root, CONTROL), 2)
        ok = True
    except ValueError as e:
        ok, a, b = False, None, None
        print(e)
    C.check(ok, "one check process loads him (floor 0.1) and the control (floor 0.01): the layouts compared without the floor")
    if ok:
        C.check(a.pull_floor == 0.1 and b.pull_floor == 0.01, "each side's player reads its own floor: him {}, the control {}".format(
            a.pull_floor, b.pull_floor))
        odds = torch.rand(64, 17) ** 4
        odds = odds / odds.sum(1, keepdim=True)
        pa = head2_.pull_vec(odds, a.pull_g, a.pull_floor)
        pb = head2_.pull_vec(odds, b.pull_g, b.pull_floor)
        low = odds < 0.01
        C.check(bool(low.any()) and not torch.equal(pa[low], pb[low]) and float(pa.min()) >= a.pull_g * np.log(0.1) - 1e-2
                and float(pb.min()) >= b.pull_g * np.log(0.01) - 1e-2,
                "on the same plan odds each side's pull stops at its own floor: him at {:.2f}, the control at {:.2f} (the least: {:.2f}, {:.2f})".format(
                    a.pull_g * np.log(0.1), b.pull_g * np.log(0.01), float(pa.min()), float(pb.min())))
    odds = torch.rand(256, 17) ** 6
    g = torch.rand(256, 1) * 2.0
    s1 = head2_.pull_vec(odds, g, 0.01)
    s2 = head2_.pull_vec(odds, g, torch.full((256, 1), 0.01))
    mix = torch.where(torch.arange(256)[:, None] % 2 == 0, torch.tensor(0.01), torch.tensor(0.1))
    s3 = head2_.pull_vec(odds, g, mix)
    s4 = head2_.pull_vec(odds, g, 0.1)
    C.check(torch.equal(s1, s2) and torch.equal(s3[0::2], s1[0::2]) and torch.equal(s3[1::2], s4[1::2]),
            "pull_vec: a floor a seat gives each row the number's own result at its floor, bit for bit (one floor for all: the number's)")
    src = open(os.path.join(ROOT, "teacher", "train", "rollout_step30.py"), encoding="utf-8").read()
    src_l = open(os.path.join(ROOT, "teacher", "train", "setup_league30.py"), encoding="utf-8").read()
    src_p = open(os.path.join(ROOT, "teacher", "train", "pre_rollout30.py"), encoding="utf-8").read()
    C.check("rs.PFLS_ = (rs.PFL_ if rs.PFLO_ == rs.PFL_" in src and "fl_ = rs.PFLS_" in src and "rs.PGS_, fl_)" in src and "ctx.SNAP_FLOOR[k_] = TP.pull_floor(ck_)" in src_l
            and "ctx.OPP_FLOOR[0] = float(ctx.SNAP_FLOOR.get(k_" in src_p,
            "the rollout's floor a seat: his the trainer's, a league seat's its league file's own (setup_league30, pre_rollout30)")
    from teacher.train import settings30
    import tomllib
    with open(os.path.join(ROOT, "docs", "runs", "3.0e", "run.toml"), "rb") as fh:   # (read as written: 3.0e's run file names trainer
        R = tomllib.load(fh)                                                       # settings deleted in 3.0f S0, so the trainer no longer loads it)
    C.check(R["settings"].get("pull_floor") == 0.1 and settings30.load().pull_floor == 0.01,
            "the run's pull_floor 0.1 in its own [settings]; settings/train30.toml's default 0.01")
    C.finish()


if __name__ == "__main__":
    main()
