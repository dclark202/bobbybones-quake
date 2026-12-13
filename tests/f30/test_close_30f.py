"""(3.0f, stage S6; CLAUDE.md rules 7 and 8; BUILD.md ANSWERS 5) drop_old_weapon_rows (teacher/side30f.py, called at the run's end by
teacher/train/close_30f.py) does what its name says: on a 3.0f save whose old weapon scores' share has faded to 0, the save it makes loads
strictly, its 3.0f parts play, the old weapon rows of pi are zero, and its scores (all 145, the memory) equal the faded save's on the same
inputs: the weapon key's the chooser's alone. The old rows are read by nothing (a change of them changes no score), and a save whose share
is not 0 is refused. Feeds the decision: may the run's end save leave the old rows behind (rule 7) without changing how he plays? Seconds.

    python -m tests.f30.test_close_30f [--save data/runs/duel_gru_3_0f_tiny_s6t1/policy.pt]"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default="data/runs/duel_gru_3_0f_tiny_s6t1/policy.pt")
    o = ap.parse_args()
    main_root = C.setup()
    import copy
    import numpy as np
    import torch
    from teacher import policy_check as PC
    from teacher import side30f as SF
    from teacher import torch_policy as TP
    path = o.save if os.path.isabs(o.save) else os.path.join(main_root, *o.save.split("/"))
    ck = torch.load(path, weights_only=False, map_location="cpu")
    try:
        SF.drop_old_weapon_rows(ck if float(ck["model"]["side.wfade"]) != 0.0 else dict(ck, model=dict(ck["model"], **{"side.wfade": torch.ones(())})))
        refused = False
    except ValueError:
        refused = True
    C.check(refused, "a save whose old weapon scores still play (wfade not 0) is refused")
    faded = copy.deepcopy(ck)
    faded["model"]["side.wfade"] = torch.zeros(())
    new = SF.drop_old_weapon_rows(faded)
    a_net, _, _ = PC.load(faded)
    b_net, _, _ = PC.load(new)
    rows = new["model"]["pi.weight"][SF.HAND_O:SF.HAND_O + SF.HAND_D]
    C.check(b_net.plays_f30() and float(rows.abs().max()) == 0.0 and float(new["model"]["pi.bias"][SF.HAND_O:SF.HAND_O + SF.HAND_D].abs().max()) == 0.0
            and new["side"]["old_weapon_rows"] is False and faded["side"].get("old_weapon_rows", True),
            "the save made loads strictly, its 3.0f parts play, pi's old weapon rows {}:{} zero, the side config says they are dropped".format(
                SF.HAND_O, SF.HAND_O + SF.HAND_D))
    g = torch.Generator().manual_seed(7)
    n = 64
    x = torch.randn(n, int(ck["obs_dim"]), generator=g).half().float()
    h = torch.randn(n, TP.H, generator=g) * 0.3
    bt = torch.randn(n, int(ck["btoken"]["dim"]), generator=g)
    tb = ck["side"]["tables"]
    trow = (torch.rand(n, 9, 2 * len(tb["row"]), generator=g) > 0.5).float()
    terow = (torch.rand(n, 9, 2 * len(tb["erow"]), generator=g) > 0.5).float()
    tsit = torch.rand(n, 2 * len(tb["sit"]), generator=g).half().float()
    side = (trow, terow, tsit) + ((torch.rand(n, 2 * len(tb["town"]), generator=g).half().float(),) if tb.get("town") else ())
    xl = torch.zeros(n, a_net.legs[0].in_features) if getattr(a_net, "legs", None) is not None else None

    def step(net):
        net.eval()
        with torch.no_grad():
            lg, _, hh = net.step(x, h, xl=xl, bt=bt, value=False, side=side, absent=torch.zeros(n, TP.N_TARGET, dtype=torch.bool))
        return lg.numpy(), hh.numpy()
    la, ha = step(a_net)
    lb, hb = step(b_net)
    C.check(np.array_equal(la, lb) and np.array_equal(ha, hb), "on {} rows: every score of the 145 and the memory equal (values) to the faded "
            "save's: the weapon key's are the chooser's alone (largest difference {:.3g})".format(n, float(np.abs(la - lb).max())))
    with torch.no_grad():
        b_net.pi.weight[SF.HAND_O:SF.HAND_O + SF.HAND_D].add_(1.0)
        b_net.pi.bias[SF.HAND_O:SF.HAND_O + SF.HAND_D].add_(1.0)
    lc, _ = step(b_net)
    C.check(np.array_equal(lb, lc), "the dropped rows are read by nothing: changed by 1, no score moves")
    C.finish()


if __name__ == "__main__":
    main()
