"""(3.0f, stage S5) A save the trainer wrote after its updates reloads and plays: every weight it holds fits its network to the letter
(policy_check.load, strict), its 3.0f parts play (f30_on, the version-3 block on), what the learner moved is in it (the side part's every-frame
part and the chooser's last layers away from zero), and the anchors of the pulls toward where parts started are saved with it. Feeds the
decision: does a run's save of 3.0f carry everything its learner needs to go on? (Its replay is the trainer resumed on it for a further
update: the played-against-learner check of that update. The checks' player cannot play it yet: checks/torch_seats.py gives the brain no
shot count (stage S6).)

    python -m tests.f30.test_reload_30f <run folder>"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    o = ap.parse_args()
    C.setup()
    import torch
    from teacher import policy_check as PC
    path = os.path.join(o.run, "policy.pt")
    ck = torch.load(path, weights_only=False, map_location="cpu")
    net, _, _ = PC.load(ck)
    C.check(net.plays_f30(), "the save loads strictly into its own network and its 3.0f parts play (f30_on, the version-3 block)")
    moved = {k_: float(v_.abs().max()) for k_, v_ in ck["model"].items()
             if k_ in ("side.efp_out.weight", "move_aim.v3.ch_out.weight", "side.mem.weight")}
    C.check(moved.get("side.efp_out.weight", 0.0) > 0.0 and moved.get("move_aim.v3.ch_out.weight", 0.0) > 0.0,
            "what the learner moved is in the save (largest weights, from 0 at the start): {}".format(
                {k_: "{:.2e}".format(v_) for k_, v_ in moved.items()}))
    C.check(ck.get("f30_anchor") is not None and len(ck["f30_anchor"]) > 0,
            "the save holds where the pulled parts started ({} tensors)".format(len(ck.get("f30_anchor") or {})))
    C.finish()


if __name__ == "__main__":
    main()
