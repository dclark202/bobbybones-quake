"""(3.0g H1; CLAUDE.md rule 8; the owner, W-198 3: "the old weapon rows of the policy are frozen entirely") After a run's updates the
policy's last layer's weapon key rows (pi rows 107 .. 116, weight and bias) are equal to the bit to its start save's, while its other rows
and the chooser moved (the run learnt). Reads a small run's folder (its policy.pt after its updates, its start in start.json), seconds.

    python -m tests.g30.test_frozen_rows --run data/runs/duel_gru_3_0g_tiny_h1a"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    o = ap.parse_args()
    from tests.d30 import common as C
    C.setup()
    import torch
    from teacher import side30f as SF
    run = o.run if os.path.isabs(o.run) else os.path.join(ROOT, o.run)
    start = json.load(open(os.path.join(run, "start.json"), encoding="utf-8"))["start"]
    start = start if os.path.isabs(start) else os.path.join(ROOT, start)
    a = torch.load(os.path.join(start, "policy.pt"), weights_only=False, map_location="cpu")["model"]
    b_ck = torch.load(os.path.join(run, "policy.pt"), weights_only=False, map_location="cpu")
    b = b_ck["model"]
    r = slice(SF.HAND_O, SF.HAND_O + SF.HAND_D)
    eq = torch.equal(a["pi.weight"][r], b["pi.weight"][r]) and torch.equal(a["pi.bias"][r], b["pi.bias"][r])
    other = float((a["pi.weight"][:SF.HAND_O] - b["pi.weight"][:SF.HAND_O]).abs().max())
    ch = float((a["move_aim.v3.ch_out.weight"] - b["move_aim.v3.ch_out.weight"]).abs().max())
    ups = b_ck.get("run_updates")
    C.check(eq and other > 0 and ch > 0, "the weapon key rows equal to the bit after {} updates ({}); the other rows moved (largest {:.2e}), "
            "the chooser's last layer moved ({:.2e})".format(ups, eq, other, ch))
    C.finish()


if __name__ == "__main__":
    main()
