"""(3.0d, CARD A2, "Before the start" 4; CLAUDE.md rule 8) The movement network's add is 3.0c's: what it adds to his scores on a frame
(teacher/torch_policy.py Policy.uni_parts: the branch on the movement inputs, its door into his memory, its gate and motor layer on his
scores) is the same function with the same weights in 3.0d's start as in 3.0c's end. Feeds the decision: is the movement network
unchanged, as the owner decided (W-057: "keep 3.0c as is")?

    python -m tests.d30.test_legs_add [--recording n_bloodrun] [--frames 3000]

- every weight the add reads (legs.*, legs_door, legs_gate, legs_motor) in the start's learner (data/runs/start_30d_from_30c/policy.pt)
  and in the control equals 3.0c's end's (data/runs/start_30c_end/policy.pt) to the bit, and its layout (legs_unify) is 3.0c's;
- on the recorded movement inputs of a 3.0c-era recording (data/carry/rec/<recording>.npz legs_x: every seat, every frame) and a
  memory of his (random, the same for both), the door's add and the gate and motor layer's add on his 145 scores, computed by the start's
  network as loaded (teacher/torch_policy.py load) and by the same network holding 3.0c's end's weights for those parts, are equal to
  the bit.
The movement inputs themselves are the game's: a seat at 3.0c's values plays them as 3.0c's game did (tests/d30/replay_30c.py compares
them on every frame); a seat hunting the enemy under ENEMY_WAY is shown the way to the believed place, by design (CARD A1)."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

PARTS = ("legs.", "legs_door.", "legs_gate.", "legs_motor.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", default="n_bloodrun")
    ap.add_argument("--frames", type=int, default=3000)
    o = ap.parse_args()
    root = C.setup()
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    runs = os.path.join(root, "data", "runs")
    old = torch.load(os.path.join(runs, "start_30c_end", "policy.pt"), weights_only=False, map_location="cpu")
    wold = {k: v for k, v in old["model"].items() if k.startswith(PARTS)}
    for name in ("policy.pt", "control_30c_end.pt"):
        ck = torch.load(os.path.join(runs, "start_30d_from_30c", name), weights_only=False, map_location="cpu")
        wnew = {k: v for k, v in ck["model"].items() if k.startswith(PARTS)}
        same = sorted(wnew) == sorted(wold) and all(torch.equal(wnew[k], wold[k]) for k in wold)
        lay = json.dumps(ck.get("legs_unify"), sort_keys=True, default=str) == json.dumps(old.get("legs_unify"), sort_keys=True, default=str)
        C.check(same and lay, "{}: the movement network's {} weights equal 3.0c's end's to the bit: {}; its layout (legs_unify) 3.0c's: {}".format(
            name, len(wold), same, lay))
    net, _, _ = TP.load(os.path.join(runs, "start_30d_from_30c", "policy.pt"))
    ref, _, _ = TP.load(os.path.join(runs, "start_30d_from_30c", "policy.pt"))
    ref.load_state_dict(wold, strict=False)
    net.eval()
    ref.eval()
    z = np.load(os.path.join(root, "data", "carry", "rec", o.recording + ".npz"))
    xl = torch.as_tensor(np.asarray(z["legs_x"][:o.frames], np.float32)).reshape(-1, z["legs_x"].shape[-1])
    h = torch.randn(len(xl), TP.H, generator=torch.Generator().manual_seed(17)) * 0.5
    worst_d = worst_g = 0.0
    with torch.no_grad():
        for i0 in range(0, len(xl), 8192):
            xb, hb = xl[i0:i0 + 8192], h[i0:i0 + 8192]
            d1, g1 = net.uni_parts(xb)
            d2, g2 = ref.uni_parts(xb)
            worst_d = max(worst_d, float((d1 - d2).abs().max()))
            worst_g = max(worst_g, float((g1(hb) - g2(hb)).abs().max()))
    C.check(worst_d == 0.0 and worst_g == 0.0, "{}: {} seat-frames of recorded movement inputs: the door's add differs by {}, the add to his "
                                             "scores by {} (3.0d's start against 3.0c's end's weights)".format(o.recording, len(xl), worst_d, worst_g))
    C.finish()


if __name__ == "__main__":
    main()
