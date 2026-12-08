"""(3.0d, CARD A3; CLAUDE.md rule 8) HOLD_TARGETS false: the pros' eight holding places leave his targets, the other targets keep their
ratios (teacher/torch_policy.py Policy.out_, the network's hold_targets from its save's block). Feeds the decision: may 3.0d's seats
play with the holding places out (is no holding place ever drawn, and is nothing else changed)?

    python -m tests.d30.test_hold_mask [<policy.pt>]

On the start's learner (default data/runs/start_30d_from_30c/policy.pt, whose block has HOLD_TARGETS false) loaded as the trainer and the
checks load it (teacher/torch_policy.py load), and the control (HOLD_TARGETS true in its 3.0c block):
- the network's hold_targets is its save's HOLD_TARGETS (false for the learner, true for the control);
- on 4,096 rows of random scores put through out_: with hold_targets false the eight holding places' scores are HOLD_OUT (-1e4), every
  other score is the one hold_targets true gives to the bit, and the odds over the nine other targets are their odds among themselves
  with the places in (their ratios kept, to 1e-9);
- the largest finite add made after out_ (the slow plan's pull and the fight lever, policy_check.hold_bound) leaves a holding place's
  score below every other target's by more than 9,000;
- 200,000 draws of the target from those scores (the frame's draw, teacher/train/draw30.py, and the held draw's Gumbel pick, as the
  rollout's HELD) draw no holding place; the other targets' shares are their odds (4 standard errors)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def main():
    root = C.setup()
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    from teacher import policy_check as PC
    from teacher.train import draw30 as D
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "data", "runs", "start_30d_from_30c", "policy.pt")
    ctl = os.path.join(os.path.dirname(path), "control_30c_end.pt")
    net, _, ck = TP.load(path)
    C.check(net.hold_targets is False and ck["player"]["HOLD_TARGETS"] is False,
            "the learner's network: hold_targets {} (its block's HOLD_TARGETS {})".format(net.hold_targets, ck["player"]["HOLD_TARGETS"]))
    if os.path.exists(ctl):
        cnet, _, cck = TP.load(ctl)
        C.check(cnet.hold_targets is True, "the control's network: hold_targets {} (its block's HOLD_TARGETS {})".format(
            cnet.hold_targets, cck["player"].get("HOLD_TARGETS")))
    g = torch.Generator().manual_seed(21)
    n = 4096
    lg = torch.randn(n, sum(TP.ACTION_DIMS), generator=g) * 3.0
    z = torch.zeros(n, TP.H)
    with torch.no_grad():
        net.hold_targets = True
        on = net.out_(lg.clone(), z, None)
        net.hold_targets = False
        off = net.out_(lg.clone(), z, None)
    h0 = TP.HD_I0 + TP.HOLD_I0
    hold = slice(h0, h0 + TP.HOLD_N)
    keep = torch.ones(off.shape[1], dtype=torch.bool)
    keep[hold] = False
    C.check(bool((off[:, hold] == TP.HOLD_OUT).all()), "hold_targets false: the eight holding places' scores are {}".format(TP.HOLD_OUT))
    C.check(torch.equal(off[:, keep], on[:, keep]), "hold_targets false: every other score is hold_targets true's, to the bit")
    t0, nt = TP.HD_I0, TP.ACTION_DIMS[10]
    kept_t = torch.ones(nt, dtype=torch.bool)
    kept_t[TP.HOLD_I0:TP.HOLD_I0 + TP.HOLD_N] = False
    p_on = torch.softmax(on[:, t0:t0 + nt].double(), -1)[:, kept_t]
    p_off = torch.softmax(off[:, t0:t0 + nt].double(), -1)
    ratio_err = float((p_off[:, kept_t] - p_on / p_on.sum(-1, keepdim=True)).abs().max())
    C.check(ratio_err < 1e-9 and float(p_off[:, ~kept_t].max()) < 1e-300 + 1e-30,
            "the nine other targets keep their ratios (largest difference {:.2e}); the places' odds at most {:.2e}".format(
                ratio_err, float(p_off[:, ~kept_t].max())))
    hi, lo = PC.hold_bound(float(net.head2.pull_g), float(ck["head2"]["slowplan"]["floor"]))
    gap = float((off[:, t0:t0 + nt][:, kept_t].min(-1).values).min()) + lo - hi
    C.check(gap > 9000.0, "after the largest finite adds (pull and lever: a place's score at most {:.1f}, another's at least its own {:+.1f}) "
                          "a place stays below every other target by {:.0f}".format(hi, lo, gap))
    # the draws: the frame's (every seat the same scores) and the held draw's Gumbel pick
    N = 200_000
    one = off[0:1].expand(N, -1).clone()
    grp = D.Group(one, torch.zeros(N, TP.H), None, torch.arange(N), torch.ones(N, dtype=torch.bool), 0.0)
    out = D.frame([grp], None, np.ones(N, bool), torch.zeros((N, 2), dtype=torch.float64), torch.ones(N, dtype=torch.bool),
                  torch.Generator().manual_seed(1), torch.zeros(61), torch.zeros(35), sample_gen=torch.Generator().manual_seed(2))
    tg = out["act"][:, 10].numpy()
    odds = torch.softmax(off[0, t0:t0 + nt].double(), -1).numpy()
    got = np.bincount(tg, minlength=nt) / N
    se = np.sqrt(np.maximum(odds * (1 - odds), 1e-12) / N)
    C.check(int(np.isin(tg, np.arange(TP.HOLD_I0, TP.HOLD_I0 + TP.HOLD_N)).sum()) == 0 and float(np.max(np.abs(got - odds) / (se + 2.5e-5))) <= 4.0,
            "the frame's draw: {} holding places in {} draws; the other targets' shares within 4 standard errors of their odds".format(
                int(np.isin(tg, np.arange(TP.HOLD_I0, TP.HOLD_I0 + TP.HOLD_N)).sum()), N))
    li = one[:, t0:t0 + nt].float()
    gn = -torch.log(-torch.log(torch.rand(N, nt, generator=torch.Generator().manual_seed(3)).clamp(1e-12, 1.0 - 1e-7)))
    ah = (torch.log_softmax(li, -1) + gn).argmax(-1).numpy()
    C.check(int(np.isin(ah, np.arange(TP.HOLD_I0, TP.HOLD_I0 + TP.HOLD_N)).sum()) == 0,
            "the held draw's Gumbel pick: {} holding places in {} picks".format(
                int(np.isin(ah, np.arange(TP.HOLD_I0, TP.HOLD_I0 + TP.HOLD_N)).sum()), N))
    C.finish()


if __name__ == "__main__":
    main()
