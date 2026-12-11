"""(3.0d, CARD B3, D3; CLAUDE.md rule 8) The frame's one draw (teacher/train/draw30.py frame) and fire's coupling (fire_couple), each
against what its name says. Feeds the decision: may the trainer and the checks draw his actions through this one function (is every
output an exact draw from its final odds, is fire coupled exactly)?

    python -m tests.d30.test_draw30

- fire_couple: for odds before p0 and after p1 (eight pairs, the rise, the fall, equal, the ends), 400,000 draws f0 from p0 coupled:
  the share of "fire" is p1 (within 4 standard errors), the share changed is |p1 - p0| (the least any coupling can change), and
  where p1 equals p0 nothing changes.
- frame, one network without the part (every seat the same fixed scores, 200,000 seats; the dice's memory 0, then 127 ms on a
  second frame from the first's leans): every output's shares equal the odds of its scores (4 standard errors per value), and the
  log-probabilities it returns are those of the played values under those scores.
- frame, two networks, one with the movement-and-aim part (its last layers given non-zero weights), seats split between them, the
  fingers' state of a built game (Aerowalk) tiled to 60,000 seats: each network's played outputs' shares equal the odds of its own
  final scores (the scores frame returns after the part's adds: keys, then aim on the keys that will play, then fire on the steps),
  fire included (the coupling); the part's network's final scores differ from the scores it was given (the adds are there)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def shares_ok(vals, odds, what, se_k=4.0):
    """the shares of each value of vals [n] against odds [K]: True when all are within se_k standard errors (+1e-4)"""
    import numpy as np
    n = len(vals)
    got = np.bincount(np.asarray(vals, np.int64), minlength=len(odds)) / n
    se = np.sqrt(np.maximum(odds * (1 - odds), 1e-12) / n)
    worst = float(np.max(np.abs(got - odds) / (se + 1e-4 / se_k)))
    return C.check(worst <= se_k, "{}: shares against the odds, the worst {:.2f} standard errors ({} draws, {} values)".format(
        what, worst, n, len(odds)))


def test_fire_couple():
    import numpy as np
    import torch
    from teacher.train import draw30 as D
    g = torch.Generator().manual_seed(11)
    pairs = [(0.2, 0.5), (0.5, 0.2), (0.3, 0.3), (0.0, 0.4), (0.7, 1.0), (1.0, 0.6), (0.05, 0.95), (0.9, 0.1)]
    n = 400_000
    for p0, p1 in pairs:
        P0, P1 = torch.full((n,), p0, dtype=torch.float64), torch.full((n,), p1, dtype=torch.float64)
        f0 = (torch.rand(n, generator=g, dtype=torch.float64) < P0).long()
        f1 = D.fire_couple(f0, P0, P1, torch.rand(n, generator=g, dtype=torch.float64))
        share, changed = float(f1.float().mean()), float((f1 != f0).float().mean())
        se = np.sqrt(max(p1 * (1 - p1), 1e-12) / n)
        sc = np.sqrt(max(abs(p1 - p0) * (1 - abs(p1 - p0)), 1e-12) / n)
        C.check(abs(share - p1) <= 4 * se + 1e-9 and abs(changed - abs(p1 - p0)) <= 4 * sc + 1e-9 and (p0 != p1 or changed == 0.0),
                "fire_couple p0 {} -> p1 {}: fire share {:.5f}, changed {:.5f} (|p1 - p0| {:.2f})".format(p0, p1, share, changed, abs(p1 - p0)))


def fixed_scores(N, seed):
    import torch
    from teacher import torch_policy as TP
    g = torch.Generator().manual_seed(seed)
    one = torch.randn(sum(TP.ACTION_DIMS), generator=g) * 1.5
    return one[None, :].expand(N, -1).clone()


def test_frame_without_part():
    import numpy as np
    import torch
    import aim_dice as AD
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    N = 200_000
    lg = fixed_scores(N, 5)
    z = torch.zeros(N, 512)
    rows, plays = torch.arange(N), torch.ones(N, dtype=torch.bool)
    lean = torch.zeros((N, 2), dtype=torch.float64)
    dgen = torch.Generator().manual_seed(7)
    sgen = torch.Generator().manual_seed(8)
    tt, pt = torch.zeros(61), torch.zeros(35)
    who = np.ones(N, bool)
    for frame_k, mem in enumerate((0.0, 127.0)):
        grp = D.Group(lg.clone(), z, None, rows, plays, AD.keep_share(mem))
        out = D.frame([grp], None, who, lean, torch.full((N,), frame_k == 0, dtype=torch.bool), dgen, tt, pt, sample_gen=sgen)
        lean = out["lean"]
        act = out["act"].numpy()
        off = np.concatenate([[0], np.cumsum(TP.ACTION_DIMS)])
        lps_ok = True
        for j in range(len(TP.ACTION_DIMS)):
            odds = torch.softmax(lg[0, off[j]:off[j + 1]].double(), -1).numpy()
            shares_ok(act[:, j], odds, "frame, no part, memory {} ms: output {} ({} values)".format(mem, j, TP.ACTION_DIMS[j]))
            want = torch.log_softmax(lg[:, off[j]:off[j + 1]].double(), -1).gather(1, out["act"][:, j:j + 1].long()).squeeze(1)
            lps_ok &= bool(torch.allclose(grp.lps[j].double(), want, atol=1e-5))
        C.check(lps_ok, "frame, no part, memory {} ms: every output's log-probability is its played value's under the scores".format(mem))
    r = AD.keep_share(127.0)
    C.check(abs(r - 0.8213) < 1e-3, "the keep share at 127 ms: {:.4f}".format(r))


def test_frame_with_part():
    import numpy as np
    import torch
    from tests.names import game as T
    from teacher import torch_policy as TP
    from teacher.train import draw30 as D
    from teacher.train import move_aim as MA
    from teacher.train.worker30 import Fingers, fingers_of
    import game_base3 as B
    env = T.build("aerowalk")
    k = 30_000
    fing = Fingers([fingers_of(env)] * k)                    # (the game's fingers' state, tiled: 2 x k seats)
    N = env.n * k
    part = MA.MoveAim()
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for hd in (part.keys, part.aim, part.fire):
            hd[2].weight.copy_(torch.randn(hd[2].weight.shape, generator=g) * 0.3)
            hd[2].bias.copy_(torch.randn(hd[2].bias.shape, generator=g) * 0.3)
    z = torch.randn(N, 512, generator=g) * 0.5
    lg0 = fixed_scores(N, 9)
    lg1 = fixed_scores(N, 10)
    half = torch.arange(N) % 2 == 0
    rows = torch.arange(N)
    g_part = D.Group(lg0.clone(), z, part, rows, half, 0.8)
    g_none = D.Group(lg1.clone(), z, None, rows, ~half, 0.0)
    tt = torch.as_tensor(np.asarray(B.TURN, np.float32))
    pt = torch.as_tensor(np.asarray(B.PITCH, np.float32))
    out = D.frame([g_part, g_none], fing, np.asarray(fing.script) == 0, torch.zeros((N, 2), dtype=torch.float64),
                  torch.ones(N, dtype=torch.bool), torch.Generator().manual_seed(4), tt, pt, sample_gen=torch.Generator().manual_seed(5))
    act = out["act"]
    off = np.concatenate([[0], np.cumsum(TP.ACTION_DIMS)])
    C.check(not torch.equal(g_part.logits, lg0) and torch.equal(g_none.logits, lg1),
            "the part's network's final scores carry its adds; the other network's are the scores it was given")
    # with every seat's scores and memory the same per network the odds differ per seat only by the part's adds (memory z per seat):
    # the played shares are compared with the mean of each seat's own final odds (an exact draw from each seat's odds gives that mean)
    for name, grp in (("with the part", g_part), ("without", g_none)):
        sel = grp.plays
        for j in range(6):
            odds_seat = torch.softmax(grp.logits.detach()[sel, off[j]:off[j + 1]].double(), -1)
            shares_ok(act[sel, j].numpy(), odds_seat.mean(0).numpy(), "frame, two networks, {}: output {}".format(name, j))
    kp = out["keys"]
    C.check(kp is not None and kp.shape == (N, 4), "the keys that will play worked out for the frame ({} seats)".format(N))


def main():
    C.setup()
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    test_fire_couple()
    test_frame_without_part()
    test_frame_with_part()
    C.finish()


if __name__ == "__main__":
    main()
