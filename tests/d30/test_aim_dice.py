"""(3.0d, CARD D) The aim's draw with a memory (game/aim_dice.py). Feeds the decision: may the dice with a memory replace the fresh
roll of turn and pitch (are they honest draws from his odds, is the lean what its name says)?

    python -m tests.d30.test_aim_dice

On fixed odds (turn: 61 steps, pitch: 35, made once from a fixed seed, with steps that have no odds):
- exact by construction: u at the middles of 1,000,000 equal slices of [0, 1] put through the pick give each step its odds to
  1 / 1,000,000 (the odds laid side by side);
- 1,000,000 steps per axis (1,000 seats x 1,000 frames) at memory 0 and at 127 ms come out in the odds' own shares: every step's
  share within 4 standard errors of its odds (the standard error at 127 ms counts the lean's frame-to-frame link), and the count of
  steps whose share rounds to its odds at 3 decimal places is reported;
- memory 0: the steps of consecutive frames are independent (their correlation under 0.01);
- 127 ms: the lean's frame-to-frame correlation is 0.821 to 2 places (exp(-25/127) = 0.8213);
- a reset gives a fresh lean: the reset seats' lean is the fresh number itself, unlinked to the one before (correlation under 0.01);
- odds with all weight on one step: every u plays that step (the first, a middle and the last step; u from leans of -40 to 40);
- the torch version picks the same step as the numpy version on 200,000 random cases."""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def fixed_odds(k, seed):
    import numpy as np
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(k, 0.7))
    p[rng.choice(k, size=k // 6, replace=False)] = 0.0        # steps with no odds at all
    return p / p.sum()


def main():
    C.setup()
    import numpy as np
    import aim_dice as D
    odds = {"turn": fixed_odds(61, 3), "pitch": fixed_odds(35, 4)}
    lg = {k: np.where(p > 0, np.log(np.maximum(p, 1e-300)), -np.inf) for k, p in odds.items()}

    # exact by construction
    K = 1_000_000
    u = (np.arange(K) + 0.5) / K
    for ax, p in odds.items():
        idx = _pick_many(D, D.odds(lg[ax]), u)
        sh = np.bincount(idx, minlength=len(p)) / K
        C.check(np.abs(sh - p).max() <= 1.0 / K + 1e-12 and (sh[p == 0] == 0).all(),
                "{}: u on 1,000,000 equal slices gives each step its odds to 1/1,000,000 (worst {:.2e}); no step without odds played".format(
                    ax, np.abs(sh - p).max()))

    # 1,000,000 steps per axis at memory 0 and 127 ms
    seats, frames = 1000, 1000
    for mem in (0.0, 127.0):
        r = D.keep_share(mem)
        rng = np.random.default_rng(20261207)
        L = D.Lean.fresh(seats, rng=rng)
        TL = np.repeat(lg["turn"][None], seats, 0)
        PL = np.repeat(lg["pitch"][None], seats, 0)
        steps = np.zeros((frames, seats, 2), np.int64)
        zs = np.zeros((frames, seats, 2))
        for t in range(frames):
            steps[t, :, 0], steps[t, :, 1] = L.draw(TL, PL, rng.standard_normal((seats, 2)), r)
            zs[t] = L.z
        n = seats * frames
        neff = n * (1 - r) / (1 + r)                         # (the lean's link: fewer independent draws, the larger error)
        for j, ax in enumerate(("turn", "pitch")):
            p = odds[ax]
            sh = np.bincount(steps[..., j].ravel(), minlength=len(p)) / n
            se = np.sqrt(p * (1 - p) / neff)
            z_ = np.abs(sh - p) / np.maximum(se, 1e-12)
            same3 = int((np.round(sh, 3) == np.round(p, 3)).sum())
            C.check(z_.max() < 4.0 and (sh[p == 0] == 0).all(),
                    "memory {:g} ms, {}: 1,000,000 steps in the odds' shares: worst difference {:.5f} ({:.2f} standard errors of {:.5f}); "
                    "{} of {} steps equal to 3 decimal places".format(mem, ax, np.abs(sh - p).max(), z_.max(), se[np.argmax(z_)], same3, len(p)))
        if mem == 0.0:
            for j, ax in enumerate(("turn", "pitch")):
                a = steps[:-1, :, j].ravel().astype(np.float64)
                b = steps[1:, :, j].ravel().astype(np.float64)
                c = np.corrcoef(a, b)[0, 1]
                C.check(abs(c) < 0.01, "memory 0, {}: consecutive frames' steps independent (correlation {:+.4f})".format(ax, c))
        else:
            c = np.corrcoef(zs[:-1].ravel(), zs[1:].ravel())[0, 1]
            C.check(round(c, 2) == round(math.exp(-25.0 / 127.0), 2) and abs(c - math.exp(-25 / 127)) < 0.005,
                    "memory 127 ms: the lean's frame-to-frame correlation {:.4f} (exp(-25/127) = {:.4f})".format(c, math.exp(-25 / 127)))
            ub = D.share_below(zs.ravel())
            ks = np.abs(np.sort(ub) - (np.arange(len(ub)) + 0.5) / len(ub)).max()
            C.check(ks < 0.01, "memory 127 ms: u spread evenly over [0, 1] (largest gap of its sorted values to the even spread {:.4f})".format(ks))

    # a reset gives a fresh lean
    rng = np.random.default_rng(5)
    zb = rng.standard_normal((200000, 2))
    fr = rng.standard_normal((200000, 2))
    reset = np.zeros(200000, bool)
    reset[::2] = True
    za = D.lean_step(zb, fr, D.keep_share(127.0), np.repeat(reset[:, None], 2, 1))
    c = np.corrcoef(zb[reset].ravel(), za[reset].ravel())[0, 1]
    c2 = np.corrcoef(zb[~reset].ravel(), za[~reset].ravel())[0, 1]
    C.check(np.array_equal(za[reset], fr[reset]) and abs(c) < 0.01,
            "a reset gives the fresh number itself (correlation with the lean before {:+.4f}; the seats not reset keep {:.3f})".format(c, c2))

    # all weight on one step
    zz = np.concatenate([np.array([-40.0, -8.0, -1.0, 0.0, 1.0, 8.0, 40.0]), np.random.default_rng(9).standard_normal(10000)])
    for k in (0, 30, 60):
        l1 = np.full(61, -np.inf)
        l1[k] = 0.0
        got = D.draw(np.repeat(l1[None], len(zz), 0), zz)
        l2 = np.full(61, -1e4)
        l2[k] = 5.0
        got2 = D.draw(np.repeat(l2[None], len(zz), 0), zz)
        C.check((got == k).all() and (got2 == k).all(), "odds all on step {}: every u plays it ({} leans from -40 to 40; scores -inf and -1e4 alike)".format(k, len(zz)))

    # torch against numpy
    import torch
    rng = np.random.default_rng(13)
    lgr = rng.normal(0, 3, (200000, 61))
    lgr[rng.random(lgr.shape) < 0.1] = -np.inf
    lgr[:, 30] = np.maximum(lgr[:, 30], 0.0)
    zr = rng.normal(0, 1.5, 200000)
    a_np = D.draw(lgr, zr)
    a_t = D.draw(torch.from_numpy(lgr).float(), torch.from_numpy(zr)).numpy()
    a_t64 = D.draw(torch.from_numpy(lgr), torch.from_numpy(zr)).numpy()
    C.check(int((a_np != a_t64).sum()) == 0, "torch (float64 scores) picks the numpy step on 200,000 cases ({} differ)".format(int((a_np != a_t64).sum())))
    C.check(int((a_np != a_t).sum()) <= 20, "torch with float32 scores: {} of 200,000 differ (the scores' rounding at a boundary)".format(int((a_np != a_t).sum())))
    zt = D.lean_step(torch.from_numpy(zb), torch.from_numpy(fr), D.keep_share(127.0), torch.from_numpy(np.repeat(reset[:, None], 2, 1)))
    C.check(np.array_equal(zt.numpy(), za), "torch's lean step equals numpy's to the bit")
    C.finish()


def _pick_many(D, p, u):
    """the pick for one row of odds and many u, in pieces"""
    import numpy as np
    out = np.empty(len(u), np.int64)
    for s in range(0, len(u), 100000):
        uu = u[s:s + 100000]
        out[s:s + len(uu)] = D.pick(np.repeat(p[None], len(uu), 0), uu)
    return out


if __name__ == "__main__":
    main()
