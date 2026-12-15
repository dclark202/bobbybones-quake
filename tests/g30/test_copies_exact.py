"""(3.0g G2; CLAUDE.md rule 8; BUILD.md stage G2 item 5) The copies' two exactness tests, through the trainer's own rollout on the CPU
(tests/g30/copies_drive.py). Feeds the decision: may the copies run beside the real matches without changing them, and does the given
choice change nothing but the output given?

    python -m tests.g30.test_copies_exact <run file> [--rollouts 1]

  real   the real matches' play is unchanged to the bit by being copied: the same rollouts with copies off (g30_copy_share 0: every match
         a real one) and on; on every seat of a match that is a real match in both, every frame: the actions as played, the pay, the long
         pay, the done flags, the log-chance of the frame, the value output, the inputs as stored
  same   a copy given the option the real match itself played plays the same frames as the real match: every copy given its real
         match's own option (the Given's rank -1), on each copy's two seats against its source's two, from the copy's first frame to its
         last (or the rollout's end): the same numbers as above. (3.0g H2) A weapon copy keeps its given weapon (the real match's own here)
         until its release: it equals its source while the real match itself keeps that weapon; the compare ends at the first kept frame
         where the real match's weapon in hand is another (from there the copy is held to the weapon and the real match is not). The
         copies whose compare ends so are counted
Each part runs in its own process (one game set up a process); the parent compares."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
KEYS = ("b_act", "b_rew", "b_rl", "b_done", "b_logp", "b_val")


def _run(run, rollouts, share, same, out):
    import numpy as np
    import torch
    from tests.g30 import copies_drive as D
    over = {"g30_copy_share": 0.0} if share == 0 else None
    ctx = D.make(run, over=over)
    pairs = []
    if same:
        ctx.G30.as_source = True                             # (G3: no gift lands with a copy given the real match's own option)
        orig = ctx.G30.before_frame

        def before(ctx_, rs, t):
            orig(ctx_, rs, t)
            g = rs.G30_GIVEN
            if g is not None:
                g.rank[:] = -1                               # (every copy given the real match's own option)
                for r, s in zip(g.rows, g.src):
                    pairs.append((int(rs.G30_ROLL), int(t), int(r), int(s)))
        ctx.G30.before_frame = before
    saved = []

    def each(k, R):
        d = {kk: R[kk].detach().cpu().clone() for kk in KEYS}
        d["b_obs"] = R["b_obs"].detach().cpu().clone()
        d["b_wpn"] = R["b_wpn"].detach().cpu().clone()
        if R.get("b_gmark") is not None:
            d["b_gmark"] = R["b_gmark"].clone()
        saved.append(d)
    try:
        D.rollouts(ctx, rollouts, each)
    finally:
        D.close(ctx)
    slot = ctx.G30.slot if ctx.G30 is not None else None
    torch.save(dict(saved=saved, pairs=pairs, slot=None if slot is None else np.asarray(slot), T=ctx.T), out)


def _eq(x, y):
    import torch
    x, y = x.reshape(-1), y.reshape(-1)
    return torch.equal(x.view(torch.uint8) if x.dtype.is_floating_point else x, y.view(torch.uint8) if y.dtype.is_floating_point else y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rollouts", type=int, default=1)
    ap.add_argument("--part", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from tests.d30 import common as C
    C.setup()
    if a.part:
        _run(a.run, a.rollouts, 0 if a.part == "off" else 1, a.part == "same", a.out)
        return
    import numpy as np
    import torch
    import tempfile                                          # (G4: the parts' results in a folder of their own, not a run's folder)
    tmp = tempfile.mkdtemp(prefix="copies_exact_")
    outs = {}
    for part in ("off", "on", "same"):
        outs[part] = os.path.join(tmp, "exact_{}.pt".format(part))
        r = subprocess.run([sys.executable, "-m", "tests.g30.test_copies_exact", a.run, "--rollouts", str(a.rollouts), "--part", part,
                            "--out", outs[part]], cwd=ROOT, creationflags=C.child_flags())
        if r.returncode != 0:
            C.check(False, "the part {} ran".format(part))
            C.finish()
    off, on, same = (torch.load(outs[p], weights_only=False) for p in ("off", "on", "same"))
    real = ~np.repeat(on["slot"], 2)
    n_eq = n = 0
    first = None
    for k, (A, B) in enumerate(zip(off["saved"], on["saved"])):
        for kk in KEYS + ("b_obs",):
            x, y = A[kk], B[kk]
            sel = torch.from_numpy(np.nonzero(real)[0])
            if kk == "b_obs":
                xs, ys = x[sel], y[sel]
            else:
                xs, ys = x[:, sel], y[:, sel]
            n += 1
            if _eq(xs, ys):
                n_eq += 1
            elif first is None:
                d = (xs.double() - ys.double()).abs()
                first = (k, kk, float(d.max()))
    C.check(n > 0 and n_eq == n, "real: {} of {} compares of the real matches' {} seats equal to the bit, copies off and on{}".format(
        n_eq, n, int(real.sum()), "" if first is None else "; first difference {}".format(first)))
    frames = frames_eq = 0
    first = None
    left = kept_eq = 0
    for (roll, t0, r, s) in same["pairs"]:
        S = same["saved"][roll]
        mk = S["b_gmark"].numpy().astype(np.int64)
        T = same["T"]
        cuts = np.nonzero((mk[t0:, r] & 2) > 0)[0]
        t1 = t0 + int(cuts[0]) if len(cuts) else T - 1
        wp = S["b_wpn"].numpy()
        apart = np.nonzero(((mk[t0:t1 + 1, r] & 16) > 0) & (wp[t0:t1 + 1, r] != wp[t0:t1 + 1, s]))[0]   # (KEPT, the real match left it)
        if len(apart):
            t1 = t0 + int(apart[0]) - 1
            left += 1
        kept_eq += int(((mk[t0:t1 + 1, r] & 16) > 0).sum())
        for t in range(t0, t1 + 1):
            for a_, b_ in ((r, s), (r ^ 1, s ^ 1)):
                frames += 1
                good = all(_eq(S[kk][t, a_], S[kk][t, b_]) for kk in KEYS) and _eq(S["b_obs"][a_, t], S["b_obs"][b_, t])
                frames_eq += int(good)
                if not good and first is None:
                    first = (roll, t0, t - t0, a_, b_, [kk for kk in KEYS if not _eq(S[kk][t, a_], S[kk][t, b_])])
    C.check(len(same["pairs"]) > 0 and frames > 0 and frames_eq == frames,
            "same: {} copies given the real match's own option: {} of {} seat-frames equal to the bit ({} kept frames among them; {} "
            "compares ended where the real match left the kept weapon){}".format(
                len(same["pairs"]), frames_eq, frames, kept_eq, left, "" if first is None else "; first difference {}".format(first)))
    C.check(kept_eq > 0, "same: kept frames compared ({})".format(kept_eq))
    C.finish()


if __name__ == "__main__":
    main()
