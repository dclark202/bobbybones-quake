"""The trainer of 3.0d (3.0c's network), the entry point:
    python teacher/train/trainer30.py docs/runs/<run>/run.toml [settings/train30.toml]
setup (setup_layout, setup_net, setup_league, setup_heads), then update after update until the run's updates or its stop time: the
rollout of update n+1 plays in its thread while update n learns (launch / join, prep_update, run_ppo_epochs, post_epoch_learners,
emit_metrics); at the end the save and the end check."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

from teacher.train import settings30
from teacher.train.ctx30 import TrainCtx
from teacher.train.metrics30 import emit_metrics, post_epoch_learners
from teacher.train.ppo_epoch30 import run_ppo_epochs
from teacher.train.ppo_prep30 import prep_update
from teacher.train.pre_rollout30 import join, launch, run_check
from teacher.train.setup_heads30 import setup_heads
from teacher.train.setup_layout30 import setup_layout
from teacher.train.setup_league30 import save_checkpoint, setup_league
from teacher.train.setup_net30 import setup_net


def _clock(ctx):
    """the time once the card has done what was asked of it (the learning's parts are timed whole)"""
    if ctx.dev.type == "cuda":
        torch.cuda.synchronize()
    return time.time()


def main(run_path, settings_path=None):
    """Run training until RUN_MINUTES or RUN_UPDATES, overlapping rollout and learning."""
    ctx = TrainCtx(HERE=HERE, ROOT=ROOT)
    setup_layout(ctx, run_path, settings_path)
    setup_net(ctx)
    setup_league(ctx)
    setup_heads(ctx)
    PEND, R, t_prev = None, None, None
    upd0_ = ctx.update
    try:
        while (
            time.time() - ctx.t_start < ctx.RUN_MINUTES * 60
            and not (ctx.RU0 + ctx.update >= ctx.RUN_UPDATES)
        ):
            ctx.update += 1
            if ctx.H2FZ is not None:
                ctx.H2FZ.set_update(ctx.update)
            if PEND is None:
                PEND = launch(ctx, ctx.update)
            t_w = time.time()
            R_new = join(PEND)
            ovl_wait = time.time() - t_w
            RM, PEND = PEND["meta"], None
            settings30.in_force(ctx.a, RM["live_rec"])
            if ctx.dev.type == "cuda":
                torch.cuda.synchronize()
            R = None
            if ctx.dev.type == "cuda":
                torch.cuda.empty_cache()
            R, R_new = R_new, None
            tl0_ = time.time()
            u = prep_update(ctx, ctx.update, R, RM, t_prev, ovl_wait)
            PEND = u.PEND
            tl1_ = _clock(ctx)
            run_ppo_epochs(ctx, u)
            tl2_ = _clock(ctx)
            post_epoch_learners(ctx, u)
            tl3_ = _clock(ctx)
            u.LEARN_PARTS = dict(prep=round(tl1_ - tl0_, 2), proximal=round(u.IS_[4], 2), labels=round(u.aux_secs, 2),
                                 epochs=round(tl2_ - tl1_, 2), side_lessons=round(tl3_ - tl2_, 2))
            t_prev = emit_metrics(ctx, u)
            u = None
        if PEND is not None:
            ctx.STOP.set()
            PEND["th"].join()
            print("overlap: the rollout of update {} was stopped unlearnt at the end".format(PEND["upd"]), flush=True)
        save_checkpoint(ctx, os.path.join(ctx.out, "policy.pt"), ctx.elapsed0 + (time.time() - ctx.t_start) / 60)
        if ctx.update > upd0_ and ctx.update not in ctx.CHECKED:
            run_check(ctx, ctx.update)
    finally:
        for p in getattr(ctx, "pipes", ()):
            try:
                p.send(("close", None))
                p.close()
            except OSError:
                pass
        for proc in getattr(ctx, "procs", ()):
            proc.join(timeout=5)
        if getattr(ctx, "shm_pool", None) is not None:
            ctx.shm_pool.close()
        if getattr(ctx, "log", None) is not None:
            ctx.log.close()


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: python teacher/train/trainer30.py <the run's own file: docs/runs/<run>/run.toml> [<settings file>]")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
