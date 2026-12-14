"""(3.0g G2) The trainer's own rollout with its copies (teacher/train/copies30g.py), no update learning: set up from a tiny run's file as the
trainer is (setup_layout, setup_net, setup_league, setup_heads: the copy slots marked), then rollouts one after another (pre_rollout,
rollout30.rollout), each one's result handed to a callback. Used by the copies' name tests (tests/g30/test_copies.py) and the cost's
measure (tests/g30/measure_copies_cost.py). On the CPU unless card=True."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def make(run, card=False, over=None):
    """the trainer's ctx set up from the run file (its [settings] and `over`'s settings on top: {name: value}) -> ctx"""
    if not card:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from teacher.train.ctx30 import TrainCtx
    from teacher.train import settings30
    from teacher.train.setup_heads30 import setup_heads
    from teacher.train.setup_layout30 import setup_layout
    from teacher.train.setup_league30 import setup_league
    from teacher.train.setup_net30 import setup_net
    if over:
        load0 = settings30.run_file

        def run_file(path, a):
            R = load0(path, a)
            for k, v in over.items():
                if k not in a:
                    raise KeyError(k)
                a._set(k, v)                                 # (the settings' own setter: a value for this process only)
            return R
        settings30.run_file = run_file
    ctx = TrainCtx(HERE=os.path.join(ROOT, "teacher", "train"), ROOT=ROOT)
    setup_layout(ctx, run, None)
    setup_net(ctx)
    setup_league(ctx)
    setup_heads(ctx)
    return ctx


def rollouts(ctx, n, each=None, frame_hook=None):
    """n rollouts one after another (no learning between them); each(k, R) after rollout k; frame_hook(ctx, rs, t, out) after each frame's
    networks and draw (out: run_net_and_draw_step's return) -> the last R"""
    import torch
    from teacher.train import rollout30
    from teacher.train.pre_rollout30 import pre_rollout
    orig = rollout30.run_net_and_draw_step
    if frame_hook is not None:
        def wrapped(ctx_, rs, net, onet, upd, t, has_snaps, opp_ns):
            out = orig(ctx_, rs, net, onet, upd, t, has_snaps, opp_ns)
            frame_hook(ctx_, rs, t, out)
            return out
        rollout30.run_net_and_draw_step = wrapped
    R = None
    try:
        for k in range(n):
            ctx.update = k + 1
            RM = pre_rollout(ctx, k + 1)
            with torch.no_grad():
                R = rollout30.rollout(ctx, ctx.ACT, RM.get("opp_net", ctx.opp), ctx.CARRY, k + 1, RM["has_snaps"], RM["opp_ns"])
            if each is not None:
                each(k, R)
    finally:
        rollout30.run_net_and_draw_step = orig
    return R


def close(ctx):
    for p in ctx.pipes:
        try:
            p.send(("close", None))
        except OSError:
            pass
    if getattr(ctx, "shm_pool", None) is not None:
        ctx.shm_pool.close()
