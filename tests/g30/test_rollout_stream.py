"""(3.0g G1a item 4; CLAUDE.md rule 8) After the dice belong to the match the rollout draws nothing from torch's shared stream: the same
rollout played twice from the same start, once with torch's shared stream seeded 1 and once seeded 2, and the second time with another
thread drawing from the shared stream all through it (as the learner's randperm does while a rollout plays), gives the same games to the
bit: every action as played, the log-chances, the pay, the done flags, his memory at the end. Feeds the decision: may the learner keep its
own draws on torch's shared stream?

    python -m tests.g30.test_rollout_stream <run file>      (a tiny run folder made by teacher/train/start30.py; e.g. 2 workers, 4 matches,
                                                             128 steps)"""
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402


def one(run, seed, noisy):
    import torch
    from teacher.train import rollout30
    from teacher.train.ctx30 import TrainCtx
    from teacher.train.pre_rollout30 import pre_rollout
    from teacher.train.setup_heads30 import setup_heads
    from teacher.train.setup_layout30 import setup_layout
    from teacher.train.setup_league30 import setup_league
    from teacher.train.setup_net30 import setup_net
    ctx = TrainCtx(HERE=os.path.join(ROOT, "teacher", "train"), ROOT=ROOT)
    setup_layout(ctx, run, None)
    setup_net(ctx)
    setup_league(ctx)
    setup_heads(ctx)
    stop = threading.Event()
    drawn = [0]

    def learner_like():
        while not stop.is_set():
            torch.randperm(ctx.N)
            torch.rand(64)
            drawn[0] += 1
    th = threading.Thread(target=learner_like, daemon=True) if noisy else None
    try:
        RM = pre_rollout(ctx, 1)
        torch.manual_seed(seed)
        if th is not None:
            th.start()
        with torch.no_grad():
            R = rollout30.rollout(ctx, ctx.ACT, RM.get("opp_net", ctx.opp), ctx.CARRY, 1, RM["has_snaps"], RM["opp_ns"])
    finally:
        stop.set()
        if th is not None:
            th.join()
        for p in ctx.pipes:
            try:
                p.send(("close", None))
            except OSError:
                pass
        ctx.shm_pool.close()
    return {k: R[k].clone() for k in ("b_act", "b_logp", "b_rew", "b_done", "b_rl")} | dict(h=ctx.CARRY["h"].clone()), drawn[0]


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    run = sys.argv[1]
    a, _ = one(run, 1, False)
    b, n = one(run, 2, True)
    same = {k: torch.equal(a[k], b[k]) for k in a}
    C.check(all(same.values()) and n > 0, "the rollout with torch's shared stream seeded 1, and seeded 2 with another thread drawing from it "
            "({} draws of a randperm and 64 uniforms beside the rollout): {} frames x {} seats, equal to the bit: {}".format(
                n, a["b_act"].shape[0], a["b_act"].shape[1], same))
    C.finish()


if __name__ == "__main__":
    main()
