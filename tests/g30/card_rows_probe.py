"""(3.0g G2) On the graphics card at the full size's batch: does a seat's network step give the same bits whatever its place in the batch
and whatever the batch's size? (A copy of a match is exact on the card only if so.) The trainer's own set-up and first frame (the run file's
workers and matches, the networks on the card): his network's step's arguments of that frame (every argument by name, as rollout_step30
calls ctx.ACT.step) tiled to --rows rows; the step run on the tiled batch; every tile's scores, value and memory against the first tile's
and against the step on the frame's own batch, to the bit. Feeds the decision: may the full-size trainer play copies on the card?

    python -m tests.g30.card_rows_probe <run file> [--rows 10080]"""
import argparse
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rows", type=int, default=10080)
    a = ap.parse_args()
    from tests.d30 import common as C
    C.setup()
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    import torch
    from tests.g30 import copies_drive as D
    ctx = D.make(a.run, card=True)
    ctx.G30 = None
    from teacher.train import rollout30
    from teacher.train.pre_rollout30 import pre_rollout
    cap = {}
    stop = threading.Event()
    step0 = ctx.ACT.step

    def step_seen(x, h, **kw):
        if "args" not in cap:
            cap["args"] = dict(x=x, h=h, **kw)
            stop.set()
        return step0(x, h, **kw)
    ctx.ACT.step = step_seen
    try:
        ctx.update = 1
        RM = pre_rollout(ctx, 1)
        with torch.no_grad():
            rollout30.rollout(ctx, ctx.ACT, RM.get("opp_net", ctx.opp), ctx.CARRY, 1, RM["has_snaps"], RM["opp_ns"], stop=stop)
    finally:
        ctx.ACT.step = step0
        D.close(ctx)
    A = cap["args"]
    N = ctx.N
    k = max(1, a.rows // N)

    def tile(v):
        if torch.is_tensor(v) and v.ndim and v.shape[0] == N:
            return v.repeat((k,) + (1,) * (v.ndim - 1))
        if isinstance(v, tuple):
            return tuple(tile(x) for x in v)
        return v
    with torch.no_grad():
        lg1, v1, h1 = ctx.ACT.step(**{kk: vv for kk, vv in A.items()})
        T = {kk: tile(vv) for kk, vv in A.items()}
        lgk, vk, hk = ctx.ACT.step(**T)
    dev = str(lg1.device)
    out = dict(device=dev, name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, seats=N, tiles=k, rows=N * k)
    for nm, a1, ak in (("scores", lg1, lgk), ("value", v1, vk), ("memory", h1, hk)):
        ak = ak.reshape((k, N) + tuple(ak.shape[1:]))
        same_tiles = all(torch.equal(ak[0], ak[i]) for i in range(1, k))
        same_batch = torch.equal(ak[0], a1)
        big = float((ak.double() - a1.double()[None]).abs().max())
        out[nm] = dict(every_tile_equal=same_tiles, equal_to_own_batch=same_batch, largest_difference=big)
    print(json.dumps(out, indent=1))
    ok = all(out[nm]["every_tile_equal"] for nm in ("scores", "value", "memory"))
    C.check(dev.startswith("cuda"), "the step ran on the card ({})".format(dev))
    C.check(ok, "every copy of a seat in a batch of {} rows gives the same bits (scores, value, memory)".format(N * k))
    print("info  equal to the step on the frame's own batch of {}: scores {}, value {}, memory {}".format(
        N, out["scores"]["equal_to_own_batch"], out["value"]["equal_to_own_batch"], out["memory"]["equal_to_own_batch"]))
    C.finish()


if __name__ == "__main__":
    main()
