"""The trainer's state objects, named once here, and the helpers that move tensors between the host and the card.

The trainer passes four objects from module to module; each module's docstring says which it reads and writes:
  ctx  TrainCtx, the run: settings (`a`), the game module (`E_`), the network (`pol`) and its rollout copy (`ACT`), the league
       (`opp`, `snaps`, `anchors`), the optimizers, the workers' pipes and shared memory, the layouts read from the save, the gates
       in force (the brain token's, the rule fade's, the turn's opening), the rings of states the side lessons learn from. Made by
       setup_layout30 / setup_net30 / setup_league30 / setup_heads30 at the start; lives for the process.
  C    ctx.CARRY, the carry from one rollout to the next: every seat's inputs, memories (h, h_opp), the brain's and the item
       picker's state, the held draw (hd), the plan (pl, pj), the fight part's per-seat state (fg), the fingers and the aim's leans,
       and the gates the next rollout plays at. Read at a rollout's start (rollout_step30.init_rollout_state), written at its end
       (rollout30.rollout).
  rs   a SimpleNamespace, one rollout's working state (rollout_step30.init_rollout_state): its buffers [T, N, ...] (b_*), the carry
       unpacked, the per-frame counters. Lives for one rollout.
  R    the dict a rollout returns to its update: the buffers (b_*), the counters and the gates as played (rollout30.rollout).
  u    a SimpleNamespace, one update's learning state (ppo_prep30.prep_update): R unpacked, the proximal pass, the advantages,
       the labels, the accumulators the record reads. Lives for one update."""
import os
from types import SimpleNamespace

import torch


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DT_MIN = 0.025 / 60.0
OBS_FREEZE = 2e9


class TrainCtx(SimpleNamespace):
    """Explicit state container passed across trainer30 modules."""


def require(ok, reason):
    """A start or resume that does not fit 3.0d's configuration stops here with its reason (never an assert: those can be off)."""
    if not ok:
        raise SystemExit("NOT STARTED: " + reason)


def FV_(t_):
    """Leave scalar counter on device in float64."""
    return t_.detach().double()


def up_(ctx, x_):
    """Transfer a host tensor to device from pinned memory when PIN is enabled."""
    return (x_.pin_memory() if ctx.PIN else x_).to(ctx.dev, non_blocking=ctx.PIN)


def BC_(y_, w_, n_):
    """Sum weighted counts by class on the tensor's own device."""
    return torch.zeros(n_, dtype=torch.float64, device=y_.device).index_add_(0, y_, w_)


def HC_(t_):
    """Keep counter tensor on device (no host sync)."""
    return t_


def hchunk(ctx, chunk):
    """Host indices for a minibatch chunk, reusing the cached epoch copy when available."""
    return ctx.CHK_[0] if (ctx.CHK_[1] is chunk) else chunk.cpu()


def hsel(ctx, src, dim, chunk, ih_=None):
    """Gather rows of `src` along `dim` for `chunk` onto `ctx.dev` via pinned staging if on CPU."""
    if src.device == ctx.dev:
        return src.index_select(dim, chunk)
    ih_ = hchunk(ctx, chunk) if ih_ is None else ih_
    sh_ = list(src.shape)
    sh_[dim] = len(ih_)
    b_ = torch.empty(sh_, dtype=src.dtype, pin_memory=ctx.PIN)
    torch.index_select(src, dim, ih_, out=b_)
    return b_.to(ctx.dev, non_blocking=ctx.PIN)


def legs_x_of(ctx, b_lx, chunk):
    """Movement branch inputs for `chunk`, cached per minibatch."""
    if ctx.XL_[0] is chunk:
        return ctx.XL_[1]
    x_ = hsel(ctx, b_lx, 1, chunk)
    ctx.XL_[:] = [chunk, x_]
    return x_
