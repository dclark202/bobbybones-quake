"""Shared trainer state (TrainCtx) and host/device tensor transfer helpers for trainer30."""
import os
from types import SimpleNamespace

import torch

from runtime.fast_dist import FastCat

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


class LazyDists:
    """Lazy per-head FastCat / JumpCat builder for teacher losses."""

    def __init__(self, lg_, action_dims, v_head, jump_cat):
        self.parts = lg_.split(action_dims, -1)
        self.d = {}
        self._v_head = v_head
        self._jump_cat = jump_cat

    def __getitem__(self, j_):
        if j_ not in self.d:
            cls = self._jump_cat if j_ == self._v_head else FastCat
            self.d[j_] = cls(logits=self.parts[j_])
        return self.d[j_]

    def __len__(self):
        return len(self.parts)

    def __iter__(self):
        return (self[j_] for j_ in range(len(self.parts)))
