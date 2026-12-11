"""(3.0d, CARD D, DETAILS 1) The aim's draw with a memory: one draw function for an ordered output (the turn's 61 steps, the pitch's
35), for the trainer (torch), the checks and the server (numpy). One body per function: each works on numpy arrays and on torch
tensors alike (the few calls that differ are chosen by the argument's kind), so the two can never drift apart.

Per seat and per axis a lean z, over time spread as a standard bell curve:
    z = r * z_before + sqrt(1 - r * r) * fresh,      r = exp(-25 ms / memory)       (memory 0: r = 0, a fresh roll every frame)
A new life or a new round starts with a fresh z (reset). u = the standard bell curve's share below z (between 0 and 1). His odds for
the steps are laid side by side from the leftmost step to the rightmost, each as wide as its odds; the step u falls in plays: the
first step whose cumulative odds reach u (a step with no odds never plays). Since z is a standard bell curve at every frame, u is
spread evenly between 0 and 1 at every frame, and each frame's step is an exact draw from that frame's odds, whatever the memory.

The per-player setting: AIM_DICE_MEMORY_MS (milliseconds; 0 = fresh dice), in the per-player block, saved with the network."""
import math

import numpy as np

FRAME_MS = 25.0


def _torch(x):
    return type(x).__module__.startswith("torch")


def keep_share(memory_ms, frame_ms=FRAME_MS):
    """r: the share of the lean kept from one frame to the next; 0 for a memory of 0 (a fresh roll)"""
    m = float(memory_ms)
    return 0.0 if m <= 0.0 else math.exp(-float(frame_ms) / m)


def lean_step(z_before, fresh, r, reset=None):
    """the lean of this frame from the one before: r * z_before + sqrt(1 - r^2) * fresh, and fresh itself where reset (a new life or
    round) is set. Arrays or tensors of one shape (any shape: seats, or seats x 2 axes); r a number"""
    r = float(r)
    z = r * z_before + math.sqrt(max(0.0, 1.0 - r * r)) * fresh
    if reset is None:
        return z
    if _torch(z):
        import torch
        return torch.where(reset.bool(), fresh, z)
    return np.where(np.asarray(reset, bool), fresh, z)


def share_below(z):
    """u: the share of a standard bell curve below z"""
    if _torch(z):
        import torch
        return torch.special.ndtr(z.double())
    z = np.asarray(z, np.float64)                             # (not scipy.special: the pinned Anaconda's scipy.special does not load
    return _ERFC(-z * _R2).astype(np.float64) * 0.5            # under its numpy, "numpy.dtype size changed")


_R2 = 1.0 / math.sqrt(2.0)
_ERFC = np.frompyfunc(math.erfc, 1, 1)


def odds(logits):
    """the odds of each step from the scores, in float64 [..., steps]"""
    if _torch(logits):
        import torch
        return torch.softmax(logits.double(), -1)
    lg = np.asarray(logits, np.float64)
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def pick(p, u):
    """the step u falls in when the odds p [..., steps] are laid side by side from the first step to the last: the first step whose
    cumulative odds reach u and that has odds of its own. The cumulative odds are divided by their total, so the last step with odds
    ends at exactly 1 and every u in [0, 1] falls in a step -> [...] int64"""
    if _torch(p):
        import torch
        cs = torch.cumsum(p, -1)
        cs = cs / cs[..., -1:]
        hit = (cs >= u.to(cs.dtype)[..., None]) & (p > 0)
        return torch.argmax(hit.to(torch.uint8), -1)
    cs = np.cumsum(p, -1)
    cs = cs / cs[..., -1:]
    hit = (cs >= np.asarray(u, np.float64)[..., None]) & (p > 0)
    return np.argmax(hit, -1).astype(np.int64)


def draw(logits, z):
    """the step played for scores logits [..., steps] and the lean z [...]"""
    return pick(odds(logits), share_below(z))


class Lean:
    """the leans of a set of seats, one per axis (turn, pitch), kept between frames (numpy or torch, as its first values are)"""

    AXES = ("turn", "pitch")

    def __init__(self, z0):
        self.z = z0                                           # [seats, 2]: a standard bell-curve number per seat and axis

    @classmethod
    def fresh(cls, seats, rng=None, generator=None, device=None):
        """a fresh lean for every seat: numpy (rng: a numpy Generator) or torch (generator: a torch.Generator; or torch's own stream)"""
        if rng is not None:
            return cls(rng.standard_normal((seats, 2)))
        import torch
        return cls(torch.randn((seats, 2), generator=generator, device=device, dtype=torch.float64))

    def draw(self, turn_logits, pitch_logits, fresh, r, reset=None):
        """this frame's turn and pitch steps: the leans moved one frame (fresh [seats, 2], a fresh bell-curve number per seat and
        axis; reset [seats]: a new life or round) and the steps drawn through them -> (turn step [seats], pitch step [seats])"""
        rs = None if reset is None else (reset[:, None].expand(-1, 2) if _torch(fresh) else np.repeat(np.asarray(reset, bool)[:, None], 2, 1))
        self.z = lean_step(self.z, fresh, r, rs)
        return draw(turn_logits, self.z[:, 0]), draw(pitch_logits, self.z[:, 1])
