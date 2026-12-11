"""A categorical distribution over logits (log_softmax, gather): what the trainer and the checks draw and score with, in place of
torch.distributions.Categorical and its per-call argument checks. Nothing in the trainer or the checks makes a torch.distributions
object, so no process-wide switch is needed or set.

FastCat.sample with a generator, one row of odds, on the CPU (the server's and the checks' draw of one seat's output): torch.multinomial's
own way for one draw, argmax(p / q) with q from Exp(1) drawn from the same generator (ATen's multinomial, the fast path for one sample),
without multinomial's argument checks (each a wait on a number). The same draw from the same stream, to the bit: checked once a process
against torch.multinomial itself (fast_draw_agrees) before the first such draw; a torch whose multinomial draws otherwise turns the fast
draw off, said on the standard error, and every draw goes through torch.multinomial (tests/server/test_fast_paths.py pins it under the
image's torch). Every other draw (several rows, the card, no generator: the trainer's global stream) is torch.multinomial's."""
import sys

import torch

FAST_DRAW = None                                             # (None: not checked yet in this process; then True or False)


def fast_draw_agrees(n=2000, seed=20261210):
    """(agrees, draws) the fast draw against torch.multinomial in this process's torch: n one-row distributions (2 to 61 values, some
    values at odds of 0 or about 1e-30, as the masked outputs), each drawn by both from two generators seeded alike, the generators'
    states compared after. Its own generators only: no other random stream is touched"""
    g = torch.Generator().manual_seed(seed)
    ga, gb = torch.Generator().manual_seed(seed + 1), torch.Generator().manual_seed(seed + 1)
    for i in range(n):
        k = int(torch.randint(2, 62, (1,), generator=g))
        lg = torch.randn(1, k, generator=g) * float(torch.rand(1, generator=g) * 6.0)
        if i % 7 == 0:
            lg[0, int(torch.randint(0, k, (1,), generator=g))] = -1e4
        p = torch.softmax(lg, -1)
        if i % 11 == 0:
            p[0, int(torch.randint(0, k, (1,), generator=g))] = 0.0
        want = torch.multinomial(p, 1, True, generator=ga).reshape(-1)
        q = torch.empty_like(p).exponential_(1, generator=gb)
        got = (p / q).argmax(-1)
        if not torch.equal(want, got):
            return False, i + 1
    return bool(torch.equal(ga.get_state(), gb.get_state())), n


def fast_draw_on():
    """the fast draw's check, made once a process (see the module's note)"""
    global FAST_DRAW
    if FAST_DRAW is None:
        ok, n = fast_draw_agrees()
        FAST_DRAW = ok
        if not ok:
            sys.stderr.write("FAST DRAW OFF: under torch {} the draw argmax(p / Exp(1)) differs from torch.multinomial (draw {}); every draw "
                             "goes through torch.multinomial (runtime/fast_dist.py)\n".format(torch.__version__, n))
            sys.stderr.flush()
    return FAST_DRAW


class FastCat:
    """Drop-in replacement for torch.distributions.Categorical(logits=...) with zero validation overhead."""

    __slots__ = ("logits", "batch_shape", "_log_probs", "_probs")

    def __init__(self, logits):
        self.logits = logits
        self.batch_shape = logits.shape[:-1]
        self._log_probs = None
        self._probs = None

    @property
    def log_probs(self):
        lp = self._log_probs
        if lp is None:
            lp = torch.log_softmax(self.logits, dim=-1)
            self._log_probs = lp
        return lp

    @property
    def probs(self):
        p = self._probs
        if p is None:
            p = torch.softmax(self.logits, dim=-1)
            self._probs = p
        return p

    def sample(self, gen=None):
        p = self.probs
        k = p.shape[-1]
        p2 = p.reshape(-1, k)
        if gen is not None and p2.shape[0] == 1 and p2.device.type == "cpu" and fast_draw_on():
            q = torch.empty_like(p2).exponential_(1, generator=gen)     # (the fast draw: see the module's note)
            return (p2 / q).argmax(-1).reshape(self.batch_shape)
        return torch.multinomial(p2, 1, True, generator=gen).T.reshape(self.batch_shape)

    def log_prob(self, value):
        lp = self.log_probs
        v = value.long().unsqueeze(-1)
        if v.shape[:-1] != self.batch_shape:
            v, lp = torch.broadcast_tensors(v, lp)
            v = v[..., :1]
        return lp.gather(-1, v).squeeze(-1)

    def entropy(self):
        p = self.probs
        lp = self.log_probs.clamp(min=torch.finfo(self.log_probs.dtype).min)
        return -(p * lp).sum(-1)
