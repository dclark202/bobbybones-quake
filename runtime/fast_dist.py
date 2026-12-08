"""A categorical distribution over logits (log_softmax, gather): what the trainer and the checks draw and score with, in place of
torch.distributions.Categorical and its per-call argument checks. Nothing in the trainer or the checks makes a torch.distributions
object, so no process-wide switch is needed or set."""
import torch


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
        return torch.multinomial(p.reshape(-1, k), 1, True, generator=gen).T.reshape(self.batch_shape)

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
