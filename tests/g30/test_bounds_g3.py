"""(3.0g G3; CLAUDE.md rule 8; the card, section 4) The aim label's new bounds do what their names say (teacher/train/ppo_epoch30.py), on
made-up numbers, seconds:

 1. g30_mem_cap (_memory_cap): labels whose gradient on his memory is 4 times the usual pay's get an added term that leaves their gradient
    on his memory at 0.5 x the usual's (the cap), their gradient on the parts after his memory untouched; labels under the cap: no term.
 2. g30_aim_budget_turn / _pitch (_aim_budget): an output whose log-chance of the played values has fallen past its budget (against the
    played weights, weighted as kl_heads) stops at that minibatch and stays stopped for the update; one under it does not stop.

    python -m tests.g30.test_bounds_g3"""
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    from tests.d30 import common as C
    C.setup()
    import torch
    from teacher.train import ppo_epoch30 as PE
    torch.manual_seed(0)
    # 1. the memory cap
    z = torch.randn(5, 3, 8, requires_grad=True)             # (the parts before his memory)
    hs = torch.tanh(z)                                       # (his memory)
    head = torch.randn(8, requires_grad=True)                # (a part after his memory)
    a_, b_ = torch.randn(5, 3, 8), torch.randn(5, 3, 8)
    pg = (hs * a_).sum()
    sig = (hs * (b_ / b_.norm() * a_.norm() * 4.0)).sum() + (hs.detach() * head).sum()
    u = SimpleNamespace(G30_MEM=torch.zeros(4, dtype=torch.float64))
    ctx = SimpleNamespace(a=SimpleNamespace(g30_mem_cap=0.5))
    extra = PE._memory_cap(ctx, u, pg, sig, hs)
    g_sig = torch.autograd.grad(sig + extra, hs, retain_graph=True)[0]
    g_use = torch.autograd.grad(pg, hs, retain_graph=True)[0]
    g_head = torch.autograd.grad(sig + extra, head, retain_graph=True)[0]
    r = float(g_sig.norm() / g_use.norm())
    C.check(abs(r - 0.5) < 1e-5 and torch.allclose(g_head, hs.detach().sum((0, 1))) and float(u.G30_MEM[2]) == 1.0,
            "1. labels 4 x the usual pay's push on his memory are left at {:.6f} x it (the cap 0.5); the part after his memory gets their whole "
            "gradient; counted capped".format(r))
    sig2 = (hs * (b_ / b_.norm() * a_.norm() * 0.3)).sum()
    extra2 = PE._memory_cap(ctx, u, pg, sig2, hs)
    C.check(isinstance(extra2, float) and extra2 == 0.0 and float(u.G30_MEM[2]) == 1.0 and float(u.G30_MEM[3]) == 2.0,
            "1. labels at 0.3 x the usual's: no term added, not counted capped")
    # 2. the budget
    T, n, K = 4, 6, 61
    lpj = torch.zeros(T, n, 13)
    lg_t = torch.zeros(T, n, K)
    A = torch.zeros(T, n, 13, dtype=torch.long)
    ds = {3: torch.distributions.Categorical(logits=lg_t), 4: torch.distributions.Categorical(logits=torch.zeros(T, n, 35))}
    lpj[..., 3] = float(ds[3].log_prob(A[..., 3])[0, 0]) + 0.05   # (turn: its played value's log-chance fell 0.05 since the played weights)
    lpj[..., 4] = float(ds[4].log_prob(A[..., 4])[0, 0]) + 0.01   # (pitch: 0.01)
    u = SimpleNamespace(AIM_STOP=[None, None], AIM_MOVE=[0.0, 0.0], MB_I=3, LPJ_PX=lpj)
    ctx = SimpleNamespace(a=SimpleNamespace(g30_aim_budget_turn=0.03193, g30_aim_budget_pitch=0.02936))
    hm = [None] * 13
    st = PE._aim_budget(ctx, u, torch.arange(n), ds, A, hm, torch.ones(T, n))
    u.MB_I = 4
    st2 = PE._aim_budget(ctx, u, torch.arange(n), ds, A, hm, torch.ones(T, n))
    C.check(st == (True, False) and st2 == (True, False) and u.AIM_STOP == [3, None] and abs(u.AIM_MOVE[0] - 0.05) < 1e-6,
            "2. turn moved 0.05 against its budget 0.03193: stopped at minibatch {} and stays stopped; pitch moved {:.3f} against 0.02936: "
            "not stopped".format(u.AIM_STOP[0], u.AIM_MOVE[1]))
    C.finish()


if __name__ == "__main__":
    main()
