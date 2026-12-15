"""(3.0g G3, H1; CLAUDE.md rule 8; the card, section 4; BUILD.md "The second build", H1) The aim label's bounds and the policy's rows' rules
do what their names say (teacher/train/ppo_epoch30.py, cf_loss30f.py), on made-up numbers and 3.0g's start network, seconds:

 1. The memory caps, each on its own (_memory_cap; g30_mem_cap for the aim label, g30_mem_cap_credit for the credit terms): a label whose
    gradient on his memory is 4 times the usual pay's gets an added term that leaves its gradient on his memory at its cap x the usual's
    (0.5 for the aim label, 0.25 for the credit terms), its gradient on the parts after his memory untouched; one under its cap: no term;
    the readouts hold each one's push before and after its cap.
 2. The budget on a window of the update's minibatches (_aim_budget; g30_aim_budget_turn / _pitch, g30_aim_budget_window, 3 here): no
    test before the window is full (a first minibatch at 0.05 alone does not stop turn); the windowed weighted means 0.0125, 0.01 leave it
    running, 0.035 stops it there for the rest of the update; pitch under its budget does not stop.
 3. The one-axis fault (cf_loss30f.signal_loss, Level): with pitch stopped, the level's usual push U is the usual pay's on the turn scores
    alone (not on both), its own push S on turn alone; the label is counted as having run on turn and not on pitch.
 4. The aim pull runs where the label ran (_f30_decays, _aim_pull_rows): label on turn only: the final layers' turn rows and the hidden
    layers pulled, the pitch rows not; on neither: no aim layer moves; the pull lr x g30_aim_pull x the distance (to float32 rounding).
 5. The frozen weapon key rows (freeze_rows): after a backward pass their gradient is zero and every other row of the policy's last layer
    keeps its own.

    python -m tests.g30.test_bounds_g3"""
import os
import sys
import types
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    from tests.d30 import common as C
    C.setup()
    import numpy as np
    import torch
    from teacher.train import cf_loss30f as CF
    from teacher.train import ppo_epoch30 as PE
    torch.manual_seed(0)
    # 1. the memory caps
    z = torch.randn(5, 3, 8, requires_grad=True)             # (the parts before his memory)
    hs = torch.tanh(z)                                       # (his memory)
    head = torch.randn(8, requires_grad=True)                # (a part after his memory)
    a_, b_ = torch.randn(5, 3, 8), torch.randn(5, 3, 8)
    pg = (hs * a_).sum()
    u = SimpleNamespace(G30_MEM=torch.zeros(2, 5, dtype=torch.float64))
    ctx = SimpleNamespace(a=SimpleNamespace(g30_mem_cap=0.5, g30_mem_cap_credit=0.25))
    for slot, cap in ((0, 0.5), (1, 0.25)):
        sig = (hs * (b_ / b_.norm() * a_.norm() * 4.0)).sum() + (hs.detach() * head).sum()
        extra = PE._memory_cap(ctx, u, pg, sig, hs, cap, slot)
        g_sig = torch.autograd.grad(sig + extra, hs, retain_graph=True)[0]
        g_use = torch.autograd.grad(pg, hs, retain_graph=True)[0]
        g_head = torch.autograd.grad(sig + extra, head, retain_graph=True)[0]
        r = float(g_sig.norm() / g_use.norm())
        m = u.G30_MEM[slot]
        C.check(abs(r - cap) < 1e-5 and torch.allclose(g_head, hs.detach().sum((0, 1))) and float(m[3]) == 1.0
                and abs(float(m[0] / m[2]) - 4.0) < 1e-5 and abs(float(m[1] / m[2]) - cap) < 1e-5,
                "1. {}: a push 4 x the usual pay's on his memory left at {:.6f} x it (its cap {}); the part after his memory gets its whole "
                "gradient; readouts before {:.4f}, after {:.4f}, counted capped".format(("the aim label", "the credit terms")[slot], r, cap,
                                                                                       float(m[0] / m[2]), float(m[1] / m[2])))
    sig2 = (hs * (b_ / b_.norm() * a_.norm() * 0.2)).sum()
    extra2 = PE._memory_cap(ctx, u, pg, sig2, hs, 0.25, 1)
    C.check(isinstance(extra2, float) and extra2 == 0.0 and float(u.G30_MEM[1, 3]) == 1.0 and float(u.G30_MEM[1, 4]) == 2.0,
            "1. the credit terms at 0.2 x the usual's (cap 0.25): no term added, not counted capped")
    # 2. the budget on a window of minibatches (window 3 here)
    T, n = 4, 6
    A = torch.zeros(T, n, 13, dtype=torch.long)
    ds = {3: torch.distributions.Categorical(logits=torch.zeros(T, n, 61)), 4: torch.distributions.Categorical(logits=torch.zeros(T, n, 35))}
    l3, l4 = float(ds[3].log_prob(A[..., 3])[0, 0]), float(ds[4].log_prob(A[..., 4])[0, 0])
    u = SimpleNamespace(AIM_STOP=[None, None], AIM_MOVE=[0.0, 0.0], AIM_WIN=[[], []], AIM_WMAX=[0.0, 0.0], AIM_MB_MAX=[0.0, 0.0], MB_I=0)
    ctx = SimpleNamespace(a=SimpleNamespace(g30_aim_budget_turn=0.03193, g30_aim_budget_pitch=0.02936, g30_aim_budget_window=3))
    hm = [None] * 13
    seq = []
    for i, (kt, w) in enumerate(((0.05, 1.0), (0.0, 2.0), (0.0, 1.0), (0.04, 1.0), (0.05, 2.0), (0.04, 1.0))):
        lpj = torch.zeros(T, n, 13)
        lpj[..., 3] = l3 + kt                                # (turn: its played value's log-chance fell kt since the played weights)
        lpj[..., 4] = l4 + 0.01                              # (pitch: 0.01)
        u.LPJ_PX, u.MB_I = lpj, i
        seq.append((PE._aim_budget(ctx, u, torch.arange(n), ds, A, hm, torch.full((T, n), w))[0], round(u.AIM_MOVE[0], 5)))
    # windows: (0.05x1 + 0 + 0)/4 = 0.0125 at minibatch 2; (0+0+0.04)/4 = 0.01 at 3; (0+0.04+0.1)/4 = 0.035 at 4: stops at 4
    C.check([s_[0] for s_ in seq] == [False, False, False, False, True, True] and u.AIM_STOP == [4, None]
            and abs(seq[2][1] - 0.0125) < 1e-5 and abs(seq[3][1] - 0.01) < 1e-5 and abs(seq[4][1] - 0.035) < 1e-5
            and abs(u.AIM_WMAX[0] - 0.035) < 1e-5 and abs(u.AIM_MB_MAX[0] - 0.05) < 1e-5 and u.AIM_STOP[1] is None,
            "2. the budget on a window of 3 minibatches: a first minibatch at 0.05 alone does not stop turn (no test before the window is "
            "full); windowed means {}; stopped at minibatch {} (largest windowed mean {:.4f}); pitch {:.3f} not stopped".format(
                [s_[1] for s_ in seq], u.AIM_STOP[0], u.AIM_WMAX[0], u.AIM_MOVE[1]))
    # 3. the one-axis fault
    import cf_common  # noqa: F401  (cf_common first: it brings in its parts)
    import cf_aim
    nt, np_ = cf_aim.NT, cf_aim.NP
    T, n = 3, 4
    Zt = torch.randn(T, n, nt, requires_grad=True)
    Zp = torch.randn(T, n, np_, requires_grad=True)
    P = {3: torch.softmax(Zt, -1), 4: torch.softmax(Zp, -1)}
    A = torch.zeros(T, n, 13, dtype=torch.long)
    A[..., 3], A[..., 4] = nt // 2, np_ // 2
    one = torch.ones(T, n)
    hits = np.zeros((2, nt, np_), np.uint8)
    hits[:, nt // 2 + 5, np_ // 2 + 2] = 1
    rows = dict(t=torch.tensor([0, 1]), i=torch.tensor([0, 2]), et=torch.zeros(2, nt), ep=torch.zeros(2, np_),
                hits=torch.from_numpy(hits).float(), weapon=torch.tensor([2, 1]))
    a_lp = torch.randn(T, n)
    X = dict(P=P, r={3: one.clone(), 4: one.clone()}, A=A, hm1={3: one, 4: one}, wgt=one, wsum=torch.tensor(float(T * n)),
             a_lp=a_lp, rows=dict(aim=rows), adds=dict(aim=torch.cat([Zt, Zp], -1)))
    acc = CF.Pushes()
    lev = CF.Level(1.0, 1e6, 0)
    CF.signal_loss(SimpleNamespace(f30_cap=1e9), SimpleNamespace(clip=0.2), X, acc, lev, stop=(False, True))
    mk = torch.zeros(T, n)
    mk[0, 0] = mk[1, 2] = 1.0
    ut = CF.usual_grad(a_lp, P[3].detach(), A[..., 3], one) * mk[..., None]
    up = CF.usual_grad(a_lp, P[4].detach(), A[..., 4], one) * mk[..., None]
    U = lev.st["aim"]["U"]
    C.check(abs(U - float(ut.norm())) < 1e-6 and abs(U - float(torch.cat([ut, up], -1).norm())) > 1e-3 and acc.ran == (True, False),
            "3. pitch stopped: the level's U {:.6f} = the usual pay's push on turn alone {:.6f} (both {:.6f}); ran (turn, pitch) {}".format(
                U, float(ut.norm()), float(torch.cat([ut, up], -1).norm()), acc.ran))
    # 4. the aim pull where the label ran; 5. the frozen rows
    from teacher import policy_check as PC
    from teacher.train import setup_net30 as SN
    path = os.path.join(C.main_checkout(), "data", "runs", "start_30g_b_from_30d", "policy.pt")
    ck = torch.load(path, weights_only=False, map_location="cpu")
    net = PC.net_of(ck)
    PC.load_net(net, ck["model"])
    lr = 1e-3
    opt = torch.optim.SGD(list(net.parameters()), lr=lr)
    anchor = {n_: p_.detach().clone() for n_, p_ in net.named_parameters()
              if n_.startswith(SN.F30_PULL_PFX + SN.G30_AIM_PULL_PFX + SN.G30_FIRE_PULL_PFX)}
    for n_ in ("pi.weight", "pi.bias"):
        anchor[SN.G30_PI_ANCHOR[n_]] = getattr(net.pi, n_.split(".")[1]).detach()[SN.PI_AIM_ROWS].clone()
    a = types.SimpleNamespace(g30_aim_pull=0.2, f30_read_pull=0.01, g30_chooser_pull=0.2, f30_readout_decay=0.01, f30_weapon_decay=0.01,
                              g30_fire_pull=0.2, g30_pi_aim_pull=0.2)
    ctx = types.SimpleNamespace(a=a, pol=net, opt=opt, F30_ANCHOR=anchor)
    names = [n_ for n_, _ in net.named_parameters() if n_.startswith(SN.G30_AIM_PULL_PFX)]
    with torch.no_grad():
        for n_ in names:
            net.get_parameter(n_).add_(torch.randn_like(net.get_parameter(n_)) * 0.05)
    res = {}
    for ran in ((True, False), (False, False)):
        before = {n_: net.get_parameter(n_).detach().clone() for n_ in names}
        PE._f30_decays(ctx, SimpleNamespace(F30_WSHARE=torch.zeros(9, dtype=torch.float64), AIM_RAN=ran))
        mv = {n_: (net.get_parameter(n_).detach() - before[n_]) for n_ in names}
        want = {n_: -lr * 0.2 * (before[n_] - anchor[n_]) for n_ in names}
        if ran == (True, False):
            for n_ in ("move_aim.aim.2.weight", "move_aim.aim.2.bias"):
                want[n_][nt:] = 0.0
            for n_ in ("move_aim.wrow.aim_w", "move_aim.wrow.aim_b"):
                want[n_][:, nt:] = 0.0
        else:
            want = {n_: torch.zeros_like(v_) for n_, v_ in want.items()}
        res[ran] = max(float((mv[n_] - want[n_]).abs().max()) for n_ in names)
        pitch_still = float(mv["move_aim.aim.2.weight"][nt:].abs().max())
        turn_moved = float(mv["move_aim.aim.2.weight"][:nt].abs().max())
        res[ran] = (res[ran], pitch_still, turn_moved)
    C.check(res[(True, False)][0] < 1e-7 and res[(True, False)][1] == 0.0 and res[(True, False)][2] > 0.0 and res[(False, False)][0] == 0.0,
            "4. the aim pull: label on turn only: largest difference from the rule {:.1e}, the pitch rows moved {:.1e}, the turn rows {:.1e}; "
            "on neither: largest move {:.1e}".format(res[(True, False)][0], res[(True, False)][1], res[(True, False)][2], res[(False, False)][0]))
    x = torch.randn(7, 512)
    net.zero_grad()
    (net.pi(x) * torch.randn(7, 145)).sum().backward()
    g0 = net.pi.weight.grad.clone()
    PE.freeze_rows(net)
    gw, gb = net.pi.weight.grad, net.pi.bias.grad
    C.check(float(gw[107:117].abs().max()) == 0.0 and float(gb[107:117].abs().max()) == 0.0 and torch.equal(gw[:107], g0[:107])
            and torch.equal(gw[117:], g0[117:]) and float(g0[107:117].abs().max()) > 0,
            "5. the frozen weapon key rows: their gradient 0 after a backward pass ({:.2e} before), every other row's kept".format(
                float(g0[107:117].abs().max())))
    C.finish()


if __name__ == "__main__":
    main()
