"""(3.0g G3; CLAUDE.md rule 8; BUILD.md G3 item 5 and "G3, the credit term") The credit term (teacher/train/credit30g.py) against a hand
computation on made-up moments, and the options' values against their parts:

 1. A weapon moment: he holds the machine gun (the real match's option, "press nothing" and its key summed as one option), owns the
    lightning gun and the railgun (copies), lacks the rocket launcher (a gift: no part in the term). The push on each of the weapon key's
    ten scores is his chance now of that value x (its option's value less the played options' average under his summed chances, not
    renormalised to one) / the advantage's spread / the minibatch's frames; zero on the rocket key and on every value of no played option;
    the summed push sum_k P_k A_k zero.
 2. A click fire moment (fire, does not fire) and a strafe moment (three options), the same rule.
 3. The gate: the real match's option's chance now past (1 + clip) x its chance at the played weights while the term raises it: no push.
 4. The cap: a push over cap x the usual pay's push on the same output is scaled down to it.
 5. The options' values: q_values = the pay + the discount x the critic's value at the option's end, with the long share (long_c x (long
    - short)) added; a round's end inside (discount 0) takes no value.
 6. The worth lesson's rows: each main weapon played less the best option he owned.

    python -m tests.g30.test_credit"""
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    import torch
    from teacher.train import credit30g as CR
    from teacher.train.draw30 import OFFS
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            fails.append(what)
    torch.manual_seed(1)
    T, n, A = 6, 2, OFFS[-1]
    MG, LG, RG, RL = 3, 2, 1, 0
    # three moments on seat 0 (frames 1, 3, 4) and the record the rollout gives
    rec = dict(kind=torch.tensor([0, 1, 2], dtype=torch.int8), seat=torch.tensor([0, 0, 1]), t=torch.tensor([1, 3, 4]),
               opt=torch.tensor([[MG, LG, RG, RL], [1, 0, -1, -1], [1, 0, 2, -1]], dtype=torch.int8),
               oseat=torch.tensor([[0, 2, 4, 6], [0, 2, -1, -1], [1, 3, 5, -1]]),
               length=torch.tensor([[2, 2, 2, 2], [1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.int16),
               owned=torch.tensor([[True, True, True, False], [True, True, False, False], [True, True, True, False]]),
               held=torch.tensor([MG, RL, LG], dtype=torch.int8),
               pay1=torch.tensor([[0.5, 0.2, -0.1, 0.9], [0.1, -0.2, 0.0, 0.0], [0.0, 0.3, -0.3, 0.0]], dtype=torch.float64),
               pay2=torch.zeros(3, 4, 2, dtype=torch.float64), disc1=torch.ones(3, 4, dtype=torch.float64),
               disc2=torch.ones(3, 4, 2, dtype=torch.float64))
    rec["disc1"][0, 1] = 0.0                                  # (a round's end inside the lightning gun's copy)
    rec["disc2"][0, 1] = 0.0
    u = SimpleNamespace(G30=dict(rec=rec), long_c=0.5, b_aux=None, b_truth=None)
    u.CR = CR.records(u)

    class Crit:                                              # (a made-up critic: its value by the option's seat)
        def values(self, aux, truth, t, seat):
            s = torch.as_tensor(seat).double()
            return torch.stack([0.1 * s, 0.01 * s, 0.03 * s], -1)
    ctx = SimpleNamespace(CRITIC=Crit(), N=8, clip=0.2, a=SimpleNamespace(g30_credit_cap=1e9, f30_efp_w=1.0),
                          CHK_=[torch.arange(8), None])
    CR.q_values(ctx, u)
    want = rec["pay1"] + rec["disc1"] * 0.1 * rec["oseat"].double() + 0.5 * (
        rec["disc2"][..., 1] * 0.03 * rec["oseat"].double() - rec["disc2"][..., 0] * 0.01 * rec["oseat"].double())
    ok = rec["opt"] >= 0
    check(bool(torch.allclose(u.CR["Q"][ok], want[ok])), "5. the options' values: pay + discount x the critic's value at the end, the long "
          "share added (long_c 0.5); the lightning copy's round ended inside: its value its pay alone ({:.3f})".format(float(u.CR["Q"][0, 1])))
    # the scores: a minibatch of seats 0 and 1 (the whole made-up game)
    lg = torch.randn(T, n, A, dtype=torch.float32, requires_grad=True)
    u.b_act = torch.zeros(T, n, 13, dtype=torch.long)
    ctx.CHK_ = [torch.arange(n), None]
    ctx.N = n
    u.CR["seat"] = torch.tensor([0, 0, 1])
    with torch.no_grad():
        for i in range(3):
            j = CR.KIND_OUT[int(rec["kind"][i])]
            P = torch.softmax(lg[rec["t"][i], u.CR["seat"][i], OFFS[j]:OFFS[j + 1]].double(), -1)
            u.CR["pprox"][i] = CR.option_chance(P[None], u.CR["keys"][i:i + 1])[0]
    a_lp = torch.ones(T, n)
    hm = [None] * 13
    acc = CR.Acc()
    sd, wsum = 1.7, 40.0
    loss = CR.loss(ctx, u, torch.arange(n), lg, a_lp, hm, sd, wsum, acc)
    g = torch.autograd.grad(loss, lg)[0].double()
    for i, name in ((0, "1. weapon"), (1, "2. click fire"), (2, "2. strafe")):
        j = CR.KIND_OUT[int(rec["kind"][i])]
        z = lg[rec["t"][i], u.CR["seat"][i], OFFS[j]:OFFS[j + 1]].detach().double()
        p = torch.softmax(z, -1)
        keys, live, Q = u.CR["keys"][i], u.CR["live"][i], u.CR["Q"][i]
        Pk = torch.tensor([float(sum(p[x] for x in keys[k] if x >= 0)) if live[k] else 0.0 for k in range(4)], dtype=torch.float64)
        Qbar = float((Pk * Q).sum() / Pk.sum())
        hand = torch.zeros_like(p)
        for k in range(4):
            if live[k]:
                for x in keys[k]:
                    if x >= 0:
                        hand[x] = p[x] * (float(Q[k]) - Qbar) / sd / wsum
        got = -g[rec["t"][i], u.CR["seat"][i], OFFS[j]:OFFS[j + 1]]
        err = float((got - hand).abs().max())
        extra = ""
        if i == 0:
            extra = "; keep = keys 0 and {} summed (push on key 0 {:.2e}, on key 4 {:.2e}); the rocket key (a gift) {:.1e}".format(
                MG + 1, float(got[0]), float(got[MG + 1]), float(got[RL + 1]))
            ok_extra = float(got[RL + 1]) == 0.0 and float(got[0]) != 0.0 and all(float(got[x]) == 0.0 for x in (5, 6, 7, 8, 9))
        else:
            ok_extra = True
        zs = float((Pk * (Q - Qbar)).sum())
        check(err < 1e-9 and ok_extra and abs(zs) < 1e-12, "{} moment: the push on each score against the hand computation, largest "
              "difference {:.1e}; sum_k P_k A_k {:.1e}{}".format(name, err, zs, extra))
    # 3. the gate
    u.CR["pprox"][0, 0] = u.CR["pprox"][0, 0] / 2.0          # (the real option's chance now twice its played: past 1 + clip)
    with torch.no_grad():
        j = 6
        z = lg[1, 0, OFFS[j]:OFFS[j + 1]].double()
        p = torch.softmax(z, -1)
        a_real = float(u.CR["Q"][0, 0]) - float((CR.option_chance(p[None], u.CR["keys"][:1])[0] * u.CR["live"][0] * u.CR["Q"][0]).sum()
                                                 / (CR.option_chance(p[None], u.CR["keys"][:1])[0] * u.CR["live"][0]).sum())
    acc = CR.Acc()
    loss = CR.loss(ctx, u, torch.arange(n), lg, a_lp, hm, sd, wsum, acc)
    g = torch.autograd.grad(loss, lg)[0]
    gw = float(g[1, 0, OFFS[6]:OFFS[7]].abs().sum())
    check((a_real > 0 and gw == 0.0 and acc.d["weapon"]["gated"] == 1) or (a_real <= 0 and gw > 0.0),
          "3. the gate: the real option's chance now twice its played one with the term raising it (A_real {:.3f}): the moment's push "
          "{:.1e}, gated {}".format(a_real, gw, acc.d["weapon"]["gated"]))
    # 4. the cap
    u.CR["pprox"][0, 0] = u.CR["pprox"][0, 0] * 2.0
    ctx.a.g30_credit_cap = 1e-4
    acc = CR.Acc()
    loss = CR.loss(ctx, u, torch.arange(n), lg, a_lp, hm, sd, wsum, acc)
    g = torch.autograd.grad(loss, lg)[0]
    e = acc.d["strafe"]
    gs = float(g[4, 1, OFFS[1]:OFFS[2]].norm())
    check(e["capped"] == 1 and abs(gs - 1e-4 * e["usual"]) < 1e-6 * max(1.0, e["usual"]),
          "4. the cap: the strafe push {:.3e} (before the cap {:.3e}) = 0.0001 x the usual pay's {:.3e} on the strafe output".format(
              gs, e["push"], e["usual"]))
    # 6. the worth lesson's rows
    wt = CR.worth_targets(u.CR)
    Q = u.CR["Q"][0]
    best = float(Q[:3].max())
    want = {LG: float(Q[1]) - best, RG: float(Q[2]) - best, RL: float(Q[3]) - best}
    got = {int(w): float(y) for w, y in zip(wt[1], wt[2])}
    check(got.keys() == want.keys() and all(abs(got[k] - want[k]) < 1e-12 for k in want),
          "6. the worth lesson: lightning, rail and the rocket gift each its value less the best owned option's (the machine gun's "
          "counted): {}".format({k: round(v, 4) for k, v in got.items()}))
    print("{} failed".format(len(fails)) if fails else "all passed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
