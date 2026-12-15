"""(3.0g G3, H1; CLAUDE.md rule 8; BUILD.md G3 item 5, "G3, the credit term" and "The second build", H1) The credit term
(teacher/train/credit30g.py) against a hand computation on made-up moments, and the options' values against their parts:

 1. A weapon moment: he holds the machine gun (the real match's option, "press nothing" and its key summed as one option), owns the
    lightning gun and the railgun (copies), lacks the rocket launcher (a gift: H1, it takes no part). The push on each of the weapon key's
    ten values is its live option's advantage itself (its value less the live options' plain mean: centred, the pushes over the live
    options sum to zero), not times its chance / the advantage's spread / the minibatch's frames; both values of the kept option move by
    the same; zero on the gift's key and on every value of no live option. It lands on the chooser's add alone (u.WKCH_): nothing reaches
    the weapon key's scores any other way.
 1c. g30_credit_form "chance" (G3's form, kept as a setting on the owner's word, W-194): each value's push his chance of it times its
    option's (centred) advantage, the gift left out.
 2. A click fire moment (fire, does not fire) and a strafe moment (three options), the same rule; fire on the click trigger's frames only:
    on a frame where it does not play, no push and the moment counted "unrouted".
 3. The gate, each option on its own ratio, both ways: an option whose chance now is past (1 + gate) x its chance at the played weights
    while the term raises it, or under (1 - gate) x while the term lowers it, gets no push; the other options still push; the other way
    round (the term pulling it back) it pushes.
 4. The cap: a push over cap x the usual pay's push on the same output is scaled down to it.
 4b. The floor: a losing option whose chance at the played weights is 0.002 (under g30_credit_floor 0.01) has its push scaled by 0.2.
 5. The options' values: q_values = the pay + the discount x the critic's value at the option's end, with the long share (long_c x (long
    - short)) added; a round's end inside (discount 0) takes no value.
 6. The worth lesson's rows: each main weapon played (the gift too) less the best option he owned.
 7. Before the critic's mark (u.CR_ON False) the term is zero.
 (3.0g H2, BUILD.md "The second build": the lesson covers the staying)
 8. The kept frames: a winning owned copy (lightning, its value over the live options' mean) kept 3 frames after its given frame gets, on
    each of them, A / K / spread / frames on "press nothing" and its own key, on the chooser's add alone (the pushes over its kept frames sum
    to one frame's: A / spread / frames on each value); a losing owned copy (rail) none on its kept frames; a gift (rockets) none; the real
    match's moment frame its usual push; a kept frame whose chance of keeping is past (1 + gate) x its chance at the played weights none,
    the others unchanged; "chance" form: each kept value's push times his chance of it there.
 9. The worth lesson at a moment where he owns no main weapon: each gift's value less his real play's (the machine gun's).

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
    # three moments on seat 0 (frames 1, 3) and seat 1 (frame 4), and the record the rollout gives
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
    u = SimpleNamespace(G30=dict(rec=rec), long_c=0.5, b_aux=None, b_truth=None, CR_ON=True)
    u.CR = CR.records(u)
    check(u.CR["live"][0].tolist() == [True, True, True, False], "1. the gift (rockets, not owned before the copy) is not live: {}".format(
        u.CR["live"][0].tolist()))

    class Crit:                                              # (a made-up critic: its value by the option's seat)
        def values(self, aux, truth, t, seat):
            s = torch.as_tensor(seat).double()
            return torch.stack([0.1 * s, 0.01 * s, 0.03 * s], -1)
    ctx = SimpleNamespace(CRITIC=Crit(), N=8, clip=0.2, a=SimpleNamespace(g30_credit_cap=1e9, g30_credit_gate=0.2, g30_credit_form="advantage",
                                                                          g30_credit_floor=0.01, f30_efp_w=1.0),
                          CHK_=[torch.arange(8), None])
    CR.q_values(ctx, u)
    want = rec["pay1"] + rec["disc1"] * 0.1 * rec["oseat"].double() + 0.5 * (
        rec["disc2"][..., 1] * 0.03 * rec["oseat"].double() - rec["disc2"][..., 0] * 0.01 * rec["oseat"].double())
    ok = rec["opt"] >= 0
    check(bool(torch.allclose(u.CR["Q"][ok], want[ok])), "5. the options' values: pay + discount x the critic's value at the end, the long "
          "share added (long_c 0.5); the lightning copy's round ended inside: its value its pay alone ({:.3f})".format(float(u.CR["Q"][0, 1])))
    # the scores: a minibatch of seats 0 and 1 (the whole made-up game); the chooser's add on the weapon key its own tensor
    lg = torch.randn(T, n, A, dtype=torch.float32, requires_grad=True)
    wch = torch.randn(T, n, 10, dtype=torch.float32, requires_grad=True)
    u.WKCH_ = [wch]
    u.F3X = [dict(click=torch.ones(T, n, dtype=torch.bool), fmask=torch.ones(T, n, dtype=torch.bool))]
    u.b_act = torch.zeros(T, n, 13, dtype=torch.long)
    ctx.CHK_ = [torch.arange(n), None]
    ctx.N = n
    u.CR["seat"] = torch.tensor([0, 0, 1])

    def prox():
        with torch.no_grad():
            for i in range(3):
                j = CR.KIND_OUT[int(rec["kind"][i])]
                P = torch.softmax(lg[rec["t"][i], u.CR["seat"][i], OFFS[j]:OFFS[j + 1]].double(), -1)
                u.CR["pprox"][i] = CR.option_chance(P[None], u.CR["keys"][i:i + 1])[0]
    prox()
    a_lp = torch.ones(T, n)
    hm = [None] * 13
    sd, wsum = 1.7, 40.0

    def run():
        acc = CR.Acc()
        loss = CR.loss(ctx, u, torch.arange(n), lg, a_lp, hm, sd, wsum, acc)
        g, gw = torch.autograd.grad(loss, [lg, wch], allow_unused=True)
        g = torch.zeros_like(lg) if g is None else g
        gw = torch.zeros_like(wch) if gw is None else gw
        return acc, g.double(), gw.double()

    def hand(i, form="advantage", scale=None):
        j = CR.KIND_OUT[int(rec["kind"][i])]
        z = lg[rec["t"][i], u.CR["seat"][i], OFFS[j]:OFFS[j + 1]].detach().double()
        p = torch.softmax(z, -1)
        keys, live, Q = u.CR["keys"][i], u.CR["live"][i], u.CR["Q"][i]
        Qm = float(Q[live].mean())
        h = torch.zeros_like(p)
        for k in range(4):
            if live[k]:
                for x in keys[k]:
                    if x >= 0:
                        v = (float(Q[k]) - Qm) / sd / wsum * (1.0 if scale is None else scale[k])
                        h[x] = v * (float(p[x]) if form == "chance" else 1.0)
        return h
    acc, g, gw = run()
    for i, name in ((0, "1. weapon"), (1, "2. click fire"), (2, "2. strafe")):
        j = CR.KIND_OUT[int(rec["kind"][i])]
        t_, s_ = rec["t"][i], u.CR["seat"][i]
        got = -(gw[t_, s_] if i == 0 else g[t_, s_, OFFS[j]:OFFS[j + 1]])
        h = hand(i)
        err = float((got - h).abs().max())
        live = u.CR["live"][i]
        Q = u.CR["Q"][i]
        zs = float((Q[live] - Q[live].mean()).sum())
        extra, ok_extra = "", True
        if i == 0:
            other = float(g[t_, s_, OFFS[6]:OFFS[7]].abs().sum())
            extra = ("; keep = keys 0 and {} (push {:.2e}, {:.2e}); the rocket gift's key {:.1e}; through the weapon key's scores other than "
                     "the chooser's add {:.1e}".format(MG + 1, float(got[0]), float(got[MG + 1]), float(got[RL + 1]), other))
            ok_extra = (float(got[RL + 1]) == 0.0 and float(got[0]) == float(got[MG + 1]) != 0.0 and other == 0.0
                        and all(float(got[x]) == 0.0 for x in (5, 6, 7, 8, 9)))
        check(err < 1e-9 and ok_extra and abs(zs) < 1e-12, "{} moment: the push on each value against the hand computation, largest "
              "difference {:.1e}; the live options' advantages sum to {:.1e}{}".format(name, err, zs, extra))
    # 1c. G3's form: p_i x A_k
    ctx.a.g30_credit_form = "chance"
    acc, g, gw = run()
    errs = []
    for i in range(3):
        j = CR.KIND_OUT[int(rec["kind"][i])]
        t_, s_ = rec["t"][i], u.CR["seat"][i]
        got = -(gw[t_, s_] if i == 0 else g[t_, s_, OFFS[j]:OFFS[j + 1]])
        if i == 0:                                           # (the chance form reads the chances of the weapon key's final scores)
            z = lg[t_, s_, OFFS[6]:OFFS[7]].detach().double()
            p = torch.softmax(z, -1)
            h = hand(0) * p
        else:
            h = hand(i, "chance")
        errs.append(float((got - h).abs().max()))
    check(max(errs) < 1e-9, "1c. g30_credit_form chance (G3's): each value's push p_i x A_k against the hand computation on the three kinds, "
          "largest difference {:.1e}".format(max(errs)))
    ctx.a.g30_credit_form = "advantage"
    # 2b. fire on a frame the click trigger does not play: no push, counted
    u.F3X[0]["click"][3, 0] = False
    acc, g, gw = run()
    gf = float(g[3, 0, OFFS[5]:OFFS[6]].abs().sum())
    check(gf == 0.0 and acc.d["fire"]["unrouted"] == 1, "2b. a fire moment where the click trigger does not play: push {:.1e}, unrouted {}".format(
        gf, acc.d["fire"]["unrouted"]))
    u.F3X[0]["click"][3, 0] = True
    # 3. the gate, each option its own ratio, both ways (strafe: three live options)
    i = 2
    A_ = hand(i)
    keys = u.CR["keys"][i]
    adv = [float(A_[int(keys[k, 0])]) for k in range(3)]
    p0 = u.CR["pprox"][i].clone()
    res = []
    for k in range(3):
        for f in (0.5, 2.0):                                 # (pprox x 0.5: its ratio now 2; x 2: its ratio now 0.5)
            u.CR["pprox"][i] = p0.clone()
            u.CR["pprox"][i, k] = p0[k] * f
            acc, g, gw = run()
            got = -g[4, 1, OFFS[1]:OFFS[2]]
            binds = (f == 0.5 and adv[k] > 0) or (f == 2.0 and adv[k] < 0)
            mine = float(got[int(keys[k, 0])])
            others = [float(got[int(keys[q, 0])]) for q in range(3) if q != k]
            okk = (mine == 0.0 if binds else mine != 0.0) and all(o != 0.0 for o in others)
            res.append((k, f, binds, okk, acc.d["strafe"]["opts"]))
    u.CR["pprox"][i] = p0
    check(all(r[3] for r in res), "3. the gate on each option's own ratio, both ways (advantages {}): {}".format(
        [round(x, 4) for x in adv], [(k, f, "gated" if b else "pushes", "ok" if o else "WRONG") for k, f, b, o, _ in res]))
    # 4. the cap
    ctx.a.g30_credit_cap = 1e-4
    acc, g, gw = run()
    e = acc.d["strafe"]
    gs = float(g[4, 1, OFFS[1]:OFFS[2]].norm())
    check(e["capped"] == 1 and abs(gs - 1e-4 * e["usual"]) < 1e-6 * max(1.0, e["usual"]),
          "4. the cap: the strafe push {:.3e} (before the cap {:.3e}) = 0.0001 x the usual pay's {:.3e} on the strafe output".format(
              gs, e["push"], e["usual"]))
    ctx.a.g30_credit_cap = 1e9
    # 4b. the floor: the losing strafe option at 0.002 of chance at the played weights
    kl = min(range(3), key=lambda q: adv[q])
    u.CR["pprox"][i] = p0.clone()
    u.CR["pprox"][i, kl] = 0.002
    acc, g, gw = run()
    got = -g[4, 1, OFFS[1]:OFFS[2]]
    h = hand(i, scale=[0.2 if q == kl else 1.0 for q in range(4)])
    # (the gate reads the same pprox: the losing option's ratio now is p/0.002, far over 1 - gate, so it is not gated)
    err = float((got - h).abs().max())
    check(adv[kl] < 0 and err < 1e-9 and acc.d["strafe"]["opts"][int(rec["opt"][i, kl])][2] == 1, "4b. the floor: the losing option ({:.4f}) at 0.002 pushed "
          "0.2 x its advantage: largest difference {:.1e}; counted floored".format(adv[kl], err))
    u.CR["pprox"][i] = p0
    # 7. before the critic's mark
    u.CR_ON = False
    acc = CR.Acc()
    loss = CR.loss(ctx, u, torch.arange(n), lg, a_lp, hm, sd, wsum, acc)
    check(float(loss) == 0.0 and not loss.requires_grad and acc.d["weapon"]["n"] == 0, "7. before the critic's mark: the term is zero")
    u.CR_ON = True
    # 6. the worth lesson's rows
    wt = CR.worth_targets(u.CR)
    Q = u.CR["Q"][0]
    best = float(Q[:3].max())
    want = {LG: float(Q[1]) - best, RG: float(Q[2]) - best, RL: float(Q[3]) - best}
    got = {int(w): float(y) for w, y in zip(wt[1], wt[2])}
    check(got.keys() == want.keys() and all(abs(got[k] - want[k]) < 1e-12 for k in want),
          "6. the worth lesson: lightning, rail and the rocket gift each its value less the best owned option's (the machine gun's "
          "counted): {}".format({k: round(v, 4) for k, v in got.items()}))
    rec_ = acc.record()
    check(set(rec_) == {"weapon", "fire", "strafe"}, "the readouts by kind: {}".format(sorted(rec_)))
    # 8. the kept frames: seat 0 the real match (moment at frame 1), seat 1 the lightning copy (owned, kept 3), seat 2 rail (owned, kept 2),
    #    seat 3 a rocket gift (kept 4)
    T2, n2 = 8, 4
    rec2 = dict(kind=torch.tensor([0], dtype=torch.int8), seat=torch.tensor([0]), t=torch.tensor([1]),
                opt=torch.tensor([[MG, LG, RG, RL]], dtype=torch.int8), oseat=torch.tensor([[0, 1, 2, 3]]),
                length=torch.tensor([[5, 5, 5, 5]], dtype=torch.int16), owned=torch.tensor([[True, True, True, False]]),
                held=torch.tensor([MG], dtype=torch.int8), pay1=torch.zeros(1, 4, dtype=torch.float64), pay2=torch.zeros(1, 4, 2, dtype=torch.float64),
                disc1=torch.ones(1, 4, dtype=torch.float64), disc2=torch.ones(1, 4, 2, dtype=torch.float64),
                kept=torch.tensor([[0, 3, 2, 4]], dtype=torch.int16), cls=torch.tensor([1], dtype=torch.int8))
    u2 = SimpleNamespace(G30=dict(rec=rec2), long_c=0.0, CR_ON=True, b_act=torch.zeros(T2, n2, 13, dtype=torch.long))
    u2.CR = CR.records(u2)
    u2.CR["Q"] = torch.tensor([[0.10, 0.40, -0.20, 0.90]], dtype=torch.float64)    # (the gift's 0.9 takes no part)
    KR = u2.CR["KR"]
    check(KR is not None and KR["t"].tolist() == [2, 3, 4, 2, 3] and KR["seat"].tolist() == [1, 1, 1, 2, 2] and KR["w"].tolist() == [LG] * 3 + [RG] * 2,
          "8. the kept rows: the owned copies' kept frames after the given frame (lightning 2..4 on seat 1, rail 2..3 on seat 2), the gift's "
          "none: {}".format(None if KR is None else list(zip(KR["t"].tolist(), KR["seat"].tolist(), KR["w"].tolist()))))
    lg2 = torch.randn(T2, n2, A, dtype=torch.float32, requires_grad=True)
    wch2 = torch.randn(T2, n2, 10, dtype=torch.float32, requires_grad=True)
    u2.WKCH_ = [wch2]
    u2.F3X = [dict(click=torch.ones(T2, n2, dtype=torch.bool), fmask=torch.ones(T2, n2, dtype=torch.bool))]
    ctx.N = n2
    ctx.CHK_ = [torch.arange(n2), None]
    CR.capture_prox(ctx, u2, torch.arange(n2), lg2.detach())

    def run2():
        acc_ = CR.Acc()
        loss_ = CR.loss(ctx, u2, torch.arange(n2), lg2, torch.ones(T2, n2), [None] * 13, sd, wsum, acc_)
        gw_ = torch.autograd.grad(loss_, [wch2], allow_unused=True)[0]
        return acc_, (torch.zeros_like(wch2) if gw_ is None else gw_).double()
    acc2, gw2 = run2()
    # 8b. a minibatch that holds kept frames but not their moment's frame (the pre-start of 12-14 crashed on it: no moment rows)
    ch_ = torch.tensor([1, 2, 3])
    f3_, acc_b = u2.F3X, CR.Acc()
    u2.WKCH_ = [wch2[:, ch_]]
    u2.F3X = [dict(click=torch.ones(T2, 3, dtype=torch.bool), fmask=torch.ones(T2, 3, dtype=torch.bool))]
    loss_b = CR.loss(ctx, u2, ch_, lg2[:, ch_], torch.ones(T2, 3), [None] * 13, sd, wsum, acc_b)
    gw_b = torch.autograd.grad(loss_b, [wch2], allow_unused=True)[0].double()
    u2.WKCH_, u2.F3X = [wch2], f3_
    check(float((gw_b[:, 1:4] - gw2[:, 1:4]).abs().max()) < 1e-12 and float(gw_b[:, 0].abs().sum()) == 0.0
          and acc_b.record()["weapon"]["kept"]["pushed"] == 3,
          "8b. a minibatch with kept frames only (no moment's frame in it): the kept pushes as in the whole batch, nothing else")
    Qm = (0.10 + 0.40 - 0.20) / 3
    a_lg = (0.40 - Qm) / sd / wsum
    pk = [float(-gw2[t, 1, x]) for t in (2, 3, 4) for x in (0, LG + 1)]
    others_lg = float(gw2[2:5, 1].abs().sum()) - sum(abs(x) for x in pk)
    rail_k = float(gw2[2:4, 2].abs().sum())
    gift_k = float(gw2[:, 3].abs().sum())
    mom = -gw2[1, 0]
    want_m = torch.zeros(10, dtype=torch.float64)
    for o, ks in ((MG, (0, MG + 1)), (LG, (LG + 1,)), (RG, (RG + 1,))):
        q = {MG: 0.10, LG: 0.40, RG: -0.20}[o]
        for x in ks:
            want_m[x] = (q - Qm) / sd / wsum
    check(max(abs(x - a_lg / 3) for x in pk) < 1e-9 and abs(sum(pk[1::2]) - a_lg) < 1e-9 and others_lg < 1e-12 and rail_k == 0.0
          and gift_k == 0.0 and float((mom - want_m).abs().max()) < 1e-9 and float(gw2[[0, 5, 6, 7]].abs().sum()) == 0.0,
          "8. kept frames: the lightning copy's 3 kept frames each {:.3e} on 'press nothing' and its key (A / K / spread / frames; their sum "
          "{:.3e} = one frame's {:.3e}); rail (losing) {:.1e}; the gift {:.1e}; the moment frame as usual (largest difference {:.1e})".format(
              pk[1], sum(pk[1::2]), a_lg, rail_k, gift_k, float((mom - want_m).abs().max())))
    kr = acc2.record()["weapon"]["kept"]
    check(kr["rows"] == 5 and kr["pushed"] == 3 and kr["gated_share"] == 0.0, "8. the kept readout: {}".format(kr))
    p0k = KR["pprox"].clone()
    KR["pprox"][1] = p0k[1] / 2.0                             # (frame 3's chance of keeping now twice the played one's: past 1 + gate)
    acc2, gw2 = run2()
    g3 = float(gw2[3, 1].abs().sum())
    pk2 = [float(-gw2[t, 1, LG + 1]) for t in (2, 4)]
    check(g3 == 0.0 and max(abs(x - a_lg / 3) for x in pk2) < 1e-9 and acc2.record()["weapon"]["kept"]["gated_share"] == 0.2,
          "8. the gate on a kept frame's own ratio: frame 3 gated ({:.1e}), frames 2 and 4 unchanged".format(g3))
    KR["pprox"][:] = p0k
    ctx.a.g30_credit_form = "chance"
    acc2, gw2 = run2()
    errs = []
    for t in (2, 3, 4):
        p_ = torch.softmax(lg2[t, 1, OFFS[6]:OFFS[7]].detach().double(), -1)
        for x in (0, LG + 1):
            errs.append(abs(float(-gw2[t, 1, x]) - a_lg / 3 * float(p_[x])))
    check(max(errs) < 1e-9, "8. chance form on the kept frames: each value's push times his chance of it (largest difference {:.1e})".format(max(errs)))
    ctx.a.g30_credit_form = "advantage"
    # 9. the worth lesson where he owns no main weapon: the real play (machine gun) owned, every main weapon a gift
    rec3 = dict(rec2)
    rec3["owned"] = torch.tensor([[True, False, False, False]])
    u3 = SimpleNamespace(G30=dict(rec=rec3))
    u3.CR = CR.records(u3)
    u3.CR["Q"] = torch.tensor([[0.10, 0.40, -0.20, 0.90]], dtype=torch.float64)
    wt3 = CR.worth_targets(u3.CR)
    got3 = {int(w): round(float(y), 9) for w, y in zip(wt3[1], wt3[2])} if wt3 is not None else None
    check(got3 == {LG: 0.3, RG: -0.3, RL: 0.8}, "9. no main weapon owned: each gift's value less the real play's: {}".format(got3))
    rec3["owned"] = torch.tensor([[False, False, False, False]])   # (the real option is his own play whatever its owned flag says)
    u3.CR = CR.records(u3)
    u3.CR["Q"] = torch.tensor([[0.10, 0.40, -0.20, 0.90]], dtype=torch.float64)
    wt3 = CR.worth_targets(u3.CR)
    check(wt3 is not None and len(wt3[0]) == 3, "9. the real option counted as his own play even if not marked owned")
    print("{} failed".format(len(fails)) if fails else "all passed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
