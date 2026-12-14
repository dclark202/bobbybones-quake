"""(3.0f, stage S5; 3.0g G0; CLAUDE.md rule 8; BUILD.md S5's name tests; card 2i) The aim label's term does what its name says, on
hand-made batches (teacher/train/cf_loss30f.py). Feeds the decision: may the learner train turn and pitch on the aim label of the instant
weapons (3.0g: the one signal left of 3.0f's)?

    python -m tests.f30.test_terms_30f

 1. ev_grad is the gradient of the expected label under his odds (against autograd).
 2. aim_scores (torch) equals game/cf_aim.py cf_aim_scores (numpy) on made-up grids, hits and "closer is better" alike.
 3. The aim signal on 3.0d's end made 3.0f-shaped (side30f.convert_30f): the hitting cell's turn and pitch chances rise after one step of
    the term alone; its gradient reaches the aim head (its hidden and shared final layers, the per-weapon layers, the row's weight, the
    aim's reading layer), the side part's reading layers and add, and his memory's GRU (owner 12-13), and nothing else (not pi, not the
    keys', the triggers' or the chooser's). 3b: the every-frame part's lesson alone gives his memory no gradient.
 4. The gate: a frame whose played value's ratio is past 1 + clip, with the signal raising it, gets no gradient; one inside the clip does;
    past 1 - clip with the signal lowering it, none.
 5. The cap: a signal 10 times over the cap's multiple of the usual pay is scaled to exactly the multiple (3 x); one under it is left as is.
 6. signal_loss on a made-up minibatch: only the judged rows' turn and pitch scores get a gradient (an unjudged frame none); the descent
    raises the hitting bins; the readout counts the judged frames.
 7. usual_grad equals autograd's gradient of dpg/dlp x log P(played) on the scores (turn and pitch).
10. unpack_bits undoes numpy's packbits.
12. (3.0g G3) The aim label's multiplier: the warm update levels it with the usual pay's push; later updates keep it or lower it, never
    raise it (cf_loss30f.Level). (Before G3: the level of 3.0f's option A: a signal 100 times too weak, and one 100 times too strong, each ends level with the usual pay's
    push (ratio 1, within a quarter as the minibatches' pushes vary by a fifth) and the cap never binds.
13. A signal with too few frames in a minibatch is left unscaled and its running averages are not moved.
14. The scale carries no gradient.
15. A resume continues the running averages (saved, loaded, the next minibatch's push equal to the bit)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


class A:
    f30_cap = 3.0
    f30_efp_w = 1.0


def main():
    C.setup()
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    from teacher.train import cf_loss30f as CF
    import cf_common  # noqa: F401,E401  (first: it brings in the label's parts)
    import cf_aim
    torch.manual_seed(0)
    # 1
    z = torch.randn(5, 7, requires_grad=True)
    v = torch.randn(5, 7)
    E = (torch.softmax(z, -1) * v).sum()
    ga = torch.autograd.grad(E, z)[0]
    g, _ = CF.ev_grad(torch.softmax(z, -1).detach(), v)
    C.check(float((g - ga).abs().max()) < 1e-6, "1. ev_grad equals autograd's gradient of the expected label ({:.2e})".format(float((g - ga).abs().max())))
    # 2
    rng = np.random.default_rng(1)
    k, nt, np_ = 6, cf_aim.NT, cf_aim.NP
    hits = (rng.random((k, nt, np_)) < 0.05).astype(np.uint8)
    hits[2] = 0
    hits[4] = 0
    ent = dict(seats=np.arange(k), hits=np.packbits(hits.reshape(k, -1), axis=1), err_turn=(rng.normal(0, 20, (k, nt))).astype(np.float16),
               err_pitch=(rng.normal(0, 10, (k, np_))).astype(np.float16))
    qt, qp = rng.dirichlet(np.ones(nt), k), rng.dirichlet(np.ones(np_), k)
    st_n, sp_n = cf_aim.cf_aim_scores(ent, qt, qp)
    st_t, sp_t = CF.aim_scores(torch.from_numpy(hits).float().double(), torch.from_numpy(ent["err_turn"].astype(np.float64)),
                               torch.from_numpy(ent["err_pitch"].astype(np.float64)), torch.from_numpy(qt), torch.from_numpy(qp))
    d2 = max(float(np.abs(st_t.numpy() - st_n).max()), float(np.abs(sp_t.numpy() - sp_n).max()))
    C.check(d2 < 1e-9, "2. aim_scores equals cf_aim.cf_aim_scores on {} frames (2 with no hit: closer is better) ({:.2e})".format(k, d2))
    # 10
    b = rng.random((4, 3, 100)) < 0.5
    pk = torch.from_numpy(np.packbits(b, axis=-1))
    C.check(bool((CF.unpack_bits(pk, 100) == torch.from_numpy(b).float()).all()), "10. unpack_bits undoes packbits")
    # 4
    gt = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0])
    r = torch.tensor([1.3, 1.1, 0.7, 0.9, 0.7])
    ok = CF.gate(gt, r, 0.2)
    C.check(ok.tolist() == [False, True, False, True, True], "4. the gate: past the clip in the signal's direction closed, else open ({})".format(ok.tolist()))
    # 5
    gs, gu = torch.randn(50, 10), torch.randn(50, 10)
    gs = gs / gs.norm() * 30.0 * gu.norm()
    s, ns, nu, capped = CF.cap_scale(gs, gu, 3.0)
    C.check(capped and abs(float((s * gs).norm() / gu.norm()) - 3.0) < 1e-5, "5. the cap: a signal 30 x the usual's scaled to {:.6f} x".format(
        float((s * gs).norm() / gu.norm())))
    s2, _, _, capped2 = CF.cap_scale(gs / 20.0, gu, 3.0)
    C.check(not capped2 and float(s2) == 1.0, "5. the cap: a signal 1.5 x the usual's left as it is")
    # 7 usual_grad against autograd
    zt = torch.randn(4, 3, nt, requires_grad=True)
    act = torch.randint(0, nt, (4, 3))
    a_lp = torch.randn(4, 3)
    mask = (torch.rand(4, 3) > 0.3).float()
    lp = torch.log_softmax(zt, -1).gather(-1, act[..., None]).squeeze(-1)
    ga = torch.autograd.grad((a_lp * mask * lp).sum(), zt)[0]
    gm = CF.usual_grad(a_lp, torch.softmax(zt, -1).detach(), act, mask)
    C.check(float((ga - gm).abs().max()) < 1e-6, "7. usual_grad equals autograd's gradient of dpg/dlp x log P(played) ({:.2e})".format(
        float((ga - gm).abs().max())))
    # 3 the aim signal on the real network
    _aim_on_network(C, CF, cf_aim)
    # 6 through signal_loss on a made-up minibatch
    _signal_loss_parts(C, CF, cf_aim)
    _level(C, CF)
    C.finish()


def _level(C, CF):
    """12 to 15: the aim label's multiplier (3.0g G3; the card, section 4: measured over a whole update after one warm update, only falling)"""
    import tempfile
    import torch
    torch.manual_seed(9)
    gu = torch.randn(40, 8, 10)
    base = torch.randn(40, 8, 10)
    base = base / base.norm() * gu.norm()

    def update(lev, mult, n=30, frames=500.0, jit=0.2):
        acc = CF.Pushes()
        for k in range(n):
            g = base * mult * (1.0 + jit * torch.randn(()))
            out = CF._bound(acc, lev, "aim", g, gu, frames, 0.0, 1e9)
        rec, _ = acc.record(0.5, 0.01)
        return float(out.norm() / gu.norm()), rec["aim"], lev.end_update()["aim"]
    lev = CF.Level(1.0, 1e6, 50)
    r1, rec1, e1 = update(lev, 0.01, jit=0.0)                # (the warm update: the update so far)
    r2, rec2, e2 = update(lev, 0.01, jit=0.0)                # (fixed at the warm update's whole measure)
    r3, rec3, e3 = update(lev, 0.005, jit=0.0)               # (a weaker label measures a larger multiplier: not raised)
    r4, rec4, e4 = update(lev, 0.02, jit=0.0)                # (a stronger one: lowered)
    C.check(abs(r1 - 1.0) < 1e-5 and abs(e1[1] - 100.0) < 1e-3 and abs(r2 - 1.0) < 1e-5 and abs(e3[0] - 200.0) < 1e-2
            and abs(e3[1] - 100.0) < 1e-3 and abs(r3 - 0.5) < 1e-5 and abs(e4[1] - 50.0) < 1e-3,
            "12. the multiplier: the warm update levels a label 100 times too weak (x {:.4f} the usual, multiplier {:.2f} after it); the next "
            "update keeps it (x {:.4f}); a label half as strong measures {:.1f} but the multiplier stays {:.1f} (x {:.4f}: only falling); "
            "twice as strong lowers it to {:.1f}".format(r1, e1[1], r2, e3[0], e3[1], r3, e4[1]))
    lev_f = CF.Level(1.0, 1e6, 50)
    _, rec_f, e_f = update(lev_f, 0.01, n=5, frames=10.0)
    C.check(rec_f["unscaled_share"] == 1.0 and rec_f["scale"] == 1.0 and e_f[0] is None and e_f[1] is None,
            "13. too few frames (10 under the floor of 50): left unscaled in 5 of 5 minibatches (scale {}), nothing measured".format(
                rec_f["scale"]))
    w = torch.zeros(10, requires_grad=True)
    g = (base * 0.01) + w * 0.0
    z = torch.zeros(40, 8, 10, requires_grad=True)
    out = CF._bound(CF.Pushes(), CF.Level(1.0, 1e6, 50), "aim", g, gu, 500.0, 0.0, 3.0)
    loss = -(out * z).sum()
    gw = torch.autograd.grad(loss, [w, z], allow_unused=True)
    C.check(not out.requires_grad and gw[0] is None and gw[1] is not None,
            "14. the scale carries no gradient: the applied push is a fixed number (requires_grad {}), the loss reaches only the scores' "
            "trained part".format(out.requires_grad))
    d = tempfile.mkdtemp(prefix="level30g_")
    lev.save(d, 7)
    lev2 = CF.Level(1.0, 1e6, 50)
    ru = lev2.load(d)
    a1 = CF._bound(CF.Pushes(), lev, "aim", base * 0.02, gu, 500.0, 0.0, 3.0)
    a2 = CF._bound(CF.Pushes(), lev2, "aim", base * 0.02, gu, 500.0, 0.0, 3.0)
    C.check(ru == 7 and lev.st["aim"]["s"] == lev2.st["aim"]["s"] and float((a1 - a2).abs().max()) == 0.0,
            "15. a resume continues the multiplier (saved after run-update {}, loaded {}), the next minibatch's push the same to the bit".format(
                ru, lev2.st["aim"]["s"]))


def _aim_on_network(C, CF, cf_aim):
    import numpy as np
    import torch
    from teacher import policy_check as PC
    from teacher import side30f as SF
    from teacher.train import move_aim as MA
    from tests.f30.test_brain30f_identical import widen
    path = os.path.join(C.main_checkout(), "data", "runs", "start_30e_from_30d", "control_30d_end.pt")
    ck = SF.convert_30f(widen(torch.load(path, weights_only=False, map_location="cpu")))
    net = PC.net_of(ck)                                      # (the widened layouts' new layers absent from the file: made at zero, FILL)
    PC.load_net(net, ck["model"])
    torch.manual_seed(3)
    T, n = 4, 6
    nt, np_ = cf_aim.NT, cf_aim.NP
    part = net.move_aim
    e_in = torch.randn(T * n, 256) * 0.5                                     # (his memory's input and his memory before the frame)
    h0 = torch.randn(T * n, 512) * 0.3
    tb = net.side.cfg["tables"]
    R_, E_, S_ = 2 * len(tb["row"]), 2 * len(tb["erow"]), 2 * len(tb["sit"])
    trow, terow, tsit = torch.rand(T, n, 9, R_), torch.rand(T, n, 9, E_), torch.rand(T, n, S_)
    town = torch.rand(T, n, net.side.n_town) if net.side.n_town else None
    efp_r = torch.zeros(T, n, 9, 2)
    bt = torch.randn(T, n, int(net.side.cfg["btok"]))
    p11 = torch.rand(T, n, MA.N_PLAYED).round()
    row = torch.rand(T, n, len(part.row))
    wpn = torch.full((T, n), 2, dtype=torch.long)                           # lightning in his hand
    row_full = trow[..., 2, :]                                               # (the full row, values and known flags, of the weapon in hand)
    with torch.no_grad():                                                    # (the reading layer starts at zero, where nothing behind it gets
        part.v3.read_aim.weight.normal_(0.0, 0.05)                           # a gradient: set as after some learning, so the test sees where
        net.side.efp_out.weight.normal_(0.0, 0.1)                            # the gradient goes)

    def memory(sf):                                                          # (as the step: his memory from its input with the side add)
        return net.gru(e_in + net.side.mem(sf).reshape(T * n, -1), h0).reshape(T, n, 512)

    def aim():
        sf, _ = SF.side_inputs(net, trow, terow, tsit, efp_r, town)
        hs = memory(sf)
        return part.aim_add(hs, p11, row, wpn, SF.reader_input(sf, row_full))
    with torch.no_grad():
        a0 = aim()
    Pt, Pp = torch.softmax(a0[..., :nt], -1), torch.softmax(a0[..., nt:], -1)
    hits = torch.zeros(T * n, nt, np_)
    it, ip = nt // 2 + 7, np_ // 2 - 3
    hits[:, it, ip] = 1.0                                                    # one cell hits: 7 turn bins right, 3 pitch bins up
    st, sp = CF.aim_scores(hits, torch.zeros(T * n, nt), torch.zeros(T * n, np_), Pt.reshape(-1, nt), Pp.reshape(-1, np_))
    gt, _ = CF.ev_grad(Pt.reshape(-1, nt), st)
    gp, _ = CF.ev_grad(Pp.reshape(-1, np_), sp)
    g = torch.cat([gt, gp], -1).reshape(T, n, nt + np_)
    REACH = ("move_aim.aim.", "move_aim.wrow.aim_", "move_aim.v3.read_aim.", "side.rows.", "side.erows.", "side.sit.", "side.town.",
             "side.mem.", "gru.")
    ps = [p_ for n_, p_ in net.named_parameters() if n_.startswith(REACH)]
    opt = torch.optim.SGD(ps, lr=0.5)
    net.zero_grad()
    (-(g.detach() * aim()).sum()).backward()
    ggru = float(sum(float(p_.grad.abs().sum()) for p_ in net.gru.parameters()))
    others = [n_ for n_, p_ in net.named_parameters() if p_.grad is not None and float(p_.grad.abs().sum()) > 0 and not n_.startswith(REACH)]
    opt.step()
    with torch.no_grad():
        a1 = aim()
    t0_, t1_ = torch.softmax(a0[..., :nt], -1)[..., it], torch.softmax(a1[..., :nt], -1)[..., it]
    p0_, p1_ = torch.softmax(a0[..., nt:], -1)[..., ip], torch.softmax(a1[..., nt:], -1)[..., ip]
    C.check(float(t1_.mean()) > float(t0_.mean()) and float(p1_.mean()) > float(p0_.mean()) and ggru > 0.0 and not others,
            "3. the aim signal: the hitting cell's turn chance {:.4f} -> {:.4f}, pitch {:.4f} -> {:.4f} on average; his memory's GRU gets a "
            "gradient ({:.2e}, owner 12-13); none outside the aim head, its reading layer, the side part's reading layers and add and the "
            "GRU ({}): not pi, not the keys', the triggers' or the chooser's".format(float(t0_.mean()), float(t1_.mean()), float(p0_.mean()),
                                                                                    float(p1_.mean()), ggru, others))
    net.zero_grad()                                                          # the every-frame part's lesson alone: his memory gets nothing
    sf, _ = SF.side_inputs(net, trow, terow, tsit, efp_r, town)
    hs = memory(sf)
    efp = net.side.efp(hs.reshape(T, n, 512), bt, trow, terow, tsit)
    efp.sum().backward()
    g_mem = sum(float(p_.grad.abs().sum()) for n_, p_ in net.named_parameters() if p_.grad is not None and n_.startswith(("gru.", "side.mem.")))
    g_efp = sum(float(p_.grad.abs().sum()) for n_, p_ in net.named_parameters() if p_.grad is not None and n_.startswith("side.efp_"))
    C.check(g_mem == 0.0 and g_efp > 0.0, "3b. the every-frame part's lesson alone gives his memory no gradient ({}) and its own part one "
            "({:.2e})".format(g_mem, g_efp))


def _signal_loss_parts(C, CF, cf_aim):
    import numpy as np
    import torch
    T, n = 3, 4
    nt, np_ = cf_aim.NT, cf_aim.NP
    torch.manual_seed(5)
    Zt = torch.zeros(T, n, nt, requires_grad=True)
    Zp = torch.zeros(T, n, np_, requires_grad=True)
    P = {3: torch.softmax(Zt, -1), 4: torch.softmax(Zp, -1)}
    A = torch.zeros(T, n, 13, dtype=torch.long)
    A[..., 3], A[..., 4] = nt // 2, np_ // 2
    one = torch.ones(T, n)
    hits = np.zeros((2, nt, np_), np.uint8)
    hits[:, nt // 2 + 5, np_ // 2 + 2] = 1                                  # the judged frames (0, 0) and (1, 2): one cell hits
    rows = dict(t=torch.tensor([0, 1]), i=torch.tensor([0, 2]), et=torch.zeros(2, nt), ep=torch.zeros(2, np_),
                hits=torch.from_numpy(hits).float(), weapon=torch.tensor([2, 1]))
    X = dict(P=P, r={3: one.clone(), 4: one.clone()}, A=A, hm1={3: one, 4: one}, wgt=one, wsum=torch.tensor(float(T * n)),
             a_lp=torch.full((T, n), 1.0), rows=dict(aim=rows), adds=dict(aim=torch.cat([Zt, Zp], -1)))
    acc = CF.Pushes()
    loss = CF.signal_loss(A_(), type("ctx", (), dict(clip=0.2))(), X, acc, CF.Level(1.0, 1e6, 0))
    acc_r, _ = acc.record(0.5, 0.01)
    loss.backward()
    g_t, g_p = Zt.grad, Zp.grad
    judged = torch.zeros(T, n, dtype=torch.bool)
    judged[0, 0] = judged[1, 2] = True
    off = float(g_t[~judged].abs().sum() + g_p[~judged].abs().sum())
    C.check(off == 0.0 and float(g_t[0, 0, nt // 2 + 5]) < 0 and float(g_p[1, 2, np_ // 2 + 2]) < 0 and acc_r["aim"]["frames"] == 2.0,
            "6. signal_loss: only the judged frames' turn and pitch get a gradient (elsewhere {}); the descent raises the hitting bins "
            "({:.2e}, {:.2e}); the readout counted {} frames".format(off, float(g_t[0, 0, nt // 2 + 5]), float(g_p[1, 2, np_ // 2 + 2]),
                                                                    acc_r["aim"]["frames"]))


def A_():
    return A()


if __name__ == "__main__":
    main()
