"""(3.0f, stage S5; CLAUDE.md rule 8; BUILD.md S5's name tests; card 2i) Each counterfactual signal's term does what its name says, on
hand-made batches (teacher/train/cf_loss30f.py). Feeds the decision: may the learner train 3.0f's network on these terms?

    python -m tests.f30.test_terms_30f

 1. ev_grad is the gradient of the expected label under his odds (against autograd).
 2. aim_scores (torch) equals game/cf_aim.py cf_aim_scores (numpy) on made-up grids, hits and "closer is better" alike.
 3. The weapon signal on 3.0d's end made 3.0f-shaped (side30f.convert_30f): a higher label for the rail raises the rail key's chance after
    one step of the term alone; its gradient reaches his memory's GRU (owner 12-13) and the chooser, the reading layers and the side add,
    and nothing of the other outputs' own parts (pi, the keys', aim's and triggers' heads). 3b: the every-frame part's lesson alone gives his
    memory no gradient.
 4. The gate: a frame whose played value's ratio is past 1 + clip, with the signal raising it, gets no gradient; one inside the clip does;
    past 1 - clip with the signal lowering it, none.
 5. The cap: a signal 10 times over the cap's multiple of the usual pay is scaled to exactly the multiple (3 x); one under it is left as is.
 6. Freelook with two doorways 100 degrees apart: the expected-score term raises the two bins at the doorways and lowers the bin between
    them (two peaks, not a pull to the middle), over 200 steps.
 7. The turn is not judged where the label says so (airborne and fast): the turn's gradient is zero there, the pitch's is not.
 8. The price term moves only the rocket launcher, railgun and lightning gun targets (3, 4, 5) of the item picker's 17.
 9. The fire-or-hold term raises fire where firing scores above holding and lowers it where holding scores above.
10. unpack_bits undoes numpy's packbits.
12. The level (owner 12-13, option A): a signal 100 times too weak, and one 100 times too strong, each ends level with the usual pay's
    push (ratio 1, within a quarter as the minibatches' pushes vary by a fifth) and the cap never binds.
13. A signal with too few frames in a minibatch is left unscaled and its running averages are not moved.
14. The scale carries no gradient.
15. A resume continues the running averages (saved, loaded, the next minibatch's push equal to the bit).
11. The dodge term (its label as the dodge's worker describes it: each of the 27 body-key combinations' cost less the played one's, in
    units of 25, with a playable mask) raises the cheaper combinations' keys and ignores a combination marked not playable."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


class A:
    f30_cap = 3.0
    f30_cf_weapon_unit = 25.0
    f30_cf_fire_unit = 25.0
    f30_freelook_bell = 25.0
    f30_cf_price_unit = 5.0
    f30_efp_w = 1.0


def main():
    C.setup()
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(ROOT, "teacher", "train"))
    from teacher.train import cf_loss30f as CF
    import cf_common  # noqa: F401,E401  (first: it brings in the labels' parts)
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
    # 6 freelook: two doorways at -50 and +50 degrees (turn); pitch level
    turn = torch.tensor(np.asarray(cf_aim.TURN if hasattr(cf_aim, "TURN") else np.linspace(-60, 60, nt), np.float64))
    zt = torch.zeros(1, nt, dtype=torch.float64, requires_grad=True)
    zp = torch.zeros(1, np_, dtype=torch.float64)
    opt = torch.optim.SGD([zt], lr=5.0)
    mid = int(torch.argmin(turn.abs()))
    i50, im50 = int(torch.argmin((turn - 50).abs())), int(torch.argmin((turn + 50).abs()))
    p0 = torch.softmax(zt.detach(), -1)[0].clone()
    for _ in range(200):
        Pt, Pp = torch.softmax(zt, -1), torch.softmax(zp, -1)
        # each bin's settled angle to the nearer doorway (the label's: two appearances, two frames' entries; their scores summed)
        s1, _ = CF.freelook_scores((turn - 50)[None], torch.zeros(1, np_, dtype=torch.float64), Pt.detach(), Pp, 25.0)
        s2_, _ = CF.freelook_scores((turn + 50)[None], torch.zeros(1, np_, dtype=torch.float64), Pt.detach(), Pp, 25.0)
        g, _ = CF.ev_grad(Pt.detach(), s1 + s2_)
        opt.zero_grad()
        (-(g.detach() * zt).sum()).backward()
        opt.step()
    p1 = torch.softmax(zt.detach(), -1)[0]
    C.check(bool(p1[i50] > p0[i50]) and bool(p1[im50] > p0[im50]) and bool(p1[mid] < p0[mid]) and bool(p1[i50] > 3 * p1[mid]),
            "6. freelook, two doorways at +-50 degrees: the bins there rise ({:.4f}, {:.4f} from {:.4f}), the middle falls to {:.4f}".format(
                float(p1[i50]), float(p1[im50]), float(p0[i50]), float(p1[mid])))
    # 3 the weapon signal on the real network
    _weapon_on_network(C, CF)
    # 7, 8, 9 through signal_loss on a made-up minibatch
    _signal_loss_parts(C, CF, cf_aim)
    _level(C, CF)
    C.finish()


def _level(C, CF):
    """12 to 16: the level (owner 12-13, option A)"""
    import tempfile
    import torch
    torch.manual_seed(9)
    gu = torch.randn(40, 8, 10)
    base = torch.randn(40, 8, 10)
    base = base / base.norm() * gu.norm()

    def run(mult, n=30, lev=None, frames=500.0, jit=0.2):
        lev = lev or CF.Level(1.0, 0.99, 1e6, 50)
        acc = CF.Pushes()
        for k in range(n):
            g = base * mult * (1.0 + jit * torch.randn(()))            # (minibatch to minibatch the push varies by about a fifth)
            out = CF._bound(acc, lev, "aim", g, gu, frames, 0.0, 3.0)
        rec, _ = acc.record(0.5, 0.01)
        return float(out.norm() / gu.norm()), rec["aim"], lev
    r_w, rec_w, _ = run(0.01)
    r_s, rec_s, _ = run(100.0)
    C.check(abs(rec_w["ratio"] - 1.0) < 0.25 and abs(rec_s["ratio"] - 1.0) < 0.25 and rec_w["capped_share"] == 0.0 and rec_s["capped_share"] == 0.0
            and abs(rec_w["scale"] - 100.0) < 25.0 and abs(rec_s["scale"] - 0.01) < 0.0025,
            "12. the level: a signal 100 times too weak ends at {:.3f} x the usual push (scale {:.2f}), one 100 times too strong at {:.3f} x "
            "(scale {:.5f}) over 30 minibatches whose push varies by a fifth; the cap never binds (capped {}, {}); last minibatch {:.3f}, "
            "{:.3f}".format(rec_w["ratio"], rec_w["scale"], rec_s["ratio"], rec_s["scale"], rec_w["capped_share"], rec_s["capped_share"],
                            r_w, r_s))
    r0w, _, _ = run(0.01, jit=0.0)
    r0s, _, _ = run(100.0, jit=0.0)
    C.check(abs(r0w - 1.0) < 1e-5 and abs(r0s - 1.0) < 1e-5, "12. with a steady push: 100 times too weak ends at {:.6f} x, 100 times too "
            "strong at {:.6f} x".format(r0w, r0s))
    _, rec_f, lev_f = run(0.01, n=5, frames=10.0)
    C.check(rec_f["unscaled_share"] == 1.0 and rec_f["scale"] == 1.0 and lev_f.st["aim"]["n"] == 0,
            "13. too few frames (10 under the floor of 50): left unscaled in 5 of 5 minibatches (scale {}), its averages untouched".format(
                rec_f["scale"]))
    w = torch.zeros(10, requires_grad=True)                            # (a stand-in for what the label's gradient is made from)
    g = (base * 0.01) + w * 0.0
    z = torch.zeros(40, 8, 10, requires_grad=True)
    out = CF._bound(CF.Pushes(), CF.Level(1.0, 0.99, 1e6, 50), "aim", g, gu, 500.0, 0.0, 3.0)
    loss = -(out * z).sum()
    gw = torch.autograd.grad(loss, [w, z], allow_unused=True)
    C.check(not out.requires_grad and gw[0] is None and gw[1] is not None,
            "14. the scale carries no gradient: the applied push is a fixed number (requires_grad {}), the loss reaches only the scores' "
            "trained part".format(out.requires_grad))
    _, _, lev1 = run(0.01, n=10)
    d = tempfile.mkdtemp(prefix="level30f_")
    lev1.save(d, 7)
    lev2 = CF.Level(1.0, 0.99, 1e6, 50)
    ru = lev2.load(d)
    a1 = CF._bound(CF.Pushes(), lev1, "aim", base * 0.02, gu, 500.0, 0.0, 3.0)
    a2 = CF._bound(CF.Pushes(), lev2, "aim", base * 0.02, gu, 500.0, 0.0, 3.0)
    C.check(ru == 7 and lev1.st == lev2.st and float((a1 - a2).abs().max()) == 0.0,
            "15. a resume continues the running averages: saved after run-update {}, loaded equal, the next minibatch's push the same to the "
            "bit".format(ru))


def _weapon_on_network(C, CF):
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
    part = net.move_aim
    e_in = torch.randn(T * n, 256) * 0.5                                     # (his memory's input and his memory before the frame)
    h0 = torch.randn(T * n, 512) * 0.3
    tb = net.side.cfg["tables"]
    R_, E_, S_ = 2 * len(tb["row"]), 2 * len(tb["erow"]), 2 * len(tb["sit"])
    trow, terow, tsit = torch.rand(T, n, 9, R_), torch.rand(T, n, 9, E_), torch.rand(T, n, S_)
    trow[..., int(net.side.cfg["in_hand"])] = 0.0
    trow[..., 2, int(net.side.cfg["in_hand"])] = 1.0                       # lightning in his hand
    town = torch.rand(T, n, net.side.n_town) if net.side.n_town else None
    efp_r = torch.zeros(T, n, 9, 2)
    bt = torch.randn(T, n, int(net.side.cfg["btok"]))
    with torch.no_grad():                                                    # (the chooser's and the every-frame part's last layers start at
        part.v3.ch_out.weight.normal_(0.0, 0.1)                              # zero, where nothing behind them gets a gradient: set as after
        net.side.efp_out.weight.normal_(0.0, 0.1)                            # some learning, so the test sees where the gradient goes)

    def memory(sf):                                                          # (as the step: his memory from its input with the side add)
        return net.gru(e_in + net.side.mem(sf).reshape(T * n, -1), h0).reshape(T, n, 512)

    def outs():
        with torch.no_grad():
            sf, _ = SF.side_inputs(net, trow, terow, tsit, efp_r, town)
            hs = memory(sf)
            cs = part.v3.chooser(hs, trow, terow, efp_r, sf)
            held = SF.held_of(net.side, trow)
            return torch.cat([(cs * held).sum(-1, keepdim=True), cs], -1)
    w0 = outs()
    P = torch.softmax(w0 * 0.0, -1)                                         # even odds over the ten values
    cfw = torch.full((T, n, 9), 10.0)
    cfw[..., 1] = 80.0                                                      # the rail would have dealt more
    owned = torch.ones(T, n, 9, dtype=torch.bool)
    v = CF.weapon_values(cfw, torch.full((T, n), 2), owned) / 25.0
    g, _ = CF.ev_grad(P, v)
    REACH = ("move_aim.v3.ch_", "side.rows.", "side.erows.", "side.sit.", "side.town.", "side.mem.", "gru.")
    ps = [p_ for n_, p_ in net.named_parameters() if n_.startswith(REACH)]
    opt = torch.optim.SGD(ps, lr=0.5)
    net.zero_grad()
    sf, _ = SF.side_inputs(net, trow, terow, tsit, efp_r, town)
    hs = memory(sf)                                                          # (under the gradient: owner 12-13)
    cs = part.v3.chooser(hs, trow, terow, efp_r, sf)
    held = SF.held_of(net.side, trow)
    add = torch.cat([(cs * held).sum(-1, keepdim=True), cs], -1)
    (-(g.detach() * add).sum()).backward()
    ggru = float(sum(float(p_.grad.abs().sum()) for p_ in net.gru.parameters()))
    others = [n_ for n_, p_ in net.named_parameters() if p_.grad is not None and float(p_.grad.abs().sum()) > 0 and not n_.startswith(REACH)]
    opt.step()
    w1 = outs()
    pr0, pr1 = torch.softmax(w0, -1)[..., 2], torch.softmax(w1, -1)[..., 2]   # (value 2: the rail's key; 0 is "press nothing")
    up = float((pr1 > pr0).float().mean())
    C.check(float(pr1.mean()) > float(pr0.mean()) and up >= 0.75 and ggru > 0.0 and not others,
            "3. the weapon signal: the rail key's chance {:.4f} -> {:.4f} on average (up on {:.0%} of the {} made-up frames); his memory's "
            "GRU gets a gradient ({:.2e}, owner 12-13); none outside the chooser, the reading layers, the side add and the GRU ({}): not pi, "
            "not the keys', aim's or triggers' heads".format(float(pr0.mean()), float(pr1.mean()), up, pr0.numel(), ggru, others))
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
    import torch
    T, n = 3, 4
    nt, np_ = cf_aim.NT, cf_aim.NP
    torch.manual_seed(5)
    Z = {j: torch.zeros(T, n, k, requires_grad=True) for j, k in ((0, 3), (1, 3), (2, 3), (3, nt), (4, np_), (5, 2), (6, 10))}
    P = {j: torch.softmax(z, -1) for j, z in Z.items()}
    A = torch.zeros(T, n, 13, dtype=torch.long)
    A[..., 3], A[..., 4] = nt // 2, np_ // 2
    one = torch.ones(T, n)
    cff = torch.zeros(T, n, 2)
    cff[:, :2, 1] = 50.0                                                    # seats 0, 1: firing would deal 50
    cff[:, 2:, 0] = 50.0                                                    # seats 2, 3: holding scores 50 (a better crossing later)
    zh = torch.zeros(T, n, 17, requires_grad=True)
    lab = dict(cfw=torch.zeros(T, n, 9), cfw_ok=torch.zeros(T, n, dtype=torch.bool), cff=cff, cff_ok=torch.ones(T, n, dtype=torch.bool),
               cfp=torch.full((T, n, 3), 20.0), cfp_ok=torch.ones(T, n, 3, dtype=torch.bool))
    # the dodge: every combination standing (vertical 0) or jumping (1) costs 3.2 (80 / 25) more than the played; crouching (2) 0; the
    # combinations with strafe 2 marked not playable and given a cost of 100 that must not count
    cfd = torch.zeros(T, n, 3, 3, 3)
    cfd[..., 0], cfd[..., 1] = 3.2, 3.2
    play = torch.ones(T, n, 3, 3, 3, dtype=torch.bool)
    play[:, :, :, 2, :] = False
    cfd[:, :, :, 2, :] = 100.0
    lab.update(cfd=cfd.reshape(T, n, 27), cfd_mask=play.reshape(T, n, 27), cfd_ok=torch.ones(T, n, dtype=torch.bool))
    et = torch.linspace(-60, 60, nt)[None].repeat(2, 1)
    rows_fl = dict(t=torch.tensor([0, 1]), i=torch.tensor([0, 1]), et=et, ep=torch.zeros(2, np_), w=torch.ones(2),
                   turn=torch.tensor([False, True]))
    H = dict(lmx=zh, r2=torch.ones(T, n), m2=one, ms2=torch.tensor(float(T * n)), g_usual=torch.full((T, n, 17), 1.0), z_add=zh)
    X = dict(P=P, r={j: torch.ones(T, n) for j in Z}, A=A, hm1={j: one for j in Z}, wgt=one, wsum=torch.tensor(float(T * n)),
             a_lp=torch.full((T, n), 1.0), lab=lab, held_ix=torch.zeros(T, n, dtype=torch.long), owned=torch.ones(T, n, 9, dtype=torch.bool),
             wfree=torch.ones(T, n, dtype=torch.bool), fire_mask=torch.ones(T, n, dtype=torch.bool),
             rows=dict(aim=None, freelook=rows_fl), adds=dict(weapon=Z[6], aim=torch.cat([Z[3], Z[4]], -1), fire=Z[5],
                                                             body=torch.cat([Z[0], Z[1], Z[2]], -1)), h2=H)
    acc = CF.Pushes()
    loss = CF.signal_loss(A_(), type("ctx", (), dict(clip=0.2, I_HEAD=10))(), X, acc, CF.Level(1.0, 0.99, 1e6, 0))
    acc_r, _ = acc.record(0.5, 0.01)
    loss.backward()
    gt0 = float(Z[3].grad[0, 0].abs().sum())
    gp0 = float(Z[4].grad[0, 0].abs().sum())
    gt1 = float(Z[3].grad[1, 1].abs().sum())
    C.check(gt0 == 0.0 and gp0 > 0.0 and gt1 > 0.0, "7. freelook: the turn unjudged (airborne and fast) gets no gradient ({}), its pitch does "
            "({:.2e}); a judged frame's turn does ({:.2e})".format(gt0, gp0, gt1))
    gh = zh.grad
    moved = sorted(set(torch.nonzero(gh.abs().sum((0, 1)) > 0, as_tuple=True)[0].tolist()))
    C.check(moved == [3, 4, 5], "8. the price term moves only targets {} of 17".format(moved))
    gf = Z[5].grad
    C.check(bool((gf[:, :2, 1] < 0).all()) and bool((gf[:, 2:, 1] > 0).all()),
            "9. fire or hold: the descent raises fire where firing scores above holding and lowers it where holding scores above")
    gv, gs_ = Z[2].grad, Z[1].grad
    C.check(bool((gv[..., 2] < 0).all()) and bool((gv[..., 0] > 0).all()) and bool((gv[..., 1] > 0).all())
            and float(gs_[..., 2].abs().max()) < float(gv.abs().max()) and acc_r["dodge"]["frames"] > 0,
            "11. the dodge: the descent raises crouching (the cheaper combinations) and lowers standing and jumping; the unplayable "
            "combinations' cost of 100 does not push strafe ({:.2e} against {:.2e}); its readout counted {} frames".format(
                float(gs_[..., 2].abs().max()), float(gv.abs().max()), acc_r["dodge"]["frames"]))


def A_():
    return A()


if __name__ == "__main__":
    main()
