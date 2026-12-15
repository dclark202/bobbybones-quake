"""(3.0g H1; CLAUDE.md rule 8; BUILD.md "The second build", H1: "The target output, the item picker (its policy and value) and the fight
lever learn on real matches only; a copy's cut ends the item picker's trace, the look-ahead labels and the fight lever's windows as a round's
end does; idle slots feed nothing") On a made-up rollout of four seats (seats 0, 1 a real match; seats 2, 3 a copy slot: a copy on frames
5 .. 11 with its cut on frame 11, then frames nobody learns from), seconds:

 1. The target output's term (the learner's masks, ppo_prep30.f30_masks): the gradient of its masked log-chance (and of its entropy as
    ppo_epoch30 masks it) on the target scores is 0 on every frame of the copy slot (the copy's and the idle ones), not 0 on the real
    match's.
 2. The played joint log-chance leaves the target output's own term out on the copy slot's frames (learn30g.target_logp_out), so the
    learner's and the played joint agree there.
 3. The item picker's trace (head2_train.gae on learn30g.done_or_cut): its advantages on the copy's frames up to the cut do not change when
    the pay after the cut changes; with the round's ends alone (G4's) they do.
 4. The look-ahead labels (ahead.labels on the same breaks): a tick whose horizon crosses the cut has no label; the labels of the ticks
    before the cut do not change when the truth after the cut changes.
 5. The seats the head's other learners read (learn30g.real_seats: the slow plan, the pass odds, the tracker's rows, the control readouts,
    the win value, the fight lever's rows and events): the real match's seats only.

The whole minibatch's gradient on the target output, the item picker's scores and value on a copy slot's frames is read on every update
of a run (d30g.real_only, ppo_epoch30._real_probe), with the fight lever's events on its seats.

    python -m tests.g30.test_real_only"""
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    from tests.d30 import common as C
    C.setup()
    import numpy as np
    import torch
    from teacher import torch_policy as TP
    from teacher import head2_train as H2T
    from teacher import ahead as AH
    from teacher.train import learn30g as L
    from teacher.train.ppo_prep30 import f30_masks
    torch.manual_seed(3)
    T, N = 24, 4
    gst = torch.zeros(T, N, dtype=torch.int8)
    gst[:, 2:] = L.ST_IDLE
    gst[5:12, 2:] = L.ST_COPY
    cut = torch.zeros(T, N)
    cut[11, 2:] = 1.0
    real = L.real_frames(gst)
    # 1. the target output
    I0 = sum(TP.ACTION_DIMS[:TP.I_HEAD])
    lg = torch.randn(T, N, sum(TP.ACTION_DIMS), requires_grad=True)
    u = SimpleNamespace(G30_REAL=real, F30R=None)
    hm = f30_masks(u, torch.arange(N), [None] * len(TP.ACTION_DIMS))
    act = torch.zeros(T, N, len(TP.ACTION_DIMS), dtype=torch.long)
    ds = TP.dists(lg)
    j = TP.I_HEAD
    lp = ds[j].log_prob(act[..., j]) * hm[j]
    ent = ds[j].entropy() * hm[j]
    g = torch.autograd.grad((lp * torch.randn(T, N)).sum() + ent.sum(), lg)[0][..., I0:I0 + TP.ACTION_DIMS[j]]
    gc, gr = float(g[real < 0.5].abs().sum()), float(g[real > 0.5].abs().sum())
    C.check(gc == 0.0 and gr > 0.0, "1. the target output's term and entropy: gradient on the copy slot's frames {:.1e}, on the real "
            "match's {:.3f}".format(gc, gr))
    # 2. the played joint
    lpi = torch.randn(T, N)
    mi = torch.ones(T, N)
    blogp = torch.randn(T, N) + lpi
    out = L.target_logp_out(blogp, lpi, mi, real)
    C.check(torch.equal(out[real > 0.5], blogp[real > 0.5]) and torch.allclose(out[real < 0.5], (blogp - lpi)[real < 0.5]),
            "2. the played joint: the target's own term out on the copy slot's frames only")
    # 3. the item picker's trace
    rew = torch.randn(T, N)
    val = torch.randn(T + 1, N)
    done = torch.zeros(T, N)
    dc = L.done_or_cut(done, cut)
    a1, _ = H2T.gae(rew, val, dc, 0.99, 0.95)
    rew2 = rew.clone()
    rew2[12:, 2:] += 5.0
    a2, _ = H2T.gae(rew2, val, dc, 0.99, 0.95)
    b1, _ = H2T.gae(rew, val, done, 0.99, 0.95)
    b2, _ = H2T.gae(rew2, val, done, 0.99, 0.95)
    d_cut = float((a1[:12, 2:] - a2[:12, 2:]).abs().max())
    d_old = float((b1[:12, 2:] - b2[:12, 2:]).abs().max())
    C.check(d_cut == 0.0 and d_old > 0.0, "3. the item picker's trace on the copy's frames: changed by the pay after the cut {:.1e} (with the "
            "round's ends alone {:.3f})".format(d_cut, d_old))
    # 4. the look-ahead labels
    cols = ("frag", "fragged", "trk_on", "yaw", "x", "y", "z", "en_fwd", "en_left", "en_up", "en_target", "en_in_view")
    T4, K = 400, 8
    aux = torch.randn(T4 + 1, N, len(cols)) * 300.0
    ci = {c: i for i, c in enumerate(cols)}
    aux[..., ci["frag"]] = 0.0
    aux[..., ci["fragged"]] = 0.0
    aux[..., ci["trk_on"]] = 1.0
    aux[..., ci["en_target"]] = 1.0
    aux[..., ci["en_in_view"]] = 0.0
    cut4 = torch.zeros(T4, N)
    cut4[200, 2:] = 1.0
    dc4 = L.done_or_cut(torch.zeros(T4, N), cut4)
    y1 = AH.labels(aux, dc4, cols, K, 17)
    aux2 = aux.clone()
    for c_ in ("x", "y", "z", "en_fwd", "en_left", "en_up", "yaw"):
        aux2[201:, 2:, ci[c_]] += 777.0
    y2 = AH.labels(aux2, dc4, cols, K, 17)
    tf = torch.arange(K - 1, T4, K)
    before = tf < 200
    fut1, fm1, fut2, fm2 = y1[0], y1[1], y2[0], y2[1]
    crosses = (tf[:, None] + torch.as_tensor(AH.FR)[None, :] > 200) & before[:, None]
    m_cross = float(fm1[:, 2:][crosses[:, None, :].expand(-1, 2, -1)].sum())
    y0 = AH.labels(aux, torch.zeros(T4, N), cols, K, 17)     # (with the round's ends alone: those ticks are labelled)
    m_cross0 = float(y0[1][:, 2:][crosses[:, None, :].expand(-1, 2, -1)].sum())
    keep = (fm1[before][:, 2:] > 0)
    d4 = float(((fut1[before][:, 2:] - fut2[before][:, 2:]).abs().sum(-1) * keep).max())
    C.check(m_cross == 0.0 and m_cross0 > 0 and bool(keep.any()) and d4 == 0.0 and torch.equal(fm1[before], fm2[before]),
            "4. the look-ahead labels: ticks whose horizon crosses the cut labelled {:.0f} times ({:.0f} with the round's ends alone); the "
            "labels before the cut changed by the truth after it {:.1e} ({} labelled)".format(m_cross, m_cross0, d4, int(keep.sum())))
    # 5. the seats the head's other learners read
    ctx = SimpleNamespace(G30=SimpleNamespace(slot=np.array([False, True, False])))
    rs = L.real_seats(ctx)
    C.check(rs.tolist() == [True, True, False, False, True, True] and L.real_seats(SimpleNamespace(G30=None)) is None,
            "5. the real matches' seats: {}".format(rs.tolist()))
    C.finish()


if __name__ == "__main__":
    main()
