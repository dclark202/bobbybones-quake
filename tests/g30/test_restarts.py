"""(3.0g G3; CLAUDE.md rule 8; BUILD.md G3 item 5 "a copy's frames train") The learner restarts each recurrent part at a copy's start from the
memory its source held there (teacher/train/learn30g.py), and gets the same numbers as the rollout stepping it frame by frame:

 1. his memory (teacher/torch_policy.py gru_seq restart): a made-up sequence of 4 players x 64 frames with resets, one player's stretch
    restarted at frame 21 (a reset on frame 20) from a given memory, one at frame 0; against nn.GRUCell stepped frame by frame with the
    memory set to the given one there. Also gru_layout's path (the trainer's).
 2. the brain (teacher/belief.py seq restart): the brain's State stepped frame by frame over 3 players x 48 frames (ticks of 8), one player
    copied at frame 13 (mid-tick: the source's state and part-gathered tick put in, a reset on frame 12), with shots; against belief.seq
    with that restart and the trainer's gru_seq.
 3. the item picker (teacher/head2_torch.py seq restart): head2's State stepped frame by frame (ticks of 8) with one player's state
    replaced at frame 11 by another's (a reset on frame 10); against head2_torch.seq with the restart: the held state each frame reads.
 2b, 3b. (G4) two copies started on one seat inside one tick's window (the first ended, the slot free a frame, the next landed: the card
    run of G3 found it, 0.968 on his log-chance): the brain's tick reads the later copy alone; the item picker's frames each read their
    own copy's state and its tick starts from the later's; the restarts given in either order.
Each to 1e-5.

    python -m tests.g30.test_restarts"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def main():
    import torch
    from teacher import torch_policy as TP
    from teacher import belief as BEL
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            fails.append(what)
    torch.manual_seed(0)
    # 1. his memory
    T, B, In, H = 64, 4, 12, 16
    cell = torch.nn.GRUCell(In, H)
    e = torch.randn(T, B, In)
    h0 = torch.randn(B, H)
    done = torch.zeros(T, B)
    done[10, 0] = 1
    done[20, 1] = 1
    done[40, 1] = 1
    done[33, 3] = 1
    hs1, hs2 = torch.randn(H), torch.randn(H)
    rst = (torch.tensor([21, 0]), torch.tensor([1, 2]), torch.stack([hs1, hs2]))
    out, h = [], h0.clone()
    with torch.no_grad():
        for t in range(T):
            if t == 0:
                h[2] = hs2
            if t == 21:
                h[1] = hs1
            h = cell(e[t], h)
            out.append(h.clone())
            h = h * (1 - done[t])[:, None]
        ref = torch.stack(out)
        got = TP.gru_seq(cell, e, h0, done, restart=rst)
        got2 = TP.gru_seq(cell, e, h0, done, lay=TP.gru_layout(done, torch.device("cpu")), restart=rst)
    err = float((ref - got).abs().max())
    err2 = float((ref - got2).abs().max())
    check(err < 1e-5 and err2 < 1e-5, "1. his memory restarted from a stored one at a copy's start (frame 21 after a reset, and frame 0): "
          "gru_seq against the frame-by-frame cell, largest difference {:.1e} ({:.1e} by gru_layout)".format(err, err2))
    try:
        TP.gru_seq(cell, e, h0, done, restart=(torch.tensor([30]), torch.tensor([0]), hs1[None]))
        refused = False
    except ValueError:
        refused = True
    check(refused, "1. a restart on a frame that does not start a stretch is refused")
    # 2. the brain
    L = BEL.layout(10, hid=8, every=8)
    L["shots"] = BEL.SHOTS_W
    mod = BEL.make_module(L)
    with torch.no_grad():
        mod.shots.weight.normal_(0, 0.3)
    T, B, K = 48, 3, 8
    x = torch.randn(T, B, 10)
    shots = (torch.rand(T, B, BEL.SHOTS_W) < 0.2).float()
    done = torch.zeros(T, B)
    done[12, 2] = 1                                          # (the copy's break)
    done[30, 0] = 1
    S = BEL.State(B, L, "cpu")
    S.s = torch.randn(B, 8)
    s0 = S.s.clone()
    ticks, keep = [], None
    with torch.no_grad():
        for t in range(T):
            if t == 13:                                      # (player 2 copies player 1's state, its part-gathered tick included)
                keep = dict(s=S.s[1].clone(), sum=S.sum[1].clone(), mx=S.mx[1].clone(), cnt=S.cnt[1].clone(), shc=S.shc[1].clone())
                for nm in ("s", "sum", "mx", "cnt", "shc"):
                    getattr(S, nm)[2] = keep[nm]
            S.frame(mod, x[t], (t + 1) % K == 0, shots=shots[t])
            if (t + 1) % K == 0:
                ticks.append(S.s.clone())
            S.reset(done[t])
        ref = torch.stack(ticks)
        rs_ = dict(t=torch.tensor([13]), b=torch.tensor([2]), **{k: v[None] for k, v in keep.items()})
        got = BEL.seq(mod, x, done, s0, K, gru_fn=TP.gru_seq, shots=shots, restart=rs_)
    err = float((ref - got).abs().max())
    check(err < 1e-5, "2. the brain restarted at a copy's start mid-tick from its source's state and part-gathered tick (shots too): "
          "belief.seq against State frame by frame, largest difference {:.1e}".format(err))
    # 2b. (G4) two copies started on one seat inside one window (frames 17 and 20, breaks on 16 and 19): the window's tick reads the later
    #     copy's part and state alone (learn30g.latest_in_window, as chunk_restarts keeps them), the restarts given in either order
    from teacher.train import learn30g as L30G
    done = torch.zeros(T, B)
    done[16, 2] = 1
    done[19, 2] = 1
    S = BEL.State(B, L, "cpu")
    S.s = s0.clone()
    ticks, keeps = [], {}
    with torch.no_grad():
        for t in range(T):
            if t in (17, 20):
                src = 1 if t == 17 else 0
                keeps[t] = dict(s=S.s[src].clone(), sum=S.sum[src].clone(), mx=S.mx[src].clone(), cnt=S.cnt[src].clone(), shc=S.shc[src].clone())
                for nm in ("s", "sum", "mx", "cnt", "shc"):
                    getattr(S, nm)[2] = keeps[t][nm]
            S.frame(mod, x[t], (t + 1) % K == 0, shots=shots[t])
            if (t + 1) % K == 0:
                ticks.append(S.s.clone())
            S.reset(done[t])
        ref = torch.stack(ticks)
        errs = []
        for order in ((20, 17), (17, 20)):
            tt, bb = torch.tensor(order), torch.tensor([2, 2])
            kb = L30G.latest_in_window(tt, bb, K)
            rs_ = dict(t=tt[kb], b=bb[kb], **{k: torch.stack([keeps[o][k] for o in order])[kb] for k in ("s", "sum", "mx", "cnt", "shc")})
            got = BEL.seq(mod, x, done, s0, K, gru_fn=TP.gru_seq, shots=shots, restart=rs_)
            errs.append(float((ref - got).abs().max()))
    check(max(errs) < 1e-5 and int(kb.sum()) == 1, "2b. the brain with two copies started on one seat inside one window: the later one's "
          "part and state alone, against State frame by frame, largest difference {:.1e} (both orders)".format(max(errs)))
    # 3. the item picker
    from teacher import head2_torch as H2
    from teacher.train import settings30  # noqa: F401
    import torch.nn as nn

    class Mod(nn.Module):                                    # (a made-up item picker of the shape head2_torch reads)
        def __init__(self):
            super().__init__()
            self.gru = nn.GRUCell(6, 5)
            self.plan_out = nn.Linear(5, 3)
            self.target = nn.Linear(5, 4)
            self.plan_in = nn.Linear(3, 7)
            self.inp = nn.Linear(6, 6)
            self.gate, self.mix, self.add = torch.tensor(0.5), torch.tensor(0.1), torch.tensor(0.2)
    m = Mod()
    Lh = dict(size=5, plan=3, n_target=4, every=8)
    pre0 = H2.pre
    H2.pre = lambda mod, u_: u_                              # (the made-up module's input as given)
    try:
        T, B, K = 32, 3, 8
        U = torch.randn(T // K, B, 6)
        dn = torch.ones(T, B)
        dn[10, 1] = 0.0                                      # (the copy's break on frame 10: player 1 restarts at 11)
        St = H2.State(B, Lh, "cpu")
        St.s, St.valid = torch.randn(B, 5), torch.ones(B)
        s0, v0 = St.snap()
        held, keep = [], None
        with torch.no_grad():
            for t in range(T):
                if t == 11:
                    keep = (St.s[0].clone(), St.valid[0].clone())
                    St.s[1], St.valid[1] = keep
                held.append(St.s.clone() * St.valid[:, None])
                if (t + 1) % K == 0:
                    St.tick(m, U[t // K])
                St.reset(1.0 - dn[t])
            ref = torch.stack(held)
            out = H2.seq(m, Lh, U, dn, s0, v0, restart=(torch.tensor([11]), torch.tensor([1]), keep[0][None], keep[1][None]))
        # 3b. (G4) two copies started on player 1 inside one segment (frames 18 and 21, breaks on 17 and 20), the restarts given in either
        #     order: frames 18 to 20 read the first's state, 21 on the second's, and the segment's tick starts from the second's
        dn2 = torch.ones(T, B)
        dn2[17, 1] = 0.0
        dn2[20, 1] = 0.0
        St = H2.State(B, Lh, "cpu")
        St.s, St.valid = s0.clone(), v0.clone()
        held2, keeps = [], {}
        with torch.no_grad():
            for t in range(T):
                if t in (18, 21):
                    src = 0 if t == 18 else 2
                    keeps[t] = (St.s[src].clone(), St.valid[src].clone())
                    St.s[1], St.valid[1] = keeps[t]
                held2.append(St.s.clone() * St.valid[:, None])
                if (t + 1) % K == 0:
                    St.tick(m, U[t // K])
                St.reset(1.0 - dn2[t])
            ref2 = torch.stack(held2)
            errs2 = []
            for order in ((21, 18), (18, 21)):
                o2 = H2.seq(m, Lh, U, dn2, s0, v0, restart=(torch.tensor(order), torch.tensor([1, 1]),
                                                             torch.stack([keeps[o][0] for o in order]),
                                                             torch.stack([keeps[o][1] for o in order])))
                errs2.append(float((ref2 - o2["s_held"]).abs().max()))
    finally:
        H2.pre = pre0
    err = float((ref - out["s_held"]).abs().max())
    check(max(errs2) < 1e-5, "3b. the item picker with two copies started on one seat inside one segment: each frame's held state against "
          "State frame by frame, largest difference {:.1e} (both orders)".format(max(errs2)))
    check(err < 1e-5, "3. the item picker restarted at a copy's start from its source's state: head2_torch.seq's held state each frame "
          "reads against State frame by frame, largest difference {:.1e}".format(err))
    print("{} failed".format(len(fails)) if fails else "all passed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
