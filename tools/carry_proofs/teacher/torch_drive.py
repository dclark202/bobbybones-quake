"""Proof 6a, the one frame both torch players are driven through (this file is loaded by its path in both processes: the first
repository's torch code, exec'd from its source in a process of its own, teacher/proof/torch_ref.py; and teacher/torch_policy.py,
teacher/proof/torch_mine.py). It does for a batch of seat-frames what the trainer's rollout does on one frame (the first repository at
3.0c's code, 47f2017: sim/train_duel_rnn.py rollout(), the lines around net.step and BS_.frame), each row from its own state:

  the item picker's held outputs from its state (head2.State, refresh), its adds into the hands (State.adds)
  net.step(x, h, xl=, bt=, g2=)                     the hands: logits [n, 145] with every add, value v, the fast memory after
  net.v2(h), head2.value(head2, s, h)               the hands' second value, the item picker's value (before its tick, as the rollout)
  belief.State.frame(net.belief, x, tick)            the brain (rows split by whether their brain ticks on this frame)
  at a tick: net.track, net.trackz, net.ahead on the brain's state; head2.feats (control_t, fight_t, goal_u), State.tick
  the win value (win_value's module on [the brain's state, the hands' memory] at half precision, as the teacher's values())
  dists(logits): every output's log-probability of fixed choices (key sets among them) and entropy; legs_fwd, legs_lp

and, with grad=True, a fixed loss on every output (sums of each output times fixed random weights) whose gradient reaches every weight.

    run(M, net, wv, B, grad) -> (outputs {name: array}, gradients {parameter name: array} or {})
      M   a namespace: dists, legs_fwd, legs_lp, head2_, belief_, H2L, BEL_L, KS_CODE
      B   the batch (teacher/proof/torch_batch.py's npz as a dict of arrays)"""
import numpy as np


def _w(name, shape):
    """the loss's fixed weights for an output: a stream of their own by the output's name"""
    rs = np.random.default_rng(abs(hash_name(name)) % (2 ** 32))
    return rs.standard_normal(shape).astype(np.float32)


def hash_name(s):
    h = 1469598103934665603
    for c in s.encode():
        h = ((h ^ c) * 1099511628211) % (2 ** 63)
    return h


def _group(M, net, wv, B, rows, tick, grad, torch):
    dev = next(net.parameters()).device
    H2L, BEL_L = M.H2L, M.BEL_L
    head2_, belief_ = M.head2_, M.belief_
    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a[rows]), dtype=dt).to(dev)     # noqa: E731
    n = len(rows)
    x, h, xl, bt = T(B["x"]), T(B["h"]), T(B["xl"]), T(B["bt"])
    S = int(H2L["size"])
    H2S = head2_.State(n, H2L, x.device)
    H2S.s = T(B["h2s"])[:, :S].contiguous()
    H2S.valid = T(B["h2s"])[:, S].contiguous()
    H2S.refresh(net.head2)
    g2 = H2S.adds(net.head2)
    lg, v, h1 = net.step(x, h, xl=xl, bt=bt, g2=g2)
    out = dict(logits=lg, v=v, h=h1, v2=net.v2(h1), vh=head2_.value(net.head2, H2S.s, h1), zl=net.zl)
    BS = belief_.State(n, BEL_L, x.device)
    BS.s, BS.sum, BS.mx, BS.cnt = T(B["b_s"]), T(B["b_sum"]), T(B["b_mx"]), T(B["b_cnt"])
    BS.frame(net.belief, x, bool(tick))
    out.update(b_s=BS.s, b_sum=BS.sum, b_mx=BS.mx, b_cnt=BS.cnt)
    if tick:
        sb = BS.s
        trk, trz, ah = net.track(sb), net.trackz(sb), net.ahead(sb)
        kf, on = T(B["kf"]), T(B["hon"])
        u2 = head2_.feats(H2L, hands=h1, ctrl=head2_.control_t(net, sb, h1, head2_.ctrl_src(H2L)), fight=head2_.fight_t(net, sb, h1, H2L),
                          wv=None, goal=head2_.goal_u(H2L, kf, on), brain=sb, trk=trk, trz=trz, ahead=ah, obs=x)
        H2S.tick(net.head2, u2)
        out.update(trk=trk, trz=trz, ahead=ah, u2=u2)
    out.update(h2_s=H2S.s, h2_valid=H2S.valid, h2_plan=H2S.plan, h2_bias=H2S.bias, h2_raw=H2S.raw)
    out["win"] = wv(torch.cat([BS.s, h1], 1).half().float()).squeeze(-1)
    act = T(B["act"], torch.long)
    ds = M.dists(lg)
    out["logp"] = torch.stack([d.log_prob(act[:, j]) for j, d in enumerate(ds)], -1)
    out["ent"] = torch.stack([d.entropy() for d in ds], -1)
    lgl = M.legs_fwd(net, xl)
    llp, _, _ = M.legs_lp(lgl, T(B["legs_raw"], torch.long), T(B["dc"]), T(B["lo"]))
    out.update(legs_logits=lgl, legs_lp=llp)
    return out


def _seq(M, net, B, U_rows, torch):
    """the learning step's sequence forms on the first side's first seats: T frames from a frame after a brain tick, every seat a
    sequence; one reset (done) inside. belief.seq (gru_seq and the loop), head2.seq (fast with gru_seq, and the plain loop) on the ticks'
    inputs the frame pass made (U_rows: [J, B] rows of the batch whose u2 they are), the hands over the sequence as the update's pass
    makes them (hx, enc, attn with bg, uni_parts, the head's gin, gru_seq, pi, mix_in, add_bias for the pull and the lever, out_)"""
    dev = next(net.parameters()).device
    H2L, BEL_L, head2_, belief_ = M.H2L, M.BEL_L, M.head2_, M.belief_
    R, U = U_rows
    J, Bn = R.shape
    K = int(H2L["every"])
    T = J * K
    f0 = np.asarray(B["frame"])[R[0]] - (K - 1)
    rows = np.asarray(B["frame0_row"])[R[0]][None, :] + (f0[None, :] + np.arange(T)[:, None]) * Bn   # [T, B] the rows, frame by frame
    assert (np.asarray(B["frame"])[rows] == f0[None, :] + np.arange(T)[:, None]).all(), "the sequence's rows are not consecutive frames"
    t = lambda k: torch.as_tensor(np.ascontiguousarray(np.asarray(B[k])[rows])).to(dev)     # noqa: E731
    xs, xls, bts = t("x"), t("xl"), t("bt")
    done = torch.zeros(T, Bn, device=dev)
    done[11, 1] = 1.0
    dn = 1.0 - done
    s0b = torch.as_tensor(np.asarray(B["b_s"])[rows[0]]).to(dev)
    S = int(H2L["size"])
    h2s0 = torch.as_tensor(np.asarray(B["h2s"])[rows[0]]).to(dev)
    out = {}
    out["bel_seq"] = belief_.seq(net.belief, xs, done, s0b, int(BEL_L["every"]), gru_fn=M.gru_seq)
    out["bel_seq_loop"] = belief_.seq(net.belief, xs, done, s0b, int(BEL_L["every"]))
    ho_f = head2_.seq(net.head2, H2L, U, dn, h2s0[:, :S], h2s0[:, S], plan_grad=0.0, gru_fn=M.gru_seq, fast=True)
    ho_s = head2_.seq(net.head2, H2L, U, dn, h2s0[:, :S], h2s0[:, S], plan_grad=0.0)
    for k in ("gin", "bias", "s_held", "s", "raw"):
        out["h2seq_f_" + k] = ho_f[k]
        out["h2seq_s_" + k] = ho_s[k]
    xh = net.hx(xs)
    e = net.enc(xh) + net.attn(xh.reshape(-1, xh.shape[-1]), bt=bts.reshape(-1, bts.shape[-1]), bg=1.0).view(T, Bn, -1)
    dadd, gadd = net.uni_parts(xls)
    eg = e + dadd + ho_f["gin"]
    h0 = torch.as_tensor(np.asarray(B["h"])[rows[0]]).to(dev)
    hs = M.gru_seq(net.gru, eg, h0, done)
    hs_l = M.gru_seq(net.gru, eg, h0, done, lay=M.gru_layout(done.cpu(), done.device))
    lg = net.pi(hs)
    lg = head2_.mix_in(lg, (None, ho_f["bias"].detach(), ho_f["k"], ho_f["raw"], ho_f["a"]), M.HD_I0)
    pull = torch.as_tensor(_w("pull", (T, Bn, int(H2L["n_target"])))).to(dev)
    lg = head2_.add_bias(lg, pull, M.HD_I0)
    lev = torch.as_tensor(_w("lev", (T, Bn))).to(dev)
    lg = head2_.add_bias(lg, M.fightnet_.lever_vec(lev, int(H2L["n_target"]), torch), M.HD_I0)
    ug = gadd(hs)
    lg = net.out_(lg, hs, (lambda _: ug))
    out.update(seq_hs=hs, seq_hs_lay=hs_l, seq_logits=lg, seq_v=net.v(hs).squeeze(-1), seq_v2=net.v2(hs), seq_dadd=dadd, seq_e=e)
    return out


def run(M, net, wv, B, grad):
    import torch
    tick = np.asarray(B["tick"], bool)
    groups = [(np.nonzero(tick)[0], True), (np.nonzero(~tick)[0], False)]
    outs = []
    with torch.set_grad_enabled(grad):
        for rows, tk in groups:
            if len(rows):
                outs.append((rows, _group(M, net, wv, B, rows, tk, grad, torch)))
        trow = outs[0][0]                                    # (the tick rows' u2, for head2.seq: the first side's first 6 ticks)
        side = np.asarray(B["side"])[trow]
        sel = trow[side == 0]
        fr = np.asarray(B["frame"])[sel]
        K = int(M.H2L["every"])
        f_t = [f for f in sorted(set(fr.tolist())) if f >= K - 1][:6]
        Bn = int(np.asarray(B["seats"])[0])
        R = np.stack([sel[fr == f] for f in f_t])             # [J, B] in seat order
        u2 = outs[0][1]["u2"]
        pos = {int(r): i for i, r in enumerate(trow)}
        U = torch.stack([u2[torch.as_tensor([pos[int(r)] for r in R[j]], device=u2.device)] for j in range(len(R))]).detach()
        sq = _seq(M, net, B, (R, U), torch)
        if grad:
            loss = 0.0
            for rows, o in outs:
                for k, t in o.items():
                    if not t.requires_grad:
                        continue
                    w = torch.as_tensor(_w(k + ("_t" if len(rows) and tick[rows[0]] else "_n"), tuple(t.shape))).to(t.device)
                    loss = loss + (torch.nan_to_num(t, neginf=0.0, posinf=0.0) * w).sum() / float(len(rows))
            for k, t in sq.items():
                if t.requires_grad:
                    w = torch.as_tensor(_w(k, tuple(t.shape))).to(t.device)
                    loss = loss + (torch.nan_to_num(t, neginf=0.0, posinf=0.0) * w).sum() / float(t.shape[0] * t.shape[1])
            for p in list(net.parameters()) + list(wv.parameters()):
                p.grad = None
            loss.backward()
    n = len(tick)
    res = {}
    for rows, o in outs:
        for k, t in o.items():
            a = t.detach().float().cpu().numpy()
            if k not in res:
                res[k] = np.full((n,) + a.shape[1:], np.nan, np.float32)
            res[k][rows] = a
    for k, t in sq.items():
        res[k] = t.detach().float().cpu().numpy()
    grads = {}
    if grad:
        for k, p in list(net.named_parameters()) + [("wv." + k, p) for k, p in wv.named_parameters()]:
            grads[k] = np.zeros(tuple(p.shape), np.float32) if p.grad is None else p.grad.detach().float().cpu().numpy()
    return res, grads
