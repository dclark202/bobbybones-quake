"""The aux foretelling lesson's labels made in hindsight from a rollout's truth columns (aux2_labels), the way measure,
and quantile helpers."""
import math
import numpy as np

BRAIN_PFX = ("track.", "trackz.", "belief.", "ahead.", "control.", "fight.", "space.")
AUX_BEL_AGE = 3000.0 / 400.0


def jump_far_rec(agg, agg_map):
    """(JUMP_FAR_P, v0.3.6) jump runs' tries by start, near and far."""
    def one_(v_):
        x_ = np.atleast_1d(v_.get("jump_far", np.zeros(4))).astype(np.float64)
        return x_ if len(x_) == 4 else np.zeros(4)
    a_ = one_(agg)
    return dict(
        near_tries=int(a_[0]), near_over=round(float(a_[1] / max(1.0, a_[0])), 3),
        far_tries=int(a_[2]), far_over=round(float(a_[3] / max(1.0, a_[2])), 3),
        by_map={m_: [int(x_[0]), round(float(x_[1] / max(1.0, x_[0])), 2), int(x_[2]), round(float(x_[3] / max(1.0, x_[2])), 2)]
                for m_, x_ in ((m_, one_(v_)) for m_, v_ in agg_map.items()) if x_[0] + x_[2] > 0},
    )


def aux_labels(A, dn, ix, frames):
    """(--aux; stage B, part 1) hindsight labels for place, appear, fight, and items."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    Wa, Wf, Wd = (int(x) for x in frames)
    dev_ = A.device
    S, E = A[:T], A[1:]
    BIG = 1 << 30
    tt = torch.arange(T + 1, device=dev_)[:, None]

    def nxt(flag):
        c_ = torch.where(flag, tt[:flag.shape[0]].expand(flag.shape), torch.full(flag.shape, BIG, dtype=torch.long, device=dev_))
        return torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))

    t0 = tt[:T]
    vis = A[..., ix["en_in_view"]] > 0.5
    hid = (S[..., ix["en_alive"]] > 0.5) & ~vis[:T]
    nc = nxt((dn > 0.5) | (E[..., ix["died"]] > 0.5))
    Y = torch.zeros(T, n, 8, dtype=torch.float32, device=dev_)
    M = torch.zeros(T, n, 6, dtype=torch.bool, device=dev_)
    Y[..., 0:3] = S[..., ix["en_fwd"]:ix["en_fwd"] + 3] / 1500.0
    M[..., 0] = hid
    na = nxt(vis)[:T]
    M[..., 1] = hid & (na - t0 <= Wa) & (nc >= na)
    yw = torch.deg2rad(A[..., ix["yaw"]])
    c_, s_ = torch.cos(yw), torch.sin(yw)
    f_, l_ = A[..., ix["en_fwd"]], A[..., ix["en_left"]]
    ew = torch.stack([A[..., ix["x"]] + c_ * f_ - s_ * l_, A[..., ix["y"]] + s_ * f_ + c_ * l_, A[..., ix["z"]] + A[..., ix["en_up"]]], -1)
    to = torch.gather(ew, 0, na.clamp(max=T)[..., None].expand(T, n, 3)) - S[..., ix["x"]:ix["x"] + 3]
    tz = to[..., 2] + 4.0 - S[..., ix["eye_h"]]
    ay = torch.rad2deg(torch.atan2(to[..., 1], to[..., 0])) - S[..., ix["yaw"]]
    ap = -torch.rad2deg(torch.atan2(tz, torch.hypot(to[..., 0], to[..., 1]) + 1e-6)) - S[..., ix["pitch"]]
    Y[..., 3] = ((ay + 180.0) % 360.0 - 180.0) / 90.0 * M[..., 1]
    Y[..., 4] = ap / 90.0 * M[..., 1]
    nf, nd = nxt(E[..., ix["frag"]] > 0.5), nxt(E[..., ix["fragged"]] > 0.5)
    lim = torch.minimum(t0 + (Wf - 1), nc)
    C = (nd <= lim).long() * 2
    C = torch.where((nf <= lim) & (nf <= nd), torch.ones_like(C), C)
    M[..., 2] = vis[:T] & (t0 + Wf <= T)
    P = torch.cat([torch.zeros(1, n, dtype=torch.float64, device=dev_),
                   torch.cumsum((E[..., ix["dmg_dealt"]] - E[..., ix["dmg_taken"]]).double(), 0)])
    end = torch.minimum(t0 + (Wd - 1), nc).clamp(max=T - 1)
    Y[..., 5] = ((torch.gather(P, 0, end + 1) - P[:T]) / 100.0).float()
    M[..., 3] = vis[:T] & (t0 + Wd <= T)
    for k_, nm_ in enumerate(("mega_s", "red_s")):
        Y[..., 6 + k_] = S[..., ix[nm_]] / 40.0
        M[..., 4 + k_] = S[..., ix[nm_]] < 39.99
    return Y, M, C


def aux_guess(A, dn, ix, window):
    """(--aux-heads target, strength, first) hindsight labels for enemy target, band/weapon, first item take."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    W = int(window)
    dev_ = A.device
    S, E = A[:T], A[1:]
    BIG = 1 << 30
    t0 = torch.arange(T, device=dev_)[:, None]

    def nxt(flag):
        c_ = torch.where(flag, t0.expand(flag.shape), torch.full(flag.shape, BIG, dtype=torch.long, device=dev_))
        return torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))

    alive = S[..., ix["en_alive"]] > 0.5
    seen = S[..., ix["en_in_view"]] > 0.5
    K = torch.zeros(T, n, 5, dtype=torch.long, device=dev_)
    M = torch.zeros(T, n, 6, dtype=torch.bool, device=dev_)
    tg = S[..., ix["en_target"]].round().long()
    K[..., 0] = tg.clamp(min=0)
    M[..., 0] = alive & (tg >= 0)
    M[..., 5] = M[..., 0] & ~seen
    K[..., 1] = S[..., ix["en_band"]].round().long().clamp(0, 3)
    M[..., 1] = alive
    K[..., 2] = S[..., ix["en_weapon"]].round().long().clamp(min=0)
    M[..., 2] = alive & ~seen
    lim = torch.minimum(t0 + (W - 1), nxt(dn > 0.5))
    for k_, (it_, tk_) in enumerate((("mega_s", "mega_take"), ("red_s", "red_take"))):
        who = E[..., ix[tk_]].round().long()
        nt = nxt(who > 0)
        K[..., 3 + k_] = torch.where(nt <= lim, torch.gather(who, 0, nt.clamp(max=T - 1)), torch.zeros_like(who))
        M[..., 3 + k_] = (S[..., ix[it_]] < 39.99) & alive & (t0 + W <= T)
    return K, M


def aux_near(A, dn, ix, window):
    """(--aux-heads near) landmark nearest the enemy now and `window` frames later."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    W = max(1, int(window))
    dev_ = A.device
    S = A[:T]
    BIG = 1 << 30
    t0 = torch.arange(T, device=dev_)[:, None]
    c_ = torch.where(dn > 0.5, t0.expand(dn.shape), torch.full(dn.shape, BIG, dtype=torch.long, device=dev_))
    ne = torch.flip(torch.cummin(torch.flip(c_, (0,)), 0).values, (0,))
    alive = S[..., ix["en_alive"]] > 0.5
    seen = S[..., ix["en_in_view"]] > 0.5
    nr = A[..., ix["en_near"]].round().long()
    lt = nr[(t0[:, 0] + W).clamp(max=T)]
    K = torch.zeros(T, n, 2, dtype=torch.long, device=dev_)
    M = torch.zeros(T, n, 4, dtype=torch.bool, device=dev_)
    K[..., 0] = nr[:T].clamp(min=0)
    M[..., 0] = alive & (nr[:T] >= 0)
    K[..., 1] = lt.clamp(min=0)
    M[..., 1] = alive & (lt >= 0) & (t0 + W <= T) & (ne >= t0 + W)
    M[..., 2] = M[..., 0] & ~seen
    M[..., 3] = M[..., 1] & ~seen
    return K, M


def aux_life(A, dn, ix, life0=None):
    """(--aux-fresh, --aux-tail) age of life in frames on each rollout row."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    rs = torch.zeros(T + 1, n, dtype=torch.bool)
    rs[1:] = (A[1:, :, ix["died"]].float() > 0.5) | (dn > 0.5)
    tt = torch.arange(T + 1)[:, None].expand(T + 1, n)
    last = torch.cummax(torch.where(rs, tt, torch.full_like(tt, -1)), 0).values
    l0 = torch.zeros(n, dtype=torch.long) if life0 is None else life0.long()
    return torch.where(last >= 0, tt - last, l0[None, :] + tt)


def aux_known(bel, life, secs, dt=0.025):
    """(--aux-fresh) whether place and near may be asked on each frame."""
    import torch
    ok = bel[..., 0] > 0.5
    ag = bel[..., 4]
    bt = torch.where(ok & (ag < 0.99999), ag * AUX_BEL_AGE, torch.full_like(ag, 99.0))
    ls = life.float() * dt
    return (ls >= secs) | (bt <= ls + 1e-3)


def aux2_labels(A, dn, bel, ix, fr, fw, nw, guess, near, fresh, unseen, tw, tail=None, life0=None, chunk=4096):
    """(v0.2.2) combined aux labels with tail stitching, freshness filter, and unseen mask."""
    import torch
    T, n = A.shape[0] - 1, A.shape[1]
    assert 0 <= tw <= T, (tw, T)
    TW = 0 if tail is None else int(tail["a"].shape[0])
    Ae = A if not TW else torch.cat([tail["a"], A])
    De = dn if not TW else torch.cat([tail["dn"], dn])
    out = {k_: [] for k_ in ("Y", "M", "C", "K", "KM", "N", "NM")}
    for c0_ in range(0, n, chunk):
        a_, d_ = Ae[:, c0_:c0_ + chunk].float(), De[:, c0_:c0_ + chunk]
        y_, m_, c_ = aux_labels(a_, d_, ix, fr)
        out["Y"].append(y_.half())
        out["M"].append(m_)
        out["C"].append(c_.to(torch.uint8))
        if guess:
            k_, m_ = aux_guess(a_, d_, ix, fw)
            out["K"].append(k_.to(torch.uint8))
            out["KM"].append(m_)
        if near:
            k_, m_ = aux_near(a_, d_, ix, nw)
            out["N"].append(k_.to(torch.uint8))
            out["NM"].append(m_)
    R = {k_: (torch.cat(v_, 1) if v_ else None) for k_, v_ in out.items()}
    st = {}
    life = aux_life(A, dn, ix, life0)
    keep = None
    if fresh > 0:
        keep = aux_known(bel, life, fresh)
        kc = keep[:T]
        hid = (A[:T, :, ix["en_alive"]].float() > 0.5) & (A[:T, :, ix["en_in_view"]].float() <= 0.5)
        cut = hid & ~kc
        st["fresh_cut"] = round(float(cut.sum()) / max(1.0, float(hid.sum())), 4)
        st["fresh_cut_old_belief"] = round(float((cut & (bel[:T, :, 0] > 0.5)).sum()) / max(1.0, float(cut.sum())), 4)
        kx = kc if not TW else torch.cat([tail["keep"], kc])
        R["M"][..., 0] &= kx
        if R["NM"] is not None:
            R["NM"] &= kx[..., None]
    if unseen and R["NM"] is not None:
        R["NM"][..., 0] = R["NM"][..., 2].clone()
        R["NM"][..., 1] = R["NM"][..., 3].clone()
    if TW:
        add_ = {}
        for q_, k_ in (("M", "m"), ("KM", "km"), ("NM", "nm")):
            if R[q_] is not None:
                R[q_][:TW] &= ~tail[k_]
                add_[q_] = [round(float(x_) / max(1.0, float(y_)), 4) for x_, y_ in zip(R[q_][:TW].sum((0, 1)).tolist(), R[q_][TW:].sum((0, 1)).tolist())]
        st["tail_added"] = add_
    R["tw"], R["life"], R["stats"], R["tail"] = TW, life[T].clone(), st, None
    if tw > 0:
        s_ = slice(TW + T - tw, TW + T)
        R["tail"] = dict(a=A[T - tw:T].clone(), dn=dn[T - tw:].clone(), keep=None if keep is None else keep[T - tw:T].clone(),
                         m=R["M"][s_].clone(), km=None if R["KM"] is None else R["KM"][s_].clone(), nm=None if R["NM"] is None else R["NM"][s_].clone())
    return R


def way_measure(store, keep=50, least=30, same=200.0):
    """(WAYS) share of trips between the same two places on the commonest way."""
    out = {}
    for mp_ in sorted(store):
        sh, nt = [], 0
        for key in sorted(store[mp_]):
            tr = store[mp_][key][-keep:]
            if len(tr) < least:
                continue
            P = np.asarray(tr, np.float64).reshape(len(tr), -1, 3)
            lead = [0]
            for i in range(1, len(P)):
                if np.linalg.norm(P[lead] - P[i], axis=2).mean(1).min() > same:
                    lead.append(i)
            lab = np.linalg.norm(P[:, None] - P[lead][None], axis=3).mean(2).argmin(1)
            sh.append(float(np.bincount(lab).max()) / len(P))
            nt += len(P)
        if sh:
            out[mp_] = dict(commonest=round(100.0 * float(np.mean(sh)), 1), pairs=len(sh), trips=nt)
    return out


def _qt(x, q):
    """torch.quantile on at most 4M numbers."""
    import torch
    x = x.flatten().float()
    if x.numel() > 4000000:
        x = x[::int(math.ceil(x.numel() / 4000000))]
    return torch.quantile(x, q)
