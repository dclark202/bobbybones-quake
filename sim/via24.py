"""2.4b (docs/runs/2.4/2.4b/CARD.md & SPEC.md): learned intermediate via-point waypoint bend (via24).

`head2` keeps Red Armor / Mega Health as the unbroken macro destination (`NEAR23=0`), while `via24` scores
whether to bend the immediate waypoint `w_0` through up to `SLOTS = 4` local perceived items (`<= 1.5 s` walk,
`<= 0.75 s` net detour) — clearing `via_c = -1` and resuming the path to the macro destination on the exact frame
the item is touched.

5-way choice:
  0: straight (no bend; logit always 0.0)
  1..4: bend through candidate slot 0..3 (logit = sc + base + OFF * (1 - via_g), -inf when invalid or via_g <= 0)

Held Gumbel noise `G` has shape `[..., CMAX + 1]` (`G[..., 0]` for straight, `G[..., cand + 1]` for candidate `cand`),
re-drawn only when a new macro trip starts so slot-order permutations cause zero rank-swap oscillation.

Numpy at top level (game server / plugin safe); torch imported inside torch functions only.
"""
import numpy as np

VERSION = 1
SLOTS = 4
N_CHOICES = SLOTS + 1
CMAX = 256
OFF = -12.0
DEFAULT_BASE = -1.0
VIA_F = 24
S_IN = 768


def layout(nf=VIA_F, s_size=S_IN, hid=64, base=DEFAULT_BASE):
    return dict(version=VERSION, nf=int(nf), s=int(s_size), hid=int(hid), slots=SLOTS, off=OFF, base=float(base))


def make_module(L, seed=2402):
    """Scorer: ss (ctx -> hid, no bias), xs (x -> hid, bias), v (hid -> 1) initialized to exact zero."""
    import torch
    import torch.nn as nn

    class Via(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                self.ss = nn.Linear(int(L["s"]), int(L["hid"]), bias=False)
                self.xs = nn.Linear(int(L["nf"]), int(L["hid"]))
                self.v = nn.Linear(int(L["hid"]), 1)
            nn.init.zeros_(self.v.weight)
            nn.init.zeros_(self.v.bias)

    return Via()


def scores(mod, ctx, X):
    """[..., S_IN] x [..., SLOTS, VIA_F] -> [..., SLOTS] (torch)."""
    import torch
    h_ = torch.tanh(mod.ss(ctx.float())[..., None, :] + mod.xs(X.float()))
    return mod.v(h_).squeeze(-1)


def np_scores(W, ctx, X):
    """scores() in numpy: W has ss.weight, xs.weight, xs.bias, v.weight, v.bias."""
    ctx = np.asarray(ctx, np.float32)
    X = np.asarray(X, np.float32)
    h_ = np.tanh((ctx @ W["ss.weight"].T)[..., None, :] + X @ W["xs.weight"].T + W["xs.bias"])
    return (h_ @ W["v.weight"].T)[..., 0] + W["v.bias"][0]


def via_logits(sc, valid, play, via_g, base=DEFAULT_BASE):
    """5-way logits [..., 5]: choice 0 = 0.0, choices 1..4 = sc + base + OFF * (1 - via_g) or -inf (torch)."""
    import torch
    sc_f = sc.float()
    z0 = torch.zeros_like(sc_f[..., :1])
    if float(via_g) <= 0.0:
        ninf = torch.full_like(sc_f, float("-inf"))
        return torch.cat([z0, ninf], -1)
    ok_ = valid.bool() & play.bool()[..., None]
    ninf = torch.full_like(sc_f, float("-inf"))
    slot_lg = torch.where(ok_, sc_f + float(base) + OFF * (1.0 - float(via_g)), ninf)
    return torch.cat([z0, slot_lg], -1)


def np_via_logits(sc, valid, play, via_g, base=DEFAULT_BASE):
    """5-way logits [..., 5] in numpy float32."""
    sc = np.asarray(sc, np.float32)
    z0 = np.zeros(sc.shape[:-1] + (1,), np.float32)
    if float(via_g) <= 0.0:
        ninf = np.full(sc.shape, -np.inf, np.float32)
        return np.concatenate([z0, ninf], -1)
    ok_ = np.asarray(valid, bool) & np.asarray(play, bool)[..., None]
    ninf = np.full(sc.shape, -np.inf, np.float32)
    slot_lg = np.where(ok_, sc + np.float32(float(base) + OFF * (1.0 - float(via_g))), ninf).astype(np.float32)
    return np.concatenate([z0, slot_lg], -1)


def held_noise(G, cand):
    """Candidate-indexed Gumbel noise [..., 5] from G [..., CMAX + 1] and cand [..., SLOTS] (-1 -> 0.0) (torch)."""
    import torch
    c_ = cand.long()
    g0 = G[..., :1]
    idx = (c_ + 1).clamp(0, G.shape[-1] - 1)
    gs = torch.where(c_ >= 0, G.gather(-1, idx), torch.zeros_like(c_, dtype=G.dtype))
    return torch.cat([g0, gs], -1)


def np_held_noise(G, cand):
    """Candidate-indexed Gumbel noise [..., 5] in numpy."""
    c_ = np.asarray(cand, np.int64)
    g0 = G[..., :1]
    idx = np.clip(c_ + 1, 0, G.shape[-1] - 1)
    gs = np.where(c_ >= 0, np.take_along_axis(G, idx, -1), np.float32(0.0)).astype(G.dtype)
    return np.concatenate([g0, gs], -1)


def size(sc, valid):
    """(Rule 13) per-seat max abs score across valid slots -> [...] (torch)."""
    return (sc.abs() * valid.float()).max(-1).values


def record(agg, via_s=None, via_acc=None, via_g=None, via_g_next=None, ez_kinds=None):
    """Build per-update metrics dict for rec['via24']."""
    q = lambda a_, b_, k=4: round(float(a_) / float(b_), k) if float(b_) > 0 else None  # noqa: E731
    out = {}
    if via_g is not None:
        out["g"] = round(float(via_g), 5)
    if via_g_next is not None:
        out["g_next"] = round(float(via_g_next), 5)
    va_ = agg.get("via")
    if va_ is not None:
        V_ = np.asarray(va_, np.float64)
        out["readings"] = int(V_[0])
        out["bends"] = int(V_[1])
        out["taken"] = int(V_[2])
        out["gone"] = int(V_[3])
        out["aborted"] = int(V_[4])
        out["taken_per_bend"] = q(V_[2], V_[1])
        out["gone_per_bend"] = q(V_[3], V_[1])
        out["aborted_per_bend"] = q(V_[4], V_[1])
        out["time_bound_share"] = q(V_[5], V_[6])
    if via_s is not None:
        S_ = np.asarray(via_s, np.float64)
        out["bend_draw_share"] = q(S_[4], S_[5])
        if float(S_[0]) > 0:
            out["roll_slots_mean"] = q(S_[1], S_[0], 2)
    if via_acc is not None:
        A_ = np.asarray(via_acc, np.float64)
        out["size_mean"] = q(A_[0], A_[1], 3)
        out["size_max"] = round(float(A_[2]), 3)
        out["grad"] = q(A_[3], A_[4], 6)
    elif via_s is not None:
        S_ = np.asarray(via_s, np.float64)
        out["size_mean"] = q(S_[2], S_[0], 3)
        out["size_max"] = round(float(S_[3]), 3)
    vk_ = agg.get("via_kind")
    if vk_ is not None and ez_kinds is not None:
        K_ = np.asarray(vk_, np.float64)
        out["by_kind"] = {kn_: [int(K_[j_, 0]), int(K_[j_, 1]), int(K_[j_, 2])]
                          for j_, kn_ in enumerate(ez_kinds) if K_[j_, 0] > 0}
    return out


def flags(rec, cap=40.0):
    """(Rule 13) Flag if size_mean or size_max exceeds cap."""
    out = []
    if not rec:
        return out
    for s_ in ("size_mean", "size_max"):
        v_ = rec.get(s_)
        if v_ is not None and v_ > cap:
            out.append("FLAG (rule 13): via24 {} = {:.2f} is over {}".format(s_, v_, cap))
    return out
