"""One movement network, steps 3 and 4 (v0.4, branch um34): his legs' branch (LEGS_IN, B-253: 61 -> 256 -> 256 -> 17 in
the trainer's Policy as legs.0, legs.2, legs.4) reaches the rest of his network in two ways, each behind a trainer flag
that is off by default, each starting exactly where the network was.

  step 3, --legs-feat: the branch's second hidden layer (256 numbers, after its tanh) goes through a new layer
          "legs_door" (Linear 256 -> 256, at zero) and is added to his fast GRU's input on every frame (the branch is
          worked out on every frame for it, whether his legs drive or not). Only the GRU reads it: the slow memory, the
          head's running mean and the attention part see the encoder's numbers as before.
  step 4, --legs-guide: his own movement outputs (forward, sideways, vertical, turn, walk, zoom: LEGS_TAKES) get
          w_j * (the branch's choice mapped onto that output's bins, as log-probabilities), w a learnt number per output
          starting at 0: p_his ~ p_own * p_branch^w (a product of experts; w = 1 is the plain product). The mapping is
          the one _legs_step() uses to turn the branch's draws into his keys: forward and sideways bin for bin, the
          branch's jump (2) onto his vertical key's first two bins (his crouch, the third, never: the floor), the
          branch's nine turn bins onto his turn bins by duel_env's t_turn (the nearest of TURN; several of the branch's
          bins on one of his are summed), walk and zoom "off" (the branch lets them go). A bin the branch never gives
          reads FLOOR. The guide is added on every frame; it counts only where his own outputs drive (the trainer's
          head_masks drop the frames his legs moved him), so it acts on the frames with the switch off.
  Both: only on rows where the branch has a way (its inputs are not all zero: duel_env's legs_prep() gives zeros on
  the rows without one, legs_xok); elsewhere they add nothing. With legs_door at zero and w at zero every answer is
  the old one bit for bit (x + 0 = x). The branch's numbers are detached: neither lesson moves the branch (with
  --legs-learn the branch still learns from its own draws as before).

The layout ("legs_unify" in a checkpoint, as text in policy.npz) carries the mapping, so the numpy side needs nothing
of the simulator. Numpy only at the top (the plugins import this file on a game server); torch inside the t_ functions.

Copied for the teacher (qlbot2 teacher/); trimmed: the torch side, the layout's making, the 2.4i mid lifts, the turn maps, describe, np_residual; in np_branch the narrower and wider branch
(legs_prep's width is the branch's); in np_guide_add the soft floor, the unmap fade, the positive-only yaw (each 0 in both saves); in
np_gate_add the yaw gate (0); in mid30_offsets the other-table case."""

import numpy as np
_T23 = [0.03, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60]
_T61 = [0.03, 0.1, 0.17, 0.25, 0.35, 0.5, 0.65, 0.82, 1.0, 1.2, 1.45, 1.7, 2.0, 2.35, 2.75, 3.2, 3.6, 4.0, 4.6, 5.3, 6.0, 7.0, 8.0, 9.5, 11.2, 13.0, 15.0, 21.0, 30.0, 60.0]
_P15 = [0.03, 0.1, 0.3, 1, 3, 8, 20]
_P35 = [0.03, 0.1, 0.18, 0.3, 0.48, 0.7, 1.0, 1.4, 1.9, 2.4, 3.0, 4.0, 5.2, 6.5, 8.0, 12.5, 20.0]


def mid30_groups(new_pos, old_pos):
    """(3.0a) each bin of the new table (from its positive half new_pos) belongs to its NEAREST old bin in degrees (ties: the
    smaller magnitude). -> (the new index of each bin's old bin [N], the group's size m of each bin [N], is-old [N])"""
    new_vals = np.array([-v for v in reversed(new_pos)] + [0] + list(new_pos), np.float64)
    old_vals = np.array([-v for v in reversed(old_pos)] + [0] + list(old_pos), np.float64)
    pos_ = {float(v): j for j, v in enumerate(new_vals)}
    assert all(float(v) in pos_ for v in old_vals), "the old bins must be a subset of the new"
    owner = np.zeros(len(new_vals), np.int64)
    for j, v in enumerate(new_vals):
        d_ = np.abs(old_vals - v)
        c_ = np.nonzero(d_ == d_.min())[0]
        k_ = c_[np.argmin(np.abs(old_vals[c_]))]             # (a tie: the smaller magnitude)
        owner[j] = pos_[float(old_vals[k_])]
    m = np.bincount(owner, minlength=len(new_vals))[owner]
    is_old = owner == np.arange(len(new_vals))
    return owner, m, is_old


def mid30_offsets(action_dims, g):
    """(3.0a, TURN_MID_G = g) the opening of the 61 yaw and 35 pitch steps, added to his final logits [sum(action_dims)]:
    in each group (an old bin and the new bins nearest it, m members, every member with the old bin's own logit before
    this) the old bin gets -ln(1 + (m - 1) g) and each new member ln(g) - ln(1 + (m - 1) g) (ln(g) at least -30: closed at
    g = 0), so the group's total chance is the old bin's, at every g, exactly. Zeros for any other table"""
    ad = [int(d) for d in action_dims]
    off = np.zeros(sum(ad), np.float32)
    g = min(1.0, max(0.0, float(g)))
    lg_ = max(np.log(g), -30.0) if g > 0.0 else -30.0
    for h_, (new_, old_) in ((3, (_T61, _T23)), (4, (_P35, _P15))):
        owner, m, is_old = mid30_groups(new_, old_)
        den_ = np.log1p((m - 1) * g)
        o_ = np.where(is_old, -den_, lg_ - den_)
        off[sum(ad[:h_]):sum(ad[:h_ + 1])] = o_.astype(np.float32)
    return off


def np_way(xl):
    """[B] float32: 1 where the branch has a way (its inputs are not all zero)"""
    return (np.abs(np.asarray(xl)).max(-1) > 0).astype(np.float32)


def np_branch(W6, xl):
    """the branch on its inputs: (the second hidden layer [B, 256], the logits [B, 17]). W6: w0, b0, w1, b1, wp, bp"""
    w0, b0, w1, b1, wp, bp = W6
    x = np.asarray(xl, np.float32)
    h2 = np.tanh(np.tanh(x @ w0.T + b0) @ w1.T + b1)
    return h2, h2 @ wp.T + bp


def np_door(Wd, bd, h2, ok):
    """what legs_door adds to his fast GRU's input [B, 256]"""
    return (h2 @ Wd.T + bd) * ok[:, None]


def np_guide_add(lay, w, lgl, ok, total, unmap_fade=None, pos_yaw=None, soft_floor=None):
    """what the guide adds to his logits [B, total]. w: [6] (the static guide) or [B, 6] (the gate g(h), v0.3.4 A)"""
    uf_ = float(lay.get("unmap_fade", 0.0) if unmap_fade is None else unmap_fade)
    py_ = float(lay.get("pos_yaw", 0.0) if pos_yaw is None else pos_yaw)
    sf_ = float(lay.get("soft_floor", 0.0) if soft_floor is None else soft_floor)
    floor_ = lay["floor"]
    eps_ = float(np.exp(floor_) * (1.0 - sf_) + 0.05 * sf_) if sf_ > 0.0 else 0.0
    off = np.concatenate([[0], np.cumsum(lay["action_dims"])]).astype(int)
    bo = np.concatenate([[0], np.cumsum(lay["bdims"])]).astype(int)
    add = np.zeros((len(lgl), total), np.float32)
    for i, (o, s) in enumerate(zip(lay["outs"], lay["src"])):
        M = np.asarray(lay["M"][i], np.float32)
        if s < 0:
            q = np.broadcast_to(M[:, 0], (len(lgl), M.shape[0]))
        else:
            l_ = lgl[:, bo[s]:bo[s + 1]].astype(np.float32)
            e_ = np.exp(l_ - l_.max(-1, keepdims=True))     # (softmax as torch works it out)
            q = (e_ / e_.sum(-1, keepdims=True)) @ M.T
        lq = np.log(np.maximum(q, np.exp(floor_)))
        wi = w[:, i:i + 1] if np.ndim(w) > 1 else w[i]
        add[:, off[o]:off[o + 1]] = wi * lq * ok[:, None]
    return add


def np_place(lay, v, total):
    """(v0.3.4 A) the motor layer's numbers [B, motor] in their outputs' places in his logits [B, total], zeros elsewhere"""
    off = np.concatenate([[0], np.cumsum(lay["action_dims"])]).astype(int)
    add = np.zeros((len(v), total), np.float32)
    j = 0
    for o in lay["outs"]:
        d = int(off[o + 1] - off[o])
        add[:, off[o]:off[o + 1]] = v[:, j:j + d]
        j += d
    return add


def np_gate_add(lay, Wg, bg, Wm, bm, z, h2, lgl, ok, total, yaw_gate=0.0, unmap_fade=None, pos_yaw=None, mot_bias_add=None, soft_floor=None):
    """(v0.3.4 A, --legs-gate) what the gate and the motor layer add to his logits [B, total]: g(z) times the legs' choice
    mapped onto his bins, plus the motor layer of the legs' 256 numbers"""
    g = z @ Wg.T + bg
    bm_ = bm if mot_bias_add is None else (bm + mot_bias_add)
    mv = (h2 @ Wm.T + bm_) * ok[:, None]
    yg_ = float(yaw_gate)
    return np_guide_add(lay, g, lgl, ok, total, unmap_fade=unmap_fade, pos_yaw=pos_yaw, soft_floor=soft_floor) + np_place(lay, mv, total)


# ---- the torch part (proof 6a), copied from the first repository's sim/legs_unify.py at 47f2017: _mid_lift_vec (40-53), dense_mid_lifts (56-71), t_way (300-301), t_branch (304-314), GuideMaps (317-401)


def _mid_lift_vec(old_pos, new_pos):
    """(2.4i) exact +ln(n_sub) inverse of tools/init_24h.py._interp_plan's -ln(n_sub) on midpoint bins"""
    old_vals = np.array([-v for v in reversed(old_pos)] + [0] + list(old_pos), np.float32)
    new_vals = np.array([-v for v in reversed(new_pos)] + [0] + list(new_pos), np.float32)
    old_map = {float(v): i for i, v in enumerate(old_vals)}
    exact_to_new = {old_map[float(v)]: j for j, v in enumerate(new_vals) if float(v) in old_map}
    lift = np.zeros(len(new_vals), np.float32)
    for j, v in enumerate(new_vals):
        fv = float(v)
        if fv not in old_map:
            kl = max(0, min(len(old_vals) - 2, int(np.searchsorted(old_vals, fv, side="right")) - 1))
            n_sub = exact_to_new[kl + 1] - exact_to_new[kl]
            lift[j] = np.float32(np.log(n_sub))
    return lift


def dense_mid_lifts(action_dims):
    """(2.4i) -> (pi_lift [sum(action_dims)], mot_lift [74]) float32 arrays restoring +ln(n_sub) on 61/35 midpoints"""
    ad = [int(d) for d in action_dims]
    pi_lift = np.zeros(sum(ad), np.float32)
    motor_n = sum(ad[o] for o in OUTS if o < len(ad))
    mot_lift = np.zeros(motor_n, np.float32)
    if len(ad) >= 5 and ad[3] == 61 and ad[4] == 35:
        yaw_lift = _mid_lift_vec(_T23, _T61)
        pit_lift = _mid_lift_vec(_P15, _P35)
        off3 = sum(ad[:3])
        off4 = off3 + 61
        pi_lift[off3:off3 + 61] = yaw_lift
        pi_lift[off4:off4 + 35] = pit_lift
        if motor_n == 74:
            mot_lift[9:70] = yaw_lift
    return pi_lift, mot_lift


def t_way(xl):
    return (xl.abs().amax(-1) > 0).float()


def t_branch(legs, xl, grad=False):
    """(detached; grad: under the gradient, v0.3.5's --no-switch) the branch's second hidden layer and logits: legs is the
    trainer's nn.Sequential (legs.0 .. legs.4)"""
    import contextlib
    import torch
    with (contextlib.nullcontext() if grad else torch.no_grad()), torch.autocast(device_type=xl.device.type, enabled=False):
        x = xl[..., :legs[0].in_features].float()            # (a branch narrower than the inputs: the old ones come first)
        if x.shape[-1] < legs[0].in_features:
            x = torch.nn.functional.pad(x, (0, legs[0].in_features - x.shape[-1]))
        h2 = legs[:4](x)
        return h2, legs[4](h2)


class GuideMaps:
    """the mapping matrices on a device, made once"""

    def __init__(self, lay, dev):
        import torch
        self.lay = lay
        self.M = [torch.tensor(m, dtype=torch.float32, device=dev) for m in lay["M"]]
        self.M3_exact = None
        self.M3_smooth = None
        self.off = np.concatenate([[0], np.cumsum(lay["action_dims"])]).astype(int)
        self.bo = np.concatenate([[0], np.cumsum(lay["bdims"])]).astype(int)

    def set_m3_blend(self, m3_exact, m3_smooth):
        import torch
        self.M3_exact = torch.tensor(m3_exact, dtype=torch.float32, device=self.M[3].device)
        self.M3_smooth = torch.tensor(m3_smooth, dtype=torch.float32, device=self.M[3].device)

    def m3_of(self, smooth_s=None):
        if smooth_s is not None and self.M3_exact is not None and self.M3_smooth is not None:
            s = float(smooth_s)
            if s <= 0.0:
                return self.M3_exact
            if s >= 1.0:
                return self.M3_smooth
            return (1.0 - s) * self.M3_exact + s * self.M3_smooth
        return self.M[3]

    def mapped(self, lgl, smooth_s=None, unmap_fade=None, soft_floor=None):
        """the branch's choices as log-probabilities over each guided output's bins: [(output, [..., its bins]), ...]"""
        import torch
        uf_ = float(self.lay.get("unmap_fade", 0.0) if unmap_fade is None else unmap_fade)
        sf_ = float(self.lay.get("soft_floor", 0.0) if soft_floor is None else soft_floor)
        floor_ = float(self.lay["floor"])
        eps_ = float(np.exp(floor_) * (1.0 - sf_) + 0.05 * sf_) if sf_ > 0.0 else 0.0
        out = []
        for i, (o, s) in enumerate(zip(self.lay["outs"], self.lay["src"])):
            M = self.m3_of(smooth_s) if i == 3 else self.M[i]
            if s < 0:
                q = M[:, 0].expand(lgl.shape[:-1] + (M.shape[0],))
            else:
                q = torch.softmax(lgl[..., self.bo[s]:self.bo[s + 1]].float(), -1) @ M.t()
            if sf_ > 0.0 and o in (0, 1, 2, 3):
                lq = torch.log((1.0 - eps_) * q + eps_)
            else:
                lq = torch.log(q.clamp(min=float(np.exp(floor_))))
            if uf_ > 0.0:
                if o == 2:
                    lq = lq.clone()
                    lq[..., 2] = float((1.0 - uf_) * floor_)
                elif o == 7:
                    lq = lq.clone()
                    lq[..., 1] = float((1.0 - uf_) * floor_)
            out.append((o, lq))
        return out

    def place(self, v):
        """(v0.3.4 A) the motor layer's numbers [..., motor] in their outputs' places in his logits, zeros elsewhere"""
        import torch
        parts, j = [], 0
        for o in range(len(self.off) - 1):
            d = int(self.off[o + 1] - self.off[o])
            if o in self.lay["outs"]:
                parts.append(v[..., j:j + d])
                j += d
            else:
                parts.append(torch.zeros(v.shape[:-1] + (d,), device=v.device, dtype=v.dtype))
        return torch.cat(parts, -1)

    def add(self, w, lgl, ok, smooth_s=None, unmap_fade=None, pos_yaw=None, soft_floor=None):
        """what the guide adds to his logits [..., total] (under the gradient of w only). w: [6], or [..., 6] (the gate)"""
        import torch
        py_ = float(self.lay.get("pos_yaw", 0.0) if pos_yaw is None else pos_yaw)
        mp = dict(self.mapped(lgl, smooth_s=smooth_s, unmap_fade=unmap_fade, soft_floor=soft_floor))
        parts = []
        for o in range(len(self.off) - 1):
            if o in mp:
                i = self.lay["outs"].index(o)
                wi = w[..., i:i + 1] if w.dim() > 1 else w[i]
                if py_ > 0.0 and o == 3:
                    val_ = torch.where(wi >= 0.0, wi, float(1.0 - py_) * wi)
                    wi = val_ + float(0.05 * py_) * (wi - wi.detach()) * (wi < 0.0).to(wi.dtype)
                parts.append(wi * mp[o] * ok[..., None])
            else:
                parts.append(torch.zeros(lgl.shape[:-1] + (int(self.off[o + 1] - self.off[o]),), device=lgl.device))
        return torch.cat(parts, -1)


# ---- the torch part (proof 6a), copied from the first repository's sim/legs_unify.py at 47f2017: as_layout (179-191)


def as_layout(x):
    """a layout from a checkpoint's dict or policy.npz's text"""
    if x is None:
        return None
    if isinstance(x, (str, bytes, np.ndarray)):
        x = json.loads(str(x))
    x = dict(x)
    x.setdefault("gate", 0)
    x.setdefault("residual", 0)
    x.setdefault("unmap_fade", 0.0)
    x.setdefault("pos_yaw", 0.0)
    x.setdefault("soft_floor", 0.0)
    return x

import json                                                  # noqa: E402 (as_layout reads a layout given as text)


# ---- The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/legs_unify.py at 3.0c (47f2017), the
# definitions teacher/train/trainer30.py executes for 3.0c's network (measured: the two-update proof's coverage) that the teacher's copy
# above did not carry, with the names they read. Copied, not changed.


OUTS = (0, 1, 2, 3, 7, 8)


SRC = (0, 1, 2, 3, -1, -1)


BDIMS = (3, 3, 2, 9)


FLOOR = -10.0


def mid30_turn_map(m3_old23, new_pos=None, old_pos=None):
    """(3.0a) the movement network's turn map [61, 9] from the exact 23-bin one [23, 9]: each new bin gets its group's
    old bin's row (its nearest old bin, as mid30_groups)"""
    new_pos = _T61 if new_pos is None else new_pos
    old_pos = _T23 if old_pos is None else old_pos
    owner, _, _ = mid30_groups(new_pos, old_pos)
    new_vals = np.array([-v for v in reversed(new_pos)] + [0] + list(new_pos), np.float64)
    old_vals = np.array([-v for v in reversed(old_pos)] + [0] + list(old_pos), np.float64)
    o2old = {j: int(np.nonzero(old_vals == new_vals[j])[0][0]) for j in set(owner.tolist())}
    M_ = np.asarray(m3_old23, np.float32)
    assert M_.shape[0] == len(old_vals), M_.shape
    return np.stack([M_[o2old[int(owner[j])]] for j in range(len(new_vals))], 0)


def layout(action_dims, turn, turn_bins, feat, guide, enc=256, hid=256, gate=0, residual=0, mem=512):
    """the parts' layout: which are on, the mapping of each guided output ("M": [his bins, the branch's bins], or a
    column for an output the branch lets go: the chance of each of his bins)"""
    action_dims = [int(d) for d in action_dims]
    t_turn = np.abs(np.asarray(turn, np.float32)[None, :] - np.asarray(turn_bins, np.float32)[:, None]).argmin(1)
    M = []
    for o, s in zip(OUTS, SRC):
        hd = action_dims[o]
        if s < 0:
            m = np.zeros((hd, 1))
            m[0, 0] = 1.0                 # walk, zoom: "off" (their first bin) for certain
        elif s == 3:
            m = np.zeros((hd, BDIMS[3]))
            m[t_turn, np.arange(BDIMS[3])] = 1.0
        else:
            assert BDIMS[s] <= hd, (o, s, hd)
            m = np.zeros((hd, BDIMS[s]))
            m[np.arange(BDIMS[s]), np.arange(BDIMS[s])] = 1.0
        M.append(m.tolist())
    return dict(version=2, feat=int(bool(feat)), guide=int(bool(guide)), gate=int(bool(gate)), residual=int(bool(residual)),
                enc=int(enc), hid=int(hid), mem=int(mem), outs=list(OUTS), src=list(SRC), bdims=list(BDIMS), floor=FLOOR, M=M,
                action_dims=action_dims, motor=int(sum(action_dims[o] for o in OUTS)))


def describe(lay):
    p = ["the legs' features into his fast GRU through legs_door"] if lay["feat"] else []
    p += ["the legs' guide on his movement outputs {}".format(lay["outs"])] if lay["guide"] else []
    p += ["the gate g(h) and the motor layer on his own movement outputs (v0.3.4 A)"] if lay.get("gate") else []
    p += ["the residual on his legs: (1 - a(h)) legs + W h (v0.3.4 B)"] if lay.get("residual") else []
    return "one movement network: " + "; ".join(p)
