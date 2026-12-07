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
