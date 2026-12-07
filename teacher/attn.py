"""v0.2, stage A of the attention model: the inputs cut into tokens, two attention blocks, a door into his memory.

What he is shown stays one flat list of inputs (docs/INPUTS.csv); this file says which inputs make which token
(layout_from_csv), holds the network part in torch for the trainer (make_module) and the same sums in plain numpy for
the checks and the game server (forward_np). The simulator's workers do not import it (no torch in a worker).

The shape, as timed on the rented server (tools/attention_timing_v16.py): every kind of token has its own first layer
to D numbers and every token a learned mark; block 1 lets every token look at every token (4 heads, then a feed-forward
part D -> 2D -> D); block 2 is worked out for two rows only, the summary token and his own; those 2D numbers go through
the door, a layer that starts at zero, and are added to what the old encoder gives his memory. With the door at zero
the network is the old one exactly.

Copied for the teacher (qlbot2 teacher/); trimmed: the torch module and the layout's making (make_module, layout_from_csv and its kind tables); in kept_rows the rows left out (no shut kind in
either save's gate); in _norm the path for non-float32 arrays; in _block the query's add and in forward_np the memory query (no 'mem' in
either layout), the shut rows' removal."""
import math

import numpy as np
# A layout may say "gated": the network then carries "gate" among its weights (not trained: a buffer), a number a token
# (the summary token too) that is added to every look at that token before the softmax of both blocks. A network that
# is given new tokens answers as before while their gate is very negative (GATE_SHUT: nothing looks at them;
# tools/targets_init.py makes such a network and opens the gate). Every file of a run has its own gate: the league's
# older selves keep theirs shut when the learner's is opened. Not gated: the sums are what they were.
GATE_SHUT = -30.0
# (1.7) The tokens of these kinds are left out altogether while their gate is at GATE_SHUT or below: the sums are exactly those of the
# network without them (a start given the order answers as the network it was made from, to the bit); opened above it, they are there.
# Older kinds' shut tokens keep the e^-30 weight their files were trained with.
DROP_SHUT = ("order", "timers", "instr", "dodge")                           # (1.7b: the timers' token too: left out while shut, the hands read them through the encoder)


def drop_rows(lay):
    """(1.7, DROP_SHUT) the token rows of the kinds left out while shut"""
    rows, r = [], 0
    for k in lay["kinds"]:
        if k["name"] in DROP_SHUT:
            rows += list(range(r, r + len(k["idx"])))
        r += len(k["idx"])
    return rows


def kept_rows(lay, gate):
    """(1.7) -> (the rows kept, the read rows among them) for this gate [tokens] (numbers), or (None, read) when every row is kept"""
    dr = [i for i in drop_rows(lay) if float(gate[i]) <= GATE_SHUT]
    if not dr:
        return None, list(lay["read"])


def params_np(sd, prefix="attn."):
    """the attention part's weights out of a state dict (numpy arrays), for forward_np"""
    return {k[len(prefix):]: (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)) for k, v in sd.items() if k.startswith(prefix)}


def _mean_last(x):
    """x.mean(-1, keepdims=True) for a float32 or float64 array, the way numpy's _methods._mean makes it (add.reduce, then
    true_divide by the count as an intp, in place, unsafe casting): the same numbers without its Python layers (the frame
    budget, 2026-10-29)"""
    r = np.add.reduce(x, -1, None, None, True)
    return np.true_divide(r, np.intp(x.shape[-1]), out=r, casting="unsafe", subok=False)


def _norm(x):
    m = _mean_last(x)
    return (x - m) / np.sqrt(_mean_last((x - m) ** 2) + 1e-5)

_TOK = {}                                                    # (the frame budget) per layout: each token kind's columns and weight name


def _tok_cols(lay):
    c_ = _TOK.get(id(lay))
    if c_ is None or c_[0] is not lay:
        c_ = (lay, [(np.asarray(k["idx"], np.int64) % (lay["obs_dim"] + 1), "emb.{}.weight".format(i))
                    for i, k in enumerate(lay["kinds"])])
        _TOK[id(lay)] = c_
    return c_[1]


def _block(P, b, xq, xall, heads, gate=None, qadd=None):
    B, Q, D = xq.shape
    T = xall.shape[1]
    hd = D // heads
    q = _norm(xq) @ P[b + ".q.weight"].T
    q = q.reshape(B, Q, heads, hd).transpose(0, 2, 1, 3)
    na = _norm(xall)
    k = (na @ P[b + ".k.weight"].T).reshape(B, T, heads, hd).transpose(0, 2, 3, 1)
    v = (na @ P[b + ".v.weight"].T).reshape(B, T, heads, hd).transpose(0, 2, 1, 3)
    a = (q @ k) / math.sqrt(hd)                        # (a Python float: under NumPy 2 np.sqrt(hd) is a float64 scalar that made the whole part float64, 2026-10-26)
    if gate is not None:
        a = a + gate
    a = np.exp(a - a.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    y = xq + (a @ v).transpose(0, 2, 1, 3).reshape(B, Q, D) @ P[b + ".o.weight"].T
    return y + np.maximum(_norm(y) @ P[b + ".f1.weight"].T, 0.0) @ P[b + ".f2.weight"].T


def forward_np(lay, P, x, hm=None, bt=None, bg=0.0):
    """the same sums as make_module().forward in numpy: x [B, obs_dim] normalised -> [B, out_dim]. hm [B, H]: his memory of
    the frame before (a layout with "mem"; read at half precision as the torch side does)"""
    x = np.asarray(x, np.float32)
    xp = np.concatenate([x, np.zeros((len(x), 1), np.float32)], 1)
    toks = [xp[:, idx] @ P[w_].T for idx, w_ in _tok_cols(lay)]
    t = np.concatenate(toks + [np.zeros((len(x), 1, lay["D"]), np.float32)], 1) + P["mark"]
    gate = np.asarray(P["gate"], np.float32) if lay.get("gated") else None
    read = list(lay["read"])
    if gate is not None:                                     # (1.7, DROP_SHUT) a shut order token: not there at all
        keep, read = kept_rows(lay, gate)
    if bt is not None and float(bg) > 0.0 and lay.get("btok") and "btok_emb.weight" in P:      # ("btok") the brain's token
        tb = np.asarray(bt, np.float32) @ np.asarray(P["btok_emb.weight"], np.float32).T + P["btok_mark"]
        t = np.concatenate([t, tb[:, None].astype(np.float32)], 1)
        g0 = gate if gate is not None else np.zeros(t.shape[1] - 1, np.float32)
        gate = np.concatenate([g0, np.array([math.log(float(bg))], np.float32)])
    t = _block(P, "b1", t, t, lay["heads"], gate)
    qa = None
    r = _block(P, "b2", t[:, read], t, lay["heads"], gate, qa)
    return _norm(r.reshape(len(x), -1)) @ P["door.weight"].T
