"""The proof's probe (W-045 P1): what the first repository's trainer and the carried one compute, written to files for compare.py.

Called from three lines patched into a copy of each trainer (patch.py; the line numbers kept): after a rollout is in hand (roll),
before and after each learning step's backward pass (loss, grad), and at the top of each update and before the last save (params).
Not part of either trainer: a run never imports it."""
import os
import pickle

OUT = [None]
STATE = dict(update=None, step=0)


def _np(v):
    import numpy as np
    import torch
    if torch.is_tensor(v):
        return v.detach().cpu().clone().numpy() if v.dtype != torch.bfloat16 else v.detach().cpu().float().numpy()
    if isinstance(v, np.ndarray):
        return v.copy()
    return None


def _put(name, obj):
    os.makedirs(OUT[0], exist_ok=True)
    with open(os.path.join(OUT[0], name), "wb") as fh:
        pickle.dump(obj, fh, protocol=4)


def roll(update, R):
    """every tensor and array of the rollout's buffers (the first rollout of the run, and the second)"""
    if OUT[0] is None:
        return
    out, other = {}, {}
    for k, v in R.items():
        a = _np(v)
        if a is not None:
            out[k] = a
        elif isinstance(v, (list, tuple)) and v and all(_np(x) is not None for x in v):
            for i, x in enumerate(v):
                out["{}[{}]".format(k, i)] = _np(x)
        else:
            other[k] = repr(v)[:2000]
    _put("roll_{}.pkl".format(update), dict(arrays=out, other=other))


def loss(update, L):
    """every scalar tensor among the learning step's locals (the loss and each of its terms), before backward"""
    if OUT[0] is None:
        return
    import torch
    if STATE["update"] != update:
        STATE.update(update=update, step=0, rows=[])
    row = {k: float(v.detach().double()) for k, v in L.items() if torch.is_tensor(v) and v.numel() == 1 and v.dtype.is_floating_point}
    row["_epoch"] = L.get("epoch")
    row["_piece"] = L.get("k_mb")
    STATE["rows"].append(row)


def grad(update, pol):
    """the gradient's size over the network's parameters after backward (before any clipping), whole and by parameter"""
    if OUT[0] is None:
        return
    import torch
    by = {n: float(p.grad.detach().double().norm()) for n, p in pol.named_parameters() if p.grad is not None}
    tot = float(torch.stack([torch.tensor(v, dtype=torch.float64) for v in by.values()]).norm()) if by else 0.0
    STATE["rows"][-1]["_grad_norm"] = tot
    STATE["rows"][-1]["_grad_by"] = by
    _put("loss_{}.pkl".format(update), STATE["rows"])


def params(update, L):
    """every parameter and buffer of every network among the trainer's locals, and the main optimiser's state, after update `update`"""
    if OUT[0] is None:
        return
    import torch
    nets = {}
    for k, v in list(L.items()):
        if isinstance(v, torch.nn.Module):
            nets[k] = {n: _np(t) for n, t in v.state_dict().items() if torch.is_tensor(t)}
    opt = L.get("opt")
    ost = None
    if opt is not None:
        sd = opt.state_dict()
        ost = {str(i): {n: _np(t) for n, t in s.items() if torch.is_tensor(t)} for i, s in sd["state"].items()}
    _put("params_{}.pkl".format(update), dict(nets=nets, opt=ost))
    if update == 1 and "a" in L:                             # (the trainer's arguments as they stand after the live file's first read, its
        known(L)                                             # environment, and the plain values of its simulator module: the fold's knowns)


def known(L):
    import numpy as np
    a, E_ = L["a"], L.get("E_")
    plain = (bool, int, float, str, type(None))

    def ok(v):
        return isinstance(v, plain) or (isinstance(v, (tuple, list)) and all(isinstance(x, plain) for x in v))
    mod = {}
    if E_ is not None:
        for k in dir(E_):
            v = getattr(E_, k)
            if not k.startswith("__") and ok(v):
                mod[k] = list(v) if isinstance(v, tuple) else v
            elif isinstance(v, np.ndarray) and v.size < 64 and v.dtype.kind in "biuf":
                mod[k] = ("ndarray", v.tolist(), str(v.dtype))
    import json
    os.makedirs(OUT[0], exist_ok=True)
    cells = {k: list(v) for k, v in L.items() if isinstance(v, list) and 0 < len(v) <= 8 and all(isinstance(x, plain) for x in v)}
    json.dump(dict(args={k: v for k, v in vars(a).items() if ok(v)}, env=dict(os.environ), module=mod, cells=cells,
                   module_name=getattr(E_, "__name__", None)), open(os.path.join(OUT[0], "known.json"), "w"), indent=1, default=repr)
