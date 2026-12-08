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
        elif k == "fg" and isinstance(v, dict) and _np(v.get("pay")) is not None:   # (3.0d) the fight network's record: his pay by part
            out["fg.pay"] = _np(v["pay"])
            out["fg.mine"] = _np(v["mine"])
            other[k] = repr(v)[:2000]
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
    if STATE.get("lpcheck") != update and update in LPS and L.get("old_h") is not None:
        STATE["lpcheck"] = update
        lp_check(update, L)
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


FEED = {}


def feed(upd, t, t_i, p_i):
    """(3.0d, W-059) the turn and pitch steps the reference recorded at rollout upd, frame t (its probe folder: QLBOT2_FEED), in place of the
    dice's; the dice's own where QLBOT2_FEED is unset. Counts the frames whose dice step differs from the reference's (FEED["diff"])"""
    src = os.environ.get("QLBOT2_FEED")
    if not src:
        return t_i, p_i
    if FEED.get("upd") != upd:
        with open(os.path.join(src, "roll_{}.pkl".format(upd)), "rb") as fh:
            FEED.update(upd=upd, act=pickle.load(fh)["arrays"]["b_act"])
    import torch
    a = torch.from_numpy(FEED["act"][t]).to(t_i.device)
    FEED["diff"] = FEED.get("diff", 0) + int((a[:, 3] != t_i).sum() + (a[:, 4] != p_i).sum())
    FEED["n"] = FEED.get("n", 0) + 2 * len(t_i)
    if OUT[0] is not None:
        with open(os.path.join(OUT[0], "feed.txt"), "w") as fh:
            fh.write("dice steps differing from the reference's: {} of {}\n".format(FEED["diff"], FEED["n"]))
    return a[:, 3].clone(), a[:, 4].clone()


LPS = {}


def lps(upd, t, lps_, z, res, w):
    """(3.0d, W-059) one frame of a rollout as played: every output's log-probability (the final odds of the drawn choice, as b_logp sums
    them), the turn's and pitch's leans, the reset before the next frame, the learner's weight"""
    import numpy as np
    import torch
    if upd not in LPS:
        LPS[upd] = dict(lp=[], z=[], res=[], w=[])
    D = LPS[upd]
    D["lp"].append(torch.stack([x.detach().float() for x in lps_], -1).cpu().numpy())
    D["z"].append(z.detach().cpu().numpy())
    D["res"].append(res.detach().cpu().numpy())
    D["w"].append(w.detach().cpu().numpy())


def lp_check(update, L):
    """the learner's log-probabilities before any step (old_h: the proximal pass, the network that played) against the played ones, per output,
    on his learner frames (weight > 0); the lean's frame-to-frame link (pairs with no reset between, his seats) -> lpcheck_<update>.json"""
    import json
    import numpy as np
    D = LPS[update]
    lp = np.stack(D["lp"])                                   # [T, N, 13]
    oh = L["old_h"].detach().float().cpu().numpy()
    w = np.stack(D["w"]) > 0
    d = np.abs(oh - lp)
    names = ("forward/back", "strafe", "jump/crouch", "turn", "pitch", "fire", "weapon key", "walk", "zoom", "lift", "target", "legs", "way")
    out = dict(update=update, frames=int(w.sum()), largest={names[j]: float(d[..., j][w].max()) for j in range(lp.shape[-1])})
    z, res = np.stack(D["z"]), np.stack(D["res"])
    ok = (~res[:-1]) & w[:-1] & w[1:]
    link = {}
    for k, nm in enumerate(("turn", "pitch")):
        a_, b_ = z[:-1, :, k][ok], z[1:, :, k][ok]
        link[nm] = float(np.corrcoef(a_, b_)[0, 1]) if len(a_) > 2 else None
    out["lean_link"] = link
    out["lean_pairs"] = int(ok.sum())
    out["lean_sd"] = [float(z[..., 0][w].std()), float(z[..., 1][w].std())]
    if OUT[0] is not None:
        os.makedirs(OUT[0], exist_ok=True)
        json.dump(out, open(os.path.join(OUT[0], "lpcheck_{}.json".format(update)), "w"), indent=1)
