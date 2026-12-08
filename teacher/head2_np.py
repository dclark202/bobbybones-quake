"""Numpy and layout helpers for the strategy head (teacher/head2.py)."""
import numpy as np
PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "fight", "wv", "obs", "hands", "ins", "goal", "slowback", "wobs")   # (1.5a) wobs: the weapon part's inputs (a layout without: 0 wide);
KEEP_FEAT = 7                                                # (1.7a) the simulator's keep_feat() columns (duel_env.KEEP_FEAT)
KSIG = 5                                                     # (2.1, KEEP_SIG) the target's change signals after keep_feat's seven (duel_env.KSIG)
CLIP = 10.0

GOAL_X = 2                                                   # (2.1c) the part "goal" after its one-hot: the target's age, on the held draw
GOAL_AGE = (20.0, 2.0)                                       # ... the age cut at 20 s and counted in twos of seconds (0 .. 10): measured on 2.0e's


def has_goal(L):
    return bool(L is not None and int(L["widths"].get("goal", 0)) > 0)


def np_goal_u(L, kf, on):
    """goal_u() in numpy"""
    n = int(L["n_target"])
    kf = np.asarray(kf, np.float32)
    out = np.zeros((len(kf), n + GOAL_X), np.float32)
    out[np.arange(len(kf)), np.clip(kf[:, 2].astype(np.int64), 0, n - 1)] = 1.0
    out[:, n] = np.clip(kf[:, 0], 0.0, GOAL_AGE[0]) / GOAL_AGE[1]
    out[:, n + 1] = np.asarray(on, np.float32)
    return out


def has_slowplan(L):
    """(2.1d) the layout has the slow plan inside the head"""
    return bool(L is not None and L.get("slowplan"))


def np_plan_params(W):
    """(2.1d) the plan's arrays (l1, l2, l3: weight, bias) from the head's weights (params_np), None without them"""
    ks = ("plan.l1.weight", "plan.l1.bias", "plan.l2.weight", "plan.l2.bias", "plan.l3.weight", "plan.l3.bias")
    return tuple(np.asarray(W[k_], np.float32) for k_ in ks)


def np_plan_odds(PW, L, hs):
    """(2.1d) plan_odds() in numpy: PW from np_plan_params, hs [B, np_state_width] (the state's first `size` columns) -> [B, horizons,
    n_target] float32"""
    S = int(L["size"])
    s = np.asarray(hs, np.float32)[:, :S]
    h = np.maximum(s @ PW[0].T + PW[1], 0.0)
    h = np.maximum(h @ PW[2].T + PW[3], 0.0)
    z = (h @ PW[4].T + PW[5]).astype(np.float64).reshape(len(s), len(L["slowplan"]["horizons"]), int(L["n_target"]))
    z = np.exp(z - z.max(-1, keepdims=True))
    return (z / z.sum(-1, keepdims=True)).astype(np.float32)


def np_pull(odds_h, g, floor):
    """(2.1d) pull_vec() in numpy: [B, n_target], rounded to half precision"""
    return (np.float32(g) * np.log(np.maximum(np.asarray(odds_h, np.float32), np.float32(floor)))).astype(np.float16).astype(np.float32)


def has_slowhalf(L):
    """(2.1e) the layout has the slow halves inside the head"""
    return bool(L is not None and L.get("slowhalf"))


def has_outlook(L):
    """(2.1f) the layout has the outlook inside the head"""
    return bool(L is not None and L.get("outlook"))


def has_parts22(L):
    return bool(L is not None and L.get("trk22") and L.get("desc22"))


def np_kf_end(env):
    """(2.1c) the simulator's keep_feat() rows with one more column: his target ended (reached and not an arrival, gone, a spawn):
    what the held draw's players read (test_suite.Policy.act, plugins/netpass.py)"""
    n = env.n
    te = (env.intent_done[:n] & ~env.intent_arr[:n]) | env.intent_gone[:n] | env.intent_new[:n]
    return np.concatenate([env.keep_feat(), te.astype(np.float32)[:, None]], 1)


def ctrl_src(L):
    """the ctrl slot's source ("none" for a layout made before it was wired)"""
    return str(L.get("ctrl_src", "none") or "none")


def np_wv_params(ck, L):
    """(1.9a, the part wv, numpy) the shadow win value's arrays from a checkpoint's top-level "win_value", None for a layout without
    the part or a file without it"""
    if not int(L["widths"].get("wv", 0)) or not ck.get("win_value"):
        return None


def np_wv(P, s_brain, hands):
    """(1.9a) wv_t() in numpy: P from np_wv_params (None: None)"""
    if P is None:
        return None


# ------------------------------------------------------------------------------------------------------------------ numpy
def params_np(sd, prefix="head2."):
    out = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = np.asarray(v.cpu().numpy() if hasattr(v, "cpu") else v, np.float32)
    return out


def np_state_width(L):
    """per seat: [s (size) | valid]"""
    return int(L["size"]) + 1


def np_open(W):
    """the head acts (its gate above 0 and plan_in or target not all zero; or, b1.4a, its mix above 0 and target not all zero)"""
    tg_ = np.abs(W["target.weight"]).sum() + np.abs(W["target.bias"]).sum()
    if (float(np.asarray(W.get("mix", 0.0))) > 0 or float(np.asarray(W.get("add", 0.0))) > 0) and tg_ > 0:
        return True


def np_mix_in(W, L, hs, lg):
    """(b1.4a) the intention's logits lg [B, n_target] (the hands', before the gate's bias is added) with the mix: (1 - k) x
    the hands' + k x its own choice, k = mix where it has a state (hs [B, np_state_width]); (1.3b) + add x its own where it
    has a state. Unchanged with mix and add 0"""
    m = float(np.asarray(W.get("mix", 0.0)))
    ad = float(np.asarray(W.get("add", 0.0)))
    S = int(L["size"])
    s, ok = hs[:, :S], hs[:, S:S + 1]
    k = np.float32(m) * ok
    raw = s @ W["target.weight"].T + W["target.bias"]
    return ((1.0 - k) * lg + (k + np.float32(ad) * ok) * raw).astype(np.float32)


def np_wadd_on(W):
    """(1.5a) the arrays have the weapon part, its add above 0 and its scores not all zero"""
    return ("wsc.weight" in W and float(np.asarray(W.get("wadd", 0.0))) > 0
            and float(np.abs(W["wsc.weight"]).sum() + np.abs(W["wsc.bias"]).sum()) > 0)


def np_wadd(W, L, hs):
    """(1.5a) what the weapon key's logits get [B, weapon] from the state hs [B, np_state_width]: wadd x its scores where it has a
    state; None without the part or at wadd 0"""
    if "wsc.weight" not in W or not float(np.asarray(W.get("wadd", 0.0))) > 0:
        return None


def np_fadd(W, L, hs):
    """(1.7) what the fire key's logits get [B, 2] from the state hs: fadd x its fire scores where it has a state; None without the
    part or at fadd 0"""
    if "fsc.weight" not in W or not float(np.asarray(W.get("fadd", 0.0))) > 0:
        return None


def np_adds(W, L, hs):
    """(the fast GRU input's addition [B, enc], the intention's bias [B, n_target]) from the state hs [B, np_state_width]"""
    S = int(L["size"])
    s, ok = hs[:, :S], hs[:, S:S + 1]
    g = np.float32(W.get("gate", 0.0))
    plan = np.tanh(s @ W["plan_out.weight"].T + W["plan_out.bias"]) * ok
    gin = g * (plan @ W["plan_in.weight"].T + W["plan_in.bias"]) * ok
    bias = g * (s @ W["target.weight"].T + W["target.bias"]) * ok
    return gin.astype(np.float32), bias.astype(np.float32)


def np_mlp(P, x):
    """Linear (2 arrays) or Linear-ReLU-Linear (4)"""
    return np.maximum(x @ P[0].T + P[1], 0.0) @ P[2].T + P[3]


def mlp_of(sd, name):
    """a readout's arrays from a state dict: name.0/name.2 (Sequential) or name.weight (Linear); None if absent"""
    g = lambda k: np.asarray(sd[k].cpu().numpy() if hasattr(sd[k], "cpu") else sd[k], np.float32)
    if name + ".0.weight" in sd:
        return tuple(g("{}.{}.{}".format(name, i, w)) for i in (0, 2) for w in ("weight", "bias"))


def np_ctrl_params(sd, L):
    """(the ctrl slot, numpy) the arrays of the readout the layout names (Linear-ReLU-Linear), None for "none" or absent"""
    src = ctrl_src(L)
    return mlp_of(sd, "control." + src)


def np_ctrl(P, s_brain, hands=None):
    """control_t() in numpy: P from np_ctrl_params (None: None); hands: the hands' memory after the frame (for "both")"""
    x = np.asarray(s_brain, np.float32)
    m = int(P[0].shape[1]) - x.shape[1]
    x = x.astype(np.float16).astype(np.float32)
    return (1.0 / (1.0 + np.exp(-np_mlp(P, x))) - 0.5).astype(np.float32)


def np_fight_params(sd, L):
    """(1.7b, the part fight, numpy) the fight odds readout's arrays (sim/fightodds.py's "fight.both"), None for a layout without the
    part or a network without the readout"""
    if not int(L["widths"].get("fight", 0)):
        return None


def np_fight(P, s_brain, hands):
    """(1.7b) fight_t() in numpy: P from np_fight_params (None: None)"""
    if P is None:
        return None


def np_feats(L, brain=None, trk=None, trz=None, ahead=None, ctrl=None, obs=None, hands=None, fight=None, ins=None, wv=None, goal=None, slowback=None):
    """feats() in numpy"""
    src = dict(brain=brain, trk=trk, trz=trz, ahead=ahead, ctrl=ctrl, obs=obs, hands=hands, wobs=obs, fight=fight, ins=ins, wv=wv, goal=goal,
               slowback=slowback)
    B = len(next(v for v in src.values() if v is not None))
    cols = []
    for p in PARTS:
        w = int(L["widths"].get(p, 0))
        if w == 0:
            continue
        v = src[p]
        v = np.asarray(v, np.float32)
        if p in ("obs", "wobs"):                             # (1.5a: wobs, the weapon part's columns of the same inputs)
            v = v[:, np.asarray(L[p + "_cols"], np.int64)]
        if p in ("trk", "trz", "ahead", "ctrl", "fight", "ins", "wv", "goal"):
            v = np.clip(v, -CLIP, CLIP)
        cols.append(v)
    return np.concatenate(cols, 1).astype(np.float16).astype(np.float32)


def np_tick(W, L, u, hs):
    """a tick for these rows: u [m, u_width], hs [m, np_state_width] -> the state after"""
    S = int(L["size"])
    s = hs[:, :S]
    n0 = int(W["inp.weight"].shape[1])                      # (1.5a) with the weapon part: inp on u before wobs, winp on wobs
    if "winp.weight" in W and u.shape[1] > n0:
        p = np.tanh(np.ascontiguousarray(u[:, :n0]) @ W["inp.weight"].T + W["inp.bias"] +
                    (np.ascontiguousarray(u[:, n0:]) @ W["winp.weight"].T + W["winp.bias"]))
    gi = p @ W["gru.weight_ih"].T + W["gru.bias_ih"]
    gh = s @ W["gru.weight_hh"].T + W["gru.bias_hh"]
    r = 1.0 / (1.0 + np.exp(-(gi[:, :S] + gh[:, :S])))
    z = 1.0 / (1.0 + np.exp(-(gi[:, S:2 * S] + gh[:, S:2 * S])))
    n = np.tanh(gi[:, 2 * S:] + r * gh[:, 2 * S:])
    out = np.empty_like(hs)
    out[:, :S] = (1 - z) * n + z * s
    out[:, S] = 1.0
    return out.astype(np.float32)



KEEP_F = 7
KEEPQ_F = 2 + KSIG
CMB_KINDS = ("target", "cut", "spam", "out")
CMB_NK = len(CMB_KINDS)
CMB_NEW, CMB_T, CMB_W = 19, 17, 3
CMB_ROWS = CMB_T + CMB_NEW + CMB_W
CMB_F, CMB_NCTX, CMB_HID = 34, 14, 64
CTRL_SRCS = ("none", "belief", "both")
