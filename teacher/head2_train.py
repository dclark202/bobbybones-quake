"""Trainer-side helpers for the strategy head (teacher/head2.py)."""
if __package__:
    from .head2_np import (
        CMB_F, CMB_HID, CMB_KINDS, CMB_NCTX, CMB_NEW, CMB_NK, CMB_ROWS, CMB_T, CMB_W,
        CTRL_SRCS, KEEP_F, KEEPQ_F, KSIG, PARTS, has_goal, has_outlook, has_parts22, has_slowhalf, has_slowplan,
    )
    from .head2_torch import u0_width, u_width
else:
    from head2_np import (
        CMB_F, CMB_HID, CMB_KINDS, CMB_NCTX, CMB_NEW, CMB_NK, CMB_ROWS, CMB_T, CMB_W,
        CTRL_SRCS, KEEP_F, KEEPQ_F, KSIG, PARTS, has_goal, has_outlook, has_parts22, has_slowhalf, has_slowplan,
    )
    from head2_torch import u0_width, u_width

# ---- The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/head2.py at 3.0c (47f2017), the
# definitions teacher/train/trainer30.py executes for 3.0c's network (measured: the two-update proof's coverage) that the teacher's copy
# above did not carry, with the names they read. Copied, not changed.














def has_plan(mod):
    """(2.1d) the module has the slow plan inside (head2.plan.*, the buffers pull_g and pull_h)"""
    return mod is not None and hasattr(mod, "pull_g") and hasattr(mod, "plan")


def plan_odds(mod, s):
    """(2.1d) the plan's odds [B, horizons, n_target] from the head's state s [B, size] (no gradient)"""
    import torch
    with torch.no_grad():
        return torch.softmax(mod.plan(s.detach().float()), -1)


def pull_vec(odds_h, g, floor):
    """(2.1d) the pull on the target's logits [B, n_target]: g x log(max(odds of the pull's horizon, floor)), rounded to half precision (the
    trainer keeps it so a frame and adds it again in the learner to the bit; the checks' player and the plugin round it the same way). g: a
    number or [B, 1]"""
    import torch
    return (g * torch.log(odds_h.float().clamp(min=float(floor)))).half().float()


def n_weights(L):
    U, I, S, P, E, N, Hh = u0_width(L), L["inp"], L["size"], L["plan"], L["enc"], L["n_target"], L["widths"]["hands"]
    Wo, Nw = int(L["widths"].get("wobs", 0)), int(L.get("weapon", 0) or 0)
    return (U * I + I) + 3 * S * (I + S) + 6 * S + (S * P + P) + (P * E + E) + (S * N + N) + (S + Hh + 1) + \
        ((S + Hh + KEEP_F + 1) if L.get("keep") else 0) + ((KEEPQ_F + 1) if L.get("keepq") else 0) + ((Wo * I + I) + (S * Nw + Nw) if Nw else 0) + \
        ((S * CMB_NK + CMB_NCTX * CMB_NK + CMB_NK + S * CMB_HID + CMB_F * CMB_HID + 2 * CMB_HID + 1) if L.get("cmb") else 0) + \
        ((S * 2 + 2) if L.get("fire") else 0) + \
        ((lambda I_: 2 * (S + int(I_["xf"]) + 2) * int(I_["hid"]) + (int(I_["a"]) + 1) * int(I_["hid"]) + int(I_["hid"]) + 1
          + (int(I_["hid"]) + 1) * int(I_["nw"]) + ((int(I_["hid"]) + 1) if I_.get("quiet") else 0))(L["ins"]) if L.get("ins") else 0) + \
        ((lambda Hs_, In_, Out_: len(L["slowhalf"]["clocks"]) * ((In_ + 1) * Hs_ + 6 * Hs_ * Hs_ + 6 * Hs_ + (Hs_ + 1) * Hs_ + (Hs_ + 1) * Out_))(
            int(L["slowhalf"]["hid"]), S + int(L["widths"]["goal"]), len(L["slowhalf"]["horizons"]) * N) if L.get("slowhalf") else 0) + \
        ((lambda Ho_, Oo_: (S + 1) * Ho_ + (Ho_ + 1) * Ho_ + (Ho_ + 1) * Oo_)(int(L["outlook"]["hid"]), (len(L["outlook"]["kinds"])
          + len(L["outlook"].get("facts") or ())) * (N + 1)) if L.get("outlook") else 0) +         ((lambda T_: (int(T_["width"]) + 1) * int(T_["hid"]) + (int(T_["hid"]) + 1) * int(T_["hid"]) + (int(T_["hid"]) + 1) * len(T_["outs"]))(L["trk22"])
         if L.get("trk22") else 0) +         ((lambda D_: len(D_["sibs"]) * ((S + len(D_["sit"]) + 1) * int(D_["hid"]) + len(D_["tgt"]) * int(D_["hid"]) + (int(D_["hid"]) + 1) * int(D_["hid"])
                                        + (int(D_["hid"]) + 1) * (len(D_["kinds"]) + len(D_["facts"]))))(L["desc22"]) if L.get("desc22") else 0) +         (((S + 1) * int(L["vw"]["hid"]) + int(L["vw"]["hid"]) + 1) if L.get("vw") else 0)


def describe(L):
    return ("strategy head (v0.4.3): GRU {} a tick every {} frames ({:.2f} s) on {} numbers ({}), plan {} into the hands' "
            "input, a bias on {} intentions, its value at gamma {} ({:.0f} s); {:,} weights").format(
        L["size"], L["every"], L["every"] * 0.025, u_width(L),
        " + ".join("{} {}{}".format(p, L["widths"].get(p, 0), "" if L["on"].get(p, 1) else " (off)") for p in PARTS if L["widths"].get(p, 0)),
        L["plan"], L["n_target"], L["gamma"], 0.025 / max(1e-9, 1.0 - L["gamma"]), n_weights(L)) + \
        ("; its weapon part: {} scores added to the weapon key's, its {} inputs read by winp".format(L["weapon"], L["widths"].get("wobs", 0))
         if L.get("weapon") else "") + \
        ("; the combat order: {} kinds ({}), a pointer of {} over {} candidates of {} numbers".format(
            CMB_NK, ", ".join(CMB_KINDS), CMB_HID, CMB_ROWS, CMB_F) if L.get("cmb") else "") + \
        ("; the fire push: 2 scores added to the fire key's" if L.get("fire") else "") +         ("; the keep choice (1.7a's) and its quiet layer on the stay value and {} change signals (2.1)".format(KSIG) if L.get("keepq") else
         ("; the keep choice (1.7a's)" if L.get("keep") else "")) + \
        ("; the slow plan inside (2.1d): {} -> {} -> {} -> {} horizons {} x {} targets, refreshed every {} keep readings, the pull's floor {}".format(
            L["size"], L["slowplan"]["hid"], L["slowplan"]["hid"], len(L["slowplan"]["horizons"]), L["slowplan"]["horizons"], L["n_target"],
            L["slowplan"]["every"], L["slowplan"]["floor"]) if has_slowplan(L) else "") + \
        ("; the slow halves inside (2.1e): {} of {} (head state + goal -> {} -> GRU {} -> {} -> horizons {} x {}), clocks {} head ticks, the "
         "read-back {} columns".format(len(L["slowhalf"]["clocks"]), L["slowhalf"]["hid"], L["slowhalf"]["hid"], L["slowhalf"]["hid"],
                                       L["slowhalf"]["hid"], L["slowhalf"]["horizons"], L["n_target"], L["slowhalf"]["clocks"],
                                       L["widths"].get("slowback", 0)) if has_slowhalf(L) else "") + \
        ("; the outlook inside (2.1f): {} -> {} -> {} -> kinds {} x ({} targets + goal-blind)".format(
            L["size"], L["outlook"]["hid"], L["outlook"]["hid"], L["outlook"]["kinds"], L["n_target"]) if has_outlook(L) else "") +         ("; its facts {}".format(L["outlook"]["facts"]) if (has_outlook(L) and L["outlook"].get("facts")) else "") +         ("; (2.2a) the tracker {} -> {} -> {} -> {} outputs; the desc outlooks {} ({} situation + {} per target numbers -> {}); the second "
         "value {} -> 1".format(L["trk22"]["width"], L["trk22"]["hid"], L["trk22"]["hid"], len(L["trk22"]["outs"]), L["desc22"]["sibs"],
                                len(L["desc22"]["sit"]), len(L["desc22"]["tgt"]), L["desc22"]["hid"], L["vw"]["hid"]) if has_parts22(L) else "")


def wv_t(mod, s_brain, hands, L=None):
    """(1.9a, the part wv) his shadow win value (sim/win_value.py's module beside the network: the brain's state and the hands' memory,
    at half precision) -> [B, 1] (no_grad, detached); None (zeros in the part) for a layout without the part or no module"""
    import torch
    if mod is None or (L is not None and not int(L["widths"].get("wv", 0))):
        return None
    with torch.no_grad():
        x = s_brain.detach().float()
        m = int(mod[0].in_features) - x.shape[1]
        x = torch.cat([x, hands.detach()[:, :m].float()], 1)
        return mod(x.half().float()).float().detach()


FAST_GAE = False


_GAE_JIT = None


def _get_gae_jit():
    global _GAE_JIT
    if _GAE_JIT is None:
        import torch

        @torch.jit.script
        def _gae_scan(rew: torch.Tensor, val: torch.Tensor, done: torch.Tensor, gamma: float, lam: float):
            T = rew.shape[0]
            adv = torch.zeros_like(rew)
            last = torch.zeros_like(rew[0])
            gl = gamma * lam
            for t in range(T - 1, -1, -1):
                nt = 1.0 - done[t]
                dl = rew[t] + gamma * val[t + 1] * nt - val[t]
                last = dl + gl * nt * last
                adv[t] = last
            return adv, adv + val[:T]

        _GAE_JIT = _gae_scan
    return _GAE_JIT


def gae(rew, val, done, gamma, lam, fast=False):
    """the head's advantages and returns: rew, done [T, B], val [T + 1, B]"""
    if fast or FAST_GAE:
        return _get_gae_jit()(rew, val, done, float(gamma), float(lam))
    import torch
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(rew[0])
    for t in reversed(range(T)):
        nt = 1.0 - done[t]
        dl = rew[t] + gamma * val[t + 1] * nt - val[t]
        last = dl + gamma * lam * nt * last
        adv[t] = last
    return adv, adv + val[:T]


