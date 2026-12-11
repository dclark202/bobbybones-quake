"""Trainer-side helpers for the strategy head (teacher/head2.py).

The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/head2.py at 3.0c (47f2017), the
definitions teacher/train/trainer30.py executes for 3.0c's network. W-073 cut what had no caller here: n_weights and describe (the
layout's printed summary), wv_t (the shadow win value input, in no save 3.0d plays) and gae's compiled variant (FAST_GAE, never on)."""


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
    number or [B, 1]; floor: a number or (3.0e: each seat's network's own) [B, 1]"""
    import torch
    if torch.is_tensor(floor):
        return (g * torch.log(torch.maximum(odds_h.float(), floor.to(device=odds_h.device, dtype=torch.float32)))).half().float()
    return (g * torch.log(odds_h.float().clamp(min=float(floor)))).half().float()


def gae(rew, val, done, gamma, lam):
    """the head's advantages and returns: rew, done [T, B], val [T + 1, B]"""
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
