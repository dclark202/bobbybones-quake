"""2.2b (docs/runs/2.2/2.2b/CARD.md "The fight network"; the owner, 11-17: "Choosing whether to fight or not and how is literally the core of the
game, so it makes sense it should be its own dedicated network"): THE FIGHT NETWORK. A plain feed-forward network (two hidden layers of 256), no
memory of its own: it reads three (the belief's, the item picker's, the hands'), all as numbers (no gradient into anything it reads), and gives

  scores [4]     one for each fight option: at him, cut him off, an angle on his path, back off (sim/duel_env.py FIGHT). They sit beside the item
                 picker's scores of the items in one list (the trainer's held draw); a trainable bias `sbias` on all four (the one number set by
                 hand at update 60: the four options' total share at that moment, then learnt)
  weapon [10]    a score for each choice of the weapon key (no press, the nine weapons): x FIGHT_W added to the hands' weapon logits
  values [2]     two forecasts of its own pay: the damage and frags part, the win-chance part (each its own lesson; their advantages brought to the
                 same size before they are added)

What it reads (the inputs rule, CLAUDE.md "Inputs": each standardised by its measured average and spread, a constant one by spread 1; clipped
to +-10 and rounded to half precision at the one source, as every reader's inputs since 2026-11-15):
  brain   the belief's memory (the brain's state at its tick)
  trk     the tracker's 18 readable outputs (sim/tracker.py: in control, the fight odds, deaths and contact soon, the enemy's stack as a range)
  obs     the item picker's own columns of his inputs by name (head2's obs_cols: his stack, weapons, ammunition, item timers, score, clock)
  items   the item picker's scores of every target (the log-probabilities of its 17, before the pull)
  head    the item picker's memory (its state that this frame's outputs read)
  hands   the hands' memory
  opts    for each fight option: order_feat()'s numbers of its place (OPT_COLS: valid, his and the enemy's seconds of way, where it is, what it
          sees, a doorway, an item), and the tracker's odds the enemy passes it within 1, 2, 4 s (at him and back off: 0)
  dest    where he is headed now: his target (one-hot), the fight option he is on (one-hot), the seconds he has been headed there

Numpy at the top level (the checks and the plugins read it); torch inside the torch functions.

2.2c (docs/runs/2.2/2.2c/CARD.md change 2; the owner, 11-18: "nothing makes him play a certain way"): THE AGGRESSION LEVER, layout VERSION_LEVER
(2). The same network made smaller in its outputs and inputs: ONE number, the lever, added (x the live share LEV_G, rounded to half precision
as played) to the item picker's own score of "the enemy" (EN_INTENT) among his targets, which stay in his list as they are (nothing shut,
no options, no practice, no weapon scores); and its two forecasts of its own pay. Its inputs: brain, trk, obs, items, head, hands as above,
and where he is headed (his target one-hot, the seconds he has been headed there); the options' numbers are out with the options. Its last
layer starts at zero: the lever is 0 and he plays as without it, to the bit. A layout of VERSION (1) is 2.2b's and plays as before.

Copied for the teacher (qlbot2 teacher/); trimmed: the 2.2b four options' network (layout, raw, options, pass_in, np_forward, reading), the torch side, the counters; in raw_lever, lever_add
and norm_in the torch forms; in reading_lever the 'no norm yet' answer (both saves' lever has its norm)."""
import numpy as np
VERSION_LEVER = 2
IN_CLIP = 10.0
EN_INTENT, HOLD_INTENT = 8, 9                                 # (sim/duel_env.py's: "the enemy", the first holding place; the trainer checks them)


def shut_mask(n_target):
    """the item picker's targets shut where the fight options are in his list: "the enemy" and the places"""
    m_ = np.zeros(int(n_target), bool)
    m_[EN_INTENT] = True
    m_[HOLD_INTENT:] = True
    return m_


def is_lever(L):
    """(2.2c) a layout of the aggression lever (VERSION_LEVER), not 2.2b's four options"""
    return int((L or {}).get("version", 0)) == VERSION_LEVER


def raw_lever(L, brain, trk, xobs, items, head, hands, tgt, secs, xp=np):
    """(2.2c) the lever's raw inputs [B, width]: as raw() without the options and the fight option he is on"""
    if xp is np:
        f32 = lambda z_: np.asarray(z_, np.float32)   # noqa: E731
        oc_ = np.asarray(L["obs_cols"], np.int64)
        dest_ = np.concatenate([np.eye(L["n_target"], dtype=np.float32)[np.clip(np.asarray(tgt, np.int64), 0, L["n_target"] - 1)],
                                np.minimum(f32(secs) / 10.0, 2.0)[:, None]], 1)
        return np.concatenate([f32(brain), f32(trk), f32(xobs)[:, oc_], f32(items), f32(head), f32(hands), dest_], 1)
    import torch
    d_ = brain.device
    oc_ = torch.as_tensor(L["obs_cols"], dtype=torch.long, device=d_)
    dest_ = torch.cat([torch.nn.functional.one_hot(tgt.long().clamp(0, L["n_target"] - 1), L["n_target"]).float(),
                       (secs.float() / 10.0).clamp(max=2.0)[:, None]], 1)
    return torch.cat([brain.float(), trk.float(), xobs.float()[:, oc_], items.float(), head.float(), hands.float(), dest_], 1)


def lever_add(lev, g, xp=np):
    """(2.2c) what the lever adds to "the enemy"'s score as played: g x lev, rounded to half precision (stored so: the learner adds it again
    to the bit)"""
    if xp is np:
        return (np.float32(g) * np.asarray(lev, np.float32)).astype(np.float16).astype(np.float32)
    return (float(g) * lev.float()).half().float()


def norm_in(L, x, xp=np):
    """the layout's measured norm: (x - mean) / sd, clipped to +-10, rounded to half precision (the one source)"""
    N_ = L["norm"]
    assert N_ is not None, "the fight network's inputs have no measured norm (tools/fight22_init.py)"
    if xp is np:
        z_ = (np.asarray(x, np.float32) - np.asarray(N_["mean"], np.float32)) / np.asarray(N_["sd"], np.float32)
        return np.clip(z_, -np.float32(IN_CLIP), np.float32(IN_CLIP)).astype(np.float16).astype(np.float32)
    import torch
    d_ = x.device
    z_ = (x.float() - torch.as_tensor(N_["mean"], dtype=torch.float32, device=d_)) / torch.as_tensor(N_["sd"], dtype=torch.float32, device=d_)
    return z_.clamp(-IN_CLIP, IN_CLIP).half().float()


def np_params(sd):
    """the weights of a state dict (torch tensors or arrays; the prefix "fight." or none) as numpy arrays"""
    g_ = lambda k_: np.asarray(sd[k_].detach().cpu().numpy() if hasattr(sd[k_], "detach") else sd[k_], np.float32)   # noqa: E731
    pre_ = "fight." if "fight.l1.weight" in sd else ""
    return {k_: g_(pre_ + k_) for k_ in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias", "sbias") if (pre_ + k_) in sd}


def np_forward_lever(P, x):
    """(2.2c) the lever's forward() in numpy -> (lever [B], values [B, 2])"""
    h_ = np.maximum(np.asarray(x, np.float32) @ P["l1.weight"].T + P["l1.bias"], 0.0)
    h_ = np.maximum(h_ @ P["l2.weight"].T + P["l2.bias"], 0.0)
    o_ = h_ @ P["l3.weight"].T + P["l3.bias"]
    return o_[:, 0].astype(np.float32), o_[:, 1:3].astype(np.float32)


class NpFight:
    """(the readers: sim/test_suite.py, the build's tests) the fight network in numpy as the trainer plays it at a keep reading. fck: the
    checkpoint's "fight22" (layout, model); h2W: the head's weights (prefix "head2." stripped: the tracker's trk.*); h2L: the head's layout"""

    def __init__(self, fck, h2W, h2L):
        from teacher import tracker as tracker_
        self.L = fck["layout"]
        self.P = np_params(fck["model"])
        self.TL = h2L["trk22"]
        self.trkW = tracker_.np_params(h2W)
        self.passW = tracker_.np_pass_params(h2W)
        self.lever = is_lever(self.L)
        assert self.trkW is not None and (self.lever or self.passW is not None), "the fight network reads the tracker and its pass odds: the head has none"

    def reading_lever(self, brain, xn, items, head, hands, tgt, secs):
        """(2.2c) the lever at a keep reading, as the trainer plays it: brain [B, 256] the brain's state; xn [B, his list] his normalised inputs;
        items [B, n_target] his target logits before the pull; head [B, S] the head's state the frame's outputs read; hands [B, H] his memory
        after the frame; tgt, secs: his target and seconds on it (the simulator's, after the frame before) -> dict(lev [B], V [B, 2], x, trk)"""
        from teacher import tracker as tracker_
        h_ = tracker_.np_trunk(self.trkW, tracker_.np_inp(self.TL, brain, xn))
        trk_ = tracker_.np_readable(h_ @ self.trkW[4].T + self.trkW[5])
        z_ = np.asarray(items, np.float32)
        z_ = z_ - z_.max(1, keepdims=True)
        lsm_ = z_ - np.log(np.exp(z_).sum(1, keepdims=True))
        xr_ = raw_lever(self.L, brain, trk_, xn, lsm_, head, hands, tgt, secs)
        x_ = norm_in(self.L, xr_)
        lev_, V_ = np_forward_lever(self.P, x_)
        return dict(lev=lev_, V=V_, x=x_, trk=trk_)


# ---- the torch part (proof 6a), copied from the first repository's sim/fightnet.py at 47f2017: lever_vec (121-130)


def lever_vec(add, n_target, xp=np):
    """(2.2c) the lever's add on his target logits [B, n_target]: add [B] in the column of "the enemy", zeros elsewhere"""
    if xp is np:
        v_ = np.zeros((len(add), int(n_target)), np.float32)
        v_[:, EN_INTENT] = np.asarray(add, np.float32)
        return v_
    import torch
    v_ = torch.zeros(tuple(add.shape) + (int(n_target),), dtype=torch.float32, device=add.device)
    v_[..., EN_INTENT] = add.float()
    return v_


# ---- The trainer's part (W-045, the trainer of 3.0c carried): copied from the first repository's sim/fightnet.py at 3.0c (47f2017), the
# definitions teacher/train/trainer30.py executes for 3.0c's network (measured: the two-update proof's coverage) that the teacher's copy
# above did not carry, with the names they read. Copied, not changed.


VERSION = 1


SEED = 2220


OPTS = ("him", "cut", "angle", "away")


NW_KEY = 10


def pass_in(L, X, xp=np):
    """the pass scorer's numbers of places: X [..., CMB_F] (order_feat()'s columns, a place read as a holding place) -> [..., 19] standardised,
    clipped, rounded to half precision (sim/desc22.py order_norm's arithmetic)"""
    P = L["pass_norm"]
    if xp is np:
        g_ = (np.asarray(X, np.float32)[..., np.asarray(P["idx"], np.int64)] - np.asarray(P["mean"], np.float32)) / np.asarray(P["sd"], np.float32)
        return np.clip(g_, -np.float32(IN_CLIP), np.float32(IN_CLIP)).astype(np.float16).astype(np.float32)
    import torch
    d_ = X.device
    g_ = (X.float()[..., torch.as_tensor(P["idx"], dtype=torch.long, device=d_)] - torch.as_tensor(P["mean"], dtype=torch.float32, device=d_)) \
        / torch.as_tensor(P["sd"], dtype=torch.float32, device=d_)
    return g_.clamp(-IN_CLIP, IN_CLIP).half().float()


def make_module(L):
    """l1 -> ReLU -> l2 -> ReLU -> l3 (4 scores, 10 weapon scores, 2 values); l3 at zero (every option level, no weapon nudge, values 0); sbias
    0; from a random stream of its own (the global one untouched)"""
    import torch
    import torch.nn as nn
    if is_lever(L):
        class LeverNet(nn.Module):
            """(2.2c) l1 -> ReLU -> l2 -> ReLU -> l3 (the lever, 2 values); l3 at zero (the lever 0, values 0); from a random stream of its own"""

            def __init__(self):
                super().__init__()
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(SEED)
                    self.l1 = nn.Linear(int(L["width"]), int(L["hid"]))
                    self.l2 = nn.Linear(int(L["hid"]), int(L["hid"]))
                    self.l3 = nn.Linear(int(L["hid"]), 3)
                with torch.no_grad():
                    self.l3.weight.zero_()
                    self.l3.bias.zero_()

            def forward(self, x):
                o_ = self.l3(torch.relu(self.l2(torch.relu(self.l1(x.float())))))
                return o_[:, 0], o_[:, 1:3]
        return LeverNet()
    assert int(L.get("version", 0)) == VERSION, "fightnet: layout version {} expected".format(VERSION)

    class FightNet(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.l1 = nn.Linear(int(L["width"]), int(L["hid"]))
                self.l2 = nn.Linear(int(L["hid"]), int(L["hid"]))
                self.l3 = nn.Linear(int(L["hid"]), int(L["n_out"]))
            with torch.no_grad():
                self.l3.weight.zero_()
                self.l3.bias.zero_()
            self.sbias = nn.Parameter(torch.zeros(()))

        def forward(self, x):
            o_ = self.l3(torch.relu(self.l2(torch.relu(self.l1(x.float())))))
            return o_[:, :len(OPTS)] + self.sbias, o_[:, len(OPTS):len(OPTS) + NW_KEY], o_[:, len(OPTS) + NW_KEY:]
    return FightNet()


def gae_ticks(pay, val, done, gamma, lam):
    """(torch) GAE on the ticks: pay [J, B] summed over each tick's frames, val [J + 1, B], done [J, B] (a round ended within the tick) ->
    (adv [J, B], ret [J, B])"""
    import torch
    J = pay.shape[0]
    adv = torch.zeros_like(pay)
    last = torch.zeros_like(pay[0])
    for j in range(J - 1, -1, -1):
        nd_ = 1.0 - done[j]
        d_ = pay[j] + gamma * val[j + 1] * nd_ - val[j]
        last = d_ + gamma * lam * nd_ * last
        adv[j] = last
    return adv, adv + val[:J]


def ppo_term(lp, lp_old, adv, w, clip, cap=3.0):
    """(torch) the clipped term on rows: ratio exp(lp - lp_old), advantages adv, weights w (0/1) -> the loss (to minimise), the share clipped"""
    import torch
    r_ = (lp - lp_old).clamp(max=30.0).exp()
    t_ = torch.min(r_ * adv, r_.clamp(1 - clip, 1 + clip) * adv)
    t_ = torch.where(adv < 0, torch.max(t_, cap * adv), t_)
    ws_ = w.sum().clamp(min=1.0)
    return -(t_ * w).sum() / ws_, float((((r_ - 1.0).abs() > clip).float() * w).sum() / ws_)


def std_adv(a, w):
    """(torch) advantages brought to mean 0, spread 1 over the rows weighted w"""
    import torch
    ws_ = w.sum().clamp(min=1.0)
    mu_ = (a * w).sum() / ws_
    sd_ = (((a - mu_) ** 2 * w).sum() / ws_).sqrt().clamp(min=1e-8)
    return (a - mu_) / sd_


def l2_decay(mod, w, lr, step_mult=1.0, all_layers=False, lever_row_mult=1.0):
    """(rule 11) decoupled decay on the first and the last layer (H2_L2's form): p -= lr x w x p"""
    import torch
    if w <= 0:
        return
    f_ = 1.0 - float(lr) * float(w) * float(step_mult)
    with torch.no_grad():
        if float(lever_row_mult) != 1.0 and hasattr(mod, "l3") and not hasattr(mod, "sbias"):
            mod.l1.weight.mul_(f_)
            mod.l3.weight[1:].mul_(f_)
            fl_ = 1.0 - float(lr) * float(w) * float(lever_row_mult)
            mod.l3.weight[:1].mul_(fl_)
            if mod.l3.bias is not None:
                mod.l3.bias[:1].mul_(fl_)
        else:
            ps_ = (mod.l1.weight, mod.l2.weight, mod.l3.weight) if all_layers else (mod.l1.weight, mod.l3.weight)
            for p_ in ps_:
                p_.mul_(f_)
            if all_layers and hasattr(mod, "l3") and mod.l3.bias is not None and not hasattr(mod, "sbias"):
                mod.l3.bias[:1].mul_(f_)


def sizes(mod):
    """the decayed layers' sizes (their norms): first and last"""
    out = dict(l1=round(float(mod.l1.weight.norm()), 4), l3=round(float(mod.l3.weight.norm()), 4))
    if hasattr(mod, "sbias"):
        out["sbias"] = round(float(mod.sbias), 4)
    else:                                                    # (2.2c) the lever's own row of the last layer
        out["l3_lever"] = round(float(mod.l3.weight[0].norm()), 4)
        out["lever_bias"] = round(float(mod.l3.bias[0]), 4)
    return out


FG_ASK, FG_KIND, FG_CAND = 2048, 4096, 65536                  # (sim/duel_env.py's keep column for a fight option; the trainer checks them)
