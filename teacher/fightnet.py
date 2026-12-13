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
and norm_in the torch forms. Cut W-073 (no caller here; the checks play the torch lever): the numpy player (NpFight, np_params,
np_forward_lever) and shut_mask."""
import numpy as np
VERSION_LEVER = 2
IN_CLIP = 10.0
EN_INTENT, HOLD_INTENT = 8, 9                                 # (sim/duel_env.py's: "the enemy", the first holding place; the trainer checks them)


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


# ---- (3.0f S4b; BUILD.md ANSWERS 17, the card's 3e and section 1, G-05) THE FIGHT FACTS: the lever's new inputs, read by a layer of their
# own (xin: Linear(x30f width -> hid), at zero) added to l1's output. Its columns (lever_x30f): the travel times to his seven route targets
# (his own normalised inputs by name, as head2's X30F_OBS), then the seat's numbers (X30F_SEAT, made by teacher/fill30f.py): the three
# fading prices and the stack he was short by; the situation block's enemy part (game/situation.py's first 15 columns, values then their
# known flags); the brain's fight's margin and damage each way in 5 s (who dies first it reads already, in "trk"). Rounded to half
# precision. A layout holds them by its entry "x30f" (layout30f); a save without it has none
X30F_ENEMY = 15                                               # (game/situation.py: the enemy's columns, 0 .. 14)
X30F_SEAT = ("price: rocket launcher", "price: railgun", "price: lightning gun", "the stack he was short by") + tuple(
    "the enemy block {}".format(i_) for i_ in range(X30F_ENEMY)) + tuple("the enemy block {} known".format(i_) for i_ in range(X30F_ENEMY)) + (
    "the brain: the fight's margin", "the brain: damage I deal in 5 s", "the brain: damage he deals in 5 s")


def layout30f(L, input_names, enemy_names=None):
    """(3.0f S4b) a lever's layout with the fight facts (its "x30f" entry): the route columns found by name in the network's own input list,
    the seat's numbers named (enemy_names: game/situation.py's first 15 column names, put in place of the numbered ones where given)"""
    from teacher.head2_np import X30F_OBS
    names = [tuple(x) for x in input_names]
    cols = [names.index(tuple(x)) for x in X30F_OBS]
    seat = list(X30F_SEAT)
    if enemy_names is not None:
        en = list(enemy_names)[:X30F_ENEMY]
        seat = seat[:4] + en + [nm_ + ": known" for nm_ in en] + seat[4 + 2 * X30F_ENEMY:]
    return dict(L, x30f=dict(obs_cols=cols, obs_names=[list(x) for x in X30F_OBS], seat=seat, width=len(cols) + len(seat)))


def x30f_width(L):
    return int((L or {}).get("x30f", {}).get("width", 0))


def zero_x30f(mod):
    """the fight facts' layer at zero (what a file without it loads as)"""
    import torch
    with torch.no_grad():
        mod.xin.weight.zero_()
        mod.xin.bias.zero_()


X30F_DECAY = 0.01                                             # (the card's 3f: the new input layers pay a weight decay of 0.01, hand-set)


def x30f_decay(mod, lr, w=X30F_DECAY):
    """(3.0f S4b) decoupled decay on the fight facts' layer (as l2_decay's): p -= lr x w x p"""
    import torch
    if not hasattr(mod, "xin") or w <= 0:
        return
    with torch.no_grad():
        mod.xin.weight.mul_(1.0 - float(lr) * float(w))


def lever_x30f(L, xobs, seat):
    """(3.0f S4b) the fight facts [B, x30f width] (torch): the route columns of his normalised inputs xobs [B, all inputs], then the seat's
    numbers seat [B, len(x30f seat)] (teacher/fill30f.py lever_seat), rounded to half precision"""
    import torch
    X = L["x30f"]
    o_ = xobs.float()[:, torch.as_tensor(X["obs_cols"], dtype=torch.long, device=xobs.device)]
    return torch.cat([o_, seat.float().to(o_.device)], 1).half().float()


def load_lever(mod, sd):
    """(3.0f S4b) a lever's weights from a file: a file without the fight facts' layer loads into a lever with it, the layer at zero (the
    lever plays as the file's own); every other key strict"""
    bad = mod.load_state_dict(sd, strict=False)
    odd = [k_ for k_ in list(bad.missing_keys) + list(bad.unexpected_keys) if not (k_.startswith("xin.") and k_ in bad.missing_keys)]
    assert not odd, "the lever does not fit: {}".format(odd)
    if bad.missing_keys:
        zero_x30f(mod)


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
                if x30f_width(L):                            # (3.0f S4b) the fight facts' layer, at zero (no draw: the stream as before)
                    with torch.random.fork_rng(devices=[]):
                        self.xin = nn.Linear(x30f_width(L), int(L["hid"]))
                    zero_x30f(self)

            def forward(self, x, x30f=None):
                """x [B, width] (norm_in's); (3.0f S4b) x30f [B, x30f width] (lever_x30f's) where the layout has the fight facts:
                added to the first layer's output (at zero: the same numbers, to the bit)"""
                if not hasattr(self, "xin"):
                    o_ = self.l3(torch.relu(self.l2(torch.relu(self.l1(x.float())))))
                    return o_[:, 0], o_[:, 1:3]
                if x30f is None:
                    raise ValueError("the lever reads the fight facts (its layout's x30f): lever_x30f must be given")
                o_ = self.l3(torch.relu(self.l2(torch.relu(self.l1(x.float()) + self.xin(x30f.float())))))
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
