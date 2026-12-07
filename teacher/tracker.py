"""2.2a (docs/runs/2.2/DESIGN.md "Three jobs, three learners"; the owner, 2026-11-16 evening: "the tracker is basically a build on to the brain"):
THE TRACKER. What is true now, and how things will go as he is playing. Plain feed-forward readouts on the brain, no memory of its own (the
brain's memory already holds what happened), its own Adam, no pay, nothing of the policy reads it: only the "desc" outlooks read its outputs,
as numbers (sim/desc22.py). Inside the strategy head (head2.trk.*) so every reader of a network file has it.

What it reads (numbers only, never a gradient back): the brain's state (256, as played: a stored number) and the columns of his own state that
the head reads (head2's obs_cols: his health, armor, weapons, ammunition, item timers, clock and score) and the counters below, by NAME from the
network's input list (each an input he already has, as perceived; none new). NOT the hands' memory. The inputs are rounded to half precision at
their one source (inp()/np_inp()): played and learnt alike.

Its outputs (OUTS, in this order; logits for the binary ones, the stack quantiles in hundreds of points):
  ctl_two ctl_one ctl_mh ctl_ra  "in control": sim/control.py's four chances, the same labels (CONTROL_TRUTH, 90 s late)
  fo_win fo_lose                 a fight now: he (the enemy) dies first / I die first (sim/fightodds.py's labels: FIGHT_TRUTH=1, 5 s late)
  idie5 idie10 hedie5 hedie10    I die within 5 / 10 s; he dies within 5 / 10 s (hindsight, from the rollout; a round's end cuts the window)
  con2 con5                      contact (the enemy in view) within 2 / 5 s (cut also by his own death)
  enh_q10 enh_q50 enh_q90        the enemy's health now: the 0.1, 0.5, 0.9 quantiles (pinball loss against the truth at that moment)
  ena_q10 ena_q50 ena_q90        ... and his armor
The yardstick of the stack: the simulator's rule-made estimate (EN_STACK's es_h, es_a, which make the "believed stack" inputs) against the
same truth. The existing readouts ("control" belief and both) keep learning beside it.

Scored BEFORE it learns from a row (prequential): Brier skill against the best constant and AUC for the binary outputs; pinball loss, the
middle's error, the rule's error, the share of truths inside low..high, the range's width by seconds since he last saw the enemy. All
moments, and split by in control / out of control by the TRUTH of "in control" (its next-two-spawns label above / below a half), which
arrives 90 s after the row: the split of a near row's scores is counted when its control label comes in (a queue of scored rows).

Numpy at the top level (the game server imports this file); torch inside the torch functions.

Copied for the teacher (qlbot2 teacher/); trimmed: everything but the numpy trunk and readouts the lever reads (the torch side, the labels, the rings, the counters); in np_params and
np_pass_params the 'absent' return."""

import numpy as np
NB = 12                                                       # the binary outputs: the first twelve


def np_inp(L, brain, obs):
    return np.concatenate([np.asarray(brain, np.float32), np.asarray(obs, np.float32)[:, np.asarray(L["obs_cols"], np.int64)]],
                          1).astype(np.float16).astype(np.float32)


def np_params(W, prefix="trk."):
    ks = ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "l3.weight", "l3.bias")
    return tuple(np.asarray(W[prefix + k_], np.float32) for k_ in ks)


def np_trunk(PW, x):
    h = np.maximum(np.asarray(x, np.float32) @ PW[0].T + PW[1], 0.0)
    return np.maximum(h @ PW[2].T + PW[3], 0.0)


def np_pass_params(W, prefix="trk."):
    ks = ("p1.weight", "p1.bias", "p2.weight", "p2.bias")
    return tuple(np.asarray(W[prefix + k_], np.float32) for k_ in ks)


def np_readable(o):
    o = np.asarray(o, np.float32)
    return np.concatenate([1.0 / (1.0 + np.exp(-o[:, :NB])), o[:, NB:]], 1).astype(np.float32)


# ---- the torch part (proof 6a), copied from the first repository's sim/tracker.py at 47f2017: make_module (88-126)


def make_module(L):
    """Linear -> ReLU -> Linear -> ReLU -> the outputs; its last layer at zero (every chance 0.5, every quantile 0), from a random stream of
    its own (the global one untouched)"""
    import torch
    import torch.nn as nn
    assert int(L.get("version", 0)) == VERSION, "tracker: layout version {} expected".format(VERSION)

    class Tracker(nn.Module):
        def __init__(self):
            super().__init__()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED)
                self.l1 = nn.Linear(int(L["width"]), int(L["hid"]))
                self.l2 = nn.Linear(int(L["hid"]), int(L["hid"]))
                self.l3 = nn.Linear(int(L["hid"]), len(OUTS))
            with torch.no_grad():
                self.l3.weight.zero_()
                self.l3.bias.zero_()
            if L.get("pass"):                                # (2.2a) THE PASS ODDS: one scorer for every place (the trunk's state + the place's numbers ->
                P_ = L["pass"]                               # 3 logits), from a random stream of its own, its last layer at zero with the measured
                with torch.random.fork_rng(devices=[]):      # base rates as its bias
                    torch.manual_seed(SEED + 5)
                    self.p1 = nn.Linear(int(L["hid"]) + int(P_["n_in"]), int(P_["hid"]))
                    self.p2 = nn.Linear(int(P_["hid"]), len(P_["horiz"]))
                with torch.no_grad():
                    self.p2.weight.zero_()
                    self.p2.bias.copy_(torch.tensor([math.log(p_ / (1.0 - p_)) for p_ in P_["prior"]]))

        def trunk(self, x):
            return torch.relu(self.l2(torch.relu(self.l1(x.float()))))

        def forward(self, x):
            return self.l3(self.trunk(x))

        def pass_logits(self, h, g):
            """h [B, hid] the trunk's state, g [B, R, n_in] the places' numbers -> [B, R, 3] logits"""
            hh = h[:, None, :].expand(-1, g.shape[1], -1)
            return self.p2(torch.relu(self.p1(torch.cat([hh, g.float()], -1))))
    return Tracker()

# (the torch part's constants, copied from sim/tracker.py lines 32-60 at 47f2017; NB as above)
VERSION = 1
SEED = 2201
OUTS = ("ctl_two", "ctl_one", "ctl_mh", "ctl_ra", "fo_win", "fo_lose", "idie5", "idie10", "hedie5", "hedie10", "con2", "con5",
        "enh_q10", "enh_q50", "enh_q90", "ena_q10", "ena_q50", "ena_q90")
QS = (0.1, 0.5, 0.9)
CTL = slice(0, 4)
FO = slice(4, 6)
NEAR_B = slice(6, 12)
ENH = slice(12, 15)
ENA = slice(15, 18)
WIN_F = dict(idie5=200, idie10=400, hedie5=200, hedie10=400, con2=80, con5=200)   # frames (DT 0.025 s)
# the counters he has, by name (group | input), beside the head's own columns: what he saw and heard of the enemy, what he dealt him since
# his last respawn, the items he saw or heard him take, how long ago the enemy last died as he knows it, his own respawn
EXTRA = (("enemy", "noticed in view"), ("enemy", "seen or heard recently"), ("enemy", "damage dealt to the enemy this life"),
         ("memory", "enemy has the mega health"), ("memory", "enemy has the red armor"),
         ("memory", "enemy seen with rocket launcher"), ("memory", "enemy seen with railgun"), ("memory", "enemy seen with lightning gun"),
         ("memory", "enemy seen with machine gun"), ("memory", "enemy seen with shotgun"), ("memory", "enemy seen with grenade launcher"),
         ("memory", "enemy seen with plasma gun"), ("memory", "enemy seen with heavy machine gun"), ("memory", "enemy seen with gauntlet"),
         ("memory", "time since his own respawn"), ("memory", "enemy's last death known"), ("memory", "time since the enemy's last death"),
         ("v02 believed", "seconds since he last heard him"))
PASS_HORIZ = (1.0, 2.0, 4.0)                                  # (2.2a, the owner's go of 11-16: the odds the enemy passes each target's place)
PASS_FR = tuple(int(round(h_ / 0.025)) for h_ in PASS_HORIZ)
PASS_R_XY, PASS_R_Z = 192.0, 128.0                            # ("passes": sim/passodds.py's rule, within this across and up or down)
PASS_TARGETS = tuple(range(1, 8)) + tuple(range(9, 17))       # (the targets that are a place: the items and the holding places)
PASS_HID = 64
SEEN_BINS = (1.0, 3.0, 10.0)                                  # (the range's width by seconds since he last saw or heard the enemy)
O22 = ("hp", "armor", "es_h", "es_a", "seen_t", "reach", "win_b", "win_it")   # (the simulators' per-seat numbers after each step: sim/train_duel_rnn.py)

import math                                                  # noqa: E402 (make_module's pass-odds prior)
