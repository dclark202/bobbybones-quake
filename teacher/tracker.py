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
