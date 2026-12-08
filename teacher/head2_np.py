"""Numpy and layout helpers for the strategy head (teacher/head2.py). W-073 cut the numpy player copies here (np_tick, np_feats, np_adds,
np_mix_in and the rest: no caller in this repository; the checks play the torch network) and the layout constants of the parts no save
3.0d plays holds (the combat order, the keep choice's quiet layer, the fight odds, shadow win value, instruction and read-back inputs)."""
import numpy as np
PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "obs", "hands", "goal", "wobs")   # (u's parts in order; (1.5a) wobs: the weapon part's inputs;
#                                                                                 a layout with any other part is refused: head2_torch.feats)
KEEP_FEAT = 7                                                # (1.7a) the simulator's keep_feat() columns (duel_env.KEEP_FEAT)
CLIP = 10.0

GOAL_X = 2                                                   # (2.1c) the part "goal" after its one-hot: the target's age, on the held draw
GOAL_AGE = (20.0, 2.0)                                       # ... the age cut at 20 s and counted in twos of seconds (0 .. 10): measured on 2.0e's


def has_goal(L):
    return bool(L is not None and int(L["widths"].get("goal", 0)) > 0)


def has_slowplan(L):
    """(2.1d) the layout has the slow plan inside the head"""
    return bool(L is not None and L.get("slowplan"))


def np_kf_end(env):
    """(2.1c) the simulator's keep_feat() rows with one more column: his target ended (reached and not an arrival, gone, a spawn):
    what the held draw's players read (test_suite.Policy.act, plugins/netpass.py)"""
    n = env.n
    te = (env.intent_done[:n] & ~env.intent_arr[:n]) | env.intent_gone[:n] | env.intent_new[:n]
    return np.concatenate([env.keep_feat(), te.astype(np.float32)[:, None]], 1)


def ctrl_src(L):
    """the ctrl slot's source ("none" for a layout made before it was wired; 3.0c's network reads "belief" only: head2_torch.control_t)"""
    return str(L.get("ctrl_src", "none") or "none")
