"""Numpy and layout helpers for the strategy head (teacher/head2.py). W-073 cut the numpy player copies here (np_tick, np_feats, np_adds,
np_mix_in and the rest: no caller in this repository; the checks play the torch network) and the layout constants of the parts no save
3.0d plays holds (the combat order, the keep choice's quiet layer, the fight odds, shadow win value, instruction and read-back inputs)."""
import numpy as np
PARTS = ("brain", "trk", "trz", "ahead", "ctrl", "obs", "hands", "goal", "wobs", "x30f")   # (u's parts in order; (1.5a) wobs: the weapon
#                                                     part's inputs; (3.0f S4b) x30f: the item facts; a layout with any other part is refused: head2_torch.feats)
# (3.0f S4b; BUILD.md ANSWERS 17, G-09; the card's 3e) THE ITEM FACTS, the part "x30f" at the end of u, read by a layer of its own (xinp, at
# zero) added to inp's: tanh(inp(u0) [+ winp(wobs)] + xinp(x30f)). At zero the head answers as without it, to the bit. Its columns: the
# travel times to his seven route targets (his own normalised inputs by name, as obs_cols: X30F_OBS), then the seat's numbers (X30F_SEAT:
# the fading prices of the three weapons, the stack he was short by, and the brain's who dies first and the fight's margin; (3.0g H3) for
# the rocket launcher, railgun and lightning gun "the pad is believed up" and "seconds until it is back" from his own item belief (the
# game's pad_belief); made by teacher/fill30f.py, rounded to half precision as every part of u). A save's layout names its own seat
# numbers (x30f_seat): the runner gives them by name (fill30f.h2_seat), so a save made before H3 plays with its seven. Item facts go to the item picker and the fight lever only (ANSWERS 17)
X30F_OBS = (("routes", "mega health: travel time"), ("routes", "red armor: travel time"), ("routes", "rocket launcher: travel time"),
            ("routes", "railgun: travel time"), ("routes", "lightning gun: travel time"), ("routes", "yellow armor: travel time"),
            ("routes", "second yellow armor: travel time"))
X30F_SEAT = ("price: rocket launcher", "price: railgun", "price: lightning gun", "the stack he was short by", "the brain: I die first",
             "the brain: he dies first", "the brain: the fight's margin") + tuple(       # (3.0g H3) the big three's pads, from his own
    "{}: {}".format(w, k) for w in ("rocket launcher", "railgun", "lightning gun")      # item belief (game pad_belief: never the truth)
    for k in ("pad believed up", "seconds until its pad is back"))
PAD_SEAT = X30F_SEAT[7:]                                     # (3.0g H3) the pads' six, in pad_belief's order


def layout30f(L, input_names):
    """(3.0f S4b) an item picker's layout with the item facts (the part "x30f"): its obs columns found by name in the network's own input
    list (input_names: [[group, name], ...], the save's), the seat's numbers named"""
    names = [tuple(x) for x in input_names]
    cols = [names.index(tuple(x)) for x in X30F_OBS]
    w = dict(L["widths"], x30f=len(cols) + len(X30F_SEAT))
    return dict(L, widths=w, on=dict(L["on"], x30f=1), x30f_cols=cols, x30f_names=[list(x) for x in X30F_OBS], x30f_seat=list(X30F_SEAT))


def x30f_width(L):
    return int(L["widths"].get("x30f", 0)) if L is not None else 0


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
