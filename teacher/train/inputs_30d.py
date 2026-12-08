"""(3.0d, W-059 stage 2b edit 5) 3.0d's input list by name: 3.0c's 907 (teacher/inputs_30c.py) without the seven "ways" inputs and the
gauntlet's ammo (constant 0: deleted, CARD E), with the seven slide inputs (game/inputs_slide.py) and hearing's "trend known"
(game/hearing_trend.py), and the function that makes 3.0d's start from 3.0c's save (every column read by name).

The order, stated. 3.0c's network reads its row in three parts: the brain's first N_BRAIN columns (its belief part), the hands' encoder
the first N_HANDS, and four last columns no first layer reads (the believed place, for the trainer's guessing lesson and the rule
fade). 3.0d keeps those parts and their order:
    1. 3.0c's brain columns (its first 691) without the eight deleted (all eight lie there): 683 columns, in 3.0c's order;
    2. hearing's "trend known" (a hearing input: the brain reads it, as it reads the rest of hearing): N_BRAIN = 684;
    3. 3.0c's columns 691 to 902 (the hands' own: 212 columns), in 3.0c's order;
    4. the seven slide inputs (the hands' own): N_HANDS = 684 + 212 + 7 = 903;
    5. 3.0c's last four columns (903 to 906), unchanged in place.
907 inputs in all, as 3.0c's (8 deleted, 8 new)."""
import numpy as np

from teacher import inputs_30c as I30C

DELETED = tuple([("weapons", "ammo: gauntlet")] + [("ways", n) for n in (
    "his way: the shortest", "his way: the second", "his way: the third", "the second way: longer", "the third way: longer",
    "the second way: differs", "the third way: differs")])
TREND = ("hearing", "trend known")
SLIDE = tuple(("slide", n) for n in (
    "slide left-right: the enemy's part", "slide left-right: his own part", "slide up-down: the enemy's part",
    "slide up-down: his own part", "his sideways speed to the line", "his closing speed", "time until he lands"))
NEW = (TREND,) + SLIDE

_OLD = tuple(tuple(x) for x in I30C.STATEMENT)
assert all(x in _OLD and _OLD.index(x) < I30C.N_BRAIN for x in DELETED), "a deleted input outside 3.0c's brain columns"
STATEMENT = (tuple(x for x in _OLD[:I30C.N_BRAIN] if x not in DELETED) + (TREND,)
             + _OLD[I30C.N_BRAIN:I30C.N_HANDS] + SLIDE + _OLD[I30C.N_HANDS:])
N_BRAIN = I30C.N_BRAIN - len(DELETED) + 1
N_HANDS = N_BRAIN + (I30C.N_HANDS - I30C.N_BRAIN) + len(SLIDE)
OBS_DIM = len(STATEMENT)
assert OBS_DIM == 907 and N_HANDS == I30C.N_HANDS and STATEMENT[N_HANDS:] == _OLD[I30C.N_HANDS:]


def old_to_new():
    """3.0c's column -> 3.0d's column (-1: deleted) [907]"""
    at = {x: k for k, x in enumerate(STATEMENT)}
    return np.array([at.get(x, -1) for x in _OLD], np.int64)


_S = []


def statement():
    """3.0d's statement (made once)"""
    if not _S:
        _S.append(I30C.Statement(STATEMENT))
    return _S[0]


def flatten(groups):
    """the game's named groups -> 3.0d's 907 inputs a seat, in its order"""
    return statement().flatten(groups)
