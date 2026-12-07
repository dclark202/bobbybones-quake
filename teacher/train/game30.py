"""The game as 3.0c's trainer reads it (its `E_`): this repository's game (game/duel_env_ffa.py) and list 30c's 907 inputs taken by
name (teacher/inputs_30c.py), in the place of the first repository's sim/duel_env_ffa30c.py.

The trainer reads the game's constants (the outputs' sizes, the weapons, the targets' names, ...) as E_.NAME; those are the game's own.
The inputs are list 30c's: OBS_DIM 907, their names as list 30c gave them (INPUT_NAMES, col()), N_BRAIN and N_HANDS. A game is built
by the game's own new_game() from the settings file; its named groups are flattened into the 907 columns by the teacher's statement."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(_ROOT, "game"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import duel_env_ffa as _B  # noqa: E402
from duel_env_ffa import *  # noqa: E402,F401,F403
from teacher import inputs_30c as _I  # noqa: E402

OBS_DIM = _I.OBS_DIM
N_BRAIN, N_HANDS = _I.N_BRAIN, _I.N_HANDS
INPUT_NAMES = [tuple(x) for x in _I.TEACHER_NAMES]
INPUT_LIST = dict(name="30c", full=OBS_DIM, names=[list(x) for x in INPUT_NAMES], n_brain=N_BRAIN, n_hands=N_HANDS)
# 3.0c's simulator values the trainer reads that this repository's game no longer has, at 3.0c's values (its module duel_env_ffa30c over
# duel_env_ffa, imported under 3.0c's environment: teacher/train/proof/known_module.py): the shares of round kinds the game's carry cut
# at zero, the head's events (off), and the block sizes of the first repository's full input list the trainer's layouts are counted in
GEN_START_SHARE = 0.0                                        # the generated starts' share of the playing time (cut at 0)
PEOPLE_START_SHARE = 0.0                                     # the people's starts' share (cut at 0)
RAIL_START_P, RAIL_START_LEN = 0.0, 30.0                     # the rail starts' share (cut at 0) and their length [s]
RDRILL_P = 0.0                                               # the rail drill's share (cut at 0)
RDR_BANDS = (500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500)   # the rail drill's distance bands [game units]
RDR_SB = (0.0, 500.0, 750.0, 1000.0, 1250.0)                  # the rail drill's stack bands
MOMENT_WEIGHTED = 0                                          # the moment bank's weighting (the bank was cut)
HEAD_EVENTS = False                                          # the head's event inputs (off in 3.0c)
N_B2, N_V02 = 64, 143                                        # the full list's block sizes: the b2 block, the v02 block
V02_GAME, V02_POS = 3, 10                                    # ... the v02 block's game and place columns
new_game = _B.new_game
flatten = _I.flatten


def col(group, name):
    """list 30c's column of an input by its name (list 30c's own words)"""
    return INPUT_NAMES.index((group, name))


def __getattr__(name):                                       # everything else is the game's
    return getattr(_B, name)
