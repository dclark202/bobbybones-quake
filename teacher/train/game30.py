"""The game as 3.0c's trainer reads it (its `E_`): this repository's game (game/duel_env_ffa.py) and list 30e's 917 inputs taken by
name (teacher/train/inputs_30e.py: list 30d's 907, teacher/train/inputs_30d.py, with the ten "weapon choice" inputs of 3.0e read by the
hands), in the place of the first repository's sim/duel_env_ffa30c.py. One input list in the run: 30e.

The trainer reads the game's constants (the outputs' sizes, the weapons, the targets' names, ...) as E_.NAME; those are the game's own.
The inputs are list 30e's: OBS_DIM 917, their names as list 30e gives them (INPUT_NAMES: 3.0c's own words for 3.0c's inputs, the declared
names for the new; col()), N_BRAIN and N_HANDS. A game is built by the game's own new_game() from the settings file; its named groups
are flattened into the 917 columns by list 30e's statement."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(_ROOT, "game"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import duel_env_ffa as _B  # noqa: E402
from duel_env_ffa import *  # noqa: E402,F401,F403
from teacher.train import inputs_30e as _I  # noqa: E402  (3.0e: list 30e, list 30d's with the ten "weapon choice" inputs)

OBS_DIM = _I.OBS_DIM
N_BRAIN, N_HANDS = _I.N_BRAIN, _I.N_HANDS
INPUT_NAMES = [tuple(x) for x in _I.TEACHER_NAMES]
INPUT_LIST = dict(name="30e", full=OBS_DIM, names=[list(x) for x in INPUT_NAMES], n_brain=N_BRAIN, n_hands=N_HANDS)
STATEMENT = _I.STATEMENT                                     # (the inputs by their declared names, in order: what a save is written with)
# The block sizes of the first repository's full input list that the trainer's layouts of 3.0c's network are counted in (the saved
# network's shapes need them; W-045 cut the nine other values the game's carry removed: the round kinds' shares at zero, the rail
# drill's bands, the moment bank's weighting, the head's events)
N_B2, N_V02 = 64, 143                                        # the full list's block sizes: the b2 block, the v02 block
V02_GAME, V02_POS = 3, 10                                    # ... the v02 block's game and place columns
new_game = _B.new_game
flatten = _I.flatten


def col(group, name):
    """list 30e's column of an input by its name (list 30e's own words)"""
    return INPUT_NAMES.index((group, name))


def __getattr__(name):                                       # everything else is the game's
    return getattr(_B, name)
