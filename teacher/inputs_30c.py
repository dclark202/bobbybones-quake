"""The teacher's statement: the 907 inputs 3.0c's network reads (its list 30c), in that list's order, by the names the game
declares (game/inputs_declared.py), and the function that flattens the game's named groups into its one row a seat.

List 30c named its inputs (group, input) in the first repository's words; TEACHER_NAMES keeps those names beside the declared ones
(position by position). The network reads the first N_BRAIN columns with its brain and the first N_HANDS with its hands' encoder;
the last four (what he knows of the enemy: the believed place's flag and place) are read by no first layer, only by the trainer's
guessing lesson. This module leaves with the teacher: nothing in game/ imports it."""
import numpy as np

from teacher._inputs_30c_n1 import TEACHER_NAMES_1
from teacher._inputs_30c_n2 import TEACHER_NAMES_2
from teacher._inputs_30c_s1 import STATEMENT_1
from teacher._inputs_30c_s2 import STATEMENT_2

N_BRAIN, N_HANDS = 691, 903

STATEMENT = STATEMENT_1 + STATEMENT_2
TEACHER_NAMES = TEACHER_NAMES_1 + TEACHER_NAMES_2
OBS_DIM = len(STATEMENT)


class Statement:
    """an ordered list of declared inputs: flatten() makes the one row a seat from the game's named groups"""

    def __init__(self, names):
        import inputs_declared as D
        names = [tuple(x) for x in names]
        assert len(set(names)) == len(names), "an input named twice in the statement"
        for g, nm in names:
            if g not in D.NAMES or nm not in D.NAMES[g]:
                raise KeyError("the statement names an undeclared input: {} / {}".format(g, nm))
        self.names = names
        self.groups = tuple(g.name for g in D.GROUPS if any(x[0] == g.name for x in names))
        off, o = {}, 0
        for g in self.groups:
            off[g] = o
            o += len(D.NAMES[g])
        self.take = np.array([off[g] + D.col(g, nm) for g, nm in names], np.int64)

    def flatten(self, groups):
        """the game's named groups ({group: [seats, its inputs]}) -> [seats, len(names)] float32, in the statement's order"""
        return np.concatenate([groups[g] for g in self.groups], 1)[:, self.take].astype(np.float32)


_S = []


def statement():
    """list 30c's statement (made once)"""
    if not _S:
        _S.append(Statement(STATEMENT))
    return _S[0]


def flatten(groups):
    """the game's named groups -> list 30c's 907 inputs a seat, in its order"""
    return statement().flatten(groups)
