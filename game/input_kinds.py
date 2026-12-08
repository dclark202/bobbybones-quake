"""The two records an input's declaration is made of (game/inputs_declared.py re-exports them): an input (its name, what it holds, its
unit and range, the sense it comes by, whether it is made from the pros' data, its average and spread) and a group of inputs (its
name, what it is about, the game's function that makes its block, whether it is the teacher's alone, its inputs). In a module of
their own so that the modules declaring a group of their own (game/hearing_trend.py, game/inputs_slide.py) and inputs_declared.py,
which gathers them, import no one another in a circle."""
from collections import namedtuple

Input = namedtuple("Input", "name holds unit range sense pros mean spread")
Group = namedtuple("Group", "name about function teacher_only inputs")
