"""v0.4.2a: the old hand-built belief faded out of the hands (docs/v0.4.0/RUN_v0.4.2a.md).

The rule-made input columns (the believed place of the unseen enemy and everything made from it, the stack filter, the
pre-fire spots and the emergence point) are multiplied by (1 - g) AFTER the input scaling, so a faded column reads its
average (raw "nothing" codes are not zero). Only the hands read the faded inputs: the encoder and the attention part.
The brain (sim/belief.py) keeps reading the unfaded inputs. g = 0 is exactly the network without the fade (nothing is
multiplied). The raw sensed facts stay: time since seen or heard, where heard, damage, life clock, death known, pickups
and weapons seen, the drift.

The columns are chosen by NAME from docs/INPUTS.csv (select()); the checkpoint's "rule_fade" entry carries the names and
their indices in the network's own input list, and the gate g. Plain numpy at the top (the plugins import it).

Copied for the teacher (qlbot2 teacher/); trimmed: the layout's making, select, cols_for, names_of, describe; in apply_np the 'g 0' return."""


def apply_np(x, cols, g):
    """x [B, inputs] normalised -> the hands' copy with the columns times (1 - g); x itself when g is 0"""
    import numpy as np
    y = np.array(x, copy=True)
    y[:, cols] = y[:, cols] * np.float32(1.0 - float(g))
    return y
