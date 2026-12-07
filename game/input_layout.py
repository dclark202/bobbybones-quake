"""(carry, part B) which inputs the game builds: exactly list 30c's 907 (3.0c's network's), in that list's order.

observe() is made of blocks, each computed by one part of the game (the blocks below, in the order they are computed). The first
repository's game computed all 46 blocks (1,248 columns) and took list 30c's columns by name at the end; here a block with no column
in the list is not computed at all, a block with some is cut to them as it is made, and the kept columns are put in the list's order.
A block's columns are named in the first repository's full list (data/game/repo/docs/INPUTS.csv); list 30c names its 907 in its own
order (data/game/repo/sim/input_list_30c.json). Both are read once, here."""
import numpy as np

import input_list as _IL

# observe()'s blocks in the first repository's order, with their widths (columns) there
BLOCKS = (("motion", 3), ("ground", 1), ("own", 5), ("mv", 2), ("walls", 16), ("floors", 8), ("opp_feat", 18), ("rk", 18),
          ("weapon_in_hand", 9), ("has", 9), ("ammo", 9), ("items", 54), ("goal", 7), ("extra", 111), ("fight", 37), ("mem", 19),
          ("routes", 7), ("ffa", 24), ("pad_ear", 11), ("more", 56), ("dense", 0), ("v9", 16), ("intent", 51), ("drops", 8),
          ("v14", 10), ("v15", 68), ("v02", 143), ("b2", 64), ("b3", 7), ("es", 6), ("raim", 20), ("pref", 39), ("emerge", 8),
          ("drift", 4), ("sm", 112), ("ord", 10), ("yt", 4), ("sp", 59), ("ins", 48), ("dodge", 7), ("fgo", 20), ("ahi", 13),
          ("b24h", 54), ("b25m", 28), ("b25b", 16), ("b30c", 9))
FULL = sum(w for _, w in BLOCKS)
LIST = _IL.load("30c")
INPUT_NAMES = [tuple(x) for x in LIST["names"]]
N_BRAIN, N_HANDS = int(LIST["n_brain"]), int(LIST["n_hands"])
OBS_DIM = len(INPUT_NAMES)
_src = np.asarray(LIST["src"], np.int64)
assert FULL == len(_IL.full_rows()), "the blocks' widths ({}) are not the full list's columns ({})".format(FULL, len(_IL.full_rows()))
assert len(set(_src.tolist())) == len(_src) and (_src >= 0).all() and (_src < FULL).all()
KEEP = {}                                                    # block -> its kept columns (indices within the block), ascending
_off = 0
for _nm, _w in BLOCKS:
    KEEP[_nm] = np.asarray(sorted(int(x) - _off for x in _src if _off <= x < _off + _w), np.int64)
    _off += _w
BUILT = tuple(nm for nm, _ in BLOCKS if len(KEEP[nm]))        # the blocks observe() computes
FULL_KEEP = {nm: len(KEEP[nm]) == w for nm, w in BLOCKS}      # ... whole (no column cut)
# (carry, part 1) the blocks whose function makes only the columns list 30c holds (its other columns are not computed)
NARROW = ("walls", "items", "extra", "more", "intent", "v15", "v02", "b2", "es", "sm")
assert not any(FULL_KEEP[nm] for nm in NARROW) and all(FULL_KEEP[nm] or nm in NARROW for nm in BUILT)
PERM = np.argsort(np.argsort(_src))                           # list position j's column is the PERM[j]-th of the kept columns in block order
_kept_sorted = np.sort(_src)
assert (_kept_sorted[PERM] == _src).all()


def assemble(parts):
    """parts: [(block name, its array [n, width]) ...] in BUILT's order -> the inputs [n, 907] in list 30c's order"""
    cols = []
    for (nm, a), want in zip(parts, BUILT):
        assert nm == want, (nm, want)
        a = np.asarray(a)
        assert a.shape[1] == len(KEEP[nm]), (nm, a.shape, len(KEEP[nm]))
        cols.append(a)
    return np.concatenate(cols, 1)[:, PERM]
