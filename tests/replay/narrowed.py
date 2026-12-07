"""The attributes of the game's state a change narrows on purpose (a buffer or a table that held columns nothing reads any more),
each with the function that takes the game before the change to what the game after it must hold.

A replay compares every attribute of the game's state with the reference recording's hash; a narrowed attribute's hash differs from
it by construction. Its proof is a second replay of the game before the change, alongside: that game's attribute, put through the
function here, must hash like the new game's on every frame (play.py --watch, with --project on the game before; compare_watch.py).

    NARROWED[name] = (what was cut, old value -> the new game's value)"""
import numpy as np


def _rows(v, cols):
    return None if v is None else np.asarray(v)[cols]


def _evd(d):
    """evd_hist: the reaction-delay history of each event input; "es" (the enemy's believed stack) keeps only its column 4,
    the pickups' clock (the five other columns are not inputs any more)"""
    out = dict(d)
    if "es" in out:
        out["es"] = [np.asarray(h)[:, 4:5] for h in out["es"]]
    return out


NARROWED = {
    "up_dirs": ("the rays above him: 5 -> 2 (straight up, up and ahead; up-left, up-behind, up-right are out of his view)",
                lambda v: _rows(v, [0, 1])),
    "long_dirs": ("the long level rays: 8 -> 3 (0, 45, 315 deg; the five others are out of his view)", lambda v: _rows(v, [0, 1, 7])),
    "_ud_ang": ("the rays above him's angles, cached: as up_dirs",
                lambda v: None if v is None else (_rows(v[0], [0, 1]), _rows(v[1], [0, 1]), _rows(v[2], [0, 1]))),
    "_ld_ang": ("the long rays' angles, cached: as long_dirs", lambda v: None if v is None else (_rows(v[0], [0, 1, 7]), _rows(v[1], [0, 1, 7]))),
    "evd_hist": ("the enemy's believed stack's delay history: 6 columns -> 1 (the pickups' clock)", _evd),
}
