"""(ex_3.0_2) The per-player names whose value is a row of the nine weapons (game/game_seats.py WEAPON_TABLES: DMG_W, UNOWNED_IN_PAY),
written in the settings file and in a save's [player] block as text, read here into the row. Imports nothing of the game (numpy only), so
a tool that does not load the game's settings (server/check_settings.py) reads them the same way; game/game_seats.py checks WEAPON_ORDER
against the game's WEAPONS."""
import numpy as np

WEAPON_ORDER = ("rl", "rg", "lg", "mg", "sg", "gl", "pg", "hmg", "g")   # (the game's WEAPONS, game/game_base1_const.py)


def weapon_weights(text):
    """(DMG_W) "rl 1.25, rg 1.75, lg 0, ..." -> [9] float64 in the game's weapon order; every weapon named once, each weight a number of
    0 or more"""
    out = np.full(len(WEAPON_ORDER), np.nan)
    for part in str(text).split(","):
        bits = part.split()
        if len(bits) != 2 or bits[0] not in WEAPON_ORDER:
            raise ValueError("DMG_W: {!r} is not '<weapon> <weight>' with a weapon of {}".format(part.strip(), WEAPON_ORDER))
        j = WEAPON_ORDER.index(bits[0])
        if not np.isnan(out[j]):
            raise ValueError("DMG_W: {} named twice".format(bits[0]))
        out[j] = float(bits[1])
    if np.isnan(out).any() or not np.isfinite(out).all() or (out < 0).any():
        raise ValueError("DMG_W: every weapon of {} once, each weight a number of 0 or more: {!r}".format(WEAPON_ORDER, text))
    return out


def weapon_set(text):
    """(UNOWNED_IN_PAY) "lg" or "lg, pg" ("" none) -> [9] bool in the game's weapon order"""
    out = np.zeros(len(WEAPON_ORDER), bool)
    for part in str(text).split(","):
        w = part.strip()
        if not w:
            continue
        if w not in WEAPON_ORDER:
            raise ValueError("UNOWNED_IN_PAY: {!r} is not a weapon of {}".format(w, WEAPON_ORDER))
        out[WEAPON_ORDER.index(w)] = True
    return out


READERS = {"DMG_W": weapon_weights, "UNOWNED_IN_PAY": weapon_set}


def same_value(name, a, b):
    """True when two values of a per-player name are the same: a weapon table's text and its row read alike"""
    if name in READERS:
        ra = READERS[name](a) if isinstance(a, str) else np.asarray(a)
        rb = READERS[name](b) if isinstance(b, str) else np.asarray(b)
        return ra.shape == rb.shape and bool(np.all(ra == rb))
    return a == b
