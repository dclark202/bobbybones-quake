"""(3.0d, W-059 stage 2b; CLAUDE.md rule 10) The per-player names 3.0d added to the settings file's per-player block, at the value each
had in 3.0c's game: what a save made before 3.0d plays (its saved block lacks the name), what the replay proof plays every seat at
(tests/d30/replay_30c.py), what game/game_seats.py's set_seat_block lays over a seat whose block lacks the name. Imports nothing of the
game, so a tool may read it before the game's settings are loaded."""

BEFORE_30D = dict(
    ENEMY_WAY=False,          # "the enemy" led to the item or holding place nearest the believed place; sight ended the hunt
    HEAR_TREND=False,         # "coming or going" always 0 ("trend known" 0)
    NOISE_DELAYED=False,      # "made a noise near a believed enemy" against the enemy's place at the end of the frame before
    ENEMY_ITEM_SEEN=False,    # "enemy has the mega / red armor" when heard only
    AIM_DICE_MEMORY_MS=0.0,   # fresh dice every frame
    HOLD_TARGETS=True,        # the pros' eight holding places among his targets
)

# (3.1, W-105) the per-player names added after 3.0d, at the value each had in 3.0d's game (the same as in 3.0c's): what a save made
# before the name plays (3.0d's end, the meld's teacher: its block lacks it), in game/game_seats.py set_seat_block and in the settings
# loader when a save's block is laid over the file (settings/__init__.py read); also 3.0c's value (block_30c)
BEFORE_31 = dict(
    SENSE_POINT=False,        # his senses traced a 2-unit box (the engine's qsim_rays*), not a thin line
)

# (3.0e) the per-player names 3.0e added, at the value each had in 3.0d's game: what a save made before 3.0e plays (3.0d's end, the
# control; the league's older files), read by the same three as BEFORE_31
BEFORE_30E = dict(
    LG_PG_IN_GAME=True,       # the lightning gun, the plasma gun, their pads and their ammo boxes exist for him
    WEAPON_KEY_MASK=False,    # a weapon key for a weapon he does not own, or owns with no ammo, could be drawn (a press thrown away)
    ROCKET_INPUTS_OWNED=False,    # the rocket aim, the splash places and the rocket's lead only with the rocket launcher in his hand
    ABSENT_TARGET_MASK=False,     # (change 19) a target that leads nowhere for him for the whole round could be drawn (and led nowhere)
)


def after_30d():
    """{name: value} of every per-player name added after 3.0d, at the value it had in 3.0d's game (BEFORE_31 and BEFORE_30E)"""
    return dict(BEFORE_31, **BEFORE_30E)


# (W-073) the per-player names the game no longer has, read by nothing when they were deleted (3.0d): a save made before holds them in
# its block; they are dropped by this list, by name (game/game_seats.py set_seat_block), and any other unknown name is refused
RETIRED = ("SURPRISE_MS", "AIM2_SMOOTH_K", "VEL_MIN")


def block_30c(file_block):
    """the settings file's [player] block (nested by part, as tomllib reads it) with every 3.0d name at its 3.0c value, and every name
    added after 3.0d at its 3.0d value (3.0c's too)"""
    before = dict(BEFORE_30D, **after_30d())
    out = {}
    for part, names in file_block.items():
        out[part] = {k: (before[k] if k in before else v) for k, v in names.items()}
    return out
