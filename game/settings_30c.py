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
    WEAPON_KEY_MASK=False,    # a weapon key for a weapon he does not own, or owns with no ammo, could be drawn (a press thrown away)
    ABSENT_TARGET_MASK=False,     # (change 19) a target that leads nowhere for him for the whole round could be drawn (and led nowhere)
)


# (3.0f S1) the per-player names 3.0f added, at the value each had in 3.0e's and 3.0d's game: what a save made before 3.0f plays
BEFORE_30F = dict(
    SIDE_TABLES=False,        # no side tables: his weapon rows for owned weapons only, the rocket's floor point with the launcher in hand,
                              # no enemy rows, no situation block, no fair records (game/situation.py _side_tables)
    AIM_LABEL=False,          # (3.0f S2; named COUNTERFACTUALS until 3.0g-nc) neither the aim label nor the fight's close is worked out for his seats (game/cf_common.py: nothing computed or kept)
)


# (3.0d-rr) the per-player name 3.0d-rr added, at the value it had in every game before: what a save made before 3.0d-rr plays (3.0d's end,
# the control and the league's opponent among them: the lightning gun is theirs as for anyone)
BEFORE_30DRR = dict(
    NO_LG=False,              # the lightning gun could be his, as any weapon (game/game_seats.py SEAT_OWN NO_LG)
)


# (ex_3.0_2) the per-player names ex_3.0_2 added, at the value each had in every game before: what a save made before ex_3.0_2 plays (3.0d's
# end, the control and the league's opponent among them: every weapon's damage paid alike, no weapon counted never his by the pay)
BEFORE_EX302 = dict(
    DMG_W="rl 1, rg 1, lg 1, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1",   # every weapon's damage paid DMG_REWARD a point (game/game_seats.py SEAT_OWN DMG_W)
    UNOWNED_IN_PAY="",        # no weapon counted never his by the pay (game/game_seats.py SEAT_OWN UNOWNED_IN_PAY)
)


# (ex_3.0_3) the per-player names ex_3.0_3 added (RAIL_FAR_PAY until then one value of the whole game), at the value every game before had:
# what a save made before ex_3.0_3 plays
BEFORE_EX303 = dict(
    RAIL_FAR_PAY=0.2,         # a far rail hit paid the shooter up to 0.2 and cost the one hit the same (game/game_seats.py SEAT_OWN RAIL_FAR_PAY)
    PREDICTS_ENEMY_RIGHT=False,   # the inputs that tell where the enemy will be were each a sum of their own, short of the truth (the same; DEVIATIONS.md 34, 35)
    SEES_ENEMY_RIGHT=False,   # the enemy's old place and speed kept after his death, the standing height for a crouched one (the same; DEVIATIONS.md 36)
)


def after_30d():
    """{name: value} of the per-player names added after 3.0d up to 3.0e, at the value each had in 3.0d's game (BEFORE_31 and BEFORE_30E):
    the names a save made by teacher/train/save30.py records beside 3.0c's (its PLAYER_NAMES; its before_30d() checks the two agree)"""
    return dict(BEFORE_31, **BEFORE_30E)


def added_after_30d():
    """{name: value} of every per-player name added after 3.0d, at the value it had in 3.0d's game (after_30d() and BEFORE_30F): what a
    save whose block lacks the name plays (game/game_seats.py set_seat_block, settings/__init__.py read, block_30c). (3.0f S1) SIDE_TABLES
    is not yet among the names teacher/train/save30.py knows (PLAYER_NAMES, BOOL_NAMES; S3's file): until it is, a save made before 3.0f
    plays it false, and save30.player_block refuses a block that names it (a save written with the settings file's whole block)"""
    return dict(after_30d(), **BEFORE_30F, **BEFORE_30DRR, **BEFORE_EX302, **BEFORE_EX303)


# (W-073) the per-player names the game no longer has, read by nothing when they were deleted (3.0d): a save made before holds them in
# its block; they are dropped by this list, by name (game/game_seats.py set_seat_block), and any other unknown name is refused.
# (3.0f S0) LG_PG_IN_GAME (3.0e's games without lightning and plasma) and ROCKET_INPUTS_OWNED (3.0e's rocket inputs for an owned
# launcher) deleted: a 3.0e save holds them; it is read with the names dropped and plays 3.0f's game (the lightning gun and the plasma
# gun always exist, the rocket inputs with the launcher in hand), not the game it trained in (BUILD.md ANSWERS 16: accepted)
RETIRED = ("SURPRISE_MS", "AIM2_SMOOTH_K", "VEL_MIN", "LG_PG_IN_GAME", "ROCKET_INPUTS_OWNED")


def block_30c(file_block):
    """the settings file's [player] block (nested by part, as tomllib reads it) with every 3.0d name at its 3.0c value, and every name
    added after 3.0d at its 3.0d value (3.0c's too)"""
    before = dict(BEFORE_30D, **added_after_30d())
    out = {}
    for part, names in file_block.items():
        out[part] = {k: (before[k] if k in before else v) for k, v in names.items()}
    return out
