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


# (W-073) the per-player names the game no longer has, read by nothing when they were deleted (3.0d): a save made before holds them in
# its block; they are dropped by this list, by name (game/game_seats.py set_seat_block), and any other unknown name is refused
RETIRED = ("SURPRISE_MS", "AIM2_SMOOTH_K", "VEL_MIN")


def block_30c(file_block):
    """the settings file's [player] block (nested by part, as tomllib reads it) with every 3.0d name at its 3.0c value"""
    out = {}
    for part, names in file_block.items():
        out[part] = {k: (BEFORE_30D[k] if k in BEFORE_30D else v) for k, v in names.items()}
    return out
