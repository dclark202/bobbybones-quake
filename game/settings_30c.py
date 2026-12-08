"""(3.0d, W-059 stage 2b; CLAUDE.md rule 10) The per-player names 3.0d added to the settings file's per-player block, at the value each
had in 3.0c's game: what a save made before 3.0d plays (its saved block lacks the name), what the replay proof plays every seat at
(tests/d30/replay_30c.py), what game/game_seats.py's set_seat_block lays over a seat whose block lacks the name. Imports nothing of the
game, so a tool may read it before the game's settings are loaded."""

BEFORE_30D = dict(
    ENEMY_WAY=False,          # "the enemy" led to the item or holding place nearest the believed place; sight ended the hunt
)


def block_30c(file_block):
    """the settings file's [player] block (nested by part, as tomllib reads it) with every 3.0d name at its 3.0c value"""
    out = {}
    for part, names in file_block.items():
        out[part] = {k: (BEFORE_30D[k] if k in BEFORE_30D else v) for k, v in names.items()}
    return out
