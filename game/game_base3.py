"""(carry stage 4) the game's shared names, part game_base3 (re-exports game_base3_aim6, game_base3_instr, game_base3_route)."""
from game_base3_route import *  # noqa: F401,F403

__all__ = [_k for _k in dir() if not _k.startswith("__")]
