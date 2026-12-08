"""(carry stage 4) the game's shared names, part game_base2 (re-exports game_base2_keys, game_base2_win, game_base2_pay)."""
from game_base2_pay import *  # noqa: F401,F403

__all__ = [_k for _k in dir() if not _k.startswith("__")]
