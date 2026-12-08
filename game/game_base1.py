"""Duel simulator shared names, part 1 (re-exports game_base1_const, game_base1_aim, game_base1_weap)."""
from game_base1_weap import *  # noqa: F401,F403

__all__ = [_k for _k in dir() if not _k.startswith("__")]
