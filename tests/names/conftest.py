"""pytest's shared parts for the names' suite: the one game of the process (tests/names/game.py), built once per test file."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.dont_write_bytecode = True


@pytest.fixture(scope="module")
def env(request):
    """the test file's game: its map from the module's MAP (default aerowalk), one two-seat match"""
    from tests.names import game as T
    return T.build(getattr(request.module, "MAP", "aerowalk"), getattr(request.module, "MATCHES", 1),
                   getattr(request.module, "SEED", 1))
