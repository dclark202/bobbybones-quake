"""Where the game's data files are: the settings package says (settings/__init__.py: DATA, REPO, SIM, QSIM_DLL, repo(), data()).
The game reads no environment; the data folder's place on this machine is the settings loader's to find."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # (the repository's root: settings/)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from settings import DATA, REPO, SIM, QSIM_DLL, repo, data  # noqa: E402,F401
