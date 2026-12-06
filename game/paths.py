"""Where the game's data files are. They are not in git (maps, tables, the pros' recorded moments): they sit under one folder,
`data/game/` at the repository's root, or the folder named by QLBOT2_DATA. Inside it `repo/` holds them at the paths the first
repository kept them at (its `sim/` and `data/` folders), so the copied code opens the same files by the same relative paths.
The physics engine's library is `data/game/qsim.dll`, or the file named by QLBOT2_QSIM."""
import os

DATA = os.environ.get("QLBOT2_DATA") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "game")
REPO = os.path.join(DATA, "repo")
SIM = os.path.join(REPO, "sim")
QSIM_DLL = os.environ.get("QLBOT2_QSIM") or os.path.join(DATA, "qsim.dll")
