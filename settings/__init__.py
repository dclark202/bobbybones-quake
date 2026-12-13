"""The one settings file of the game, `settings/game.toml`, and its loader (CLAUDE.md rule 6: one settings file is the game).

    import settings
    S = settings.game()          # the values, read once per process; S.NAME is a value, a missing NAME is an error

The file is grouped by part (physics, weapons, items, senses, eyes, hand, keys, rounds, pay, ...); every value sits under its part
with a one-line description and its unit as the comment beside it. The loader flattens the parts: a name is unique across the file.
There are no defaults in code: a name the game reads and the file lacks is an error at load, and a name in the file the game does not
read is an error at load (`check`: the names the game's code reads as S.NAME, found in its source).

Another file can be given before the game is imported: `settings.use(path)`. The per-player block (`[player]`: eyes, hand, keys) is a
part a saved network carries whole (CLAUDE.md rule 10): `settings.use(path, player=<that block as a dict>)` lays it over the file's."""
import os
import re
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT = os.path.join(HERE, "game.toml")
GAME_DIR = os.path.join(ROOT, "game")

# Where the game's data files are on this machine (not a value of the game, so not in the settings file): `data/game/` at the
# repository's root, or the folder named by QLBOT2_DATA. Inside it `repo/` holds the files at the paths the first repository kept
# them at (its `sim/`, `data/` and `docs/` folders). The physics engine's library: `data/game/qsim5.dll` (Windows;
# since 2026-12-12, with the calls that save and load one player's state; the library before them, `qsim.dll`, is kept beside it) or
# `data/game/libqsim.so` (elsewhere: the play-test server's image, server/Dockerfile), or the file named by QLBOT2_QSIM.
# A path in the settings file is written "a/b/c" in that layout and found with repo().
DATA = os.environ.get("QLBOT2_DATA") or os.path.join(ROOT, "data", "game")
REPO = os.path.join(DATA, "repo")
SIM = os.path.join(REPO, "sim")
QSIM_DLL = os.environ.get("QLBOT2_QSIM") or os.path.join(DATA, "qsim5.dll" if os.name == "nt" else "libqsim.so")


def repo(rel):
    """a path written in the settings file ("a/b/c", in the first repository's layout) -> that file in the data folder"""
    return os.path.join(REPO, *rel.split("/"))


def data(rel):
    """a path written in the settings file under the data folder itself"""
    return os.path.join(DATA, *rel.split("/"))

_path = [DEFAULT]
_player = [None]
_loaded = [None]


class Settings:
    """the values by name (read only); .parts: {part: [names]}"""

    def __init__(self, values, parts, path):
        object.__setattr__(self, "_v", dict(values))
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "path", path)

    def __getattr__(self, name):
        v = object.__getattribute__(self, "_v")
        if name not in v:
            raise AttributeError("settings: {} is not in {}".format(name, object.__getattribute__(self, "path")))
        return v[name]

    def __setattr__(self, name, value):
        raise AttributeError("settings are read only (a value is changed in the settings file)")

    def __contains__(self, name):
        return name in object.__getattribute__(self, "_v")

    def items(self):
        return object.__getattribute__(self, "_v").items()


def use(path, player=None):
    """the file to load (before the game is imported); player: a [player] block laid over the file's (a saved network's own)"""
    if _loaded[0] is not None and (os.path.abspath(path) != _loaded[0].path or player is not None):
        raise RuntimeError("settings: {} is already loaded in this process".format(_loaded[0].path))
    _path[0] = os.path.abspath(path)
    _player[0] = player


def _flatten(doc, path):
    values, parts = {}, {}

    def walk(d, part):
        for k, v in d.items():
            if isinstance(v, dict) and not k.isupper():
                walk(v, part + "." + k if part else k)
                continue
            if k in values:
                raise ValueError("settings: {} is named twice in {}".format(k, path))
            values[k] = v
            parts.setdefault(part, []).append(k)
    walk(doc, "")
    return values, parts


INTERPRETER = os.path.join(HERE, "interpreter.toml")


def interpreter_versions():
    """{python, numpy, scipy}: this process's versions"""
    import sys
    import numpy
    import scipy
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__}


def interpreter_differences():
    """the pinned versions (settings/interpreter.toml) this process does not have: ["numpy 2.2.6 here, 2.0.2 pinned", ...]"""
    with open(INTERPRETER, "rb") as fh:
        want = tomllib.load(fh)
    have = interpreter_versions()
    return ["{} {} here, {} pinned".format(k, have[k], want[k]) for k in have if have[k] != want[k]]


def check_interpreter():
    """refuse to go on under another Python, numpy or scipy than the pinned ones"""
    bad = interpreter_differences()
    if bad:
        raise RuntimeError("settings: the game is pinned to the interpreter in {} and this one differs: {}".format(INTERPRETER, "; ".join(bad)))


def _before_31():
    """{name: value} of the per-player names added after 3.0d at the value each had in 3.0d's game (game/settings_30c.py after_30d:
    BEFORE_31 and BEFORE_30E, read from its file: nothing of the game is imported here)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_settings_30c_names", os.path.join(GAME_DIR, "settings_30c.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.added_after_30d())                   # (3.0f S1: with BEFORE_30F, SIDE_TABLES)


def read(path=DEFAULT, player=None):
    """the file's values, checked against the names the game reads (and the interpreter against the pinned one). player: a save's
    [player] block laid over the file's; it must name what the file's names, except a name added after 3.0d that a save made before
    it lacks (game/settings_30c.py BEFORE_31): that name takes the value it had in 3.0d's game"""
    check_interpreter()
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    if player is not None:
        if "player" not in doc:
            raise ValueError("settings: {} has no [player] block to lay a save's over".format(path))
        pv, pparts = _flatten({"player": doc["player"]}, path)
        sv, _ = _flatten({"player": player}, "the save's player block")
        later = _before_31()
        lacking = {k for k in set(pv) - set(sv) if k in later}
        if lacking:                                          # (a save made before a name was added plays the value it had then)
            player = {part: (dict(names) if isinstance(names, dict) else names) for part, names in player.items()}
            for part, names in pparts.items():
                for k in names:
                    if k in lacking:
                        player.setdefault(part.split(".", 2)[1], {})[k] = later[k]
            sv, _ = _flatten({"player": player}, "the save's player block")
        if set(pv) != set(sv):
            raise ValueError("settings: the save's player block names {} where the file's names {}".format(
                sorted(set(sv) ^ set(pv)), "the others"))
        doc = dict(doc, player=player)
    values, parts = _flatten(doc, path)
    check(values, path)
    return Settings(values, parts, os.path.abspath(path))


def game():
    """the settings of this process (loaded once)"""
    if _loaded[0] is None:
        _loaded[0] = read(_path[0], _player[0])
    return _loaded[0]


_NAME = re.compile(r"\bS\.([A-Z][A-Z0-9_]*)\b")


def read_names(folder=GAME_DIR):
    """{name: [file:line, ...]} of every S.NAME in the game's source"""
    out = {}
    for d, _, fs in os.walk(folder):
        for f in sorted(fs):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                for i, ln in enumerate(open(p, encoding="utf-8"), 1):
                    for m in _NAME.finditer(ln):
                        out.setdefault(m.group(1), []).append("{}:{}".format(os.path.relpath(p, ROOT), i))
    return out


def check(values, path=DEFAULT):
    """a name the game reads must be in the file, and a name in the file must be one the game reads"""
    used = read_names()
    missing = sorted(set(used) - set(values))
    unknown = sorted(set(values) - set(used))
    if missing or unknown:
        raise ValueError("settings {}: {}{}".format(
            path, "missing (the game reads them): {} ".format(", ".join("{} ({})".format(k, used[k][0]) for k in missing)) if missing else "",
            "unknown (the game does not read them): {}".format(", ".join(unknown)) if unknown else ""))
