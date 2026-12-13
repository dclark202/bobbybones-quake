"""(3.0g G1a, G1b) Every piece of the game object's state by its path: the walk the match's layout (game/match_layout.py) is made from and
checked against, and what the copy of a match (game/match_copy.py) and the match's view (the per-match compare of tests/g30) read.

A path names one value inside the game: "name" an attribute of the game; "name.key" a key of a dict whose keys are strings, or an
attribute of an object the game holds; "name[]" every element of a list (a list of frames: the delay lines, the histories); "name[k]"
the k-th member of a tuple (a record of fixed members). Everything else is a leaf: an array, a number, a string, None, a dict whose keys
are not strings (kept by frame, by seat, by object), a set, an object the walk does not enter (the engine, the map's fields).

walk(env) -> {path: signature}: a signature is ("A", shape, dtype) for an array, ("L", length) for a list (its elements walked as
"path[]"), ("K", the keys' types, length) for a dict with other keys, ("S", type name) for anything else."""
import numpy as np

# objects the walk does not enter: the engine, the map's fields and tables, the networks' weights, caches of a pure function of the map
NOT_ENTERED = ("World", "Vis", "NavField", "RouteField", "MoveEnv", "Zones", "Ways", "_LinkTable", "module", "type", "function",
               "method", "builtin_function_or_method", "CDLL", "Generator")
MAX_DEPTH = 4


def _sig(x):
    if isinstance(x, np.ndarray):
        return ("A", tuple(x.shape), str(x.dtype))
    if isinstance(x, list):
        return ("L", len(x))
    if isinstance(x, dict):
        return ("K", tuple(sorted({type(k).__name__ for k in x})), len(x))
    return ("S", type(x).__name__)


def _enter(x):
    return (hasattr(x, "__dict__") and not isinstance(x, (np.ndarray, type)) and not callable(x)
            and type(x).__name__ not in NOT_ENTERED and type(x).__module__ not in ("ctypes",))


def walk(env, out=None):
    """{path: signature} of every value of the game (see the module's note); the game itself is entered once (back-references to it
    from objects it holds are leaves)"""
    out = {} if out is None else out
    seen = {id(env)}

    def go(x, path, depth):
        if isinstance(x, dict) and all(isinstance(k, str) for k in x) and depth < MAX_DEPTH:
            out[path] = ("D",)
            for k, v in x.items():
                go(v, path + "." + k, depth + 1)
        elif isinstance(x, list):
            out[path] = _sig(x)
            for v in x:
                go(v, path + "[]", depth + 1)
        elif isinstance(x, tuple):
            out[path] = ("T", len(x))
            for k, v in enumerate(x):
                go(v, "{}[{}]".format(path, k), depth + 1)
        elif _enter(x) and depth < MAX_DEPTH and id(x) not in seen:
            seen.add(id(x))
            out[path] = ("O", type(x).__name__)
            for k, v in vars(x).items():
                go(v, path + "." + k, depth + 1)
        else:
            out[path] = _sig(x) if not (hasattr(x, "__dict__") and id(x) in seen) else ("S", "ref:" + type(x).__name__)

    for k, v in vars(env).items():
        go(v, k, 0)
    return out


def get_all(env, path):
    """[(container, key)] of every place a path names in the game now (a list's path: one place an element); [] where it is not there"""
    import re
    parts = re.findall(r"\.?([^.\[\]]+)|(\[\])|\[(\d+)\]", path)
    places = [(None, None, env)]                              # (container, key, value)
    for name, every, idx in parts:
        nxt = []
        for _, _, v in places:
            if every:
                if isinstance(v, list):
                    nxt += [(v, k, e) for k, e in enumerate(v)]
            elif idx != "":
                if isinstance(v, tuple) and int(idx) < len(v):
                    nxt.append((v, int(idx), v[int(idx)]))
            elif isinstance(v, dict):
                if name in v:
                    nxt.append((v, name, v[name]))
            elif v is not None and hasattr(v, "__dict__") and name in vars(v):
                nxt.append((v, name, vars(v)[name]))
        places = nxt
    return [(c, k) for c, k, _ in places]
