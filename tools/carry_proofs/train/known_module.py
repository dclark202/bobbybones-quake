"""The plain values of the simulator module 3.0c's trainer loads (duel_env_ffa30c over duel_env_ffa), imported under the trainer's own
environment as probe.py recorded it (known.json's "env"): the fold's knowns for getattr(E_, "X", ...) and E_.X.

    python known_module.py <known.json> <tree> <out.json>"""
import json
import os
import sys

import numpy as np


def main():
    kj, tree, out = sys.argv[1:4]
    K = json.load(open(kj))
    os.environ.clear()
    os.environ.update(K["env"])
    sys.path.insert(0, os.path.join(tree, "sim"))
    import importlib
    E = importlib.import_module(K["module_name"])
    B = importlib.import_module("duel_env_ffa")
    plain = (bool, int, float, str, type(None))
    mod = {}
    for M in (B, E):
        for k in dir(M):
            if k.startswith("__"):
                continue
            v = getattr(M, k)
            if isinstance(v, plain) or (isinstance(v, (tuple, list)) and all(isinstance(x, plain) for x in v)):
                mod[k] = list(v) if isinstance(v, tuple) else v
            elif isinstance(v, np.ndarray) and v.size < 64 and v.dtype.kind in "biuf":
                mod[k] = ["ndarray", v.tolist(), str(v.dtype)]
    mod["__names__"] = sorted(set(dir(B)) | set(dir(E)))
    json.dump(mod, open(out, "w"), indent=0)
    print(len(mod), "names")


if __name__ == "__main__":
    main()
