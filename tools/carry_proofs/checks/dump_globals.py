"""Dump the game module's upper-case globals (simple values) to a pickle, for comparing the game the first repository's checks played
with this repository's game under a settings file (one game module a process).

    python -m tools.carry_proofs.checks.dump_globals ref <ref_src> <check set json> <out.pkl>     the first repository's sim/duel_env_ffa under the
                                                                                                check's environment (the json's "set" block)
    python -m tools.carry_proofs.checks.dump_globals here <settings.toml> <out.pkl>               this repository's game under that settings file
"""
import json
import os
import pickle
import sys

import numpy as np


def simple(v):
    if isinstance(v, (bool, int, float, str, type(None), np.integer, np.floating, np.bool_)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype != object and v.size < 10_000_000
    if isinstance(v, (tuple, list)):
        return all(simple(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, (str, int)) and simple(x) for k, x in v.items())
    return False


def dump(mod, out):
    d = {k: v for k, v in vars(mod).items() if k[:1].isupper() and k.upper() == k and simple(v)}
    with open(out, "wb") as fh:
        pickle.dump(d, fh)
    print(len(d), "globals ->", out)


def main():
    if sys.argv[1] == "ref":
        ref, setj, out = sys.argv[2:5]
        with open(setj) as fh:
            env = json.load(fh)
        os.environ.update({k: str(v) for k, v in env.items()})
        sys.path.insert(0, os.path.join(ref, "sim"))
        os.chdir(ref)
        import importlib
        E = importlib.import_module("duel_env_ffa")
        dump(E, out)
    else:
        toml, out = sys.argv[2:4]
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        sys.path.insert(0, root)
        import settings
        settings.use(toml)
        sys.path.insert(0, os.path.join(root, "game"))
        import duel_env_ffa as E
        dump(E, out)


if __name__ == "__main__":
    main()
