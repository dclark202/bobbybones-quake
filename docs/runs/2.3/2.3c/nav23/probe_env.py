"""2.3c nav23: build one env of a map under the 2.2e measurement's settings (docs/runs/2.3/2.3c/measure/out/settings.json) from a
given tree, for probing the route fields. Import and call make(tree, map, extra_sets)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SETS = os.path.join(ROOT, "docs", "runs", "2.3", "2.3c", "measure", "out", "settings.json")


def make(tree, mp, extra=None, n_matches=1, seed=5, module="duel_env_ffa"):
    ev = json.load(open(SETS))["sets"]
    ev = dict(ev)
    ev.update(extra or {})
    for k in ("EASY_LOG", "STUCK_LOG"):
        ev.setdefault(k, "1")
    os.environ.update({k: str(v) for k, v in ev.items()})
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, os.path.join(tree, "sim"))
    import importlib
    E = importlib.import_module(module)
    data = os.path.join(ROOT, "data")
    nav = os.path.join(data, "maps", "nav_{}_sim.json".format(mp))
    env = E.DuelEnv(os.path.join(data, "maps", mp + ".bsp"), n_matches=n_matches, seed=seed, loadout="all", nav=nav)
    return E, env
