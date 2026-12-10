"""(W-103, BACKLOG B-17; CLAUDE.md rule 8) A map's collision is the same however many maps the process loaded before it. Feeds the
decision: may this engine library be the game's (is every trace on a map the same in a process that loaded it first and in one that
loaded sixteen maps before it)?

    python -m tests.test_engine_reload [<engine library>]          (default: the settings loader's, data/game/qsim.dll)

The library before W-103 handed every Cvar_Get a new slot of a 16-slot table and gave all later calls the last slot: from the fifth or
sixth map loaded in one process cm_noCurves read 1 and every trace went through the map's curved surfaces. This test fails on that
library and passes on the fixed one (game/engine/sim_api.c Cvar_Get).

Two child processes (hidden, below-normal priority, the library named by QLBOT2_QSIM in their environment only):
- fresh: toxicity loaded once (World then add_solids, as the game builds it);
- long: toxicity loaded 6 times, then the nine other duel maps, then toxicity again (16 loads), traced after every load.
On each toxicity load: 5,000 segments drawn from a fixed stream (starts inside the playable map), traced as a point with mask SOLID and
with the player's mask, and as the player's box with the player's mask. Checked: the fresh traces stop on something (the set is not
empty of hits); each of the long process's seven toxicity loads gives results equal to the fresh process's, byte for byte."""
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tests.d30 import common as C  # noqa: E402

SEGMENTS = 5000
OTHERS = [m for m in C.MAPS if m != "toxicity"]
LONG = ["toxicity"] * 6 + OTHERS + ["toxicity"]


def child(loads):
    """load the maps in order; per toxicity load print (sha256 of the results, traces that stop short of their end)"""
    C.setup()
    import numpy as np
    import paths
    import qsim
    solid, player = 1, 1 | 0x10000 | 0x2000000              # MASK_SOLID, MASK_PLAYERSOLID (game/engine/q3/bg_public.h)
    mins = np.array([-15, -15, -24], np.float32)
    maxs = np.array([15, 15, 32], np.float32)
    out = []
    for name in loads:
        w = qsim.World(os.path.join(paths.REPO, "data", "maps", name + ".bsp"), n=2)
        w.add_solids()
        if name == "toxicity":
            rng = np.random.default_rng(103)
            lo, hi = w.bounds()
            p = rng.uniform(lo, hi, (8 * SEGMENTS, 3)).astype(np.float32)
            a = p[np.array([w.cluster(q) >= 0 for q in p])][:SEGMENTS]
            d = rng.normal(size=(len(a), 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            b = (a + d * rng.uniform(16.0, 3000.0, (len(a), 1))).astype(np.float32)
            f1, f2 = w.lines(a, b, mask=solid), w.lines(a, b, mask=player)
            box = np.zeros((len(a), 9), np.float32)
            for i in range(len(a)):
                w.fast["qsim_trace_m"](a[i].ctypes.data, b[i].ctypes.data, mins.ctypes.data, maxs.ctypes.data, player, box[i].ctypes.data)
            h = hashlib.sha256(a.tobytes() + b.tobytes() + f1.tobytes() + f2.tobytes() + box.tobytes()).hexdigest()
            out.append(dict(sha=h, n=len(a), short=int((f1 < 1).sum() + (f2 < 1).sum() + (box[:, 0] < 1).sum())))
        del w
    print(json.dumps(out), flush=True)


def run(lib, loads):
    env = dict(os.environ, QLBOT2_QSIM=os.path.abspath(lib), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.run([sys.executable, "-m", "tests.test_engine_reload", "--child", ",".join(loads)], cwd=C.ROOT, env=env,
                       capture_output=True, text=True, creationflags=C.child_flags())
    if p.returncode != 0:
        raise RuntimeError("child failed:\n" + p.stderr[-3000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return child(sys.argv[2].split(","))
    C.setup()
    import settings
    lib = sys.argv[1] if len(sys.argv) > 1 else settings.QSIM_DLL
    print("engine library: {}".format(os.path.abspath(lib)), flush=True)
    fresh = run(lib, ["toxicity"])[0]
    C.check(fresh["n"] == SEGMENTS and fresh["short"] > 0,
            "fresh process: {} segments on toxicity, {} of their {} traces stop short of the end".format(fresh["n"], fresh["short"], 3 * fresh["n"]))
    long_ = run(lib, LONG)
    where = [k + 1 for k, m in enumerate(LONG) if m == "toxicity"]
    for k, r in zip(where, long_):
        C.check(r["sha"] == fresh["sha"], "load {:2d} of {} in one process (toxicity): its traces {} a fresh process's ({} stop short, "
                "fresh {})".format(k, len(LONG), "equal to" if r["sha"] == fresh["sha"] else "DIFFERENT from", r["short"], fresh["short"]))
    C.finish()


if __name__ == "__main__":
    main()
