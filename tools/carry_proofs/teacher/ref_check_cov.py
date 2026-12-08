"""Proof 5a, the coverage half: the first repository's own check (tools/duel_eval.py play(), 3.0c's code at 47f2017) played with 3.0c's
end against the control, as the end check played them (the check's settings: the "set" block of a check's json; the delays 100 / 175 ms;
whole games), with the lines of the player's modules executed recorded. Run in a process of its own (the reference's module names clash
with the game's).

    python teacher/proof/ref_check_cov.py --ref <ref_src> --check <chk_145_prev_<map>.json> --end <policy_end_30c.pt> --control <control_22e.pt>
        --map bloodrun --games 2 --minutes 1 --seed 100 [--swap] --out <coverage.json>

Writes {file: [executed lines]} for every .py of the reference's sim/ and tools/duel_eval.py."""
import argparse
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def common():
    """tests/replay/common.py of this repository, loaded by its path (no package import: the reference's module names stay first)"""
    import importlib.util
    sp = importlib.util.spec_from_file_location("replay_common", os.path.join(REPO, "tests", "replay", "common.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--check", required=True, help="a check's json: its 'set' block is the game's settings")
    ap.add_argument("--end", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = common()
    pin, Coverage = C.pin, C.Coverage
    pin()
    ref = os.path.abspath(a.ref)
    sets = dict(json.load(open(a.check, encoding="utf-8"))["set"])
    sets["LEGS_NET"] = os.path.join(ref, "data", "sim_runs", "legs_30a.npz")     # (the same file, copied into the reference tree)
    os.environ["QLBOT_ROOT"] = ref
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    files = glob.glob(os.path.join(ref, "sim", "*.py")) + [os.path.join(ref, "tools", "duel_eval.py")]
    cov = Coverage(files)
    cov.start()
    sys.path.insert(0, os.path.join(ref, "tools"))
    import numpy as np
    import duel_eval as DE
    import test_suite as T
    pol = T.Policy(a.end, seed=1)
    opp = T.Policy(a.control, seed=2)
    idx, oidx = DE.input_idx(pol), DE.input_idx(opp)
    delays = (pol.react_ms, pol.acquire_ms, opp.react_ms, opp.acquire_ms)
    rounds = (DE.round_of(600.0, pol, a.map), DE.round_of(600.0, opp, a.map), False)
    job = ("duel_env_ffa", sets, a.map, a.games, a.minutes, a.seed, pol, idx, "policy", opp, oidx, rounds, a.swap, delays)
    t0 = time.perf_counter()
    res = DE.play(job)
    cov.stop()
    json.dump(cov.result(), open(a.out, "w"))
    print("played {} games of {} min on {} (swap {}): score {}; {:.0f} s".format(
        a.games, a.minutes, a.map, a.swap, np.asarray(res["score"]).tolist(), time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
