"""3.0c: the mean and spread of the 9 new "b30c fingers" inputs, measured on the start's own play (docs/guides/ARCHITECTURE.md: "a new input
comes with its measured average and spread"), for tools/init_30c.py widen --stats. The widened start (its new columns at zero weight: it
plays as 2.2e's converted end) against itself through tools/duel_eval.py's play() (the columns by name), 3.0c's command with the ramp at
clock 0 (what plays at update 0: FIRE_HOLD 4, FINGER_IN 1, ...), whole games, every frame of every living seat. A spread under 0.1 is
taken as 0.1 (a column nearly constant in the sample must not be scaled up to the clip when it moves).

    QLBOT_ROOT=<checkout> OPENBLAS_NUM_THREADS=1 python docs/runs/3.0/3.0c/finger_stats.py <start_30c.pt> <out.json> [--maps bloodrun,hektik]
        [--minutes 3] [--games 8]
(also the hook duel_eval's play() loads by BRANCH_HOOK=finger_stats: it sums the columns into FS_OUT)"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
GROUP = "b30c fingers"
VAR_FLOOR = 0.01


class Hook:
    """duel_eval play()'s hook (BRANCH_HOOK): every frame, the full inputs of every living seat, the group's columns summed"""

    def __init__(self, E, env, mp, seed, ev, od):
        import csv
        R = list(csv.DictReader(open(os.path.join(ROOT, "docs", "INPUTS.csv"), encoding="utf-8")))
        self.ix = [int(r["index"]) for r in R if r["group"] == GROUP]
        self.names = [[r["group"], r["input"]] for r in R if r["group"] == GROUP]
        self.env = env
        self.S = np.zeros((3, len(self.ix)))

    def top(self, t, obs, h, h2):
        pass

    def act(self, t, obs, a):
        al_ = np.asarray(self.env.hp[:len(obs)]) > 0
        x_ = np.asarray(obs, np.float64)[al_][:, self.ix]
        self.S += np.stack([np.full(len(self.ix), float(len(x_))), x_.sum(0), (x_ ** 2).sum(0)])

    def after(self, t, r, info):
        pass

    def end(self):
        json.dump(dict(names=self.names, sums=self.S.tolist()), open(os.environ["FS_OUT"], "w"))


def play_one(pol_path, mp, minutes, games, out):
    sys.path.insert(0, HERE)
    import names_test_30c as NT
    ev = NT.cmd_env(clock=0.0)
    ev.update(BRANCH_HOOK="finger_stats", FS_OUT=out)
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import test_suite as T
    import duel_eval as DE
    pol, opp = T.Policy(pol_path, seed=1), T.Policy(pol_path, seed=2)
    idx = DE.input_idx(pol)
    delays = (pol.react_ms, pol.acquire_ms, opp.react_ms, opp.acquire_ms)
    job = ("duel_env_ffa", ev, mp, games, minutes, 100, pol, idx, "policy", opp, idx,
           (DE.round_of(0.0, pol, mp), DE.round_of(0.0, opp, mp), False), False, delays)
    DE.play(job)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "play":
        play_one(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("pol")
    ap.add_argument("out")
    ap.add_argument("--maps", default="bloodrun,hektik")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--games", type=int, default=8)
    a = ap.parse_args()
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
    procs = []
    import tempfile
    tmp_ = tempfile.mkdtemp(prefix="fstats30c_")             # (each map's sums: a scratch folder of their own, never beside the result)
    for mp in a.maps.split(","):
        f = os.path.join(tmp_, "{}.part.json".format(mp))
        procs.append((mp, f, subprocess.Popen([sys.executable, os.path.abspath(__file__), "play", a.pol, mp, str(a.minutes), str(a.games), f],
                                              env=env, creationflags=NOWIN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
    S, names = None, None
    for mp, f, p in procs:
        txt, _ = p.communicate()
        if p.returncode != 0 or not os.path.exists(f):
            print(txt[-3000:])
            raise SystemExit("finger_stats: {} failed".format(mp))
        d = json.load(open(f))
        S = np.asarray(d["sums"]) if S is None else S + np.asarray(d["sums"])
        names = d["names"]
    n = S[0]
    mean = S[1] / n
    var = np.maximum(S[2] / n - mean ** 2, 0.0)
    out = dict(names=names, mean=[float(x) for x in mean], var=[float(max(x, VAR_FLOOR)) for x in var], var_measured=[float(x) for x in var],
               about=dict(network=os.path.basename(a.pol), maps=a.maps, minutes=a.minutes, games=a.games, seat_frames=int(n[0]), var_floor=VAR_FLOOR))
    json.dump(out, open(a.out, "w"), indent=1)
    for nm, m_, v_ in zip(names, mean, var):
        print("{:50s} mean {:.4f} spread {:.4f}{}".format(nm[1], m_, np.sqrt(v_), " (floor 0.1)" if v_ < VAR_FLOOR else ""))
    print("wrote {} ({} seat-frames)".format(a.out, int(n[0])))


if __name__ == "__main__":
    main()
