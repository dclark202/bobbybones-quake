"""2.3c nav23: the M2 stuck measurement (docs/runs/2.3/2.3c/measure/run_m23c.py's games: 2.2e's end against itself, its settings as
measure/out/settings.json holds them, checked there against 2.2e's train.cmd) played from a given tree (a git archive copy), on some maps,
with extra settings (NAV23=1 or none). The hook is nav23_hook (m23c_hook + samples of the stuck seats). Hidden processes; at most
procs x par at once.
    C:\\Users\\<you>\\anaconda3\\python.exe docs/runs/2.3/2.3c/nav23/run_nav23.py --tree <copy> --out <folder> --maps sinister,cure
        [--games 20] [--procs 5] [--par 2] [--set NAV23=1] [--seed 2300]"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
MEAS = os.path.join(ROOT, "docs", "runs", "2.3", "2.3c", "measure")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2300)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--hook", default="nav23_hook")
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)                           # (the games run in the tree: a relative folder would land there)
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(MEAS, "out", "settings.json")))
    plays, pol = dict(S["sets"]), S["policy"]
    for kv in a.set:
        k, v = kv.split("=", 1)
        plays[k] = v
    json.dump(dict(args=vars(a), sets=plays, policy=pol), open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    cache = os.path.join(a.out, "route_cache")
    os.makedirs(cache, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1", BRANCH_HOOK=a.hook,
               PYTHONPATH=HERE + os.pathsep + MEAS, MEAS_OUT=os.path.join(a.out, "raw"), QLBOT_ROOT=ROOT, ROUTE_CACHE=cache)
    maps = a.maps.split(",")
    tree = os.path.abspath(a.tree)
    for w in range(0, len(maps), a.par):
        jobs = []
        for mp in maps[w:w + a.par]:
            js = os.path.join(a.out, "eval_{}.json".format(mp))
            cmd = [sys.executable, os.path.join(tree, "tools", "duel_eval.py"), "--run", "duel_gru_2_2e", "--policy", pol, "--opp", "policy:" + pol,
                   "--inputs", os.path.join(ROOT, "docs", "INPUTS.csv"),
                   "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", str(a.games), "--minutes", str(a.minutes),
                   "--procs", str(a.procs), "--swap", "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100",
                   "--opp-acquire-ms", "175", "--round", "600", "--opp-round", "600", "--seed", str(a.seed),
                   "--hold", "8.0", "--opp-hold", "8.0", "--contact", "1.0", "--opp-contact", "1.0", "--wown", "1", "--opp-wown", "1"]
            for k_, v_ in plays.items():
                cmd += ["--set", "{}={}".format(k_, v_)]
            lf = open(js + ".log", "w")
            jobs.append((mp, lf, subprocess.Popen(cmd, cwd=tree, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=NOWIN | 0x4000)))
        for mp, lf, p in jobs:
            p.wait()
            lf.close()
            print(mp, "exit", p.returncode, flush=True)


if __name__ == "__main__":
    main()
