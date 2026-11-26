"""2.3c change 5, the readouts' calibration: 2.2e's end against itself in the simulator, whole ten-minute games, exactly as
docs/runs/2.3/2.3c/measure/run_m23c.py plays them (tools/duel_eval.py with --swap, both seats at 100 / 175 ms, --round 600, hold 8,
contact 1, WEAPON_OWN), with the settings of docs/runs/2.3/2.3c/measure/out/settings.json (FIGHT_TRUTH=1, TRACK_TRUTH=1, CONTROL_TRUTH=1
among them) and the hook ro_hook.py in place of m23c_hook.py. CPU only.
    C:\\Users\\<you>\\anaconda3\\python.exe docs/runs/2.3/2.3c/readouts/run_ro.py --out data/sim_runs/scratch_23c_ro_1 --maps a,b,c --games 8"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
SETTINGS = os.path.join(ROOT, "docs", "runs", "2.3", "2.3c", "measure", "out", "settings.json")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--par", type=int, default=3)
    ap.add_argument("--maps", default="bloodrun,aerowalk,lostworld,sinister,furiousheights,hektik")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2400)
    a = ap.parse_args()
    S = json.load(open(SETTINGS))
    sets, pol = S["sets"], S["policy"]
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(args=vars(a), sets=sets, policy=pol, from_settings=SETTINGS), open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1", BRANCH_HOOK="ro_hook",
               PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""), RO_OUT=os.path.join(a.out, "raw"), RO_POLICY=pol)
    maps = a.maps.split(",")
    for w in range(0, len(maps), a.par):
        jobs = []
        for mp in maps[w:w + a.par]:
            js = os.path.join(a.out, "eval_{}.json".format(mp))
            cmd = [sys.executable, os.path.join(ROOT, "tools", "duel_eval.py"), "--run", "duel_gru_2_2e", "--policy", pol, "--opp", "policy:" + pol,
                   "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", str(a.games), "--minutes", str(a.minutes),
                   "--procs", str(a.procs), "--swap", "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100",
                   "--opp-acquire-ms", "175", "--round", "600", "--opp-round", "600", "--seed", str(a.seed),
                   "--hold", "8.0", "--opp-hold", "8.0", "--contact", "1.0", "--opp-contact", "1.0", "--wown", "1", "--opp-wown", "1"]
            for k_, v_ in sets.items():
                cmd += ["--set", "{}={}".format(k_, v_)]
            lf = open(js + ".log", "w")
            jobs.append((mp, lf, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=NOWIN | 0x4000)))
        for mp, lf, p in jobs:
            p.wait()
            lf.close()
            print(mp, "exit", p.returncode, flush=True)


if __name__ == "__main__":
    main()
