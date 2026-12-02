"""2.3b measurements: games under 2.3a's check settings (tools/duel_eval.py, as tools/run/watch.py runs a check) with meas_hook.py on.

    python docs/runs/2.3/2.3b/measure/run_games.py --mode own|rec --policy <pt> --opp <pt> --out <folder> [--maps all] [--games 20]
           [--minutes 10] [--procs 10] [--shadow <pt>] [--set NAME=VALUE ...] [--pay]

The settings: the `set` of 2.3a's own check (data/sim_runs/duel_gru_2_3a/watch/chk_10_prev_aerowalk.json), both seats' delays as there
(100 / 175 ms), whole-game clocks (--round 600), --swap. --pay adds 2.3a's training settings from its train.cmd (the pay's dials:
JUDGE_PAY, WIN_ADD, ...; the RACE, RDRILL and machine lines left out) under the check's own, so the simulator's pay r is the training's.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SKIP = re.compile(r"^(RACE|RDRILL|GPU_|CUDA|OPENBLAS|PYTHON|ROOT|AWARE_LOG|CONTEST_LOG|RAIL_WOULD|TRACK_RACE|LIVE|RUN_)")


def train_sets():
    out = {}
    for ln in open(os.path.join(ROOT, "docs", "runs", "2.3", "2.3a", "train.cmd"), encoding="utf-8", errors="replace"):
        m = re.match(r"^set ([A-Z0-9_]+)=(.*)$", ln.strip())
        if m and not SKIP.match(m.group(1)):
            out[m.group(1)] = m.group(2).replace("%ROOT%", ROOT).strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--opp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default="all")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--shadow", default="")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--pay", action="store_true")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--par", type=int, default=1, help="maps played at once")
    a = ap.parse_args()
    chk = json.load(open(os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_3a", "watch", "chk_10_prev_aerowalk.json")))
    sets = train_sets() if a.pay else {}
    sets.update(chk["set"])
    for s_ in a.set:
        k_, v_ = s_.split("=", 1)
        sets[k_] = v_
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(args=vars(a), sets=sets), open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1", BRANCH_HOOK="meas_hook",
               PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""), MEAS_MODE=a.mode, MEAS_OUT=a.out, MEAS_PLAY=a.policy,
               MEAS_SHADOW=a.shadow)
    maps = MAPS if a.maps == "all" else a.maps.split(",")
    for w in range(0, len(maps), a.par):
        run_batch(a, maps[w:w + a.par], sets, env)


def run_batch(a, maps, sets, env):
    jobs = []
    for mp in maps:
        js = os.path.join(a.out, "eval_{}.json".format(mp))
        cmd = [sys.executable, os.path.join(ROOT, "tools", "duel_eval.py"), "--run", "duel_gru_2_3a", "--policy", a.policy, "--opp", "policy:" + a.opp,
               "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", str(a.games), "--minutes", str(a.minutes),
               "--procs", str(a.procs), "--swap", "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100",
               "--opp-acquire-ms", "175", "--round", "600", "--opp-round", "600", "--seed", str(a.seed)]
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
