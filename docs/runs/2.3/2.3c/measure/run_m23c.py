"""2.3c measurements M1-M3: 2.2e's end against itself in the simulator, whole ten-minute games on the ten maps, as the checks play them
(tools/duel_eval.py, tools/run/watch.py's arguments: --swap, both seats at 100 / 175 ms, --round 600, the save's own target lock, free
contact and WEAPON_OWN), under 2.2e's command's settings with the differences written in measure.cmd and checked by
tools/run/check_settings.py against docs/runs/2.2/2.2e/train.cmd before any game:
  AUTO_HOP=0                                  (the brief; 2.3c's setting)
  EASY_LOG=1 STUCK_LOG=1                      (the counters, logging only: ident_23c.log)
  RDRILL, RDRILL_P out                        (whole games only: the checks never play a drill)
  PRO_START_P, FIGHT_START_P, CONTEST_P, STAGGER_START out   (the training's starts: a check's game begins at the game's start)
  AWARE_LOG, CONTEST_LOG, RAIL_WOULD, TRACK_RACE out          (logging and labels only)
  GPU_MEM_FRACTION out                        (the trainer's)
    C:\\Users\\<you>\\anaconda3\\python.exe docs/runs/2.3/2.3c/measure/run_m23c.py --out <folder> [--games 20] [--procs 5] [--par 4]"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
CMD = os.path.join(ROOT, "docs", "runs", "2.2", "2.2e", "train.cmd")
POL = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OUT_OF = ("RDRILL", "RDRILL_P", "PRO_START_P", "FIGHT_START_P", "CONTEST_P", "STAGGER_START", "AWARE_LOG", "CONTEST_LOG", "RAIL_WOULD",
          "TRACK_RACE", "GPU_MEM_FRACTION")
SET = {"AUTO_HOP": "0", "EASY_LOG": "1", "STUCK_LOG": "1"}


def cmd_sets(path):
    """every `set NAME=VALUE` of the command and the files it calls, in order (check_settings.read_cmd's reading)"""
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import check_settings as CS
    env, args = CS.read_cmd(path)
    return env, args


def write_cmd(sets, args, path):
    lines = ["@echo off", "rem 2.3c measurements M1-M3 (docs/runs/2.3/2.3c/measure/run_m23c.py writes this file and plays its settings with",
             "rem tools/duel_eval.py; it is not a training command). 2.2e's train.cmd with the differences listed in run_m23c.py.",
             "set ROOT=%~dp0..\\..\\..\\..\\.."]
    for k, v in sets.items():
        lines.append("set {}={}".format(k, v))
    lines.append("rem 2.2e's trainer line, for the settings check only (the delays it gives are the games' own: --react-ms / --acquire-ms):")
    lines.append("rem python sim\\train_duel_rnn.py " + " ".join("{} {}".format(k, v).strip() for k, v in args.items()))
    open(path, "w", newline="\r\n").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--par", type=int, default=4, help="maps played at once")
    ap.add_argument("--maps", default="all")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env0, args0 = cmd_sets(CMD)
    sets = {k: v for k, v in env0.items() if k not in OUT_OF}
    sets.update(SET)
    mcmd = os.path.join(HERE, "measure.cmd")
    write_cmd(sets, args0, mcmd)
    chk = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "run", "check_settings.py"), mcmd, "--ref", CMD], capture_output=True,
                         text=True, creationflags=NOWIN, cwd=ROOT)
    open(os.path.join(a.out, "check_settings.txt"), "w").write(chk.stdout + chk.stderr)
    print(chk.stdout + chk.stderr, flush=True)
    plays = {k: (v.replace("%ROOT%\\", ROOT + os.sep) if isinstance(v, str) else v) for k, v in sets.items()}
    plays = {k: re.sub(r"(?i)^%ROOT%", lambda m_: ROOT, v) for k, v in plays.items()}
    for k_, v_ in plays.items():                             # (a path the command names must be there)
        if ("\\" in v_ or "/" in v_) and (v_.endswith(".json") or v_.endswith(".npz")):
            p_ = v_ if os.path.isabs(v_) else os.path.join(ROOT, v_)
            assert os.path.exists(p_), (k_, p_)
            plays[k_] = p_
    json.dump(dict(args=vars(a), sets=plays, policy=POL), open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONFAULTHANDLER="1", CUDA_VISIBLE_DEVICES="-1", BRANCH_HOOK="m23c_hook",
               PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""), MEAS_OUT=os.path.join(a.out, "raw"))
    maps = MAPS if a.maps == "all" else tuple(a.maps.split(","))
    for w in range(0, len(maps), a.par):
        jobs = []
        for mp in maps[w:w + a.par]:
            js = os.path.join(a.out, "eval_{}.json".format(mp))
            cmd = [sys.executable, os.path.join(ROOT, "tools", "duel_eval.py"), "--run", "duel_gru_2_2e", "--policy", POL, "--opp", "policy:" + POL,
                   "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", str(a.games), "--minutes", str(a.minutes),
                   "--procs", str(a.procs), "--swap", "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100",
                   "--opp-acquire-ms", "175", "--round", "600", "--opp-round", "600", "--seed", str(a.seed),
                   "--hold", "8.0", "--opp-hold", "8.0", "--contact", "1.0", "--opp-contact", "1.0", "--wown", "1", "--opp-wown", "1"]
            for k_, v_ in plays.items():
                cmd += ["--set", "{}={}".format(k_, v_)]
            lf = open(js + ".log", "w")
            jobs.append((mp, lf, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, creationflags=NOWIN | 0x4000)))
        for mp, lf, p in jobs:
            p.wait()
            lf.close()
            print(mp, "exit", p.returncode, flush=True)


if __name__ == "__main__":
    main()
