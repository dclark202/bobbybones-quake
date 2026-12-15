"""3.0g, the diagnosis after update 20 (WORKLOG W-197): 200-game checks of the run's saves between updates 20 and 40 against 3.0d's end,
one at a time, as the run's own checks played them (checks/trainer_entry.py _one: checks.run with 20 games a map of 10 minutes on the ten
maps, the run's checks.json control and label, the settings file's default), on new folders only.

    nohup setsid nice -n 10 .venv/bin/python docs/runs/3.0g/measure/diag_checks.py > <log> 2>&1 &

Which saves (the run folder's snapshots are named by the minutes at the end of update N's rollout and hold the network after update N-1:
snap_28818.pt equals checks/u265/he.pt, the save of update 20, weight for weight):
    update 24  snapshots/snap_28847.pt   seed 100 (the run's checks' seed)
    update 30  snapshots/snap_28902.pt   seed 100
    update 36  snapshots/snap_28956.pt   seed 100
    update 20  checks/u265/he.pt          seed 300 (a second 200 games; seed 100 would replay the run's own games)
    update 40  checks/u285/he.pt          seed 300
Each save is copied into its check's folder first (the run folder is read only). --procs 20: the 20 jobs a check (two a map) are seeded
each by itself (checks/run.py build_jobs: seed + 17 k + 1000 b), so the number of processes changes only the time a check takes.
Results: data/runs/duel_gru_3_0g_tiny_diag/checks/u<245+update>/ (24, 30, 36) and data/runs/duel_gru_3_0g_tiny_diag_replay/checks/u<..>/
(20, 40), read by tools/run/readout.py --run 3.0g --folder <that folder> --checks."""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
RUN = os.path.join(HERE, "data", "runs", "duel_gru_3_0g")
DIAG = os.path.join(HERE, "data", "runs", "duel_gru_3_0g_tiny_diag")
REPLAY = os.path.join(HERE, "data", "runs", "duel_gru_3_0g_tiny_diag_replay")
JOBS = [  # (run update, source save, folder, seed)
    (24, os.path.join(RUN, "snapshots", "snap_28847.pt"), DIAG, 100),
    (30, os.path.join(RUN, "snapshots", "snap_28902.pt"), DIAG, 100),
    (36, os.path.join(RUN, "snapshots", "snap_28956.pt"), DIAG, 100),
    (20, os.path.join(RUN, "checks", "u265", "he.pt"), REPLAY, 300),
    (40, os.path.join(RUN, "checks", "u285", "he.pt"), REPLAY, 300),
]
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def say(*x):
    print(time.strftime("%m-%d %H:%M:%S"), *x, flush=True)


def main(only=None):
    with open(os.path.join(RUN, "checks.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    for upd, src, root, seed in JOBS:
        if only and upd not in only:
            continue
        out = os.path.join(root, "checks", "u{}".format(245 + upd))
        if os.path.exists(os.path.join(out, "check.json")):
            say("update", upd, "has a result already:", out)
            continue
        os.makedirs(out, exist_ok=True)
        he = os.path.join(out, "he.pt")
        shutil.copyfile(src, he)
        argv = [sys.executable, "-m", "checks.run", "--he", he, "--opp", cfg["control"], "--out", out, "--games", "20",
                "--minutes", "10", "--procs", "20", "--seed", str(seed), "--label", cfg["label"]]
        say("update", upd, "from", src, "seed", seed, "->", out)
        t0 = time.time()
        with open(os.path.join(out, "start.log"), "w") as fh:
            r = subprocess.run(argv, cwd=HERE, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                               env=dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"))
        rec = None
        if os.path.exists(os.path.join(out, "check.json")):
            with open(os.path.join(out, "check.json"), encoding="utf-8") as fh:
                s = json.load(fh).get("summary") or {}
            rec = "{}-{} win {:.1%} frags {:.1%} {}".format(s.get("won"), s.get("lost"), s.get("win_rate", 0), s.get("frag_share", 0),
                                                         s.get("by_map"))
        say("update", upd, "exit", r.returncode, "in {:.1f} min".format((time.time() - t0) / 60), rec)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or None)
