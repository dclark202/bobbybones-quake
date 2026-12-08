"""A restart of a proof run (W-045, the schedule's clock): the trainer started again on a proof folder run_here.py made, on the same run
folder (its policy.pt, opt.pt, metrics.jsonl: a restart as the owner's would be), with the run's length raised to --updates.

    python restart_here.py <a run_here.py folder> --name <the restart's own folder name under it> --updates <the run's whole length>

Writes <folder>/<name>/: run.toml (the folder's run file with `updates` changed), job.json (the probe's files go there), trainer.log,
pid.txt. Nothing of the first start is overwritten. Starts the trainer hidden at below-normal priority and returns."""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--updates", type=int, required=True)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    src = os.path.abspath(a.folder)
    out = os.path.join(src, a.name)
    if os.path.exists(out):
        raise SystemExit("{} exists: not started (nothing overwritten)".format(out))
    os.makedirs(out)
    job = json.load(open(os.path.join(src, "job.json"), encoding="utf-8"))
    rf = open(os.path.join(src, "run.toml"), encoding="utf-8").read()
    rf, n = re.subn(r"(?m)^updates = \d+", "updates = {}".format(a.updates), rf)
    assert n == 1
    open(os.path.join(out, "run.toml"), "w", encoding="utf-8", newline="\n").write(rf)
    job["call_main"][0] = os.path.join(out, "run.toml")
    job["out"] = out
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=1)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    log = open(os.path.join(out, "trainer.log"), "ab")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    p = subprocess.Popen([a.python, os.path.join(HERE, "driver.py"), os.path.join(out, "job.json")], cwd=os.path.join(src, "tree"), env=env,
                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    open(os.path.join(out, "pid.txt"), "w").write(str(p.pid))
    print("started pid {}".format(p.pid))


if __name__ == "__main__":
    main()
