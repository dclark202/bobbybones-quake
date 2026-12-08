"""Stage 0: the reference recordings, each map its own hidden process on cores 14 to 17 (at most four at once).

    python -m tests.replay.record_all --ref <the archived tree> --live <live_checks.json> --out <folder> [--maps a,b] [--frames N] [--jobs 4]"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.replay.common import pin, child_flags  # noqa: E402

MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--live", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=7)
    ap.add_argument("--tag", default="r")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--no-coverage", action="store_true")
    ap.add_argument("--policy", default="random")
    ap.add_argument("--net", default=None)
    a = ap.parse_args()
    pin()
    os.makedirs(a.out, exist_ok=True)
    todo = []
    for i, m in enumerate(a.maps.split(",")):
        base = os.path.join(a.out, "{}_{}".format(a.tag, m))
        cmd = [sys.executable, "-m", "tests.replay.record", "--ref", a.ref, "--live", a.live, "--map", m, "--seed", str(a.seed0 + i),
               "--frames", str(a.frames), "--matches", str(a.matches), "--out", base + ".npz", "--opens", base + "_opens.json"]
        if a.policy != "random":
            cmd += ["--policy", a.policy, "--net", a.net]
        if not a.no_coverage:
            cmd += ["--coverage", base + "_cov.json"]
        todo.append((m, cmd, base + ".log"))
    run = []
    t0 = time.time()
    while todo or run:
        while todo and len(run) < a.jobs:
            m, cmd, log = todo.pop(0)
            fh = open(log, "w")
            run.append((m, subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, creationflags=child_flags()), fh))
        time.sleep(2)
        for r in list(run):
            if r[1].poll() is not None:
                r[2].close()
                print("{} exit {} ({:.0f} s)".format(r[0], r[1].returncode, time.time() - t0), flush=True)
                run.remove(r)


if __name__ == "__main__":
    main()
