"""(W-162) The fight-or-leave measurement's launcher: P worker processes (tests/branch/fight_or_leave.py), hidden, below normal, each
on one map, each playing games one after another (one game a process, a new seed each) until the stop time; their rows appended to
one jsonl a worker. Writes its own pid and its workers' pids to <work>/pids.txt.

    pythonw -m tests.branch.launch <work folder> <stop at, unix seconds> [P] [K]"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from checks.run import MAPS  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
PY = r"C:\Users\dacla\anaconda3\python.exe" if os.name == "nt" else sys.executable


def main():
    work, stop_at = sys.argv[1], float(sys.argv[2])
    P = int(sys.argv[3]) if len(sys.argv) > 3 else 17
    K = sys.argv[4] if len(sys.argv) > 4 else "4"
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="-1")
    slots = [dict(map=MAPS[i % len(MAPS)], n=0, p=None, i=i) for i in range(P)]
    pid_log = open(os.path.join(work, "pids.txt"), "a")
    pid_log.write("launcher {}\n".format(os.getpid()))
    pid_log.flush()
    while time.time() < stop_at - 60 or any(s["p"] is not None and s["p"].poll() is None for s in slots):
        for s in slots:
            if s["p"] is not None and s["p"].poll() is None:
                continue
            if time.time() >= stop_at - 60:
                s["p"] = None
                continue
            seed = 1000 + 100 * s["i"] + s["n"]
            out = os.path.join(work, "w{:02d}_{}.jsonl".format(s["i"], s["map"]))
            log = open(os.path.join(work, "w{:02d}_{}_{}.log".format(s["i"], s["map"], s["n"])), "w")
            s["p"] = subprocess.Popen([PY, "-m", "tests.branch.fight_or_leave", s["map"], str(seed), out, str(stop_at), K], cwd=ROOT,
                                      env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW | BELOW_NORMAL)
            pid_log.write("worker {} {} seed {} pid {}\n".format(s["i"], s["map"], seed, s["p"].pid))
            pid_log.flush()
            s["n"] += 1
        time.sleep(5)


if __name__ == "__main__":
    main()
