"""Runs the names' suite (see tests/names/__init__.py): every tests/names/test_*.py in a process of its own (pytest), at most --jobs
at a time, below-normal priority on the spare cores (tests.replay.common.pin), no window; a summary per file and in all.
Exit 0 when nothing failed (expected failures are findings, listed, not failures)."""
import argparse
import glob
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.replay.common import child_flags, pin  # noqa: E402

COUNT = re.compile(r"(\d+) (passed|failed|xfailed|xpassed|error|errors|skipped)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", help="test file stems (test_inputs_self ...); none: all")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--logs", default=None, help="a folder for each file's pytest output (made if missing)")
    a = ap.parse_args()
    for k in ("QLBOT2_DATA", "QLBOT2_QSIM"):
        if not os.environ.get(k):
            raise SystemExit("set {} (tests/names/__init__.py)".format(k))
    pin()
    files = sorted(glob.glob(os.path.join(HERE, "test_*.py")))
    if a.files:
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in set(a.files)]
    if a.logs:
        os.makedirs(a.logs, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    todo, running, done = list(files), [], []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < a.jobs:
            f = todo.pop(0)
            cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfEX", "--tb=short", f]
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 creationflags=child_flags() if os.name == "nt" else 0)
            running.append((f, p, time.time()))
        for item in list(running):
            f, p, ts = item
            if p.poll() is None:
                continue
            out = p.stdout.read().decode("utf-8", "replace")
            running.remove(item)
            stem = os.path.splitext(os.path.basename(f))[0]
            if a.logs:
                with open(os.path.join(a.logs, stem + ".log"), "w", encoding="utf-8") as fh:
                    fh.write(out)
            tail = out.strip().splitlines()[-1] if out.strip() else ""
            c = {}
            for n_, k_ in COUNT.findall(tail):
                c[k_.rstrip("s") if k_ == "errors" else k_] = int(n_)
            done.append((stem, c, time.time() - ts, p.returncode, out))
            print("{:<42} {:>6.1f} s  {}".format(stem, time.time() - ts, tail), flush=True)
        time.sleep(0.2)
    tot = {}
    for _, c, _, _, _ in done:
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v
    bad = [s for s, c, _, rc, _ in done if rc != 0]        # (pytest: 0 all passed or expected; a strict xfail that passes fails)
    print("ALL: " + ", ".join("{} {}".format(v, k) for k, v in sorted(tot.items())) +
          "; {:.1f} s on {} processes at a time".format(time.time() - t0, a.jobs))
    for s, c, _, rc, out in done:
        if s in bad:
            print("\n==== {} (exit {})".format(s, rc))
            print("\n".join(out.strip().splitlines()[-40:]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
