"""Ends a run's helpers when the run ends (owner 2026-12-07: "fix it so that they auto terminate when the run does").

A run's start script launches this hidden (pythonw), right after the trainer and the helpers:

    pythonw tools/run/reaper.py <run folder> --trainer-pid <pid> \
        --finishing <watcher pid> --helper <ramp pid> --helper <self-play logger pid>

What it does, in order, writing every step to <run folder>/watch/reaper.log:
1. Waits for the trainer process to exit (the pid is checked against its start time, so a reused pid is not mistaken for it).
2. Stops every --helper at once: their work ends with training.
3. Waits for every --finishing helper (the watcher, which plays the end check) to exit on its own, for at most --end-grace
   minutes (default 150: 3.0c's end check took 73 minutes); then stops the ones left.
4. Stops every other process whose command line names the run folder or the trainer's log (a monitoring session's
   `tail -f`, an `until grep` wait loop, a stray helper), except itself and its own parents.
Every stop takes the process's children with it. Nothing here opens a window.
A run continued after a stop (tools/train30_start.ps1 -Resume) starts a reaper of its own for the same folder: from then on that one
has the run, and this one ends at its next look without stopping anything (it would otherwise stop the continued run's reaper and
checks, which name the run's folder).
"""
import argparse
import os
import re
import sys
import time

import psutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="the run's folder, e.g. data/runs/<run>")
    ap.add_argument("--trainer-pid", type=int, required=True)
    ap.add_argument("--helper", type=int, action="append", default=[], help="stopped as soon as the trainer exits")
    ap.add_argument("--finishing", type=int, action="append", default=[], help="given --end-grace minutes to end on its own")
    ap.add_argument("--end-grace", type=float, default=150.0, help="minutes")
    ap.add_argument("--poll", type=float, default=10.0, help="seconds")
    a = ap.parse_args()

    run_dir = os.path.abspath(a.run_dir)
    os.makedirs(os.path.join(run_dir, "watch"), exist_ok=True)
    logf = os.path.join(run_dir, "watch", "reaper.log")

    def log(s):
        with open(logf, "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n")

    def proc(pid):
        try:
            p = psutil.Process(pid)
            return p, p.create_time()
        except psutil.Error:
            return None, None

    def alive(p, t0):
        try:
            return p is not None and p.is_running() and p.create_time() == t0 and p.status() != psutil.STATUS_ZOMBIE
        except psutil.Error:
            return False

    def stop(p, why):
        try:
            kids = p.children(recursive=True)
            desc = "{} {}".format(p.pid, " ".join(p.cmdline())[:160])
        except psutil.Error:
            return
        for q in kids + [p]:
            try:
                q.terminate()
            except psutil.Error:
                pass
        gone, left = psutil.wait_procs(kids + [p], timeout=10)
        for q in left:
            try:
                q.kill()
            except psutil.Error:
                pass
        log("stopped ({}): {}".format(why, desc))

    me_t0 = psutil.Process().create_time()
    rn_me = os.path.basename(run_dir.rstrip("\\/")).lower()

    def taken_over():
        """a later reaper of this run's folder runs (the run was continued): it has the run now"""
        pat = re.compile(r"[/\\]" + re.escape(rn_me) + r"(?=[/\\.\"' ]|$)")
        for q in psutil.process_iter(["pid", "cmdline", "create_time"]):
            cq = " ".join(q.info["cmdline"] or []).lower()
            if q.info["pid"] != os.getpid() and "reaper.py" in cq and pat.search(cq) and (q.info["create_time"] or 0) > me_t0:
                log("a later reaper of the run ({}) has the run now (it was continued): this one ends, stopping nothing".format(q.info["pid"]))
                return True
        return False

    trainer = proc(a.trainer_pid)
    helpers = [(pid,) + proc(pid) for pid in a.helper]
    finishing = [(pid,) + proc(pid) for pid in a.finishing]
    log("watching trainer {} ; helpers {} ; finishing {} ; end grace {} min".format(
        a.trainer_pid, a.helper, a.finishing, a.end_grace))
    if trainer[0] is None:
        log("the trainer {} is not running: going straight to the end".format(a.trainer_pid))

    while alive(*trainer):
        time.sleep(a.poll)
    log("the trainer exited")
    if taken_over():
        return 0

    for pid, p, t0 in helpers:
        if alive(p, t0):
            stop(p, "helper, the trainer exited")
        else:
            log("helper {} had already ended".format(pid))

    # (3.0d, W-059) the run's checks the trainer started itself (checks/trainer_entry.py, its end check among them: their pids are not
    # known at the start) are finishing helpers too: given the same grace, never stopped as "naming the run" while it lasts
    rn_ = os.path.basename(run_dir.rstrip("\\/")).lower()
    for q in psutil.process_iter(["pid", "cmdline"]):
        cq_ = " ".join(q.info["cmdline"] or []).lower()
        if "checks.trainer_entry" in cq_ and re.search(r"[/\\]" + re.escape(rn_) + r"(?=[/\\.\"' ]|$)", cq_):
            pq_ = proc(q.info["pid"])
            if pq_[0] is not None:
                finishing.append((q.info["pid"],) + pq_)
                log("the run's check {} is a finishing helper".format(q.info["pid"]))
    deadline = time.time() + a.end_grace * 60
    while any(alive(p, t0) for _, p, t0 in finishing) and time.time() < deadline:
        if taken_over():
            return 0
        time.sleep(a.poll)
    if taken_over():
        return 0
    for pid, p, t0 in finishing:
        if alive(p, t0):
            stop(p, "finishing helper, {} min grace over".format(a.end_grace))
        else:
            log("finishing helper {} ended on its own".format(pid))

    # anything else still naming the run: watchers' tails, wait loops, stray helpers
    me = psutil.Process()
    keep = {me.pid} | {q.pid for q in me.parents()}
    # the run's folder or the trainer's log (<parent>/<run>.log), as a path ending at the run's name: a run named x_3_0 is not x_3_0c
    name = os.path.basename(run_dir.rstrip("\\/")).lower()
    names_run = re.compile(r"[/\\]" + re.escape(name) + r"(?=[/\\.\"' ]|$)")
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.info["pid"] in keep:
            continue
        cmd = " ".join(p.info["cmdline"] or []).lower()
        if cmd and names_run.search(cmd):
            stop(p, "names the run")
    log("done: nothing of the run is left")


if __name__ == "__main__":
    sys.exit(main())
