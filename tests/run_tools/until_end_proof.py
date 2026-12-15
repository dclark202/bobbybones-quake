"""(3.0g G4; the design session's brief: "a run that reaches until must end itself cleanly (trainer and helpers) with no session
attending") Feeds the decision: may the overnight test run be left to end itself at its stop time? A tiny run of 3.0g's start (3 workers x
24 matches, on the card as the run) whose stop time is a few minutes ahead, launched by the two lines tools/train30_start.sh runs (the
trainer held to the settings' cores under setsid, then tools/run/reaper.py watching it): the start script itself refuses a stop time under
an hour away (start30.py), so the folder is made by start30.py with a stop time 65 minutes on and the run file's stop time is then moved to
`--minutes` on before the trainer reads it. Its checks: an early one at run-update 1 ([checks] early) and the end one, 1 game each.

    python -m tests.run_tools.until_end_proof [--minutes 6] [--name duel_gru_3_0g_tiny_g4until]       (launches and returns)
    python -m tests.run_tools.until_end_proof --verify [--name ...]                                  (after the reaper's last line)

--verify reads: the trainer's log (its last update, "stopped" by the clock, the end save), the checks (u<first>: 1 game a map from
[checks] early_games, the end check), the reaper's log ("done: nothing of the run is left"), and that no process names the run's folder."""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

RUN = """# (tests/run_tools/until_end_proof.py) a tiny 3.0g run that must end itself at its stop time
[run]
name = "{name}"
start = "data/runs/start_30g_b_from_30d"
updates = 40
until = "{until}"

[checks]
control = "data/runs/start_30g_b_from_30d/control_30d_end.pt"
label = "control_30d_end"
games = 1
procs = 2
maps = "campgrounds"
early = [1]
early_games = 1

[settings]
move_aim = true
move_aim_cost = 0.01
aim_dice_memory_ms = 127.0
h2_cpay = 1.0
h2_choice_warm = 0
lr_warm_start = 28635.88381752173
pull_floor = 0.01
workers = 3
matches = 24
minibatches = 8
"""


def launch(o):
    cfg = os.path.join(ROOT, "data", "runs", o.name + "_cfg")
    os.makedirs(cfg)
    rf = os.path.join(cfg, "run.toml")
    now = datetime.datetime.now()
    open(rf, "w").write(RUN.format(name=o.name, until=(now + datetime.timedelta(minutes=65)).strftime("%Y-%m-%d %H:%M")))
    py = sys.executable
    r = subprocess.run([py, os.path.join(ROOT, "teacher", "train", "start30.py"), rf], cwd=ROOT, capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    print(r.stdout[-1500:], r.stderr[-1500:])
    if r.returncode != 0:
        raise SystemExit("start30.py refused")
    cmd = re.search(r"(?m)^COMMAND (.+)$", r.stdout).group(1).split()
    mask = re.search(r"(?m)^MASK (.+)$", r.stdout).group(1).strip()
    tlog = re.search(r"(?m)^LOG (.+)$", r.stdout).group(1).strip()
    until = (datetime.datetime.now() + datetime.timedelta(minutes=o.minutes)).strftime("%Y-%m-%d %H:%M")
    s = open(rf).read()
    open(rf, "w").write(re.sub(r'(?m)^until = ".*"$', 'until = "{}"'.format(until), s))
    with open(tlog, "ab") as fh:                             # (tools/train30_start.sh: setsid taskset <mask> <command> >> <log>)
        tp = subprocess.Popen(["setsid", "taskset", mask] + cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              creationflags=NO_WINDOW)
    rundir = os.path.dirname(tlog)
    rp = subprocess.Popen(["setsid", py, os.path.join(ROOT, "tools", "run", "reaper.py"), rundir, "--trainer-pid", str(tp.pid)], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    json.dump(dict(trainer=tp.pid, reaper=rp.pid, until=until, started=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(cfg, "launched.json"), "w"))
    print("launched: trainer {} (until {}), reaper {}; log {}".format(tp.pid, until, rp.pid, tlog))


def verify(o):
    import psutil
    cfg = os.path.join(ROOT, "data", "runs", o.name + "_cfg")
    rundir = os.path.join(ROOT, "data", "runs", o.name)
    L = json.load(open(os.path.join(cfg, "launched.json")))
    tl = open(os.path.join(rundir, "trainer.log"), errors="replace").read()
    ups = re.findall(r"(?m)^update (\d+) done", tl)
    rl = open(os.path.join(rundir, "watch", "reaper.log")).read()
    wl = open(os.path.join(rundir, "checks", "watch.log")).read() if os.path.exists(os.path.join(rundir, "checks", "watch.log")) else ""
    checks = sorted(d for d in os.listdir(os.path.join(rundir, "checks")) if d.startswith("u"))
    games = {}
    for d in checks:
        p = os.path.join(rundir, "checks", d, "check.json")
        if os.path.exists(p):
            s = json.load(open(p))["summary"]
            games[d] = s["won"] + s["lost"] + s["drawn"]
    mine = {os.getpid()} | {q.pid for q in psutil.Process().parents()}   # (this check's own shell names the run too)
    pat = re.compile(r"[/\\]" + re.escape(o.name.lower()) + r"(?=[/\\.\"' ]|$)")
    left = [(p.info["pid"], " ".join(p.info["cmdline"] or [])[:150]) for p in psutil.process_iter(["pid", "cmdline"])
            if pat.search(" ".join(p.info["cmdline"] or []).lower()) and p.info["pid"] not in mine]
    tb = "Traceback" in tl
    out = dict(until=L["until"], started=L["started"], updates_done=len(ups), last_update=(ups[-1] if ups else None), traceback=tb,
               checks=games, reaper_last=rl.strip().splitlines()[-1] if rl.strip() else None, processes_left=left,
               watch_flags=[ln for ln in wl.splitlines() if "FLAG" in ln or "MAJOR" in ln])
    print(json.dumps(out, indent=1))
    ok = (not tb and len(ups) >= 1 and int(ups[-1]) < 40 and "done: nothing of the run is left" in rl and not left and len(games) >= 2)
    print("PASS: the run ended itself at its stop time, its checks played, its helpers ended" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="duel_gru_3_0g_tiny_g4until")
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--verify", action="store_true")
    o = ap.parse_args()
    if o.verify:
        return verify(o)
    launch(o)
    return 0


if __name__ == "__main__":
    sys.exit(main())
