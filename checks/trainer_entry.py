"""The watcher's entry for a trainer: a check of 200 games (20 a map on the ten maps) of a save against the run's control, started with no
window and returned from at once (CLAUDE.md rule 21: 200 games every 20 updates against the control; rule 31: nothing opens a window).

    from checks import trainer_entry
    trainer_entry.start(run_dir, save, update)          # returns the started process's id at once

What the check plays is read from <run_dir>/checks.json, written by the run's start (no default: a run without it is refused):
    {"control": <the control's save>, "label": <its name in the log>, "settings": <the run's settings file; absent: settings/game.toml>,
     "games": 20, "minutes": 10, "procs": 8, "opp_eyes": false, "maps": <absent: the ten>,
     "control2": <a second control, optional>, "label2": <its name>, "every2": <the second control on every every2-th check, e.g. 4>}
Every save, the controls included, plays through the checks' torch player (checks/torch_seats.py; checks/run.py). A check's number is
its place among the run's checks (the queue: the first 1); the second control plays after the first on checks every2, 2 x every2, ...,
its results in <run_dir>/checks/u<update>/control2/.
The save is copied first (<run_dir>/checks/u<update>/he.pt), so the trainer may overwrite its own file. Each check waits for the checks
started before it (one check at a time, in update order; a check that has not ended after 12 hours no longer holds the next).
Results: <run_dir>/checks/u<update>/ (check.json, check.log, chk_<map>.json), one line a check in <run_dir>/checks/checks.jsonl and in
<run_dir>/checks/watch.log; a record under 40% gives a FLAG line in watch.log (rule 18)."""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
WAIT_LIMIT_S = 12 * 3600


def _quiet_python():
    """pythonw beside this interpreter where there is one (no console at all), else this interpreter (started with no window)"""
    w = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return w if os.path.exists(w) else sys.executable


def start(run_dir, save, update):
    run_dir = os.path.abspath(run_dir)
    cfg_p = os.path.join(run_dir, "checks.json")
    if not os.path.exists(cfg_p):
        raise FileNotFoundError("checks: {} names no control (checks.json is missing)".format(run_dir))
    cfg = json.load(open(cfg_p, encoding="utf-8"))
    if not os.path.exists(cfg["control"]):
        raise FileNotFoundError("checks: the control {} is missing".format(cfg["control"]))
    out = os.path.join(run_dir, "checks", "u{}".format(int(update)))
    os.makedirs(out, exist_ok=True)
    he = os.path.join(out, "he.pt")
    shutil.copyfile(save, he)
    q = os.path.join(run_dir, "checks", "queue")
    os.makedirs(q, exist_ok=True)
    open(os.path.join(q, "u{:08d}.wait".format(int(update))), "w").close()
    p = subprocess.Popen([_quiet_python(), "-m", "checks.trainer_entry", run_dir, he, str(int(update))], cwd=HERE,
                         creationflags=NO_WINDOW | BELOW_NORMAL, stdin=subprocess.DEVNULL, stdout=open(os.path.join(out, "start.log"), "w"),
                         stderr=subprocess.STDOUT, close_fds=True,
                         env=dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))   # (the card: the torch check's games, checks/torch_seats.py device())
    return p.pid


def _wait_turn(q, update):
    t0 = time.time()
    while time.time() - t0 < WAIT_LIMIT_S:
        earlier = [f for f in os.listdir(q) if f.endswith(".wait") and int(f[1:9]) < update
                   and not os.path.exists(os.path.join(q, f[:-5] + ".done"))]
        if not earlier:
            return
        time.sleep(30.0)


def _run(run_dir, he, update):
    from checks import run as R
    cfg = json.load(open(os.path.join(run_dir, "checks.json"), encoding="utf-8"))
    q = os.path.join(run_dir, "checks", "queue")
    out = os.path.dirname(he)
    wlog = os.path.join(run_dir, "checks", "watch.log")

    def say(*x):
        with open(wlog, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%m-%d %H:%M:%S ") + " ".join(str(v) for v in x) + "\n")
    try:
        _wait_turn(q, update)
        k = check_index(q, update)
        plays = [(cfg["control"], cfg.get("label") or os.path.basename(cfg["control"]), out)]
        if second_due(cfg, k):                               # (3.0d card "Checks") the second control on every every2-th check
            if not os.path.exists(cfg["control2"]):
                say("check update", update, "(check {}): the second control {} is missing: not played".format(k, cfg["control2"]))
            else:
                plays.append((cfg["control2"], cfg.get("label2") or os.path.basename(cfg["control2"]), os.path.join(out, "control2")))
        for ctl, label, o_ in plays:
            _one(R, cfg, run_dir, he, update, k, ctl, label, o_, say)
    finally:
        open(os.path.join(q, "u{:08d}.done".format(update)), "w").close()


def check_index(q, update):
    """this check's number in the run (1 the first): the checks queued at this update or before (the queue folder outlives a restart)"""
    return sum(1 for f in os.listdir(q) if f.endswith(".wait") and int(f[1:9]) <= int(update))


def second_due(cfg, k):
    """(3.0d card "Checks") does check number k also play the second control: checks.json names control2 and every2, and k is a whole
    multiple of every2 (every2 4: checks 4, 8, 12, ...)"""
    e = int(cfg.get("every2") or 0)
    return bool(cfg.get("control2")) and e > 0 and int(k) % e == 0


def _one(R, cfg, run_dir, he, update, k, ctl, label, out, say):
    """one 200-game check of his save against a control; its line in checks.jsonl and watch.log"""
    os.makedirs(out, exist_ok=True)
    say("check update", update, "(check {})".format(k), "against", label, "started")
    argv = ["--he", he, "--opp", ctl, "--out", out, "--games", str(cfg.get("games", 20)), "--minutes", str(cfg.get("minutes", 10.0)),
            "--procs", str(cfg.get("procs", 8)), "--label", label]
    if cfg.get("settings"):
        argv += ["--settings", cfg["settings"]]
    if cfg.get("maps"):
        argv += ["--maps", ",".join(cfg["maps"]) if isinstance(cfg["maps"], list) else cfg["maps"]]
    if cfg.get("opp_eyes"):
        argv += ["--opp-eyes"]
    s = R.main(argv)
    if s is None:
        say("check update", update, "against", label, "gave no result: see", os.path.join(out, "check.log"))
        return
    line = dict(update=update, check=k, label=label, won=s["won"], drawn=s["drawn"], lost=s["lost"], win_rate=s["win_rate"],
                frag_share=s["frag_share"], by_map=s["by_map"], control=ctl)
    with open(os.path.join(run_dir, "checks", "checks.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    for ln in R.summary_lines(s, label):
        say("check update", update, ln)
    if s["win_rate"] < 0.40:
        say("FLAG check update", update, "against", label, "under 40%: record {}-{} ({:.1%})".format(s["won"], s["lost"], s["win_rate"]))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    _run(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]))
