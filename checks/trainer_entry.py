"""The watcher's entry for a trainer: a check of 200 games (20 a map on the ten maps) of a save against the run's control, started with no
window and returned from at once (CLAUDE.md rule 21: 200 games every 20 updates against the control; rule 31: nothing opens a window).

    from checks import trainer_entry
    trainer_entry.start(run_dir, save, update)          # returns the started process's id at once

What the check plays is read from <run_dir>/checks.json, written by the run's start (no default: a run without it is refused):
    {"control": <the control's save>, "label": <its name in the log>, "settings": <the run's settings file; absent: settings/game.toml>,
     "games": 20, "minutes": 10, "procs": 8, "maps": <absent: the ten>}
Every save, the control included, plays through the checks' torch player (checks/torch_seats.py; checks/run.py).
The save is copied first (<run_dir>/checks/u<update>/he.pt), so the trainer may overwrite its own file. Each check waits for the checks
started before it (one check at a time, in update order; a check that has not ended after 12 hours, or whose process no longer runs,
no longer holds the next).
The check runs on the cores the trainer is not held to but the last four, which stay the owner's, one game process a core at most (_cores_beside). Results: <run_dir>/checks/u<update>/ (check.json, check.log, chk_<map>.json), one line a check in <run_dir>/checks/checks.jsonl and in
<run_dir>/checks/watch.log; a record under 40% gives a FLAG line in watch.log (rule 18)."""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
WAIT_LIMIT_S = 12 * 3600
OWNER_CORES = 4                                              # (the owner, 11-02 and 12-21: the trainer the 8 fast cores, the checks 8 of the others, 4 always his)


def _quiet_python():
    """pythonw beside this interpreter where there is one (no console at all), else this interpreter (started with no window)"""
    w = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    return w if os.path.exists(w) else sys.executable


def start(run_dir, save, update, games=None):
    """the check of `save` at `update`, started and returned from at once; games: games a map for this check alone (3.0g G4: the run file's
    early checks), else checks.json's"""
    run_dir = os.path.abspath(run_dir)
    cfg_p = os.path.join(run_dir, "checks.json")
    if not os.path.exists(cfg_p):
        raise FileNotFoundError("checks: {} names no control (checks.json is missing)".format(run_dir))
    with open(cfg_p, encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not os.path.exists(cfg["control"]):
        raise FileNotFoundError("checks: the control {} is missing".format(cfg["control"]))
    out = os.path.join(run_dir, "checks", "u{}".format(int(update)))
    os.makedirs(out, exist_ok=True)
    he = os.path.join(out, "he.pt")
    shutil.copyfile(save, he)
    q = os.path.join(run_dir, "checks", "queue")
    os.makedirs(q, exist_ok=True)
    with open(os.path.join(q, "u{:08d}.wait".format(int(update))), "w"):
        pass
    with open(os.path.join(out, "start.log"), "w") as out_fh:
        p = subprocess.Popen([_quiet_python(), "-m", "checks.trainer_entry", run_dir, he, str(int(update))]
                             + ([str(int(games))] if games is not None else []), cwd=HERE,
                             creationflags=NO_WINDOW | BELOW_NORMAL, stdin=subprocess.DEVNULL, stdout=out_fh,
                             stderr=subprocess.STDOUT, close_fds=True,
                             env=dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"))   # (the games on the CPU)
    with open(os.path.join(q, "u{:08d}.wait".format(int(update))), "w") as fh:   # (its process, so a later check knows when it is gone)
        fh.write(str(p.pid))
    return p.pid


def _gone(q, f):
    """an earlier check that has not written its .done is over all the same when its process no longer runs (stopped from outside: a
    reaper's grace over, a kill), so it never holds the next for the wait limit. Its .wait holds its process id (none written: running)"""
    try:
        with open(os.path.join(q, f), encoding="utf-8") as fh:
            pid = int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return False
    if not pid:
        return False
    import psutil
    try:
        return "checks.trainer_entry" not in " ".join(psutil.Process(pid).cmdline())
    except psutil.Error:
        return True


def _wait_turn(q, update):
    t0 = time.time()
    while time.time() - t0 < WAIT_LIMIT_S:
        earlier = [f for f in os.listdir(q) if f.endswith(".wait") and int(f[1:9]) < update
                   and not os.path.exists(os.path.join(q, f[:-5] + ".done")) and not _gone(q, f)]
        if not earlier:
            return
        time.sleep(30.0)


def _cores_beside():
    """the check's cores: those the process that started it is not held to, less the last OWNER_CORES, which stay free for the owner (it inherits the trainer's core mask, trainer_cpu_mask: a
    check held to the trainer's cores at below-normal priority got 0.38 of a core a game, d30i); every core when that mask is every
    core. Its game processes inherit them. -> (the cores before, the cores now)"""
    import psutil
    me = psutil.Process()
    had = sorted(me.cpu_affinity())
    every = list(range(psutil.cpu_count(logical=True)))
    beside = [c for c in every if c not in had]
    other = beside[:-OWNER_CORES] or beside or every
    me.cpu_affinity(other)
    return had, other


def _run(run_dir, he, update, games=None):
    from checks import run as R
    with open(os.path.join(run_dir, "checks.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    if games is not None:                                    # (3.0g G4: an early check's own number of games a map)
        cfg["games"] = int(games)
    q = os.path.join(run_dir, "checks", "queue")
    out = os.path.dirname(he)
    wlog = os.path.join(run_dir, "checks", "watch.log")

    def say(*x):
        with open(wlog, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%m-%d %H:%M:%S ") + " ".join(str(v) for v in x) + "\n")
    try:
        had, other = _cores_beside()
        cfg["procs"] = min(int(cfg.get("procs", 8)), len(other))     # (a core a game: more only take turns)
        say("check update", update, "on cores {} (started from a process held to {})".format(_mask(other), _mask(had)))
        _wait_turn(q, update)
        _one(R, cfg, run_dir, he, update, cfg["control"], cfg.get("label") or os.path.basename(cfg["control"]), out, say)
    finally:
        with open(os.path.join(q, "u{:08d}.done".format(update)), "w"):
            pass


def _mask(cores):
    return "{:X}".format(sum(1 << c for c in cores))


def _one(R, cfg, run_dir, he, update, ctl, label, out, say):
    """one 200-game check of his save against a control; its line in checks.jsonl and watch.log"""
    os.makedirs(out, exist_ok=True)
    say("check update", update, "against", label, "started")
    argv = ["--he", he, "--opp", ctl, "--out", out, "--games", str(cfg.get("games", 20)), "--minutes", str(cfg.get("minutes", 10.0)),
            "--procs", str(cfg.get("procs", 8)), "--label", label]
    if cfg.get("settings"):
        argv += ["--settings", cfg["settings"]]
    if cfg.get("maps"):
        argv += ["--maps", ",".join(cfg["maps"]) if isinstance(cfg["maps"], list) else cfg["maps"]]
    s = R.main(argv)
    if s is None:
        say("check update", update, "against", label, "gave no result: see", os.path.join(out, "check.log"))
        return
    line = dict(update=update, label=label, won=s["won"], drawn=s["drawn"], lost=s["lost"], win_rate=s["win_rate"],
                frag_share=s["frag_share"], by_map=s["by_map"], control=ctl)
    with open(os.path.join(run_dir, "checks", "checks.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")
    for ln in R.summary_lines(s, label):
        say("check update", update, ln)
    if s["win_rate"] < 0.40:
        say("FLAG check update", update, "against", label, "under 40%: record {}-{} ({:.1%})".format(s["won"], s["lost"], s["win_rate"]))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    _run(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
