"""The three tests of CLAUDE.md rule 20 before a run's start, in one command, and the start save's 200-game check. Mechanical only: it
states the numbers; the go, and what they mean, are the owner's.

    python tools/run/prestart.py --run <run> [--skip-check] [--dry]

Any Python 3.11 or later with psutil runs it; the tests themselves run under the pinned interpreter (settings/interpreter.toml [where],
or QLBOT2_PY), as the start script does. It refuses at once when a training run is going on the machine (a process naming trainer30.py,
a run's check, or a run file under docs/runs/), saying which. In order:

a. the "off = identical" replay tests the run names in docs/runs/<run>/tools.toml:
       [[prestart.replay]]
       module = "tests.e30.test_identical_30e"
       args = ["{tree:4f91e25d}"]
   each run as `<pinned python> -m <module> <args>` from the repository's root; "{tree:<commit>}" is a checkout of that commit apart
   (an existing git worktree at it, else one made with `git worktree add --detach` in <repository>/../qlbot2_trees/<commit>). Passed =
   exit 0. None named: said so, nothing guessed.
b. the start script's dry run on the run's own file (tools/train30_start.sh, on Windows .ps1, -Run <run> -DryRun) with its `until` set for the dry run to
   now + 3 h (the start script refuses a stop time under an hour away) and the file's bytes put back exactly afterwards (written as
   bytes: no byte-order mark). Passed = exit 0 and "DRY RUN: every check passed".
c. two updates at full size: docs/runs/<run>/pre_start/<stamp>/accept_run.toml, the run's file with name = "<name>_accept_<stamp>",
   updates = 2 and until = now + 3 h (a stamp is yyyymmdd_HHMM: an existing folder is never reused), started by the start script
   (-RunFile, -LogFile); it waits for "update 2 done" in the test's trainer.log, or a Traceback, an Error or REFUSED, or the trainer gone
   without it. Then the test's reaper and its end check (and the trainer, if it has not exited 15 minutes after its last update) are
   stopped by their process ids: the processes whose command lines name the test's folder or the test's run file, nothing else.
d. (unless --skip-check) checks.run of the save after those two updates (the test's policy.pt) against the run's control, as the run's
   checks play it (the test folder's checks.json), on every logical core (--procs = the core count, this process's cores widened to all
   first: the trainer is gone). Why that save and not the start folder's: the trainer writes the run's own settings into the save it
   makes, so the save after two updates is the one that plays as the run will.
e. the results copied into docs/runs/<run>/pre_start/<stamp>/ (the two updates' metrics lines, the trainer's log, the reaper's log, the
   check's json and log, the dry run's output, each replay's output) and one summary printed and written there (accept_tests_summary.txt):
   each test passed or not, the check's record, and "FLAG: under 40%" when it is.
It never starts the real run. --dry prints every command and file it would make and runs and writes nothing. Nothing it starts opens a
window (CREATE_NO_WINDOW; the start script launches the trainer and the reaper hidden)."""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runfiles as RF  # noqa: E402

ROOT = RF.ROOT
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ACCEPT_UPDATES = 2
UNTIL_HOURS = 3
WAIT_UPDATES_MIN = 90          # the longest wait for the two updates (W-129: 15 minutes)
WAIT_EXIT_MIN = 15             # the longest wait for the test's trainer to exit after its last update
CHECK_LIMIT_MIN = 240          # the longest wait for the check (W-129: 47 minutes on 8 processes)
FAULT = re.compile(r"Traceback|REFUSED|\w*Error\b")


# ---------------------------------------------------------------- pure parts (tests/run_tools/test_prestart.py)

def stamp_of(now):
    return now.strftime("%Y%m%d_%H%M")


def until_of(now, hours=UNTIL_HOURS):
    return (now + datetime.timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M")


def test_name(name, stamp):
    """the test run's name: the run's own with _accept_<stamp>, so an existing folder is never met"""
    return "{}_accept_{}".format(name, stamp)


def _table_span(data, table):
    """(start, end) byte offsets of a [table]'s body in a TOML file's bytes"""
    m = re.search(rb"(?m)^[ \t]*\[" + re.escape(table.encode()) + rb"\][ \t]*(?:#[^\r\n]*)?\r?$", data)
    if not m:
        raise ValueError("no [{}] table".format(table))
    n = re.search(rb"(?m)^[ \t]*\[", data[m.end():])
    return m.end(), (m.end() + n.start() if n else len(data))


def set_value(data, table, key, literal):
    """the bytes of a TOML file with [table] key's value replaced by `literal` (a TOML literal, e.g. '"2026-12-12 10:28"' or '2');
    every other byte kept: the line's indent, its spacing, its comment, the file's line ends. Exactly one such key in the table, else
    refused."""
    a, b = _table_span(data, table)
    pat = re.compile(rb"(?m)^([ \t]*" + re.escape(key.encode()) + rb"[ \t]*=[ \t]*)(\"[^\"\r\n]*\"|[^\s#]+)")
    hits = list(pat.finditer(data, a, b))
    if len(hits) != 1:
        raise ValueError("[{}] {}: {} lines found, one expected".format(table, key, len(hits)))
    h = hits[0]
    return data[:h.start(2)] + literal.encode() + data[h.end(2):]


def newline_of(data):
    return b"\r\n" if b"\r\n" in data else b"\n"


def accept_file(data, run, name, stamp, until):
    """the test's run file from the run's own: its name, two updates, a stop time; one comment line on top says what it is"""
    out = set_value(data, "run", "name", '"{}"'.format(test_name(name, stamp)))
    out = set_value(out, "run", "updates", str(ACCEPT_UPDATES))
    out = set_value(out, "run", "until", '"{}"'.format(until))
    head = "# (tools/run/prestart.py, {}) the pre-start test's copy of docs/runs/{}/run.toml: its name, {} updates and its stop time " \
           "differ".format(stamp, run, ACCEPT_UPDATES).encode()
    return head + newline_of(data) + out


def busy(procs, own=(), me=None):
    """the processes that show a training run going on the machine: (pid, command line) of each naming trainer30.py, a run's check
    (checks.trainer_entry) or a run file under docs/runs/, but those naming one of `own` (this test's folder or file) and `me`.
    procs: [(pid, command line)]"""
    pat = re.compile(r"trainer30\.py|checks\.trainer_entry|docs[\\/]+runs[\\/]+[^\\/\"]+[\\/]+(?:[^\\/\"\s]+[\\/]+)*[^\\/\"\s]*\.toml",
                     re.I)
    own_l = [o.lower().replace("/", "\\") for o in own if o]
    out = []
    for pid, cmd in procs:
        c = (cmd or "")
        if pid == me or not c or not pat.search(c):
            continue
        if any(o in c.lower().replace("/", "\\") for o in own_l):
            continue
        out.append((pid, c))
    return out


def trainer_state(text, updates=ACCEPT_UPDATES):
    """the test trainer's log -> ("done", line) when "update <updates> done" is in it, ("fault", line) at the first Traceback / Error /
    REFUSED line, else (None, "")"""
    for ln in text.splitlines():
        if FAULT.search(ln):
            return "fault", ln.strip()
        if re.match(r"\s*update {} done\b".format(updates), ln):
            return "done", ln.strip()
    return None, ""


def path_key(p):
    """a path or a command line in one form on both systems (lower case, every separator a backslash), so a file's path is found in a
    process's command line on Linux as on Windows (3.0g G4: on Linux the test's run file was never found, the trainer read as gone)"""
    return str(p).lower().replace("/", "\\")


def runs_file(cmd, path):
    """a command line names the run file `path` (and is the trainer: trainer30.py)"""
    return "trainer30.py" in cmd and path_key(os.path.normpath(path)) in path_key(cmd)


def names_folder(name):
    """a command line naming the folder <name> as a path's part (a run named x_3_0 is not x_3_0c: tools/run/reaper.py's rule)"""
    return re.compile(r"[/\\]" + re.escape(name.lower()) + r"(?=[/\\.\"' ]|$)")


def tree_commits(args):
    return [m.group(1) for a in args for m in re.finditer(r"\{tree:([0-9a-fA-F]{6,40})\}", a)]


def fill_trees(args, trees):
    return [re.sub(r"\{tree:([0-9a-fA-F]{6,40})\}", lambda m: trees[m.group(1)], a) for a in args]


def record_line(s):
    return "{}-{} (drawn {}), win rate {:.1%}, frag share {:.1%}".format(s["won"], s["lost"], s.get("drawn", 0), s["win_rate"],
                                                                        s["frag_share"])


# ---------------------------------------------------------------- the machine

def pinned_python():
    """the pinned interpreter as the start script finds it: QLBOT2_PY, else settings/interpreter.toml [where]: Windows %USERPROFILE%/<windows>,
    Linux <the repository's root>/<linux>"""
    if os.environ.get("QLBOT2_PY"):
        return os.environ["QLBOT2_PY"]
    where = RF.load_toml(os.path.join(ROOT, "settings", "interpreter.toml"))["where"]
    if os.name != "nt":
        return os.path.join(ROOT, *where["linux"].split("/"))
    w = where["windows"]
    return os.path.join(os.environ.get("USERPROFILE", os.path.expanduser("~")), *w.split("/"))


def all_procs():
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            out.append((p.info["pid"], " ".join(p.info["cmdline"] or [])))
        except Exception:                                   # noqa: BLE001
            pass
    return out


def stop_tree(pid, say):
    import psutil
    try:
        p = psutil.Process(pid)
        kids = p.children(recursive=True)
        desc = " ".join(p.cmdline())[:200]
    except psutil.Error:
        return
    for q in kids + [p]:
        try:
            q.terminate()
        except psutil.Error:
            pass
    _, left = psutil.wait_procs(kids + [p], timeout=15)
    for q in left:
        try:
            q.kill()
        except psutil.Error:
            pass
    say("stopped {} (and {} below it): {}".format(pid, len(kids), desc))


def worktrees():
    """{commit: path} of the repository's worktrees that exist on disk"""
    out = subprocess.run(["git", "-C", ROOT, "worktree", "list", "--porcelain"], capture_output=True, text=True,
                         creationflags=NO_WINDOW).stdout
    res, path = {}, None
    for ln in out.splitlines():
        if ln.startswith("worktree "):
            path = ln[9:].strip()
        elif ln.startswith("HEAD ") and path and os.path.isdir(path) and _clean(path):
            res.setdefault(ln[5:].strip(), os.path.normpath(path))
    return res


def _clean(path):
    """a worktree with no change to a tracked file (a reference must be its commit's bytes: a worker's working copy at the same commit is not)"""
    r = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                       creationflags=NO_WINDOW)
    return r.returncode == 0 and not r.stdout.strip()


def tree_for(commit, dry, say):
    for full, path in worktrees().items():
        if full.startswith(commit.lower()):
            return path, None
    path = os.path.normpath(os.path.join(ROOT, "..", "qlbot2_trees", commit))
    cmd = ["git", "-C", ROOT, "worktree", "add", "--detach", path, commit]
    if dry:
        return path, cmd
    say("making a checkout of {} apart: {}".format(commit, " ".join(cmd)))
    r = subprocess.run(cmd, capture_output=True, text=True, creationflags=NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError("git worktree add failed: {}".format((r.stdout + r.stderr).strip()))
    return path, cmd


def start_script(args):
    """the start script's command: tools/train30_start.ps1 on Windows, tools/train30_start.sh elsewhere (the same switches)"""
    if os.name != "nt":
        return ["bash", os.path.join(ROOT, "tools", "train30_start.sh")] + args
    return ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
            os.path.join(ROOT, "tools", "train30_start.ps1")] + args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    ap.add_argument("--skip-check", action="store_true", help="leave out the 200-game check of the save after the two updates")
    ap.add_argument("--dry", action="store_true", help="print every command and file it would make; run and write nothing")
    o = ap.parse_args(argv)
    now = datetime.datetime.now()
    stamp, until = stamp_of(now), until_of(now)
    rf = RF.run_file_path(o.run)
    if not os.path.exists(rf):
        print("REFUSED: no run file {}".format(rf))
        return 1
    run_doc = RF.load_run(o.run)
    tools = RF.load_tools(o.run)
    name = run_doc["run"]["name"]
    tname = test_name(name, stamp)
    out_dir = os.path.join(RF.run_dir_docs(o.run), "pre_start", stamp)
    test_folder = os.path.normpath(os.path.join(os.path.dirname(RF.run_folder(run_doc)), tname))
    acc = os.path.join(out_dir, "accept_run.toml")
    lines = []

    def say(s=""):
        s = str(s)
        print(s, flush=True)
        lines.append(s)

    tag = "(dry: not done) " if o.dry else ""
    say("prestart of run {} ({}), {}: {}".format(o.run, name, now.strftime("%Y-%m-%d %H:%M"), "DRY: nothing runs, nothing is written"
                                                 if o.dry else "the three tests of rule 20" + ("" if o.skip_check else " and the check")))
    say("results folder: {}".format(out_dir))
    b = busy(all_procs(), own=(), me=os.getpid())
    if b:
        msg = "a training run is going on this machine: " + "; ".join("pid {}: {}".format(p, c[:220]) for p, c in b)
        if not o.dry:
            say("REFUSED: " + msg)
            return 1
        say("NOW THIS WOULD BE REFUSED: " + msg)
    else:
        say("no training run is going on this machine")
    py = pinned_python()
    say("the pinned interpreter: {}{}".format(py, "" if os.path.exists(py) else " (NOT THERE)"))
    if not os.path.exists(py) and not o.dry:
        say("REFUSED: the pinned interpreter is not there")
        return 1
    if os.path.exists(test_folder) or os.path.exists(out_dir):
        say("REFUSED: {} or {} exists already (one test a minute)".format(test_folder, out_dir))
        if not o.dry:
            return 1
    if not o.dry:
        os.makedirs(out_dir)
    results = {}

    # a. the replay tests
    reps = tools.get("prestart", {}).get("replay", [])
    say("")
    say("a. the \"off = identical\" replay tests ({}):".format(RF.tools_file_path(o.run)))
    if not reps:
        say("   the run names none (no [[prestart.replay]] in its tools.toml): none run, none guessed")
        results["replay"] = "none named"  # (said so; nothing guessed)
    ok_all = True
    for i, rp in enumerate(reps):
        trees = {}
        for c in tree_commits(rp.get("args", [])):
            path, made = tree_for(c, o.dry, say)
            trees[c] = path
            if made and o.dry:
                say("   {}would make a checkout of {} apart: {}".format(tag, c, " ".join(made)))
            elif not made:
                say("   the checkout of {}: {} (exists)".format(c, path))
        cmd = [py, "-m", rp["module"]] + fill_trees(rp.get("args", []), trees)
        log = os.path.join(out_dir, "accept_replay_{}.log".format(rp["module"].split(".")[-1]))
        say("   {}{} > {}".format(tag, " ".join(cmd), log))
        if o.dry:
            continue
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL)
        tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-1:] or [""]
        say("   {}: exit {} in {:.0f} s ({}): {}".format(rp["module"], r.returncode, time.time() - t0, "passed" if r.returncode == 0
                                                       else "FAILED", tail[0]))
        ok_all &= r.returncode == 0
    if reps and not o.dry:
        results["replay"] = "passed" if ok_all else "FAILED"

    # b. the dry run on the real run file
    say("")
    say("b. the start script's dry run on {} with until = \"{}\" for the dry run, its bytes put back after".format(rf, until))
    cmd_b = start_script(["-Run", o.run, "-DryRun"])
    log_b = os.path.join(out_dir, "accept_real_run_file_dryrun.log")
    say("   {}{} > {}".format(tag, " ".join(cmd_b), log_b))
    if not o.dry:
        orig = open(rf, "rb").read()
        with open(os.path.join(out_dir, "real_run_file_before_dryrun.toml"), "wb") as fh:
            fh.write(orig)
        try:
            with open(rf, "wb") as fh:
                fh.write(set_value(orig, "run", "until", '"{}"'.format(until)))
            r = subprocess.run(cmd_b, cwd=ROOT, capture_output=True, text=True, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL)
        finally:
            with open(rf, "wb") as fh:
                fh.write(orig)
        back = open(rf, "rb").read() == orig
        out_b = r.stdout + r.stderr
        open(log_b, "w", encoding="utf-8").write(out_b)
        ok_b = r.returncode == 0 and "DRY RUN: every check passed" in out_b
        say("   exit {}: {}; the run file put back byte for byte: {}".format(r.returncode, "passed" if ok_b else "FAILED: " + " | ".join(
            ln for ln in out_b.splitlines() if "REFUSED" in ln)[:600], "yes" if back else "NO: put it back from "
            + os.path.join(out_dir, "real_run_file_before_dryrun.toml")))
        results["dry run"] = "passed" if ok_b else "FAILED"
        if not back:
            results["dry run"] += " (the run file was NOT put back)"

    # c. two updates at full size
    say("")
    say("c. two updates at full size: {} (run folder {})".format(acc, test_folder))
    data = open(rf, "rb").read()
    acc_bytes = accept_file(data, o.run, name, stamp, until)
    say("   {}write {}: name = \"{}\", updates = {}, until = \"{}\"; every other byte the run file's".format(tag, acc, tname, ACCEPT_UPDATES,
                                                                                                         until))
    log_c = os.path.join(out_dir, "accept_start.log")
    cmd_c = start_script(["-Run", o.run, "-RunFile", acc, "-LogFile", log_c])
    say("   {}{}".format(tag, " ".join(cmd_c)))
    tlog = os.path.join(test_folder, "trainer.log")
    say("   {}wait (up to {} min) for \"update {} done\" in {}, or a Traceback / Error / REFUSED there, or its trainer gone".format(
        tag, WAIT_UPDATES_MIN, ACCEPT_UPDATES, tlog))
    say("   {}then stop, by their process ids, the test's reaper, its end check and anything else naming {} or {} (the trainer too if it "
        "has not exited {} min after its last update)".format(tag, tname, acc, WAIT_EXIT_MIN))
    passed_c = False
    if not o.dry:
        with open(acc, "wb") as fh:
            fh.write(acc_bytes)
        r = subprocess.run(cmd_c, cwd=ROOT, capture_output=True, text=True, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL)
        say("   the start script: exit {}".format(r.returncode))
        for ln in (r.stdout + r.stderr).splitlines():
            if "REFUSED" in ln or "started" in ln or "NOT" in ln:
                say("     " + ln.strip())
        state, line = (None, "")
        if r.returncode == 0:
            accl = path_key(os.path.normpath(acc))
            t0 = time.time()
            while time.time() - t0 < WAIT_UPDATES_MIN * 60:
                txt = open(tlog, encoding="utf-8", errors="replace").read() if os.path.exists(tlog) else ""
                state, line = trainer_state(txt)
                if state:
                    break
                if not any(runs_file(c, acc) for _, c in all_procs()):
                    txt = open(tlog, encoding="utf-8", errors="replace").read() if os.path.exists(tlog) else ""
                    state, line = trainer_state(txt)
                    if not state:
                        state, line = "fault", "the test's trainer is gone without \"update {} done\"".format(ACCEPT_UPDATES)
                    break
                time.sleep(20)
            if not state:
                state, line = "fault", "no \"update {} done\" within {} minutes".format(ACCEPT_UPDATES, WAIT_UPDATES_MIN)
            say("   the test's trainer: {}: {}".format(state, line))
            passed_c = state == "done"
            if passed_c:                                    # its trainer saves, starts its end check and exits
                t0 = time.time()
                while time.time() - t0 < WAIT_EXIT_MIN * 60 and any(
                        runs_file(c, acc) for _, c in all_procs()):
                    time.sleep(10)
            pat = names_folder(tname)
            mine = [(p, c) for p, c in all_procs() if p != os.getpid() and (pat.search(c.lower()) or accl in path_key(c))]
            for p, c in sorted(mine, key=lambda pc: 0 if "reaper.py" in pc[1] else 1):   # (the reaper first: it would stop the rest)
                stop_tree(p, lambda s: say("   " + s))
        results["two updates"] = "passed" if passed_c else "FAILED"
        for src, dst in (("trainer.log", "accept_trainer_2_updates.log"), (os.path.join("watch", "reaper.log"), "accept_reaper.log")):
            if os.path.exists(os.path.join(test_folder, src)):
                shutil.copyfile(os.path.join(test_folder, src), os.path.join(out_dir, dst))
        mj = os.path.join(test_folder, "metrics.jsonl")
        if os.path.exists(mj):
            n0 = json.load(open(os.path.join(test_folder, "start.json"), encoding="utf-8")).get("records", 0) \
                if os.path.exists(os.path.join(test_folder, "start.json")) else 0
            recs = open(mj, "rb").read().splitlines()[n0:]
            with open(os.path.join(out_dir, "accept_metrics_2_updates.jsonl"), "wb") as fh:
                fh.write(b"\n".join(recs) + (b"\n" if recs else b""))
            for rec in recs:
                try:
                    d = json.loads(rec)
                except ValueError:
                    continue
                pv = (d.get("d30") or {}).get("played_vs_learner_logp", {})
                say("   update {} (run-update {}): kl {}, played against learner log-probability mean {} largest {}".format(
                    d.get("update"), d.get("run_update"), d.get("kl"), pv.get("mean_err"), pv.get("max_err")))

    # d. the check of the save after the two updates
    say("")
    procs_n = os.cpu_count() or 1
    save = os.path.join(test_folder, "policy.pt")
    chk_out = os.path.join(test_folder, "prestart_check")
    say("d. the check of the save after the two updates ({}) against the run's control ({}), 200 games as the run's checks play them, "
        "--procs {} on every core".format(save, run_doc["checks"]["control"], procs_n))
    say("   (the save after two updates, not the start folder's: the trainer writes the run's own settings into the saves it makes, so "
        "this save plays as the run will)")
    if o.skip_check:
        say("   --skip-check: left out")
        results["check"] = "left out (--skip-check)"
    elif not o.dry and not passed_c:
        say("   not played: the two updates did not pass, so there is no save after them")
        results["check"] = "not played"
    else:
        if o.dry:
            cfg = {"control": os.path.normpath(os.path.join(ROOT, *run_doc["checks"]["control"].split("/"))),
                   "label": run_doc["checks"]["label"]}
            cfg.update({k: run_doc["checks"][k] for k in ("games", "minutes", "maps") if k in run_doc["checks"]})
        else:
            cfg = json.load(open(os.path.join(test_folder, "checks.json"), encoding="utf-8"))
        argv_ = ["--he", save, "--opp", cfg["control"], "--out", chk_out, "--games", str(cfg.get("games", 20)), "--minutes",
                 str(cfg.get("minutes", 10.0)), "--procs", str(procs_n), "--label", cfg.get("label") or os.path.basename(cfg["control"])]
        if cfg.get("settings"):
            argv_ += ["--settings", cfg["settings"]]
        if cfg.get("maps"):
            argv_ += ["--maps", ",".join(cfg["maps"]) if isinstance(cfg["maps"], list) else cfg["maps"]]
        cmd_d = [py, "-m", "checks.run"] + argv_
        say("   {}{}".format(tag, " ".join(cmd_d)))
        if not o.dry:
            b = busy(all_procs(), own=(tname, acc), me=os.getpid())
            if b:
                say("   NOT PLAYED: a training run is going on this machine: " + "; ".join("pid {}: {}".format(p, c[:200]) for p, c in b))
                results["check"] = "not played (the machine is busy)"
            else:
                import psutil
                every = list(range(psutil.cpu_count(logical=True)))
                psutil.Process().cpu_affinity(every)        # (its games inherit every core)
                t0 = time.time()
                env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
                with open(os.path.join(out_dir, "accept_check_stdout.txt"), "w", encoding="utf-8") as fh:
                    p = subprocess.Popen(cmd_d, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, creationflags=NO_WINDOW, env=env_,
                                         stdin=subprocess.DEVNULL)
                    try:
                        psutil.Process(p.pid).cpu_affinity(every)
                    except psutil.Error:
                        pass
                    try:
                        p.wait(timeout=CHECK_LIMIT_MIN * 60)
                    except subprocess.TimeoutExpired:
                        stop_tree(p.pid, lambda s: say("   " + s))
                        say("   the check did not end within {} minutes: stopped".format(CHECK_LIMIT_MIN))
                say("   the check: exit {} in {:.0f} min".format(p.returncode, (time.time() - t0) / 60))
                base = "accept_check_after_2_updates_vs_control_{}procs".format(procs_n)
                for src, ext in (("check.json", ".json"), ("check.log", ".log")):
                    if os.path.exists(os.path.join(chk_out, src)):
                        shutil.copyfile(os.path.join(chk_out, src), os.path.join(out_dir, base + ext))
                s = None
                if os.path.exists(os.path.join(chk_out, "check.json")):
                    s = json.load(open(os.path.join(chk_out, "check.json"), encoding="utf-8")).get("summary")
                if s:
                    results["check"] = record_line(s) + ("  FLAG: under 40%" if s["win_rate"] < 0.40 else "")
                else:
                    results["check"] = "NO RESULT (see {})".format(os.path.join(out_dir, base + ".log"))

    # e. the summary
    say("")
    say("SUMMARY of the prestart of run {} ({}); the go is the owner's:".format(o.run, stamp))
    for k in ("replay", "dry run", "two updates", "check"):
        say("  {:12s} {}".format(k, results.get(k, "(dry: not run)" if o.dry else "not run")))
    if not o.dry:
        say("  files: {}".format(out_dir))
        say("  left on disk outside git: the test's run folder {}{}".format(test_folder, " (and the checkouts apart named above)"
                                                                            if reps else ""))
        open(os.path.join(out_dir, "accept_tests_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
