"""Waits for the next thing about a running run that the owner is to be told, prints it as one event block and exits. Read-only on the
run: it looks at the run's files (size and new lines only) and the process list every 15 seconds; it never starts, stops or signals
anything. The monitoring skill (.claude/skills/monitor-run/SKILL.md) runs it in the background, then runs the report command it prints.

    python tools/run/watch.py --run <run> [--once] [--reset] [--state <file>]

The events, the first in this order when several are due (each is reported once):
  TRAINER_GONE  no python runs teacher/train/trainer30.py with docs/runs/<run>/run.toml, and the run had not reached its updates or its
                stop time
  TRACEBACK     a new line holding Traceback, Error or REFUSED in trainer.log (the lines are quoted)
  NAN           a nan or infinity in a new update record's key numbers ([readout] key) or kl, or
                d30.played_vs_learner_logp.mean_err over 1e-3 (the learner's log-probabilities against the played ones)
  ALARM         a "shown wrong by" alarm on an update's number ([[monitor.alarm]] with a metrics.jsonl path and an op) tripped by a
                new update record at an update it names (or any update)
  FLAG          a new FLAG or MAJOR line in checks/watch.log, or a new "MAJOR PROBLEM" or "FLAG" line in trainer.log (quoted); a FLAG
                line holding one of [monitor] known_flags (substrings the session judged known, each with its mark in an alarm) is
                skipped, never a MAJOR one
  CHECK         a check's result newly in checks/u<n>/check.json
  STALL         no new update for 20 minutes while the trainer runs; said again every 20 minutes the stall lasts
  RUN_END       the trainer has exited and the run is over: it reached its updates or its stop time (the end check's result is waited
                for, up to the reaper's grace, 150 minutes by default), or it ended short and its reaper has finished
  MORNING       the local time passed [monitor] morning (default 07:00) for the first time since the watch began or since the last
                morning report, and the run started before it
  HOUR          [monitor] hourly_minutes (default 60) since the last HOUR or since the watch began; never when it is 0
  START         the first look for this run (report.py --event START also counts as it)

What was already said is kept in a small file outside the run folder and outside git: <runs_dir>/_watch/<run>.json (data/runs/_watch/
3.0e.json): the offsets read in each file, the checks reported, the last hour, the last morning, the stall, the trainer seen, and every
event with its time. It is written whole (a temporary file, then a rename) before the event is printed, so a watch killed while it
waits and started again reports nothing twice and misses nothing. --reset starts the file over; --state names another file (trials).
The file is named by the run's folder under docs/runs (3.0e), never by its run folder's name: the run's reaper stops every process whose
command line names the run folder.

Exit 0 with the event block (or "NOTHING DUE" with --once); exit 2 when the run has no run.toml, no run folder or no start.json (it
never started); exit 3 when the run's end was already reported."""
import argparse
import datetime
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runfiles as RF  # noqa: E402

POLL_S = 15.0
STALL_MIN = 20.0
END_GRACE_MIN = 150.0            # tools/run/reaper.py --end-grace's default, used when the reaper's log names none
MEAN_ERR_MAX = 1e-3
PRIORITY = ["TRAINER_GONE", "TRACEBACK", "NAN", "ALARM", "FLAG", "CHECK", "STALL", "RUN_END", "MORNING", "HOUR", "START"]
TB_RE = re.compile(r"Traceback|Error|REFUSED")
STATE_VERSION = 1


class NotStarted(Exception):
    pass


class Run:
    """a run's files: docs/runs/<run>/run.toml and tools.toml, its run folder, start.json"""

    def __init__(self, run, root=RF.ROOT, folder=None):
        self.run, self.root = run, root
        if not os.path.exists(RF.run_file_path(run, root)):
            raise NotStarted("no run {}: {} does not exist".format(run, RF.run_file_path(run, root)))
        self.doc = RF.load_run(run, root)
        self.tools = RF.load_tools(run, root)
        self.mon = self.tools.get("monitor", {})
        self.ro = self.tools.get("readout", {})
        self.name = self.doc["run"]["name"]
        self.folder = folder or RF.run_folder(self.doc, root)
        if not os.path.isdir(self.folder):
            raise NotStarted("run {} never started: its run folder {} does not exist".format(run, self.folder))
        sj = os.path.join(self.folder, "start.json")
        if not os.path.exists(sj):
            raise NotStarted("run {} never started: {} has no start.json".format(run, self.folder))
        with open(sj, encoding="utf-8") as fh:
            self.records = int(json.load(fh).get("records", 0))
        self.started = os.path.getmtime(sj)
        self.updates = int(self.doc["run"]["updates"])
        self.until = self.doc["run"].get("until")
        self.check_every = int(RF.train_setting("check_every", self.doc))
        self.control = self.doc.get("checks", {}).get("label", "the control")
        self.alarms = RF.alarms(self.tools)
        self.runs_dir = os.path.normpath(os.path.join(root, *str(RF.train_setting("runs_dir", self.doc)).split("/")))

    def p(self, *a):
        return os.path.join(self.folder, *a)

    def until_ts(self):
        if not self.until:
            return None
        return datetime.datetime.strptime(self.until, "%Y-%m-%d %H:%M").timestamp()

    def check_u(self, update):
        """the check folder's number of the run's update (the trainer names it by the records before it: start.json's plus the run's)"""
        return self.records + update

    def update_of(self, u):
        return u - self.records

    def default_state(self):
        return os.path.join(self.runs_dir, "_watch", self.run + ".json")


def find_trainer(run, hint=None):
    """(pid, its start time) of the running python whose command line holds trainer30.py and the run's run.toml, or None. A known pid
    is checked first (cheap); the whole process list only when it is gone."""
    import psutil
    if hint:
        try:
            p = psutil.Process(hint[0])
            if p.create_time() == hint[1] and p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                return tuple(hint)
        except psutil.Error:
            pass
    want = "docs/runs/{}/run.toml".format(run.run).lower()
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            if not (p.info["name"] or "").lower().startswith("python"):
                continue
            c = " ".join(p.info["cmdline"] or []).replace("\\", "/").lower()
            if "trainer30.py" in c and want in c:
                return (p.info["pid"], p.info["create_time"])
        except psutil.Error:
            continue
    return None


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def hm(t):
    return time.strftime("%H:%M", time.localtime(t))


def size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def last_record(path, records):
    """(the run's own records in metrics.jsonl, the newest of them parsed or None), reading the file once"""
    lines, _ = RF.tail(path, 0)
    own = max(0, len(lines) - records)
    for ln in reversed(lines[records:]):
        try:
            return own, json.loads(ln)
        except ValueError:
            continue
    return own, None


def updates_of(rec):
    """the run's updates done when a record was written (its run_update counts from 0)"""
    return int(rec["run_update"]) + 1 if rec and rec.get("run_update") is not None else None


def check_result(run, u):
    """a check's check.json parsed, when it holds its result (a file being written does not parse: not yet)"""
    p = run.p("checks", "u{}".format(u), "check.json")
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (ValueError, OSError):
        return None
    return doc if (doc.get("summary") or {}) else None


def check_numbers(run):
    d = run.p("checks")
    if not os.path.isdir(d):
        return []
    return sorted(int(m.group(1)) for x in os.listdir(d) for m in [re.fullmatch(r"u(\d+)", x)] if m)


def reaper(run):
    """the run's reaper (watch/reaper.log, its last start's lines): {exited: time or None, done: bool, grace: minutes}"""
    out = dict(exited=None, done=False, grace=END_GRACE_MIN)
    p = run.p("watch", "reaper.log")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    k = max([i for i, ln in enumerate(lines) if "watching trainer" in ln] or [0])
    year = time.localtime().tm_year
    for ln in lines[k:]:
        m = re.search(r"end grace ([0-9.]+) min", ln)
        if m:
            out["grace"] = float(m.group(1))
        if "the trainer exited" in ln:
            try:
                out["exited"] = datetime.datetime.strptime("{} {}".format(year, ln[:14]), "%Y %m-%d %H:%M:%S").timestamp()
            except ValueError:
                out["exited"] = None
        if "done: nothing of the run is left" in ln or "has the run now" in ln:
            out["done"] = True
    return out


def morning_at(hhmm, after):
    """the first local time hh:mm strictly after `after` (seconds)"""
    h, m = (int(x) for x in hhmm.split(":"))
    d = datetime.datetime.fromtimestamp(after)
    t = d.replace(hour=h, minute=m, second=0, microsecond=0)
    if t.timestamp() <= after:
        t += datetime.timedelta(days=1)
    return t.timestamp()


def last_morning(hhmm, now):
    """the latest local time hh:mm at or before now"""
    t = morning_at(hhmm, now)
    return (datetime.datetime.fromtimestamp(t) - datetime.timedelta(days=1)).timestamp()


def new_state(run, now, finder):
    """the state of a first look: everything already in the run's files counts as seen (the START report lists it)"""
    own, rec = last_record(run.p("metrics.jsonl"), run.records)
    mj = size(run.p("metrics.jsonl"))
    tl = size(run.p("trainer.log"))
    tr = finder(run, None)
    return dict(version=STATE_VERSION, run=run.run, folder=run.folder, began=now, start_done=False,
                tl_tb=tl, tl_flag=tl, wl=size(run.p("checks", "watch.log")), mj_seen=mj, mj_nan=mj, mj_alarm=mj,
                updates_done=updates_of(rec) or 0,
                checks_done=[u for u in check_numbers(run) if check_result(run, u) is not None],
                hour_last=now, morning_last=None, stall=None, trainer=list(tr) if tr else None, gone_reported=None, gone_at=None,
                run_end_done=False, alarms_fired=[], events=[])


def load_state(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_state(path, st):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=1)
    os.replace(tmp, path)


def state_for(run, path, now, finder, reset=False):
    st = None if reset else load_state(path)
    if st is None or st.get("version") != STATE_VERSION or st.get("folder") != run.folder:
        st = new_state(run, now, finder)
    return st


def bad_number(v):
    return isinstance(v, float) and (math.isnan(v) or math.isinf(v))


def look(run, st, now, finder=find_trainer):
    """one look at the run -> (the event due or None, the state after the look). An event is a dict: kind, text, lines, check (u<n> or
    None), update; only the chosen event's changes and the quiet ones (offsets with nothing in them) enter the state"""
    st = json.loads(json.dumps(st))
    cand = {}

    # the updates done (always taken: no event of its own)
    lines, off = RF.tail(run.p("metrics.jsonl"), st["mj_seen"])
    for ln in reversed(lines):
        try:
            u = updates_of(json.loads(ln))
        except ValueError:
            continue
        if u is not None:
            st["updates_done"] = u
            break
    st["mj_seen"] = off
    upd = st["updates_done"]

    # the trainer
    tr = finder(run, st.get("trainer"))
    if tr and list(tr) != st.get("trainer"):
        if st.get("trainer") and st.get("run_end_done"):           # a new trainer after the end: the run was continued
            st["run_end_done"] = False
        st["trainer"], st["gone_reported"] = list(tr), None
    st["gone_at"] = None if tr else (st.get("gone_at") or now)
    until = run.until_ts()
    finished = upd >= run.updates or (until is not None and now >= until)
    ident = (st.get("trainer") or ["none"])[0]
    if not tr and not finished and st.get("gone_reported") != ident:
        last = (RF.tail(run.p("trainer.log"), max(0, size(run.p("trainer.log")) - 4000))[0] or [""])[-1:]
        cand["TRAINER_GONE"] = dict(text="no python runs trainer30.py with docs/runs/{}/run.toml; the run had reached {} of {} updates{}".format(
            run.run, upd, run.updates, " and its stop time is {}".format(run.until) if run.until else ""),
            lines=["trainer.log's last line: " + last[0]] if last and last[0] else [], commit=dict(gone_reported=ident))

    # trainer.log: tracebacks and errors
    lines, off = RF.tail(run.p("trainer.log"), st["tl_tb"])
    hits = [ln for ln in lines if TB_RE.search(ln) and not ln.startswith("update=")]
    if hits:
        cand["TRACEBACK"] = dict(text="{} new line(s) holding Traceback, Error or REFUSED in trainer.log".format(len(hits)), lines=hits,
                                 commit=dict(tl_tb=off))
    else:
        st["tl_tb"] = off

    # metrics.jsonl: nan, the learner's error
    lines, off = RF.tail(run.p("metrics.jsonl"), st["mj_nan"])
    hits = []
    keys = [q for p in run.ro.get("key", []) for q in RF.expand(p)] + ["kl"]
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        bad = ["{} {}".format(k, RF.get_path(rec, k)) for k in keys if bad_number(RF.get_path(rec, k))]
        me = RF.get_path(rec, "d30.played_vs_learner_logp.mean_err")
        if RF.number(me) and (me > MEAN_ERR_MAX or bad_number(me)):
            bad.append("d30.played_vs_learner_logp.mean_err {} (over {})".format(me, MEAN_ERR_MAX))
        if bad:
            hits.append("update {}: {}".format(updates_of(rec), "; ".join(bad)))
    if hits:
        cand["NAN"] = dict(text="a nan or a learner's error over {} in the update records".format(MEAN_ERR_MAX), lines=hits,
                           commit=dict(mj_nan=off))
    else:
        st["mj_nan"] = off

    # metrics.jsonl: the alarms on an update's numbers
    lines, off = RF.tail(run.p("metrics.jsonl"), st["mj_alarm"])
    hits, fired = [], []
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        u = updates_of(rec)
        for a in run.alarms:
            if a["of"] != "update" or a["op"] is None or u is None:
                continue
            key = "{}".format(a["id"]) if a["at"] == "any" else "{}@{}".format(a["id"], u)
            key += " {} {!r}".format(a["op"], a["value"])           # (W-223) the mark is part of the key: a mark the session raises fires again once
            if (a["at"] != "any" and u not in a["at"]) or key in st["alarms_fired"] or key in fired:
                continue
            j = RF.judge(a, rec)
            if j["verdict"].startswith("tripped"):
                fired.append(key)
                hits.append("update {}: alarm {}: {} = {} {} {}: {}. ({})".format(u, a["id"], a["path"], j["value"], a["op"], j["ref"],
                                                                                  j["verdict"], a["text"]))
    if hits:
        cand["ALARM"] = dict(text="{} alarm(s) tripped by the update records".format(len(hits)), lines=hits,
                             commit=dict(mj_alarm=off, alarms_fired=st["alarms_fired"] + fired))
    else:
        st["mj_alarm"] = off

    # FLAG and MAJOR lines
    wl, woff = RF.tail(run.p("checks", "watch.log"), st["wl"])
    tl, toff = RF.tail(run.p("trainer.log"), st["tl_flag"])
    hits = ["checks/watch.log: " + ln for ln in wl if "FLAG" in ln or "MAJOR" in ln]
    hits += ["trainer.log: " + ln for ln in tl if ("MAJOR PROBLEM" in ln or ln.startswith("FLAG")) and not ln.startswith("update=")]
    known = [str(k) for k in run.mon.get("known_flags", [])]  # (W-222) FLAG lines the session judged known: their text, as substrings
    hits = [h for h in hits if "MAJOR" in h or not any(k in h for k in known)]
    if hits:
        cand["FLAG"] = dict(text="{} new FLAG or MAJOR line(s)".format(len(hits)), lines=hits, commit=dict(wl=woff, tl_flag=toff))
    else:
        st["wl"], st["tl_flag"] = woff, toff

    # a check's result
    for u in check_numbers(run):
        if u in st["checks_done"]:
            continue
        doc = check_result(run, u)
        if doc is not None:
            s = doc["summary"]
            cand["CHECK"] = dict(text="the check at update {} (checks/u{}) has its result: {}-{}, win rate {:.1%}".format(
                run.update_of(u), u, s.get("won"), s.get("lost"), s.get("win_rate", 0)), lines=[], check="u{}".format(u),
                commit=dict(checks_done=st["checks_done"] + [u]))
            break

    # a stall
    if tr:
        prog = max(x for x in (tr[1], mtime(run.p("metrics.jsonl")) if upd > 0 else None, run.started) if x is not None)
        k = st["stall"]["count"] if st.get("stall") and abs(st["stall"]["since"] - prog) < 1 else 0
        if now - prog >= STALL_MIN * 60 * (k + 1):
            cand["STALL"] = dict(text="no new update for {:.0f} minutes while the trainer runs (the last: update {} at {})".format(
                (now - prog) / 60, upd, stamp(prog)), lines=[], commit=dict(stall=dict(since=prog, count=k + 1)))

    # the run's end
    if not tr and not st.get("run_end_done"):
        rp = reaper(run)
        exited = rp["exited"] or st["gone_at"]
        end_u = run.check_u(upd)
        has_end = check_result(run, end_u) is not None
        why = None
        if finished:
            how = "it reached its {} updates".format(run.updates) if upd >= run.updates else "its stop time {} passed".format(run.until)
            if has_end:
                why = "{}; the end check (checks/u{}) has its result".format(how, end_u)
            elif rp["done"]:
                why = "{}; the reaper has finished, the end check (checks/u{}) has no result".format(how, end_u)
            elif now - exited >= rp["grace"] * 60:
                why = "{}; the end check (checks/u{}) has no result {:.0f} minutes after the trainer exited".format(how, end_u, rp["grace"])
        elif st.get("gone_reported") == ident and (rp["done"] or now - exited >= rp["grace"] * 60):
            why = "it ended short, at {} of {} updates; the trainer is gone and the run's reaper has finished".format(upd, run.updates)
        if why:
            cand["RUN_END"] = dict(text=why, lines=[], commit=dict(run_end_done=True))

    # the morning report
    mo = run.mon.get("morning", "07:00")
    m_at = morning_at(mo, st.get("morning_last") or st["began"])
    if now >= m_at and run.started < m_at:
        cand["MORNING"] = dict(text="the morning report ({})".format(mo), lines=[], commit=dict(morning_last=last_morning(mo, now)))

    # the hourly line
    hm = float(run.mon.get("hourly_minutes", 60))             # 0: no hourly line (the owner's standing plan, W-222: nothing between events)
    if hm > 0 and now - st["hour_last"] >= hm * 60:
        cand["HOUR"] = dict(text="the hourly line", lines=[], commit=dict(hour_last=now))

    if not st.get("start_done"):
        cand["START"] = dict(text="the watch's first look at the run", lines=[], commit=dict(start_done=True))

    for kind in PRIORITY:
        if kind in cand:
            c = cand[kind]
            st.update(c["commit"])
            ev = dict(kind=kind, time=now, update=upd, text=c["text"], lines=c["lines"], check=c.get("check"))
            st["events"].append(ev)
            return ev, st
    return None, st


def block(run, ev, state_arg):
    """the event as printed: its name, when, what, and the report command to run"""
    cmd = "python tools/run/report.py --run {} --event {}".format(run.run, ev["kind"])
    if ev.get("check"):
        cmd += " --check " + ev["check"]
    if state_arg:
        cmd += " --state " + state_arg
    out = ["EVENT {}{}".format(ev["kind"], " " + ev["check"] if ev.get("check") else ""),
           "{}, update {} of {}: {}".format(stamp(ev["time"]), ev["update"], run.updates, ev["text"])]
    out += ["  " + ln for ln in ev["lines"][:20]]
    if len(ev["lines"]) > 20:
        out.append("  ({} more lines)".format(len(ev["lines"]) - 20))
    out.append("report: " + cmd + " --log")
    return "\n".join(out)


def main(argv=None, clock=time.time, finder=find_trainer, sleep=time.sleep):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    ap.add_argument("--once", action="store_true", help="one look: the event due, or NOTHING DUE")
    ap.add_argument("--reset", action="store_true", help="start the watch's state over")
    ap.add_argument("--state", default="", help="the state file (default <runs_dir>/_watch/<run>.json)")
    ap.add_argument("--root", default=RF.ROOT, help=argparse.SUPPRESS)
    o = ap.parse_args(argv)
    try:
        run = Run(o.run, o.root)
    except NotStarted as e:
        print("NOT STARTED: {}".format(e))
        return 2
    path = o.state or run.default_state()
    st = state_for(run, path, clock(), finder, o.reset)
    if st.get("run_end_done"):
        ends = [e for e in st["events"] if e["kind"] == "RUN_END"]
        print("RUN ENDED: the run's end was reported at {}; nothing more to watch".format(stamp(ends[-1]["time"]) if ends else "?"))
        save_state(path, st)
        return 3
    while True:
        ev, st2 = look(run, st, clock(), finder)
        if ev is not None:
            save_state(path, st2)
            print(block(run, ev, o.state))
            sys.stdout.flush()
            return 0
        if st2 != st:
            save_state(path, st2)
        st = st2
        if o.once:
            print("NOTHING DUE at {}: update {} of {}".format(stamp(clock()), st["updates_done"], run.updates))
            return 0
        sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main())
