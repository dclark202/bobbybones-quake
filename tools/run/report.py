"""The text to post in the monitoring chat for one event of a running run (tools/run/watch.py says which), in GitHub markdown, ready
as it is: the model that runs it posts it unchanged. Read-only on the run; the numbers come from readout.py's readers (one reader) and
the watch's state (the events already said). It ends with the report: no advice, no next steps.

    python tools/run/report.py --run <run> --event START|CHECK|HOUR|MORNING|RUN_END|FLAG|TRACEBACK|STALL|TRAINER_GONE|NAN|ALARM
                               [--check u<n>] [--state <file>] [--log] [--folder <run folder>]

  START         what plays, the update it is on and when it started, the end rule, the next check, whether the trainer runs, the checks
                and flags so far; it also opens the watch's state when there is none (so the watch's first look does not say it again)
  CHECK         one check (the last with a result, or --check u<n>): the record and win rate against the control ("MAJOR: under 40%"
                and [monitor] expect when under 40%), frag share, the maps, both seats side by side ([readout] check), the key numbers
                since the last check, the alarms read at this update
  HOUR          one line: the time, the update, the training minutes, what plays at this update, the last check, the key numbers
  MORNING       one page: every check, the trends, every event the watch said, the alarms, what to look at first, where the run is
  RUN_END       the same page, with how the run ended
  FLAG, TRACEBACK, STALL, TRAINER_GONE, NAN, ALARM   the watch's last event of that kind: its lines quoted, the update and the time

--log appends the text to docs/runs/<run>/MONITOR.md under a dated heading (the session's log of what it posted). --folder reads
another run folder of the same run's files (e.g. a pre-start's), for trials.

    python tools/run/report.py --run <run> --append-note <file> [--event <EVENT>]

appends the monitoring session's own reading (its "reading against the card", written to <file> with its editor; "-" reads stdin) to
docs/runs/<run>/MONITOR.md under a dated heading naming the event it reads ("NOTE" when none is given), as it is. Nothing else is read
or written."""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as R  # noqa: E402
import runfiles as RF  # noqa: E402
import watch as W  # noqa: E402

sys.path.insert(0, os.path.join(RF.ROOT, "teacher", "train"))
import settings30  # noqa: E402  (the schedules' clock, as the trainer reads it)

EVENTS = ["START", "CHECK", "HOUR", "MORNING", "RUN_END", "FLAG", "TRACEBACK", "STALL", "TRAINER_GONE", "NAN", "ALARM"]
STANDING = "Nothing was stopped or changed; a stop or resume is the owner's word."
WEAPONS = "lg lightning, rl rockets, rg rail, mg machine gun, sg shotgun, gl grenades, pg plasma"


def pct(v):
    return "{:.1%}".format(v) if RF.number(v) else "-"


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def quote(lines, most=12):
    """the lines as they are, in a code block (a markdown quote would run them into one line)"""
    if not lines:
        return []
    out = ["```"] + [ln.replace("```", "'''")[:400] for ln in lines[:most]]
    if len(lines) > most:
        out.append("({} more lines)".format(len(lines) - most))
    return out + ["```"]


class View:
    """what a report reads: the run, its own update records, its checks, the trainer, the watch's state"""

    def __init__(self, run, st, now, finder=W.find_trainer):
        self.run, self.st, self.now = run, st or {}, now
        mj = run.p("metrics.jsonl")
        recs = R.read_records(mj, max(0, run.records - 1)) if os.path.exists(mj) else []
        self.start_rec = recs[0] if (recs and run.records > 0) else None
        self.own = recs[1:] if run.records > 0 else recs
        self.by_update = {W.updates_of(r): r for r in self.own if W.updates_of(r) is not None}
        self.upd = max(self.by_update) if self.by_update else 0
        self.checks = [(u, W.check_result(run, u)) for u, _ in R.check_folders(run.folder)]
        self.done_checks = [(u, d) for u, d in self.checks if d is not None]
        self.trainer = finder(run, (self.st or {}).get("trainer"))

    def last(self):
        return self.own[-1] if self.own else None

    def minutes_run(self):
        last = self.last()
        if not last or not self.start_rec or not RF.number(last.get("minutes")) or not RF.number(self.start_rec.get("minutes")):
            return None
        return last["minutes"] - self.start_rec["minutes"]

    def plays_at(self, upd):
        """the schedules' values at the run-update being played (n updates done: the rollout of run-update n)"""
        sch = self.run.doc.get("schedule", [])
        if not sch:
            return "every value as at the start (no schedule)"
        return ", ".join("{} {}".format(s["name"], R.fmt(settings30.value_at(s, upd))) for s in sch)

    def next_check(self):
        n = (self.upd // self.run.check_every + 1) * self.run.check_every
        if self.upd >= self.run.updates:
            return "none: the run has done its {} updates (the end check is checks/u{})".format(
                self.run.updates, self.run.check_u(self.run.updates))
        if n > self.run.updates:
            return "at the end (update {}, checks/u{})".format(self.run.updates, self.run.check_u(self.run.updates))
        return "at update {} (checks/u{})".format(n, self.run.check_u(n))

    def trainer_line(self):
        if self.trainer:
            return "alive (python pid {}, running since {})".format(self.trainer[0], W.stamp(self.trainer[1])[:16])
        return "**not running** (no python runs trainer30.py with docs/runs/{}/run.toml)".format(self.run.run)

    def last_check(self):
        if not self.done_checks:
            return None
        return self.done_checks[-1]

    def check_record(self, u, doc):
        s = doc["summary"]
        return "update {}: {}-{} ({})".format(self.run.update_of(u), s.get("won"), s.get("lost"), pct(s.get("win_rate")))

    def keys(self):
        return R.columns(self.run.ro.get("key", []))

    def key_values(self, rec):
        return "; ".join("{} {}".format(k, R.fmt(RF.get_path(rec or {}, k))) for k in self.keys()) or "(the run declares no key numbers)"

    def games(self):
        c = self.run.doc.get("checks", {})
        return int(c.get("games", 20)) * (len(c["maps"]) if c.get("maps") else 10)


# ---- the alarms ----

def alarm_at_check(v, a, u):
    """an alarm read at the check u (a check's number: on that check; an update's number: on the update's record, or for "any" on every
    record since the check before) -> (the number shown, the verdict)"""
    upd = v.run.update_of(u)
    if a["of"] == "check" or a["path"] is None:
        doc = dict(v.checks).get(u)
        j = RF.judge(a, doc)
        return shown(a, j), j["verdict"]
    if a["at"] != "any":
        rec = v.by_update.get(upd)
        if rec is None:
            return "-", "cannot be read: no record of update {}".format(upd)
        j = RF.judge(a, rec)
        return shown(a, j), j["verdict"]
    before = [x for x, d in v.done_checks if x < u]
    lo = v.run.update_of(before[-1]) + 1 if before else 1
    return over_updates(v, a, lo, upd)


def over_updates(v, a, lo, hi):
    """an "any update" alarm on an update's number over the records of updates lo..hi"""
    js = [(x, RF.judge(a, v.by_update[x])) for x in range(lo, hi + 1) if x in v.by_update]
    if not js:
        return "-", "cannot be read: no record of updates {} to {}".format(lo, hi)
    tripped = [(x, j) for x, j in js if j["verdict"].startswith("tripped")]
    if tripped:
        return ", ".join("update {}: {}".format(x, R.fmt(j["value"])) for x, j in tripped[:5]) + (
            " (and {} more)".format(len(tripped) - 5) if len(tripped) > 5 else ""), "tripped"
    readable = [j for _, j in js if not j["verdict"].startswith("cannot")]
    if not readable:
        return "-", js[-1][1]["verdict"]
    return "updates {} to {}, the last {}".format(lo, hi, R.fmt(readable[-1]["value"])), "not tripped"


def shown(a, j):
    if j["value"] is RF.MISSING and j["ref"] is RF.MISSING:
        return "-"
    s = "{} {}".format(a["path"], R.fmt(j["value"]))
    if a["op"]:
        s += " {} {}".format(a["op"], R.fmt(j["ref"]) if not isinstance(a["value"], str) else "{} {}".format(a["value"], R.fmt(j["ref"])))
    elif j["ref"] is not RF.MISSING and j["ref"] is not None:
        s += "; {} {}".format(a["value"], R.fmt(j["ref"]))
    return s


def alarm_lines(v, u):
    """the alarms that name this check's update or any update, each with its number and verdict"""
    upd = v.run.update_of(u)
    out = []
    for a in v.run.alarms:
        if a["at"] != "any" and upd not in a["at"]:
            continue
        num, verdict = alarm_at_check(v, a, u)
        out.append("- ({}) {}: {}. **{}**".format(a["id"], a["text"], num, verdict) if verdict.startswith("tripped") else
                   "- ({}) {}: {}. {}".format(a["id"], a["text"], num, verdict))
    return out


def alarm_rows(v):
    """every alarm at every update it names (or, for "any", over every check or update so far): [(alarm, at, number, verdict)]"""
    rows = []
    for a in v.run.alarms:
        if a["at"] != "any":
            for x in a["at"]:
                if x > v.upd:
                    rows.append((a, "update {}".format(x), "-", "not yet: update {} not reached".format(x)))
                    continue
                u = v.run.check_u(x)
                if (a["of"] == "check" or a["path"] is None) and dict(v.checks).get(u) is None:
                    rows.append((a, "update {}".format(x), "-", "not yet: the check at update {} has no result".format(x)))
                    continue
                num, verdict = alarm_at_check(v, a, u)
                rows.append((a, "update {}".format(x), num, verdict))
        elif a["of"] == "update" and a["path"] is not None:
            num, verdict = over_updates(v, a, 1, v.upd)
            rows.append((a, "any update", num, verdict))
        else:
            if not v.done_checks:
                rows.append((a, "every check", "-", "not yet: no check has a result"))
            for u, _ in v.done_checks:
                num, verdict = alarm_at_check(v, a, u)
                rows.append((a, "update {}".format(v.run.update_of(u)), num, verdict))
    return rows


# ---- the reports ----

def start(v):
    run = v.run
    out = ["**Watching {} ({}): update {} of {}, started {}.**".format(run.run, run.name, v.upd, run.updates, W.stamp(run.started)[:16]),
           "- Trainer: {}.".format(v.trainer_line()),
           "- What plays: {}. At this update: {}.".format(run.mon.get("clock") or "the schedules of run.toml", v.plays_at(v.upd)),
           "- Ends at {} updates{}, whichever comes first.".format(run.updates, " or at {}".format(run.until) if run.until else ""),
           "- Checks: {} games every {} updates and at the end against {}; the next {}.".format(
               v.games(), run.check_every, run.control, v.next_check())]
    if run.mon.get("expect"):
        out.append("- Expected: {}.".format(run.mon["expect"].rstrip(".")))
    if v.done_checks:
        out.append("- Checks so far: " + "; ".join(v.check_record(u, d) for u, d in v.done_checks) + ".")
    else:
        out.append("- Checks so far: none.")
    fl = R.flag_lines(run.folder)
    tb = 0
    if os.path.exists(run.p("trainer.log")):
        with open(run.p("trainer.log"), encoding="utf-8", errors="replace") as fh:
            tb = sum(1 for ln in fh if W.TB_RE.search(ln) and not ln.startswith("update="))
    out.append("- FLAG or MAJOR lines in checks/watch.log so far: {}; lines holding Traceback, Error or REFUSED in trainer.log so far: {}.".format(
        len(fl), tb))
    out += quote(fl, 6)
    out.append("- Reported here: every check at once, anything wrong at once, a line every {} minutes, a morning report at {}.".format(
        run.mon.get("hourly_minutes", 60), run.mon.get("morning", "07:00")))
    return "\n".join(out)


def seat_table(v, doc):
    rows = []
    for e in v.run.ro.get("check", []):
        i, j = e.find("{"), e.find("}")
        if i >= 0 and [c.strip() for c in e[i + 1:j].split(",")] == ["he", "opponent"]:
            for rest in RF.expand(e[j + 1:]):
                rows.append([rest.lstrip(".").replace("weapons_by_round.", ""),
                             R.fmt(RF.get_path(doc, e[:i] + "he" + rest)), R.fmt(RF.get_path(doc, e[:i] + "opponent" + rest))])
        else:
            for q in RF.expand(e):
                rows.append([q, R.fmt(RF.get_path(doc, q)), ""])
    return md_table(["", "he", "the opponent ({})".format(v.run.control)], rows) if rows else []


def check(v, cu=None):
    run = v.run
    if cu:
        u = int(cu.lstrip("u"))
        doc = dict(v.checks).get(u)
        if doc is None:
            return "**No result for check {}** ({}).".format(cu, run.p("checks", cu, "check.json"))
    else:
        if not v.done_checks:
            return "**No check has a result yet.**"
        u, doc = v.done_checks[-1]
    s = doc["summary"]
    upd = run.update_of(u)
    wr = s.get("win_rate", 0)
    out = ["**Check at update {}: {}-{} ({}) against {}**".format(upd, s.get("won"), s.get("lost"), pct(wr), run.control)]
    if RF.number(wr) and wr < 0.4:
        out.append("**MAJOR: under 40%.**")
        if run.mon.get("expect"):
            out.append("Expected: {}.".format(run.mon["expect"].rstrip(".")))
    out.append("")
    out.append("His frag share: {} of the frags in {} games ({} drawn); checks/u{}.".format(
        pct(s.get("frag_share")), (s.get("won") or 0) + (s.get("lost") or 0) + (s.get("drawn") or 0), s.get("drawn", 0), u))
    if s.get("by_map"):
        out.append("")
        rows = []
        for m, val in s["by_map"].items():
            parts = str(val).split()
            rows.append([m, parts[0], parts[1] if len(parts) > 1 else "-"])
        out += md_table(["map", "record", "his frag share"], rows)
    st = seat_table(v, doc)
    if st:
        out += ["", "Both seats ({}):".format(WEAPONS), ""] + st
    before = [x for x, _ in v.done_checks if x < u]
    lo = run.update_of(before[-1]) if before else min(v.by_update or [0])
    a, b = v.by_update.get(lo), v.by_update.get(upd)
    if v.keys():
        out.append("")
        out.append("Since {} {}: ".format("the check at update" if before else "update", lo) + "; ".join(
            "{} {} to {}".format(k, R.fmt(RF.get_path(a or {}, k)), R.fmt(RF.get_path(b or {}, k))) for k in v.keys()) + ".")
    al = alarm_lines(v, u)
    if al:
        out += ["", "The card's \"shown wrong by\" lines at update {}:".format(upd)] + al
    return "\n".join(out)


def hour(v):
    last = v.last_check()
    mr = v.minutes_run()
    return "`{}` update {} of {}; {} training minutes in this run; plays: {}; last check: {}; {}.".format(
        W.stamp(v.now)[:16], v.upd, v.run.updates, "{:.0f}".format(mr) if mr is not None else "-", v.plays_at(v.upd),
        "{} vs {}".format(v.check_record(*last), v.run.control) if last else "none yet", v.key_values(v.last()))


def followed(v, ev):
    """what came after an event: the updates done since, the next check's record"""
    out = []
    if v.upd > (ev.get("update") or 0):
        out.append("updates went on to {}".format(v.upd))
    else:
        out.append("no update since")
    nxt = [(u, d) for u, d in v.done_checks if (W.mtime(v.run.p("checks", "u{}".format(u), "check.json")) or 0) > ev["time"]]
    if nxt:
        out.append("the next check " + v.check_record(*nxt[0]))
    return "; ".join(out)


def page(v, kind):
    run = v.run
    out = []
    if kind == "RUN_END":
        ends = [e for e in v.st.get("events", []) if e["kind"] == "RUN_END"]
        how = ends[-1]["text"] if ends else ("it reached its {} updates".format(run.updates) if v.upd >= run.updates else
                                             "the trainer is {}".format("alive" if v.trainer else "gone"))
        out.append("**Run end: {} at update {} of {}, {}: {}.**".format(run.run, v.upd, run.updates, W.stamp(v.now)[:16], how))
    else:
        out.append("**Morning report {}: {} at update {} of {}.**".format(W.stamp(v.now)[:16], run.run, v.upd, run.updates))
    out.append("")
    if v.done_checks:
        rows = []
        for u, d in v.done_checks:
            s = d["summary"]
            ws = ["/".join(pct(RF.get_path(d, "summary.seats.{}.weapons_by_round.real game.frag_share.{}".format(seat, w)))
                           for w in ("rg", "rl", "lg")) for seat in ("he", "opponent")]
            rows.append([run.update_of(u), "{}-{}".format(s.get("won"), s.get("lost")), pct(s.get("win_rate")), pct(s.get("frag_share"))] + ws)
        out += ["Every check against {}:".format(run.control), ""] + md_table(
            ["update", "record", "win", "his frag share", "his frag share rail/rockets/lightning",
             "the opponent's rail/rockets/lightning"], rows)
        tc = R.columns(run.ro.get("check_trend", []))
        if tc:
            out += ["", "His numbers across the checks:", ""] + md_table(
                [""] + ["update {}".format(run.update_of(u)) for u, _ in v.done_checks],
                [[c.replace("summary.seats.", "").replace("weapons_by_round.", "")] + [R.fmt(RF.get_path(d, c)) for _, d in v.done_checks]
                 for c in tc])
    else:
        out.append("No check has a result yet.")
    if v.keys() and v.by_update:
        cols = sorted(set([min(v.by_update)] + [run.update_of(u) for u, _ in v.done_checks if run.update_of(u) in v.by_update]
                          + [v.upd]))
        out += ["", "The key numbers across the updates:", ""] + md_table(
            [""] + ["update {}".format(x) for x in cols], [[k] + [R.fmt(RF.get_path(v.by_update[x], k)) for x in cols] for k in v.keys()])
    evs = [e for e in v.st.get("events", []) if e["kind"] in ("FLAG", "TRACEBACK", "STALL", "TRAINER_GONE", "NAN", "ALARM")]
    out.append("")
    if evs:
        out += ["What the watch reported:", ""] + md_table(
            ["time", "event", "update", "what", "then"],
            [[W.stamp(e["time"])[5:16], e["kind"], e.get("update"),
              ((e["lines"][0] if e.get("lines") else e["text"])[:160]).replace("|", "\\|"), followed(v, e)] for e in evs])
    else:
        out.append("The watch reported no FLAG, MAJOR, Traceback, stall, nan, alarm or lost trainer{}.".format(
            " since {}".format(W.stamp(v.st["began"])[:16]) if v.st.get("began") else ""))
    rows = alarm_rows(v)
    if rows:
        out += ["", "The card's \"shown wrong by\" lines:", ""] + md_table(
            ["", "line", "read at", "the number", "verdict"],
            [[a["id"], a["text"].replace("|", "\\|"), at, str(num).replace("|", "\\|"),
              "**{}**".format(vd) if vd.startswith("tripped") else vd] for a, at, num, vd in rows])
    out += ["", "What to look at first:"]
    tripped = [(a, at, num) for a, at, num, vd in rows if vd.startswith("tripped")]
    if tripped:
        out += ["- ({}) {} ({}: {})".format(a["id"], a["text"], at, num) for a, at, num in tripped]
    else:
        out += ["- no alarm tripped; the largest movers:"] + ["  - " + m for m in movers(v)]
    if kind == "MORNING" and v.trainer:
        out += ["", "Now: update {} of {}; the trainer {}; the next check {}.".format(v.upd, run.updates, v.trainer_line(), v.next_check())]
    elif kind == "MORNING":
        out += ["", "Now: update {} of {}; the trainer {}.".format(v.upd, run.updates, v.trainer_line())]
    return "\n".join(out)


def movers(v, most=3):
    """the numbers that moved most, relative to where they began: his check trend numbers from the first check to the last, or with
    fewer than two checks the key numbers from the first update to the last"""
    if len(v.done_checks) >= 2:
        (u0, a), (u1, b) = v.done_checks[0], v.done_checks[-1]
        cols, where = R.columns(v.run.ro.get("check_trend", [])), "the checks at updates {} and {}".format(v.run.update_of(u0),
                                                                                                          v.run.update_of(u1))
    elif v.by_update:
        a, b = v.by_update[min(v.by_update)], v.by_update[v.upd]
        cols, where = v.keys(), "updates {} and {}".format(min(v.by_update), v.upd)
    else:
        return ["nothing to compare yet"]
    ch = []
    for c in cols:
        x, y = RF.get_path(a, c), RF.get_path(b, c)
        if RF.number(x) and RF.number(y):
            ch.append((abs(y - x) / max(abs(x), 1e-9), c, x, y))
    ch.sort(key=lambda t: -t[0])
    return ["{} {} to {} (between {})".format(c, R.fmt(x), R.fmt(y), where) for _, c, x, y in ch[:most]] or ["nothing to compare yet"]


def alert(v, kind):
    evs = [e for e in v.st.get("events", []) if e["kind"] == kind]
    if not evs:
        return "**{}**: no {} event in the watch's state ({}).".format(kind, kind, v.st.get("_path", "none"))
    e = evs[-1]
    out = ["**{}** {}, update {} of {}: {}.".format(kind, W.stamp(e["time"])[:16], e.get("update"), v.run.updates, e["text"])]
    out += quote(e.get("lines") or [])
    out.append(STANDING)
    return "\n".join(out)


def text_for(v, event, cu=None):
    if event == "START":
        return start(v)
    if event == "CHECK":
        return check(v, cu)
    if event == "HOUR":
        return hour(v)
    if event in ("MORNING", "RUN_END"):
        return page(v, event)
    return alert(v, event)


def log(run, event, text, now, root=RF.ROOT):
    p = os.path.join(RF.run_dir_docs(run.run, root), "MONITOR.md")
    new = not os.path.exists(p)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        if new:
            fh.write("# {} monitor log\n".format(run.run))
        fh.write("\n## {} {} (tools/run/report.py)\n\n{}\n".format(W.stamp(now)[:16], event, text))


def append_note(run, event, text, now, root=RF.ROOT):
    """the session's own text appended to docs/runs/<run>/MONITOR.md under its own dated heading -> the file's path"""
    d = RF.run_dir_docs(run, root)
    if not os.path.isdir(d):
        raise FileNotFoundError("no run {}: {} does not exist".format(run, d))
    p = os.path.join(d, "MONITOR.md")
    new = not os.path.exists(p)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        if new:
            fh.write("# {} monitor log\n".format(run))
        fh.write("\n## {} {} (the monitoring session's reading against the card)\n\n{}\n".format(W.stamp(now)[:16], event or "NOTE",
                                                                                                 text.strip("\n")))
    return p


def main(argv=None, clock=time.time, finder=W.find_trainer):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    ap.add_argument("--event", choices=EVENTS, help="the event to report (with --append-note: the event the note reads)")
    ap.add_argument("--append-note", default="", help="append this file's text (- for stdin) to docs/runs/<run>/MONITOR.md as the "
                                                       "session's own reading; nothing else is done")
    ap.add_argument("--check", default="", help="with CHECK: the check, e.g. u265 (default: the last with a result)")
    ap.add_argument("--state", default="", help="the watch's state file (default <runs_dir>/_watch/<run>.json)")
    ap.add_argument("--log", action="store_true", help="also append the text to docs/runs/<run>/MONITOR.md")
    ap.add_argument("--folder", default="", help="another run folder of the run's files (trials)")
    ap.add_argument("--root", default=RF.ROOT, help=argparse.SUPPRESS)
    o = ap.parse_args(argv)
    if o.append_note:
        if o.append_note == "-":
            text = sys.stdin.read()
        else:
            with open(o.append_note, encoding="utf-8-sig") as fh:
                text = fh.read()
        if not text.strip():
            print("NOT APPENDED: {} is empty".format(o.append_note))
            return 1
        p = append_note(o.run, o.event, text, clock(), o.root)
        print("appended {} lines to {}".format(len(text.strip("\n").splitlines()), p))
        return 0
    if not o.event:
        ap.error("--event is required (or --append-note)")
    try:
        run = W.Run(o.run, o.root, o.folder or None)
    except W.NotStarted as e:
        print("NOT STARTED: {}".format(e))
        return 2
    now = clock()
    path = o.state or run.default_state()
    st = W.load_state(path)
    if o.event == "START" and (st is None or not st.get("start_done")):
        st = W.state_for(run, path, now, finder)
        st["start_done"] = True
        st["events"].append(dict(kind="START", time=now, update=st["updates_done"], text="report.py --event START", lines=[], check=None))
        W.save_state(path, st)
    st = dict(st or {}, _path=path)
    text = text_for(View(run, st, now, finder), o.event, o.check or None)
    print(text)
    if o.log:
        log(run, o.event, text, now, o.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
