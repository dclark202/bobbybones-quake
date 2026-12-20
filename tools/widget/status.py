"""What the desktop widget (tools/widget/package, a KDE Plasma 6 widget) shows of a training run, printed as one line of JSON. Read-only on
the run: it reads the run's files and the process list, and never starts, stops, signals or writes anything.

    python tools/widget/status.py [<run>]        # without a name: the run whose trainer is alive, else the one with the newest record

The states: training; stalled (the trainer lives, no update for 30 minutes); stopped (tools/train30_stop.sh was used: it leaves
<runs_dir>/_watch/<run>.stopped); failed (the trainer is gone, short of its updates and its stop time, and nobody stopped it); finished.
The alarm line: the latest check or one of the last 10 updates trips an alarm of the run's tools.toml, or the end of trainer.log holds a
traceback or a MAJOR line.
The run's words come from its tools.toml: [widget] about = "Rocket exploiter", against = "3.0d" (either may be missing)."""
import collections
import datetime
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
import runfiles as RF  # noqa: E402
import watch as W  # noqa: E402

STALL_MIN = 30.0
RECENT = 10                  # an update's alarm stays this many updates
FEW_SHOTS = 100              # a hit rate from fewer shots is greyed out
MAPS = dict(bloodrun="Blood Run", lostworld="Lost World", furiousheights="Furious Heights")
OP_WORDS = {"<": "under", "<=": "at most", ">": "over", ">=": "at least", "==": "equal to", "!=": "not"}


def day(t):
    d = datetime.datetime.fromtimestamp(t)
    return "{} {}".format(d.strftime("%a %b"), d.day)


def clock(t):
    return datetime.datetime.fromtimestamp(t).strftime("%I:%M %p").lstrip("0")


def span(minutes):
    m = max(0, round(minutes))
    return "{} min".format(m) if m < 100 else "{} h".format(round(m / 60))


def records(run):
    """(the run's first own record, its last ones, oldest first): metrics.jsonl's lines after the start save's"""
    first, last = None, collections.deque(maxlen=RECENT + 1)
    try:
        with open(run.p("metrics.jsonl"), "rb") as fh:
            for i, ln in enumerate(fh):
                if i < run.records or not ln.endswith(b"\n"):
                    continue
                first = first or ln
                last.append(ln)
    except OSError:
        pass
    out = []
    for ln in last:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return (json.loads(first) if first else None), out


def alarm_words(a, j, u):
    v, ref = j["value"], j["ref"]
    if a["path"] == "summary.win_rate":
        return "Win rate {} {:.0%} at update {}".format(OP_WORDS[a["op"]], ref, u)
    return "{} is {:.3g}, {} {:.3g}, at update {}".format(a["path"].split(".", 1)[-1], v, OP_WORDS[a["op"]], ref, u)


def alarm(run, recs, check, check_u):
    """the one line to show, or None"""
    for a in run.alarms:
        if a["of"] == "check" and check and (a["at"] == "any" or check_u in a["at"]):
            j = RF.judge(a, check)
            if j["verdict"].startswith("tripped"):
                return alarm_words(a, j, check_u)
    try:
        with open(run.p("trainer.log"), "rb") as fh:
            fh.seek(max(0, W.size(run.p("trainer.log")) - 65536))
            for ln in fh.read().decode("utf-8", "replace").splitlines()[:0:-1]:
                if not ln.startswith("update=") and ("Traceback" in ln or "MAJOR PROBLEM" in ln):
                    return "The trainer's log holds an error" if "Traceback" in ln else ln[:90]
    except OSError:
        pass
    for rec in reversed(recs[-RECENT:]):
        u = W.updates_of(rec)
        for a in run.alarms:
            if a["of"] == "update" and a["op"] and (a["at"] == "any" or u in a["at"]):
                j = RF.judge(a, rec)
                if j["verdict"].startswith("tripped"):
                    return alarm_words(a, j, u)
    return None


def weapons(he):
    w = he.get("weapons") or {}
    dealt = collections.Counter()
    for band in ((he.get("fights") or {}).get("damage_dealt_a_minute") or {}).values():
        dealt.update(band)
    total = sum(dealt.values())
    get = lambda part, k: (w.get(part) or {}).get(k)  # noqa: E731
    return [dict(name=n, frags=get("frag_share", k), hit=get("hit_rate", k), damage=dealt[k] / total if total else None,
                 hand=get("in_hand", k), few=(get("shots_counted", k) or 0) < FEW_SHOTS)
            for n, k in (("Rockets", "rl"), ("Lightning", "lg"), ("Rail", "rg"))]


def items(doc):
    """his part of what the two picked up"""
    f = (((doc["summary"].get("seats") or {}).get("he") or {}).get("fights")) or {}
    y = [sum(((m.get(s) or {}).get("yellow_per_min") or 0) * m.get("games", 0) for m in doc.get("maps", {}).values())
         for s in ("he", "opponent")]
    return [dict(name=n, share=v) for n, v in (("Mega health", f.get("mega_share")), ("Red armor", f.get("red_share")),
                                               ("Yellow armor", y[0] / sum(y) if sum(y) else None)) if v is not None]


def status(run, trainer, now):
    words = run.tools.get("widget", {})
    first, recs = records(run)
    upd = W.updates_of(recs[-1]) if recs else 0
    # (the trainer's own record file came with the start save: before the first own update the start is the last sign of life)
    last = W.mtime(run.p("metrics.jsonl")) if recs else run.started
    steps = [b["minutes"] - a["minutes"] for a, b in zip(recs[-6:], recs[-5:])]
    pace = statistics.median(steps) if steps else None
    trained = recs[-1]["minutes"] - first["minutes"] + (pace or 0) if recs else 0.0
    left = run.updates - upd
    until = run.until_ts()
    out = dict(run=run.run, about=words.get("about", ""), against=words.get("against", run.control), update=upd, updates=run.updates,
               left="{} updates left".format(left))

    if trainer:
        since = max(last, trainer[1])
        out["elapsed"] = span(trained + (now - since) / 60)
        if now - since >= STALL_MIN * 60:
            out.update(state="stalled", when="No update for {}".format(span((now - since) / 60)))
        else:
            out.update(state="training", when="")
            if pace:
                end = max(now, last + left * pace * 60)
                end = min(end, until) if until and until > now else end
                near = datetime.datetime.fromtimestamp(end + 1800)
                out.update(left="About {} left".format(span((end - now) / 60)),
                           when="Done about {}, {}".format(day(end), clock(end)) if end - now < 6000 else
                           "Done about {}, {}".format(day(near.timestamp()), near.strftime("%I %p").lstrip("0")))
    else:
        mark = W.mtime(os.path.join(run.runs_dir, "_watch", run.run + ".stopped"))
        gone = W.reaper(run)["exited"] or last
        out["elapsed"] = span(trained)
        if left <= 0 or (until and gone >= until - 1800):        # the trainer ends itself before its stop time when no update fits
            out.update(state="finished", left="Complete" if left <= 0 else out["left"], when="Finished {}, {}".format(day(gone), clock(gone)))
        elif mark and mark >= last:
            out.update(state="stopped", when="Stopped {}, {}".format(day(mark), clock(mark)))
        else:
            out.update(state="failed", when="Trainer died {}, {}".format(day(gone), clock(gone)))

    pts, doc, doc_u = [], None, None
    for u in W.check_numbers(run):
        d = W.check_result(run, u)
        if d is not None:
            s = d["summary"]
            done = os.path.getmtime(run.p("checks", "u{}".format(u), "check.json"))    # when its result was written
            pts.append(dict(update=run.update_of(u), win=s["win_rate"], frag=s["frag_share"], when="{}, {} ago".format(
                (clock(done) + " today") if day(done) == day(now) else "{}, {}".format(day(done), clock(done)), span((now - done) / 60))))
            doc, doc_u = d, run.update_of(u)
    out["checks"] = pts
    if doc:
        he = (doc["summary"].get("seats") or {}).get("he") or {}
        out.update(weapons=weapons(he), items=items(doc), maps=sorted(
            (dict(name=MAPS.get(k, k.capitalize()), won=m["won"], drawn=m.get("drawn", 0), lost=m["lost"])
             for k, m in doc.get("maps", {}).items()), key=lambda m: m["lost"] - m["won"]))
    out["alarm"] = alarm(run, recs, doc, doc_u)
    return out


def pick(name=None, root=ROOT, finder=W.find_trainer):
    """(the run to show, its trainer or None), or None"""
    d = os.path.join(root, "docs", "runs")
    found = []
    for r in [name] if name else sorted(os.listdir(d)):
        try:
            run = W.Run(r, root)
        except (W.NotStarted, ValueError, KeyError):
            continue
        found.append((max(W.mtime(run.p("metrics.jsonl")) or 0, run.started), run))   # (a new run's copied records keep their old date)
    found.sort(key=lambda x: -x[0])
    for _, run in found[:3]:
        tr = finder(run)
        if tr:
            return run, tr
    return (found[0][1], None) if found else None


def main(argv):
    got = pick(argv[0] if argv else None)
    print(json.dumps(status(*got, time.time()) if got else dict(state="none")))


if __name__ == "__main__":
    main(sys.argv[1:])
