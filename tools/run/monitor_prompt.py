"""The monitoring session's prompt for a started run, filled from the run's files (docs/runs/MONITOR_PROMPT.md holds the template and
says where each part comes from). Read-only; it prints the prompt for the owner to paste into a new session.

    python tools/run/monitor_prompt.py --run <run>

Refused (exit 1, the missing parts named) when a placeholder is left unfilled: the run's start row in WORKLOG.csv, its start time in
docs/runs/<run>/start.log, or the [monitor] section's expect and wrong_if in docs/runs/<run>/tools.toml."""
import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runfiles as RF  # noqa: E402

ROOT = RF.ROOT
TEMPLATE = os.path.join(ROOT, "docs", "runs", "MONITOR_PROMPT.md")


def template_text(path=TEMPLATE):
    with open(path, encoding="utf-8") as fh:
        t = fh.read()
    a, b = t.index("<!-- BEGIN TEMPLATE -->"), t.index("<!-- END TEMPLATE -->")
    return t[a + len("<!-- BEGIN TEMPLATE -->"):b].strip("\r\n") + "\n"


def fill(template, values):
    """the template with each <<NAME>> replaced; -> (text, the names left unfilled)"""
    out = template
    for k, v in values.items():
        if v is not None:
            out = out.replace("<<{}>>".format(k), str(v))
    return out, sorted(set(re.findall(r"<<([A-Z_]+)>>", out)))


def start_row(rows, run):
    """the last WORKLOG.csv row of kind "run" whose title is "<run>: started" -> (id, date) or None"""
    hit = None
    for r in rows:
        if r.get("kind") == "run" and (r.get("title") or "").strip().lower().startswith("{}: started".format(run).lower()):
            hit = (r["id"], r["date"])
    return hit


def start_time(log_text):
    """the last 'trainer started' line of the start script's log -> "MM-dd HH:mm:ss" or None"""
    t = None
    for ln in log_text.splitlines():
        m = re.match(r"(\d\d-\d\d \d\d:\d\d:\d\d) trainer started", ln)
        if m:
            t = m.group(1)
    return t


def clock_from(schedules):
    if not schedules:
        return "no schedule: every value as at the start"
    return "; ".join("{name} {from_value} held to run-update {from_update}, then to {to_value} by run-update {to_update}".format(**s)
                     for s in schedules)


def values_for(run, root=ROOT):
    run_doc = RF.load_run(run, root)
    mon = RF.load_tools(run, root).get("monitor", {})
    with open(os.path.join(root, "WORKLOG.csv"), encoding="utf-8", newline="") as fh:
        row = start_row(list(csv.DictReader(fh)), run)
    sl = os.path.join(RF.run_dir_docs(run, root), "start.log")
    t = start_time(open(sl, encoding="utf-8", errors="replace").read()) if os.path.exists(sl) else None
    start = None
    if row and t:
        start = "{}-{} {}".format(row[1][:4], t[:5], t[6:])
    c = run_doc["checks"]
    every = RF.train_setting("check_every", run_doc)
    games = 10 * int(c.get("games", 20)) if not c.get("maps") else len(c["maps"]) * int(c.get("games", 20))
    wrong = mon.get("wrong_if")
    return {
        "RUN": run,
        "REPO": root,
        "START": start,
        "START_ROW": row[0] if row else None,
        "UPDATES": run_doc["run"]["updates"],
        "UNTIL": run_doc["run"]["until"],
        "FOLDER": RF.run_folder(run_doc, root),
        "CHECKS": "{} games every {} updates and at the end against {} ({})".format(games, every, c["label"], c["control"]),
        "CLOCK": mon.get("clock") or clock_from(run_doc.get("schedule", [])),
        "READOUT": "python tools/run/readout.py --run {}".format(run),
        "EXPECT": mon.get("expect"),
        "WRONG_IF": "\n".join("    - " + w for w in wrong) if wrong else None,
        "HOURLY": mon.get("hourly_minutes", 60),
        "MORNING": mon.get("morning", "07:00"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    o = ap.parse_args(argv)
    text, left = fill(template_text(), values_for(o.run))
    if left:
        print("REFUSED: unfilled: {} (the start row in WORKLOG.csv, the 'trainer started' line in docs/runs/{}/start.log, the [monitor] "
              "section of docs/runs/{}/tools.toml)".format(", ".join(left), o.run, o.run))
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
