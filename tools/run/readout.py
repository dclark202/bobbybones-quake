"""A run's numbers, read-only: one line per update from the run folder's metrics.jsonl, and each check's record, with the numbers the
run itself declares it turns on. The tool knows nothing about any one run. Its readers feed the monitoring session's reports
(tools/run/report.py, the skill .claude/skills/monitor-run): each check, the hourly line, the morning page.

    python tools/run/readout.py --run <run> [--every N] [--last K]      the update table
    python tools/run/readout.py --run <run> --key                       the hourly line: the last update's key numbers, the last check
    python tools/run/readout.py --run <run> --checks [--check u<n>]     every check's record and trend numbers, then one check in full
                                                                        (the last, or u<n>), both seats side by side

The numbers: docs/runs/<run>/tools.toml (the trainer refuses any other table in run.toml, so the lists are not there)
    [readout]
    update = [...]       the update table's columns: dotted paths into one metrics.jsonl record
    key = [...]          the hourly line's two or three numbers (paths into a metrics.jsonl record)
    check = [...]        one check in full: paths into its check.json, e.g. "summary.seats.{he,opponent}.speed" (he | the opponent)
    check_trend = [...]  the columns of the checks' trend table (paths into check.json)
Braces give choices ("a.{x,y}.b" is a.x.b then a.y.b; several multiply). A value a record does not hold prints as "-". The update table
holds the run's own updates only (the records the start brought, start.json "records", are skipped), every Nth with --every (the last
always), the last K with --last. --checks also lists every FLAG and MAJOR line of checks/watch.log. Files are opened for reading only,
shared: the trainer and its checks go on writing them."""
import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runfiles as RF  # noqa: E402


def fmt(v):
    if v is RF.MISSING or v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if v != v:
            return "nan"
        a = abs(v)
        return "{:.4g}".format(v) if (a >= 1e-3 or a == 0) else "{:.2e}".format(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"))
    return str(v)


def columns(paths):
    """the declared paths expanded, in order, each once"""
    out = []
    for p in paths:
        for q in RF.expand(p):
            if q not in out:
                out.append(q)
    return out


def legend(cols, start=1):
    return ["  c{:<3d} {}".format(i + start, c) for i, c in enumerate(cols)]


def table(head, rows):
    """rows of strings aligned under their heads"""
    w = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(head)]
    return ["  ".join(s.rjust(w[i]) for i, s in enumerate(r)) for r in [head] + rows]


def read_records(path, skip):
    """the metrics.jsonl records after the first `skip` lines (a line being written is left out)"""
    out = []
    with open(path, "rb") as fh:
        for i, ln in enumerate(fh):
            if i < skip or not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def pick(recs, every, last):
    if every > 1:
        recs = [r for k, r in enumerate(recs) if (k + 1) % every == 0 or k == len(recs) - 1]
    return recs[-last:] if last else recs


def update_lines(recs, cols):
    head = ["update", "run-upd"] + ["c{}".format(i + 1) for i in range(len(cols))]
    rows = [[fmt(r.get("update", RF.MISSING)), fmt(r.get("run_update", RF.MISSING))] + [fmt(RF.get_path(r, c)) for c in cols]
            for r in recs]
    return table(head, rows)


def check_folders(folder):
    """[(update, its folder)] of the run's checks, in order"""
    cdir = os.path.join(folder, "checks")
    if not os.path.isdir(cdir):
        return []
    return sorted((int(m.group(1)), os.path.join(cdir, d)) for d in os.listdir(cdir) for m in [re.fullmatch(r"u(\d+)", d)] if m)


def load_check(cfolder):
    p = os.path.join(cfolder, "check.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def record_of(doc):
    s = (doc or {}).get("summary") or {}
    if not s:
        return None
    return "{}-{} (drawn {}), win rate {:.1%}, frag share {:.1%}".format(s.get("won"), s.get("lost"), s.get("drawn", 0),
                                                                        s.get("win_rate", 0), s.get("frag_share", 0))


def check_trend(folder, cols):
    """one row a check: its record and the declared trend numbers (k1, k2, ...)"""
    head = ["check", "record", "win", "frags"] + ["k{}".format(i + 1) for i in range(len(cols))]
    rows = []
    for u, cf in check_folders(folder):
        doc = load_check(cf)
        s = (doc or {}).get("summary") or {}
        if not s:
            rows.append(["u{}".format(u), "no result yet", "", ""] + [""] * len(cols))
            continue
        rows.append(["u{}".format(u), "{}-{}".format(s.get("won"), s.get("lost")), "{:.1%}".format(s.get("win_rate", 0)),
                     "{:.1%}".format(s.get("frag_share", 0))] + [fmt(RF.get_path(doc, c)) for c in cols])
    return table(head, rows) if rows else ["no check yet"]


def check_block(doc, entries):
    """one check, each declared entry on its line: its first brace's choices apart by " | ", the values of the rest of each by
    spaces (an entry "summary.seats.{he,opponent}.hit_rates.{lg,rl}" reads "his lg rl | the opponent's lg rl", side by side)"""
    out = ["  record: {}".format(record_of(doc) or "no result yet")]
    s = (doc or {}).get("summary") or {}
    if s.get("by_map"):
        out.append("  by map: " + ", ".join("{} {}".format(k, v) for k, v in s["by_map"].items()))
    for e in entries:
        out.append("  {}: {}".format(e, " | ".join(" ".join(fmt(RF.get_path(doc or {}, q)) for q in RF.expand(g))
                                                    for g in first_brace_groups(e))))
    return out


def first_brace_groups(e):
    """an entry split on its first brace's choices: "s.{he,opponent}.x.{a,b}" -> ["s.he.x.{a,b}", "s.opponent.x.{a,b}"] (the groups
    printed apart by " | ", the rest of each group's values by spaces)"""
    i, j = e.find("{"), e.find("}")
    if i < 0 or j < i:
        return [e]
    return [e[:i] + c.strip() + e[j + 1:] for c in e[i + 1:j].split(",")]


def flag_lines(folder):
    wl = os.path.join(folder, "checks", "watch.log")
    if not os.path.exists(wl):
        return []
    with open(wl, encoding="utf-8", errors="replace") as fh:
        return [ln.rstrip() for ln in fh if "FLAG" in ln or "MAJOR" in ln]


def last_update_line(folder, now=None):
    p = os.path.join(folder, "trainer.log")
    if not os.path.exists(p):
        return "no trainer.log in {}".format(folder)
    with open(p, encoding="utf-8", errors="replace") as fh:
        done = [ln.strip() for ln in fh if re.match(r"\s*update \d+ done", ln)]
    age = ((now or time.time()) - os.path.getmtime(p)) / 60.0
    return "trainer.log: last \"{}\"; the log last written {:.1f} minutes ago".format(done[-1] if done else "no update done yet", age)


def key_line(recs, cols, folder):
    if not recs:
        return "no update of the run's own yet"
    r = recs[-1]
    cs = check_folders(folder)
    last = None
    for u, cf in reversed(cs):
        rec = record_of(load_check(cf))
        if rec:
            last = "check u{}: {}".format(u, rec)
            break
    return "update {} (run-update {}), training minutes {}: {}; last check: {}".format(
        fmt(r.get("update", RF.MISSING)), fmt(r.get("run_update", RF.MISSING)), fmt(r.get("minutes", RF.MISSING)),
        ", ".join("{} {}".format(c, fmt(RF.get_path(r, c))) for c in cols) or "(no [readout] key declared)", last or "none yet")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    ap.add_argument("--every", type=int, default=1, help="every Nth update (the last always shown)")
    ap.add_argument("--last", type=int, default=0, help="only the last K lines")
    ap.add_argument("--key", action="store_true", help="the hourly line only: the last update's key numbers and the last check")
    ap.add_argument("--checks", action="store_true", help="every check's record and trend, then one check in full")
    ap.add_argument("--check", default="", help="with --checks: the check shown in full, e.g. u40 (default: the last with a result)")
    o = ap.parse_args(argv)
    run_doc = RF.load_run(o.run)
    ro = RF.load_tools(o.run).get("readout", {})
    folder = RF.run_folder(run_doc)
    sj = os.path.join(folder, "start.json")
    skip = 0
    if os.path.exists(sj):
        with open(sj, encoding="utf-8") as fh:
            skip = int(json.load(fh).get("records", 0))
    mj = os.path.join(folder, "metrics.jsonl")
    recs = read_records(mj, skip) if os.path.exists(mj) else []
    if o.key:
        print(key_line(recs, columns(ro.get("key", [])), folder))
        print(last_update_line(folder))
        return 0
    print("run {} ({}), folder {}".format(o.run, run_doc["run"]["name"], folder))
    if not ro:
        print("the run declares no numbers ({} has no [readout]): only the update and run-update are shown".format(
            RF.tools_file_path(o.run)))
    print(last_update_line(folder))
    if not o.checks:
        ucols = columns(ro.get("update", []))
        print("updates: {} of the run's own in metrics.jsonl (the start's {} records skipped)".format(len(recs), skip))
        print("\n".join(legend(ucols)))
        print("\n".join(update_lines(pick(recs, o.every, o.last), ucols)))
        return 0
    tcols = columns(ro.get("check_trend", []))
    print("checks (checks/u<n>/check.json; record = won-lost, win = win rate, frags = his frag share):")
    print("\n".join("  k{:<3d} {}".format(i + 1, c) for i, c in enumerate(tcols)))
    print("\n".join(check_trend(folder, tcols)))
    fl = flag_lines(folder)
    print("FLAG and MAJOR lines in checks/watch.log: {}".format(len(fl)))
    print("\n".join("  " + f for f in fl))
    cs = [(u, cf) for u, cf in check_folders(folder) if (o.check and "u{}".format(u) == o.check)
          or (not o.check and load_check(cf) and (load_check(cf).get("summary")))]
    if cs:
        u, cf = cs[-1]
        print("check u{} in full ({}):".format(u, os.path.join(cf, "check.json")))
        print("\n".join(check_block(load_check(cf), ro.get("check", []))))
    elif o.check:
        print("no check {} in {}".format(o.check, os.path.join(folder, "checks")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
