"""A run's numbers, read-only: one line per update from the run folder's metrics.jsonl, and each check's record, with the numbers the
run itself declares it turns on. The tool knows nothing about any one run. Its readers feed the monitoring session's reports
(tools/run/report.py, the skill .claude/skills/monitor-run): each check, the hourly line, the morning page.

    python tools/run/readout.py --run <run> [--every N] [--last K]      the update table
    python tools/run/readout.py --run <run> --key                       the hourly line: the last update's key numbers, the last check
    python tools/run/readout.py --run <run> --checks [--check u<n>]     every check's record and trend numbers, then one check in full
                                                                        (the last, or u<n>), both seats side by side
    python tools/run/readout.py --run <run> --paths [--check u<n>]      every path that holds a number (or yes/no) and its value now:
                                                                        in the newest update record, or in a check's summary (his seat
                                                                        and the opponent's on one line, he | the opponent)
    python tools/run/readout.py --run <run> --path <p> [<p> ...] [--every N] [--last K] [--check-series]
                                                                        those paths' values: an update's path ("summary." not first) at
                                                                        the start (the last record the start brought) and every update;
                                                                        a check's path ("summary. ...") at every check, a seat's path as
                                                                        he | the opponent. --check-series: the update paths only at the
                                                                        updates a check was taken at (and the last update)
    --folder <run folder> reads another folder of the run's files (trials: e.g. a pre-start's checks)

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


# ---- any number by its path (--paths, --path) ----

SEATS = ("he", "opponent")
SEAT_RE = re.compile(r"summary\.seats\.(he|opponent|\{\s*he\s*,\s*opponent\s*\}|\{\s*opponent\s*,\s*he\s*\})\.(.+)")


def update_paths(rec):
    """["<path> = <value>"] of every number in one update record"""
    return ["{} = {}".format(p, fmt(v)) for p, v in RF.leaf_paths(rec)]


def check_paths(doc):
    """["<path> = <value>"] of every number in a check's summary; a path both seats hold (or either) is one line,
    "summary.seats.{he,opponent}.<rest> = <his> | <the opponent's>\""""
    s = (doc or {}).get("summary") or {}
    seats = s.get("seats") or {}
    out = ["{} = {}".format(p, fmt(v)) for p, v in RF.leaf_paths({k: v for k, v in s.items() if k != "seats"}, "summary")]
    rests = []
    for seat in SEATS:
        for p, _ in RF.leaf_paths(seats.get(seat) or {}):
            if p not in rests:
                rests.append(p)
    for r in rests:
        out.append("summary.seats.{{he,opponent}}.{} = {}".format(r, " | ".join(fmt(RF.get_path(seats.get(seat) or {}, r))
                                                                               for seat in SEATS)))
    for seat in seats:
        if seat not in SEATS:
            out += ["{} = {}".format(p, fmt(v)) for p, v in RF.leaf_paths(seats[seat], "summary.seats." + seat)]
    return out


def check_columns(paths):
    """the check paths as columns: [(name, [paths read, he's first])]; a seat's path reads both seats (he | the opponent)"""
    out = []
    for p in paths:
        m = SEAT_RE.fullmatch(p)
        if m:
            for rest in RF.expand(m.group(2)):
                c = ("summary.seats.{{he,opponent}}.{}".format(rest), ["summary.seats.{}.{}".format(s, rest) for s in SEATS])
                if c not in out:
                    out.append(c)
        else:
            for q in RF.expand(p):
                if (q, [q]) not in out:
                    out.append((q, [q]))
    return out


def check_series(folder, cols, skip):
    """one row a check: its folder, its update, then each column's value (a seat's as he | the opponent)"""
    head = ["check", "update"] + ["k{}".format(i + 1) for i in range(len(cols))]
    rows = []
    for u, cf in check_folders(folder):
        doc = load_check(cf)
        if not (doc or {}).get("summary"):
            rows.append(["u{}".format(u), str(u - skip), "no result yet"] + [""] * (len(cols) - 1))
            continue
        rows.append(["u{}".format(u), str(u - skip)] + [" | ".join(fmt(RF.get_path(doc, q)) for q in qs) for _, qs in cols])
    return table(head, rows) if rows else ["no check yet in {}".format(os.path.join(folder, "checks"))]


def series_lines(start_rec, recs, cols):
    """the update table with the start's last record first, its update shown as "start" """
    head = ["update", "run-upd"] + ["c{}".format(i + 1) for i in range(len(cols))]
    rows = [["start", "-"] + [fmt(RF.get_path(start_rec, c)) for c in cols]] if start_rec is not None else []
    rows += [[fmt(r.get("update", RF.MISSING)), fmt(r.get("run_update", RF.MISSING))] + [fmt(RF.get_path(r, c)) for c in cols]
             for r in recs]
    return table(head, rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the run's folder under docs/runs, e.g. 3.0e")
    ap.add_argument("--every", type=int, default=1, help="every Nth update (the last always shown)")
    ap.add_argument("--last", type=int, default=0, help="only the last K lines")
    ap.add_argument("--key", action="store_true", help="the hourly line only: the last update's key numbers and the last check")
    ap.add_argument("--checks", action="store_true", help="every check's record and trend, then one check in full")
    ap.add_argument("--check", default="", help="with --checks: the check shown in full, e.g. u40 (default: the last with a result); "
                                                "with --paths: list that check's paths instead of the newest update's")
    ap.add_argument("--paths", action="store_true", help="every path that holds a number, with its value now")
    ap.add_argument("--path", nargs="+", default=[], help="these paths' values at every update (or every check, for summary. paths)")
    ap.add_argument("--check-series", action="store_true", help="with --path: update paths only at the updates checks were taken at")
    ap.add_argument("--folder", default="", help="another folder of the run's files (trials)")
    ap.add_argument("--root", default=RF.ROOT, help=argparse.SUPPRESS)
    o = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    run_doc = RF.load_run(o.run, o.root)
    ro = RF.load_tools(o.run, o.root).get("readout", {})
    folder = o.folder or RF.run_folder(run_doc, o.root)
    sj = os.path.join(folder, "start.json")
    skip = 0
    if os.path.exists(sj):
        with open(sj, encoding="utf-8") as fh:
            skip = int(json.load(fh).get("records", 0))
    mj = os.path.join(folder, "metrics.jsonl")
    both = read_records(mj, max(0, skip - 1)) if os.path.exists(mj) else []
    start_rec = both[0] if (both and skip > 0) else None
    recs = both[1:] if skip > 0 else both
    if o.paths:
        if o.check:
            cf = os.path.join(folder, "checks", o.check)
            doc = load_check(cf)
            if not (doc or {}).get("summary"):
                print("no result in {}".format(os.path.join(cf, "check.json")))
                return 1
            lines = check_paths(doc)
            print("{} paths in {} (update {}); a seat's path: he | the opponent".format(
                len(lines), os.path.join(cf, "check.json"), int(o.check.lstrip("u")) - skip))
        else:
            rec, what = (recs[-1], "the newest update record") if recs else (start_rec, "the start's last record (no update of the run's own yet)")
            if rec is None:
                print("no update record in {}".format(mj))
                return 1
            lines = update_paths(rec)
            print("{} paths in {}: update {} (run-update {}), {}".format(len(lines), what, fmt(rec.get("update", RF.MISSING)),
                                                                        fmt(rec.get("run_update", RF.MISSING)), mj))
        print("\n".join(lines))
        return 0
    if o.path:
        upaths = [p for p in o.path if not p.startswith("summary.")]
        cpaths = [p for p in o.path if p.startswith("summary.")]
        if upaths:
            cols = columns(upaths)
            sel = pick(recs, o.every, o.last)
            if o.check_series:
                at = {u - skip for u, _ in check_folders(folder)}
                sel = [r for r in recs if (r.get("run_update") is not None and int(r["run_update"]) + 1 in at) or r is recs[-1]]
            print("updates ({}): \"start\" is the last record the start brought; update = the run's updates done".format(mj))
            print("\n".join(legend(cols)))
            print("\n".join(series_lines(start_rec, sel, cols)))
        if cpaths:
            cc = check_columns(cpaths)
            print("checks ({}; update = the run's update the check was taken at; a seat's path: he | the opponent):".format(
                os.path.join(folder, "checks")))
            print("\n".join("  k{:<3d} {}".format(i + 1, n) for i, (n, _) in enumerate(cc)))
            print("\n".join(check_series(folder, cc, skip)))
        return 0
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
