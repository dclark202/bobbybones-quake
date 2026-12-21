"""Add or change a WORKLOG.csv row, the one way every skill writes it (the skill `sync`, small pass; WORKLOG.csv W-266).

    python tools/sync/worklog.py add --kind decision --title "..." --question "..." --done "..." --result "..." \
        --produced "..." --next "..." --status decided            prints the id it took
    python tools/sync/worklog.py set W-123 --status done --result "..."   replaces the named fields of one row

The id is taken at the moment of writing, under a lock, so two sessions writing at once cannot take the same number. A row that breaks the
rules of tools/sync/pages.toml [worklog] (a kind or status not listed, a row over the most characters) is refused with the reason, and
nothing is written. The file keeps its line ends. Standard library only: safe beside a training run."""
import argparse
import csv
import datetime as dt
import io
import os
import sys
import time
import tomllib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drift  # noqa: E402

ROOT = drift.ROOT
FIELDS = (("kind", 2), ("title", 3), ("question", 4), ("done", 5), ("result", 6), ("produced", 7), ("next", 8), ("status", 9))


class Refused(Exception):
    pass


class Lock:
    """a lock file made with O_EXCL (works on Linux and Windows); a lock older than `stale` seconds is a dead writer's and is taken over"""

    def __init__(self, path, wait=20.0, stale=120.0):
        self.path, self.wait, self.stale = path + ".lock", wait, stale

    def __enter__(self):
        end = time.time() + self.wait
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(self.path) > self.stale:
                        os.remove(self.path)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() > end:
                    raise Refused("another session holds {} for over {} s".format(self.path, self.wait))
                time.sleep(0.1)

    def __exit__(self, *a):
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass


def read(path):
    raw = open(path, "rb").read().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    return list(csv.reader(io.StringIO(raw, newline=""))), nl


def write(path, rows, nl):
    out = io.StringIO()
    csv.writer(out, lineterminator=nl).writerows(rows)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(out.getvalue().encode("utf-8"))
    os.replace(tmp, path)


def check(row, rules):
    rep = drift.Report()
    drift.check_worklog([row], rules, dt.date.today(), rep)
    if rep.faults:
        raise Refused("; ".join(t for _, t in rep.faults))


def next_id(rows):
    ns = [drift.number(r[0]) for r in rows[1:] if r]
    return "W-{}".format(max(n for n in ns if n is not None) + 1)


def add(path, rules, f, today=None):
    with Lock(path):
        rows, nl = read(path)
        row = [next_id(rows), (today or dt.date.today()).isoformat()] + [""] * 8
        for name, col in FIELDS:
            row[col] = f.get(name) or ""
        check(row, rules)
        write(path, rows + [row], nl)
    return row[0]


def change(path, rules, wid, f):
    with Lock(path):
        rows, nl = read(path)
        hit = [i for i, r in enumerate(rows) if r and r[0] == wid]
        if len(hit) != 1:
            raise Refused("{} rows have the id {}".format(len(hit), wid))
        row = list(rows[hit[0]])
        for name, col in FIELDS:
            if f.get(name) is not None:
                row[col] = f[name]
        check(row, rules)
        rows[hit[0]] = row
        write(path, rows, nl)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("add", "set"):
        p = sub.add_parser(cmd)
        if cmd == "set":
            p.add_argument("id")
        for name, _ in FIELDS:
            p.add_argument("--" + name, required=(cmd == "add" and name in ("kind", "title", "status")))
    a = ap.parse_args(argv)
    with open(os.path.join(ROOT, "tools", "sync", "pages.toml"), "rb") as fh:
        rules = tomllib.load(fh)["worklog"]
    path = os.path.join(ROOT, "WORKLOG.csv")
    f = {name: getattr(a, name) for name, _ in FIELDS}
    try:
        if a.cmd == "add":
            print(add(path, rules, f))
        else:
            change(path, rules, a.id, f)
            print(a.id)
    except Refused as e:
        print("REFUSED: " + str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
