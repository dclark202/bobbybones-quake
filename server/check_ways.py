"""Check of the server's data (WORKLOG W-S04): every ways table the brain asks for on each map of the pool is in the data folder the
server is given, by name, and the brain's game touches no file of the data folder for writing. Decides whether a data folder may be sent
with an image (a table it lacks used to cost the brain its frame on Lost World: W-S03, W-S04).

    python server/check_ways.py --save <data root>/runs/duel_gru_3_0d/policy.pt [--maps bloodrun,lostworld] [--json out.json]

The data folder is the settings loader's (QLBOT2_DATA). Each map in a child process of its own (one game a process; no window), which
builds the brain's game (server/seat.py ServerGame, the save's own block) with its tables refused rather than made (ways_make False:
server/seat.py; game/enemy_way.py ways_ready) and reports:
  - each table its seats' ways are read on (the field, the file, present or missing);
  - each path under the data folder the game asked for (os.path.exists) that is not there;
  - each file under the data folder the game opened to write (open, numpy's save and savez).
Exit 1 when any table is missing, the game could not be built, or anything was written."""
import argparse
import builtins
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAPS = ("bloodrun", "aerowalk", "lostworld", "sinister", "furiousheights", "battleforged", "campgrounds", "hektik", "toxicity", "cure")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def one_map(save, mapname):
    """(the child) the brain's game on one map with its tables refused if missing -> report dict"""
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    import numpy as np
    data = os.path.normcase(os.path.abspath(settings.DATA))
    under = lambda p: os.path.normcase(os.path.abspath(str(p))).startswith(data)   # noqa: E731
    absent, written = set(), set()
    exists_ = os.path.exists

    def exists(p):
        got = exists_(p)
        if not got and under(p):
            absent.add(os.path.relpath(os.path.abspath(str(p)), settings.DATA).replace(os.sep, "/"))
        return got
    os.path.exists = exists
    open_ = builtins.open

    def open_w(file, mode="r", *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and any(c in mode for c in "wax+") and under(file):
            written.add(os.path.relpath(os.path.abspath(str(file)), settings.DATA).replace(os.sep, "/"))
        return open_(file, mode, *a, **k)
    builtins.open = open_w
    for nm in ("save", "savez", "savez_compressed"):
        f_ = getattr(np, nm)

        def wrap(file, *a, _f=f_, **k):
            if isinstance(file, (str, os.PathLike)) and under(file):
                written.add(os.path.relpath(os.path.abspath(str(file)), settings.DATA).replace(os.sep, "/"))
            return _f(file, *a, **k)
        setattr(np, nm, wrap)
    rep = dict(map=mapname, tables=[], absent=[], written=[], error=None)
    try:
        from server.seat import ServerGame
        g = ServerGame(save, mapname, ways_make=False)
        rep["tables"] = [dict(field=f, file=os.path.relpath(p, settings.DATA).replace(os.sep, "/"), present=True, made=bool(m))
                         for f, p, m, u in g.ways]
    except FileNotFoundError as e:
        rep["error"] = "missing: " + os.path.relpath(str(e.filename or e.args[0]), settings.DATA).replace(os.sep, "/")
    except Exception as e:                                   # noqa: BLE001
        rep["error"] = "{}: {}".format(type(e).__name__, e)
    rep["absent"], rep["written"] = sorted(absent), sorted(written)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    ap.add_argument("--maps", default=",".join(MAPS))
    ap.add_argument("--json", default=None)
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print("REPORT " + json.dumps(one_map(a.save, a.one)), flush=True)
        return
    reps, bad = [], 0
    for m in a.maps.split(","):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--save", a.save, "--one", m], capture_output=True, text=True,
                           creationflags=NO_WINDOW, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"))
        line = [x for x in p.stdout.splitlines() if x.startswith("REPORT ")]
        rep = json.loads(line[-1][7:]) if line else dict(map=m, tables=[], absent=[], written=[], error="no report: " + p.stderr[-600:])
        reps.append(rep)
        ok = rep["error"] is None and bool(rep["tables"]) and not rep["written"]
        bad += not ok
        print("{:15s} {}".format(m, "ok" if ok else "FAIL " + str(rep["error"] or "")))
        for t in rep["tables"]:
            print("    {:9s} {}  {}".format(t["field"], t["file"], "present" if t["present"] else "MISSING"))
        for x in rep["absent"]:
            print("    asked for, not in the data: " + x)
        for x in rep["written"]:
            print("    WRITTEN: " + x)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(reps, f, indent=1)
    print("{} map(s) failed".format(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
