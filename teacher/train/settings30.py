"""The trainer's settings for 3.0c's network (settings/train30.toml) and a run's own file (its schedules), read and checked.

    import settings30
    T = settings30.load()                         # every value by name: T.lr, T.gamma, ...; a missing or an unknown name is an error
    R = settings30.run_file("docs/runs/3.0d/run.toml", T)     # the run's own file: its name, its start, its schedules
    n = settings30.run_updates_done(run_dir)      # the run's own clock: its completed updates (records minus those the start brought)
    settings30.apply_schedules(T, R, n)           # the scheduled values at run-update n, in force for this thread's reads of T
    The run's file may also hold [settings]: the run's own values of trainer settings (name = value), set on T by run_file.

The trainer reads its settings as `a.<name>` (the first repository's argument names, kept: the carry copies the trainer, it does not
rename it). The file holds exactly the names the trainer's code reads: a name the code reads and the file lacks is an error, and a
name in the file the code does not read is an error (`check`: the names read as a.<name> in teacher/train/'s source).

A value that changes during a run is a schedule in the run's own file, never a value in a command: name, from value, to value, from
update, to update, a straight line between them on the update clock; before its first update the from value, after its last the to
value. The clock is the run's own: the rollout of run-update n (n updates of this run completed, counted across restarts from the
run folder's records minus those its start brought) plays the value at n, and that update's learning reads the same value; the first
rollout of a run plays the from value. It is a function of the run's update alone, so it never holds or steps back (CLAUDE.md rule
18). Only a trainer setting may be
scheduled. A setting whose other values the carry cut (a branch the first repository's code took at 3.0c's value was kept and the
other way deleted: folded.json) refuses a value, in the file or along a schedule, that would have taken the other way."""
import ast
import json
import os
import re
import threading
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT = os.path.join(ROOT, "settings", "train30.toml")
FOLDED = os.path.join(HERE, "folded.json")
OWN = ("path", "parts", "items")                             # (the settings object's own attributes, not settings)
_READ = re.compile(r"\ba\.([a-z_][a-z0-9_]*)\b")


class Settings:
    """the trainer's values by name; read only, except through apply_schedules / in_force. The scheduled values are held per thread
    (the rollout of update n+1 plays in its own thread while update n learns in the main one: each reads its own update's values)"""

    def __init__(self, values, parts, path):
        object.__setattr__(self, "_v", dict(values))
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "_tl", threading.local())

    def __getattr__(self, name):
        o = getattr(object.__getattribute__(self, "_tl"), "over", None)
        if o is not None and name in o:
            return o[name]
        v = object.__getattribute__(self, "_v")
        if name not in v:
            raise AttributeError("train settings: {} is not in {}".format(name, object.__getattribute__(self, "path")))
        return v[name]

    def __setattr__(self, name, value):
        raise AttributeError("train settings are read only (a value is changed in the settings file, or by a schedule in the run's file)")

    def __contains__(self, name):
        return name in object.__getattribute__(self, "_v")

    def items(self):
        return object.__getattribute__(self, "_v").items()

    def _set(self, name, value):
        object.__getattribute__(self, "_v")[name] = value


def read_names(folder=HERE):
    """{name: [file:line, ...]} of every a.<name> the trainer's source reads (the proof's tools excluded)"""
    out = {}
    for d, sub, fs in os.walk(folder):
        sub[:] = [s for s in sub if s not in ("proof", "__pycache__")]
        for f in sorted(fs):
            if f.endswith(".py") and f != os.path.basename(__file__):
                p = os.path.join(d, f)
                for i, ln in enumerate(open(p, encoding="utf-8"), 1):
                    code = ln.split("#", 1)[0]
                    for m in _READ.finditer(code):
                        if m.group(1) in OWN:
                            continue
                        out.setdefault(m.group(1), []).append("{}:{}".format(os.path.relpath(p, ROOT), i))
    return out


def _flatten(doc, path):
    values, parts = {}, {}

    def walk(d, part):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, part + "." + k if part else k)
                continue
            if k in values:
                raise ValueError("train settings: {} is named twice in {}".format(k, path))
            values[k] = v
            parts.setdefault(part, []).append(k)
    walk(doc, "")
    return values, parts


def check(values, path=DEFAULT, names=None):
    used = read_names() if names is None else names
    missing = sorted(set(used) - set(values))
    unknown = sorted(set(values) - set(used))
    if missing or unknown:
        raise ValueError("train settings {}: {}{}".format(
            path, "missing (the trainer reads them): {} ".format(", ".join("{} ({})".format(k, used[k][0]) for k in missing)) if missing else "",
            "unknown (the trainer does not read them): {}".format(", ".join(unknown)) if unknown else ""))


def folded():
    """folded.json: by_setting {name: [(test, outcome, other names' values)]}: the branches the carry folded at 3.0c's values of each
    setting; fixed {name: the value the fold kept it at}; an error when the file is missing (the loader never runs unchecked)"""
    if not os.path.exists(FOLDED):
        raise ValueError("{} is missing (hand-kept since its generator was deleted): a setting's value cannot be checked".format(FOLDED))
    return json.load(open(FOLDED, encoding="utf-8"))


def _ev(expr, values, others=None):
    """a folded test's truth with the settings' values (a.<name>) and the other names it read (plain names) at their 3.0c values"""
    t = ast.parse(expr, mode="eval").body

    class A:
        pass
    a = A()
    for k, v in values.items():
        setattr(a, k, v)
    return bool(eval(compile(ast.Expression(t), "<folded test>", "eval"), {"__builtins__": {"bool": bool, "int": int, "float": float,
                                                                                            "len": len, "abs": abs, "min": min, "max": max,
                                                                                            "str": str, "tuple": tuple}},
                     dict(others or {}, a=a)))


def check_folded(values, path):
    """refuse a value that would take a branch the carry deleted (the setting named, and the value its test was folded at)"""
    bad = []
    F = folded()
    for name, tests in F["by_setting"].items():
        if name not in values:
            continue
        for expr, outcome, others in tests:
            try:
                got = _ev(expr, values, others)
            except Exception as e:                           # noqa: BLE001
                bad.append("{}: the test {} cannot be read ({})".format(name, expr, e))
                continue
            if got != outcome:
                bad.append("{} = {!r} refused: it is fixed at {!r} (the test `{}` would be {}; the carry kept only its {} way, the other "
                           "was deleted with its code)".format(name, values[name], F["fixed"].get(name), expr, got, outcome))
    if bad:
        raise ValueError("train settings {}: {}".format(path, "; ".join(bad)))


def load(path=DEFAULT, names=None):
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    values, parts = _flatten(doc, path)
    check(values, path, names)
    check_folded(values, path)
    return Settings(values, parts, os.path.abspath(path))


SCHED_KEYS = ("name", "from_value", "to_value", "from_update", "to_update")
RUN_KEYS = ("name", "start", "updates", "until")
CHECK_KEYS = ("control", "label")                           # [checks]: the control the run is checked against, its name in the log
CHECK_OPTS = ("games", "minutes", "procs", "maps", "early", "early_games", "baseline")   # ... and what checks/trainer_entry.py's defaults are
#                                                             otherwise (20, 10, 8, the ten); (3.0g G4) early: the run-updates checked before the first check_every
#                                                             one, each with early_games a map (none: no early check); (3.0d-rr) baseline true: the start save
#                                                             itself checked at run-update 0, before any learning, with the run's games (train_loop30)


def run_file(path, T):
    """a run's own file: [run] name (its folder's name under the runs folder), start (the save it starts from, a path under the data
    folder), updates (the most it trains), until (the local time it stops at, "YYYY-MM-DD HH:MM"); [[schedule]] entries. Every key
    named, none more; each schedule's name a trainer setting; from update below to update; along the line every value passes the
    folded tests"""
    with open(path, "rb") as fh:
        doc = tomllib.load(fh)
    unknown = set(doc) - {"run", "schedule", "checks", "settings"}
    if unknown or "run" not in doc or "checks" not in doc:
        raise ValueError("run file {}: needs [run] and [checks] and may have [settings] and [[schedule]]; {} not known".format(path, sorted(unknown)))
    own = dict(doc.get("settings", {}))                      # (3.0d) [settings]: this run's values of trainer settings, set on T here (the
    for k, v in own.items():                                 # settings file holds the values every run starts from; a run's own values are
        if k not in T:                                       # in its own file, never in a command)
            raise ValueError("run file {}: [settings] {} is not a trainer setting ({})".format(path, k, T.path))
        if isinstance(v, dict) or (type(v) is not type(getattr(T, k)) and not (isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                            and isinstance(getattr(T, k), (int, float)) and not isinstance(getattr(T, k), bool))):
            raise ValueError("run file {}: [settings] {} = {!r} is not of the setting's kind ({!r})".format(path, k, v, getattr(T, k)))
    if own:
        vals = dict(T.items())
        vals.update(own)
        check_folded(vals, path)
        for k, v in own.items():
            T._set(k, v)
    c = doc["checks"]
    if not set(CHECK_KEYS) <= set(c) or set(c) - set(CHECK_KEYS) - set(CHECK_OPTS):
        raise ValueError("run file {}: [checks] must name {} and may name {} (it names {}; one control: the run is checked against it "
                         "alone)".format(path, CHECK_KEYS, CHECK_OPTS, sorted(c)))
    if "early" in c and not (isinstance(c["early"], list) and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in c["early"])
                             and isinstance(c.get("early_games"), int) and c["early_games"] > 0):
        raise ValueError("run file {}: [checks] early must be a list of run-updates (whole, above 0) with early_games (games a map, "
                         "above 0) beside it".format(path))
    if "baseline" in c and not isinstance(c["baseline"], bool):
        raise ValueError("run file {}: [checks] baseline must be true or false".format(path))
    if "early_games" in c and "early" not in c:
        raise ValueError("run file {}: [checks] early_games without early".format(path))
    r = doc["run"]
    if set(r) != set(RUN_KEYS):
        raise ValueError("run file {}: [run] must name exactly {} (it names {})".format(path, RUN_KEYS, sorted(r)))
    scheds = doc.get("schedule", [])
    seen = set()
    for s in scheds:
        if set(s) != set(SCHED_KEYS):
            raise ValueError("run file {}: a schedule must name exactly {} (it names {})".format(path, SCHED_KEYS, sorted(s)))
        if s["name"] not in T:
            raise ValueError("run file {}: {} is not a trainer setting ({}); a game setting changes only in settings/game.toml".format(
                path, s["name"], T.path))
        if s["name"] in seen:
            raise ValueError("run file {}: {} is scheduled twice".format(path, s["name"]))
        if s["name"] in own:
            raise ValueError("run file {}: {} is both in [settings] and scheduled".format(path, s["name"]))
        seen.add(s["name"])
        if not (isinstance(s["from_update"], int) and isinstance(s["to_update"], int) and 0 <= s["from_update"] < s["to_update"]):
            raise ValueError("run file {}: {}: from update {} must be below to update {} (whole updates, 0 or more)".format(
                path, s["name"], s["from_update"], s["to_update"]))
        for v in (s["from_value"], s["to_value"]):
            cur = getattr(T, s["name"])
            if type(v) is not type(cur) and not (isinstance(v, (int, float)) and not isinstance(v, bool)
                                                  and isinstance(cur, (int, float)) and not isinstance(cur, bool)):
                raise ValueError("run file {}: {}: {!r} is not of the setting's kind ({!r})".format(path, s["name"], v, cur))
        for u in range(s["from_update"], s["to_update"] + 1):
            vals = dict(T.items())
            vals[s["name"]] = value_at(s, u)
            check_folded(vals, path)
    return dict(run=r, schedules=scheds, checks=dict(c), settings=own)


def checks_json(R, root):
    """the run folder's checks.json (checks/trainer_entry.py reads it) from the run file's [checks]: the control as an absolute path, which
    must exist (refused here, at the start, never at the first check)"""
    c = dict(R["checks"])
    c["control"] = os.path.normpath(c["control"] if os.path.isabs(c["control"]) else os.path.join(root, *str(c["control"]).split("/")))
    if not os.path.isfile(c["control"]):
        raise ValueError("the run's control {} is missing (the run file's [checks] control)".format(c["control"]))
    return c


def value_at(s, update):
    """a schedule's value at an update: the from value up to its from update, the to value from its to update, a straight line between"""
    a, b, u0, u1 = s["from_value"], s["to_value"], s["from_update"], s["to_update"]
    if update <= u0:
        return a
    if update >= u1:
        return b
    if isinstance(a, bool) or not isinstance(a, (int, float)):
        raise ValueError("{}: only a number moves on a straight line".format(s["name"]))
    return a + (b - a) * (update - u0) / (u1 - u0)


def schedules_at(R, run_update):
    """{name: value} of every schedule at this run-update (the run's own count of its completed updates, from 0)"""
    return {s["name"]: value_at(s, run_update) for s in R["schedules"]}


def in_force(T, values):
    """the scheduled values `values` ({name: value}) in force for the calling thread's reads of T"""
    T._tl.over = dict(values)


def apply_schedules(T, R, run_update):
    """the scheduled values at this run-update, in force for the calling thread; returns {name: value} (the update's record)"""
    out = schedules_at(R, run_update)
    in_force(T, out)
    return out


START_FILE = "start.json"                                    # the run folder's record of what its start brought (start30.py writes it)


def write_start(run_dir, start, records):
    """<run>/start.json: the start folder and the number of update records (metrics.jsonl's lines) it brought into the run folder"""
    with open(os.path.join(run_dir, START_FILE), "w", encoding="utf-8") as fh:
        json.dump(dict(start=start, records=int(records)), fh, indent=1)


def count_records(path):
    """the update records of a metrics.jsonl (its non-empty lines; 0 when there is none)"""
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return sum(1 for x in fh if x.strip())


def start_records(run_dir):
    """the update records the run's start brought into its folder (<run>/start.json); an error when start.json is missing"""
    p = os.path.join(run_dir, START_FILE)
    if not os.path.isfile(p):
        raise ValueError("{}: no {} (the number of records the start brought; start30.py writes it): the run's own update count "
                         "cannot be read".format(run_dir, START_FILE))
    return int(json.load(open(p, encoding="utf-8"))["records"])


def run_clock(recorded, saved):
    """the run's own clock at a (re)start: the run-updates its saved network has learnt -> (clock, note).
    recorded: the run's update records (metrics.jsonl's lines past the start's); saved: the run-update count policy.pt holds (None: a
    save no update of this run wrote, the start's copy). The network, its optimiser and the clock go together: the clock is the save's.
    A save is written after every update's record (emit_metrics), so the records are the save's count, or one more when a stop came
    between the two: that update's learning is lost, its record stays, and the run plays it again under the same run-update (note says
    so). Anything else cannot be the run folder's own history: an error."""
    if saved is None:
        if recorded != 0:
            raise ValueError("the run's policy.pt holds no run-update count but the run has {} update records: it is not a save this "
                             "trainer wrote after an update".format(recorded))
        return 0, None
    saved = int(saved)
    if recorded == saved:
        return saved, None
    if recorded == saved + 1:
        return saved, ("the last update record (run-update {}) is of an update whose learning was not saved (stopped between its record "
                       "and its save): the run continues from the save, at run-update {}, and records it again".format(saved, saved))
    raise ValueError("the run's policy.pt holds the network after {} run-updates but the run has {} update records".format(saved, recorded))


def run_updates_done(run_dir):
    """the updates this run has recorded = the run folder's records minus those its start brought (<run>/start.json); an error when
    start.json is missing or the records are fewer than the start's (the clock itself: run_clock, against the save)"""
    brought = start_records(run_dir)
    have = count_records(os.path.join(run_dir, "metrics.jsonl"))
    if have < brought:
        raise ValueError("{}: metrics.jsonl holds {} records, fewer than the {} its start brought".format(run_dir, have, brought))
    return have - brought


def minutes_to(until):
    """the minutes from now to a local time "YYYY-MM-DD HH:MM" (the run's stop; 3.0c's start.ps1 -Until)"""
    import datetime
    t = datetime.datetime.strptime(until, "%Y-%m-%d %H:%M")
    return (t - datetime.datetime.now()).total_seconds() / 60.0
