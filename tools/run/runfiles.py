"""What the run tools (tools/run/prestart.py, readout.py, watch.py, report.py) read about a run, read-only: its own file, its tools
file, the trainer's settings file and the run's folder. Nothing here imports the game or the trainer, so the tools run under any
Python 3.11 or later and never load torch.

A run's files (docs/runs/<run>/):
  run.toml    the run's own file, read by the trainer (teacher/train/settings30.py run_file: it refuses any table but [run], [checks],
              [settings] and [[schedule]], so nothing for the tools may go in it)
  tools.toml  the run's settings for these tools, never read by the trainer:
                [prestart] the "off = identical" replay tests of rule 20 ([[prestart.replay]] module = "...", args = [...])
                [readout]  update = [<dotted paths in a metrics.jsonl record>], check = [<dotted paths in a check's check.json>]
                [monitor]  clock = "..." (plain words; absent: made from the schedules), expect = "...", hourly_minutes, morning,
                           and the card's "shown wrong by" lines, each either a plain string (wrong_if = ["...", ...]) or a
                           structured alarm the tools compare themselves:
                  [[monitor.alarm]]
                  at = [20, 40]          # the updates it is read at, or "any" (every check, or every update for an update number)
                  path = "..."           # a check's number ("summary. ..." in checks/u<n>/check.json) or an update's (metrics.jsonl)
                  op = "<"               # < <= > >= == != ; without op the numbers are shown and the session reads them (why = "...")
                  value = 0.4            # a number, or a path of the same kind (e.g. the opponent seat's value in the same check)
                  text = "..."           # the card's words
"""
import math
import os
import re
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TRAIN_SETTINGS = os.path.join(ROOT, "settings", "train30.toml")


def run_dir_docs(run, root=ROOT):
    return os.path.join(root, "docs", "runs", run)


def run_file_path(run, root=ROOT):
    return os.path.join(run_dir_docs(run, root), "run.toml")


def tools_file_path(run, root=ROOT):
    return os.path.join(run_dir_docs(run, root), "tools.toml")


def load_toml(path):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_run(run, root=ROOT):
    """the run's own file, parsed (refused by the caller when missing)"""
    return load_toml(run_file_path(run, root))


def load_tools(run, root=ROOT):
    """the run's tools file, parsed; {} when the run has none"""
    p = tools_file_path(run, root)
    return load_toml(p) if os.path.exists(p) else {}


def train_setting(name, run_doc=None, path=TRAIN_SETTINGS):
    """a trainer setting's value: the run file's [settings] value where it names one, else the settings file's (its tables are only
    groups: every name is flat, as teacher/train/settings30.py reads them)"""
    if run_doc is not None and name in run_doc.get("settings", {}):
        return run_doc["settings"][name]
    doc = load_toml(path)
    if name in doc and not isinstance(doc[name], dict):
        return doc[name]
    for v in doc.values():
        if isinstance(v, dict) and name in v:
            return v[name]
    raise KeyError("{} names no {}".format(path, name))


def run_folder(run_doc, root=ROOT):
    """the run's own folder (<runs_dir>/<name>, outside git)"""
    return os.path.normpath(os.path.join(root, *str(train_setting("runs_dir", run_doc)).split("/"), run_doc["run"]["name"]))


def expand(path):
    """a dotted path with brace choices -> the paths it names, in order: "a.{x,y}.b" -> ["a.x.b", "a.y.b"] (several braces multiply;
    no nesting). Keys may hold spaces ("d30e.real game.frag_share.rg")"""
    i = path.find("{")
    if i < 0:
        return [path]
    j = path.find("}", i)
    if j < 0:
        raise ValueError("an unclosed brace in {!r}".format(path))
    out = []
    for choice in path[i + 1:j].split(","):
        out += expand(path[:i] + choice.strip() + path[j + 1:])
    return out


MISSING = object()


def get_path(doc, path):
    """the value a dotted path names in a parsed record, or MISSING. A part that is a whole number indexes a list ("legs.speed.1" is
    the second number of the list at legs.speed)"""
    return _get_parts(doc, path.split("."))


def _get_parts(cur, parts):
    """get_path on a path split at its dots. A record's key may itself hold a dot (3.0g H2: d30g.copies.kept's "lg.owned"): where a part is
    not a key of the dict, the part joined with the parts after it is tried, the shortest join first"""
    if not parts:
        return cur
    k = parts[0]
    if isinstance(cur, dict):
        if k in cur:
            v = _get_parts(cur[k], parts[1:])
            if v is not MISSING:
                return v
        for j in range(2, len(parts) + 1):
            kj = ".".join(parts[:j])
            if kj in cur:
                v = _get_parts(cur[kj], parts[j:])
                if v is not MISSING:
                    return v
        return MISSING
    if isinstance(cur, list) and k.isdigit() and int(k) < len(cur):
        return _get_parts(cur[int(k)], parts[1:])
    return MISSING


def leaf_paths(doc, prefix=""):
    """every (dotted path, value) in a parsed record whose value is a number or yes/no, in the record's order; lists are entered by
    index (path.0, path.1, ...). Strings and empty values are left out"""
    if isinstance(doc, dict):
        for k, v in doc.items():
            yield from leaf_paths(v, "{}.{}".format(prefix, k) if prefix else str(k))
    elif isinstance(doc, list):
        for i, v in enumerate(doc):
            yield from leaf_paths(v, "{}.{}".format(prefix, i) if prefix else str(i))
    elif isinstance(doc, (int, float)):         # bool is an int: yes/no values are kept
        yield prefix, doc


# ---- the card's "shown wrong by" lines as alarms ([monitor] alarm and wrong_if) ----

OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
       "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def at_of_text(text):
    """the updates a plain "shown wrong by" line names ("update 20 or 40: ..." -> [20, 40]); "any update" or none named -> "any"
    (a line that names no update is read at every check)"""
    m = re.match(r"\s*updates?\s+([0-9][0-9 ,]*(?:(?:or|and|,)\s*[0-9]+\s*)*)\s*:", text)
    if not m:
        return "any"
    return [int(x) for x in re.findall(r"[0-9]+", m.group(1))]


def alarms(tools):
    """[monitor] alarm entries then the plain wrong_if strings, each as {id, at, path, of, op, value, text, why}; `of` is "check" for a
    path into check.json (it starts "summary.") and "update" for a path into a metrics.jsonl record"""
    mon = tools.get("monitor", {})
    out = []
    for a in mon.get("alarm", []):
        at = a.get("at", "any")
        if at != "any":
            at = [int(x) for x in (at if isinstance(at, list) else [at])]
        path, op = a.get("path"), a.get("op")
        if op is not None and op not in OPS:
            raise ValueError("an alarm's op {!r} is not one of {}".format(op, " ".join(OPS)))
        if op is not None and (path is None or "value" not in a):
            raise ValueError("an alarm with op {!r} needs a path and a value: {!r}".format(op, a.get("text")))
        if "text" not in a:
            raise ValueError("an alarm without text: {!r}".format(a))
        of = a.get("of") or (("check" if path.startswith("summary.") else "update") if path else None)
        out.append(dict(id=len(out) + 1, at=at, path=path, of=of, op=op, value=a.get("value"), text=a["text"],
                        why=a.get("why") or ("" if op else "no machine test")))
    for w in mon.get("wrong_if", []):
        out.append(dict(id=len(out) + 1, at=at_of_text(w), path=None, of=None, op=None, value=None, text=w,
                        why="plain words: no machine test"))
    return out


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def judge(alarm, doc):
    """an alarm read on one document (a check's check.json or one metrics.jsonl record) ->
    {"verdict": "tripped" | "not tripped" | "cannot be read: ..." | "not machine-checked: ...", "value": .., "ref": ..}"""
    if alarm["path"] is None:
        return dict(verdict="not machine-checked: " + alarm["why"], value=MISSING, ref=MISSING)
    v = get_path(doc or {}, alarm["path"])
    ref = alarm["value"]
    if isinstance(ref, str):
        ref = get_path(doc or {}, ref)
    if alarm["op"] is None:
        return dict(verdict="not machine-checked: " + alarm["why"], value=v, ref=ref)
    if v is MISSING or v is None or not number(v):
        return dict(verdict="cannot be read: {} holds no number at {}".format("the check" if alarm["of"] == "check" else "the record",
                                                                              alarm["path"]), value=v, ref=ref)
    if ref is MISSING or ref is None or not number(ref):
        return dict(verdict="cannot be read: no number at {}".format(alarm["value"]), value=v, ref=ref)
    if isinstance(v, float) and math.isnan(v):
        return dict(verdict="tripped (the number is nan)", value=v, ref=ref)
    return dict(verdict="tripped" if OPS[alarm["op"]](v, ref) else "not tripped", value=v, ref=ref)


def tail(path, off):
    """the complete lines written to a file after byte `off` -> (lines, the offset after the last complete line). A line still being
    written (no newline yet) is left for the next look; a file shorter than `off` was replaced and is read from its start. Opened for
    reading only, shared: the writer goes on writing."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return [], off
    if size < off:
        off = 0
    if size == off:
        return [], off
    with open(path, "rb") as fh:
        fh.seek(off)
        data = fh.read(size - off)
    end = data.rfind(b"\n")
    if end < 0:
        return [], off
    return [ln.decode("utf-8", "replace").rstrip("\r") for ln in data[:end + 1].split(b"\n")[:-1]], off + end + 1
