"""What the run tools (tools/run/prestart.py, readout.py, monitor_prompt.py) read about a run, read-only: its own file, its tools
file, the trainer's settings file and the run's folder. Nothing here imports the game or the trainer, so the tools run under any
Python 3.11 or later and never load torch.

A run's files (docs/runs/<run>/):
  run.toml    the run's own file, read by the trainer (teacher/train/settings30.py run_file: it refuses any table but [run], [checks],
              [settings] and [[schedule]], so nothing for the tools may go in it)
  tools.toml  the run's settings for these tools, never read by the trainer:
                [prestart] the "off = identical" replay tests of rule 20 ([[prestart.replay]] module = "...", args = [...])
                [readout]  update = [<dotted paths in a metrics.jsonl record>], check = [<dotted paths in a check's check.json>]
                [monitor]  expect = "...", wrong_if = ["...", ...], clock = "..." (plain words; absent: made from the schedules)
"""
import os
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
    """the value a dotted path names in a parsed record, or MISSING"""
    cur = doc
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return MISSING
    return cur
