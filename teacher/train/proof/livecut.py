"""The carry's tool for the live file (W-045): 3.0c's live.json machinery cut from the trainer, every value it set made a setting.

    python livecut.py <trainer30.py> --known <known.json with "cells"> --applied <live_applied.json> --out-settings <live_settings.json>

In the first repository the trainer read <run>/live.json before every rollout and set, from its trainer names (lt_), arguments
(a.X = ...) and one-number cells of main() (X[i] = ...). Here a value that changes during a run is a schedule in the run's own file, set
on the settings object (settings30.apply_schedules). So:
  - the block that reads the file (`if os.path.exists(LIVE_PATH): ...` in pre_rollout) is deleted, and with it every name only it used;
  - each cell X[i] it set from the live name K is read as the setting a.<k> wherever main() reads X[i] (k: K in lower case), so a
    schedule moves it; its value in the settings file is the one 3.0c held at its end (the probe's cells, read after the first live
    read, at update 1: the trainer's own numbers, not the file's);
  - an argument it set (a.X = ...) is the setting a.X at 3.0c's end value (the probe's args);
A cell some other line also writes is not converted (listed). Prints what it did; writes {setting: value} for the settings file."""
import argparse
import ast
import json
import re
import sys


def key_of(node):
    """the live name an expression reads from lt_ (lt_.get("K", ...) or lt_["K"]), or None"""
    for t in ast.walk(node):
        if isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute) and t.func.attr == "get" and isinstance(t.func.value, ast.Name) \
                and t.func.value.id == "lt_" and t.args and isinstance(t.args[0], ast.Constant):
            return t.args[0].value
        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "lt_" and isinstance(t.slice, ast.Constant):
            return t.slice.value
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--known", required=True)
    ap.add_argument("--applied", required=True)
    ap.add_argument("--out-settings", required=True)
    o = ap.parse_args()
    src = open(o.path, encoding="utf-8").read()
    K = json.load(open(o.known))
    force = json.load(open(o.applied))["in_force"]
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"][0]
    blk = [t for t in ast.walk(fn) if isinstance(t, ast.If) and ast.unparse(t.test) == "os.path.exists(LIVE_PATH)"]
    assert len(blk) == 1, len(blk)
    blk = blk[0]
    inside = {id(t) for t in ast.walk(blk)}
    cells, args_set = {}, set()                              # {(NAME, i): live key}
    for t in ast.walk(blk):
        if isinstance(t, ast.Assign) and len(t.targets) == 1:
            tg, k = t.targets[0], key_of(t.value)
            if isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Name) and isinstance(tg.slice, ast.Constant) and k:
                cells[(tg.value.id, tg.slice.value)] = k
            elif isinstance(tg, ast.Attribute) and isinstance(tg.value, ast.Name) and tg.value.id == "a":
                args_set.add(tg.attr)
        if isinstance(t, ast.For) and isinstance(t.iter, ast.Tuple) and isinstance(t.target, ast.Tuple):
            hv = t.target.elts[1].id
            for el in t.iter.elts:
                kk, nm = el.elts[0].value, el.elts[1]
                for u in ast.walk(t):
                    if isinstance(u, ast.Assign) and isinstance(u.targets[0], ast.Subscript) and isinstance(u.targets[0].value, ast.Name) \
                            and u.targets[0].value.id == hv and isinstance(nm, ast.Name):
                        cells[(nm.id, u.targets[0].slice.value)] = kk
    # other writers of a cell (outside the block)
    other_w = set()
    for t in ast.walk(fn):
        if id(t) in inside:
            continue
        if isinstance(t, ast.Subscript) and isinstance(t.ctx, ast.Store) and isinstance(t.value, ast.Name):
            other_w.add(t.value.id)
    conv = {c: k for c, k in cells.items() if c[0] not in other_w}
    skipped = {c: k for c, k in cells.items() if c[0] in other_w}
    values = {}
    for (nm, i), k in sorted(conv.items()):
        if nm not in K["cells"]:
            print("NOT A CELL AT THE END (no value): {}[{}] <- {}".format(nm, i, k))
            continue
        values[k.lower()] = K["cells"][nm][i]
    for at in sorted(args_set):
        values[at] = K["args"][at]
    lines = src.split("\n")
    edits = []
    for t in ast.walk(fn):                                    # reads X[i] -> a.<k>
        if id(t) in inside:
            continue
        if isinstance(t, ast.Subscript) and isinstance(t.ctx, ast.Load) and isinstance(t.value, ast.Name) and isinstance(t.slice, ast.Constant) \
                and (t.value.id, t.slice.value) in conv and conv[(t.value.id, t.slice.value)].lower() in values and t.lineno == t.end_lineno:
            edits.append((t.lineno - 1, t.col_offset, t.end_col_offset, "a." + conv[(t.value.id, t.slice.value)].lower()))
    for ln, c0, c1, txt in sorted(edits, reverse=True):
        lines[ln] = lines[ln][:c0] + txt + lines[ln][c1:]
    a0, b0 = blk.lineno - 1, blk.end_lineno - 1
    ind = len(lines[a0]) - len(lines[a0].lstrip())
    lines[a0:b0 + 1] = [" " * ind + "LIVE_REC = settings30.apply_schedules(a, RUN, update) or None   # (the run's schedules at this update; "
                        "3.0c's live.json in the first repository)"]
    out = "\n".join(lines)
    ast.parse(out)
    open(o.path, "w", encoding="utf-8", newline="\n").write(out)
    json.dump(values, open(o.out_settings, "w"), indent=1, sort_keys=True)
    print("{} cells made settings ({} reads), {} arguments; not converted (written elsewhere too): {}".format(
        len(conv), len(edits), len(args_set), sorted("{}[{}]<-{}".format(c[0], c[1], k) for c, k in skipped.items())))
    print("values at 3.0c's end:", json.dumps(values, sort_keys=True))


if __name__ == "__main__":
    main()
