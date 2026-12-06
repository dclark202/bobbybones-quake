"""Stage 3's fourth tool: take out every module-level statement that assigns one of the named globals (and the comment lines right above
it that are its own), e.g. the first repository's save bookkeeping (PLAY_VARS: the names a save carried, now the settings file's
[player] block).

    python -m tests.replay.cut_names <module.py> --names A,B [--log <json>]"""
import argparse
import ast
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--names", required=True)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    names = set(a.names.split(","))
    src = open(a.path, encoding="utf-8", newline="").read()
    tree = ast.parse(src)
    lines = src.split("\n")
    spans = []
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            ids = {y.id for x in tg for y in ast.walk(x) if isinstance(y, ast.Name)}
            if ids and ids <= names:
                spans.append((n.lineno - 1, n.end_lineno - 1))
    for a_, b_ in sorted(spans, reverse=True):
        del lines[a_:b_ + 1]
    src = "\n".join(lines)
    ast.parse(src)
    open(a.path, "w", encoding="utf-8", newline="").write(src)
    print("{} statements, {} lines".format(len(spans), sum(b_ - a_ + 1 for a_, b_ in spans)))
    if a.log:
        json.dump([dict(first=a_ + 1, last=b_ + 1) for a_, b_ in spans], open(a.log, "w"))


if __name__ == "__main__":
    main()
