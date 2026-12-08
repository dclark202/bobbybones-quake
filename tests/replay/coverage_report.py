"""The share of a source file's lines a set of replays executed, and the executed-never lines grouped by the function they are in.

    python -m tests.replay.coverage_report <source.py> <coverage.json> [<coverage.json> ...] [--key <the file's key in the json>] [--out <json>]

A coverage file is {file path: [line, ...]} (tests/replay/record.py --coverage, tests/replay/play.py --coverage). A line counts when
it holds code (the compiler reports it). The lines never executed are listed by the function or method they are in (module level:
"<module>"), largest first: where a replay proves nothing about a line, a reader looks there."""
import argparse
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.replay.common import executable_lines  # noqa: E402


def owners(path):
    """line -> the innermost function's qualified name"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    own = {}

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nm = prefix + ch.name
                for ln in range(ch.lineno, ch.end_lineno + 1):
                    own[ln] = nm
                walk(ch, nm + ".")
            else:
                walk(ch, prefix)
    walk(tree, "")
    return own


def report(src, covs, key=None):
    lines = executable_lines(src)
    hit = set()
    want = os.path.normcase(os.path.abspath(src))
    for c in covs:
        d = json.load(open(c))
        for f, ls in d.items():
            if (key and f == key) or (not key and (os.path.normcase(os.path.abspath(f)) == want or f.replace("\\", "/").endswith(
                    "/" + os.path.basename(src)) or f == os.path.basename(src))):
                hit.update(ls)
    hit &= lines
    miss = sorted(lines - hit)
    own = owners(src)
    by = {}
    for ln in miss:
        by.setdefault(own.get(ln, "<module>"), []).append(ln)
    groups = sorted(((k, len(v), v[0], v[-1]) for k, v in by.items()), key=lambda x: -x[1])
    return dict(source=src, lines=len(lines), executed=len(hit), share=round(len(hit) / max(1, len(lines)), 4), never=len(miss),
                never_by_function=[dict(function=k, lines=n, first=a, last=b) for k, n, a, b in groups])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("coverage", nargs="+")
    ap.add_argument("--key", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    r = report(a.source, a.coverage, a.key)
    print("{}: {} lines of code, {} executed ({:.1%}), {} never".format(os.path.basename(a.source), r["lines"], r["executed"], r["share"], r["never"]))
    for g in r["never_by_function"][:a.top]:
        print("  {:6d}  {} (lines {} to {})".format(g["lines"], g["function"], g["first"], g["last"]))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
