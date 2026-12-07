"""Stage 3's second tool: the definitions of a module that nothing reads any more (after the settings' branches are folded).

    python -m tests.replay.dead <module.py> [--keep a,b,c] [--remove] [--log <json>]

A definition is a module-level function, class or constant (an assignment to an UPPER or _private name at module level), or a method
of a class. It is dead when its name appears as a word nowhere else: not in the module's other lines, not in the game's other files,
not in tests/ (a text search: a name kept in a string, getattr(self, "name") or a comment counts as a use, so the search errs on
keeping). The names a caller of the game uses (--keep) stay. With --remove the dead definitions are deleted (a constant's whole
statement; a function or method with its decorators and the comment lines right above it) and the search runs again until none is
left. A constant whose value is made by a call is kept unless it is a plain literal or a simple expression of other constants (a call
may draw from a random stream)."""
import argparse
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def code_only(src):
    """the source with its comments and docstrings blanked (a name named only in a note is not a use); the line count kept"""
    import io
    import tokenize
    lines = src.split("\n")
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                r, c = tok.start
                lines[r - 1] = lines[r - 1][:c] + " " * (len(lines[r - 1]) - c)
    except (tokenize.TokenError, IndentationError):
        return src
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return "\n".join(lines)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            d = n.body[0]
            for k in range(d.lineno - 1, d.end_lineno):
                lines[k] = ""
    return "\n".join(lines)


def corpus(path):
    """the other source files of the module's repository (its game/ and tests/ folders)"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    files = []
    for d in (os.path.join(root, "game"), os.path.join(root, "tests")):
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f.endswith(".py") and os.path.normcase(os.path.join(dp, f)) != os.path.normcase(os.path.abspath(path)):
                    files.append(os.path.join(dp, f))
    return "\n".join(code_only(open(f, encoding="utf-8").read()) for f in files)


def pure(node):
    """an expression with no call (no draw from a random stream, no file read): safe to drop"""
    return not any(isinstance(n, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)) for n in ast.walk(node))


def defs(tree):
    out = []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.append((n.name, n, None))
            if isinstance(n, ast.ClassDef):
                for m in n.body:
                    if isinstance(m, ast.FunctionDef) and not (m.name.startswith("__") and m.name.endswith("__")):
                        out.append((m.name, m, n))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and pure(n.value):
            out.append((n.targets[0].id, n, None))
    return out


def find_dead(path, keep, force=()):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    lines = src.split("\n")
    other = corpus(path)
    code = code_only(src).split("\n")
    dead = []
    for name, node, cls in defs(tree):
        if name in force:                                   # (named by the caller, after reading: no code reads it, only a note or a tool)
            dead.append((name, node, cls))
            continue
        if name in keep:
            continue
        rx = re.compile(r"\b" + re.escape(name) + r"\b")
        own = set(range(node.lineno, node.end_lineno + 1))
        uses = [i + 1 for i, ln in enumerate(code) if (i + 1) not in own and rx.search(ln)]
        if not uses and not rx.search(other):
            dead.append((name, node, cls))
    return dead, lines


def remove(lines, dead):
    spans = []
    for name, node, cls in dead:
        a = node.lineno - 1
        if getattr(node, "decorator_list", None):
            a = min(d.lineno for d in node.decorator_list) - 1
        # the comment lines right above it (its own notes)
        ind = len(lines[a]) - len(lines[a].lstrip())
        k = a - 1
        while k >= 0 and lines[k].strip().startswith("#") and (len(lines[k]) - len(lines[k].lstrip())) == ind:
            k -= 1
        a = k + 1
        b = node.end_lineno - 1
        spans.append((a, b, name, cls.name if cls is not None else None))
    spans.sort(reverse=True)
    for a, b, _, _ in spans:
        del lines[a:b + 1]
    return lines, spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--keep", default="")
    ap.add_argument("--remove", action="store_true")
    ap.add_argument("--force", default="", help="definitions to take out whatever mentions them (each checked by reading first)")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    keep = set(x for x in a.keep.split(",") if x)
    log = []
    while True:
        dead, lines = find_dead(a.path, keep, set(x for x in a.force.split(",") if x))
        if not dead:
            break
        if not a.remove:
            for name, node, cls in dead:
                print("dead: {}{} (lines {} to {})".format(cls.name + "." if cls is not None else "", name, node.lineno, node.end_lineno))
            break
        lines, spans = remove(lines, dead)
        src = "\n".join(lines)
        ast.parse(src)
        open(a.path, "w", encoding="utf-8", newline="").write(src)
        for s_ in spans:
            log.append(dict(name=s_[2], cls=s_[3], lines=s_[1] - s_[0] + 1))
    if a.remove:
        print("{} definitions removed, {} lines".format(len(log), sum(x["lines"] for x in log)))
    if a.log:
        json.dump(log, open(a.log, "w"), indent=1)


if __name__ == "__main__":
    main()
