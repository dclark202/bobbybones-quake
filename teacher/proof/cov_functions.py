"""Proof 5a, the coverage reading: from one or more coverage files ({file: [executed lines]}, ref_check_cov.py), each source file's
functions (and classes' methods) with whether any of their lines ran, and inside each that ran, its lines that never ran.

    python teacher/proof/cov_functions.py <cov.json> [<cov.json> ...] [--files attn.py,btoken.py] [--lines]"""
import argparse
import ast
import json
import os


def executable(path):
    src = open(path, encoding="utf-8").read()
    code = compile(src, path, "exec")
    out, stack = set(), [code]
    while stack:
        c = stack.pop()
        for _, _, ln in c.co_lines():
            if ln is not None:
                out.add(ln)
        stack.extend(k for k in c.co_consts if hasattr(k, "co_lines"))
    return out


def functions(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                nm = prefix + ch.name
                out.append((nm, ch.lineno, ch.end_lineno, isinstance(ch, ast.ClassDef)))
                walk(ch, nm + ".")
    walk(tree, "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cov", nargs="+")
    ap.add_argument("--files", default="")
    ap.add_argument("--lines", action="store_true")
    a = ap.parse_args()
    hit = {}
    for c in a.cov:
        for f, v in json.load(open(c)).items():
            hit.setdefault(os.path.normcase(f), set()).update(v)
    want = [x for x in a.files.split(",") if x]
    for f in sorted(hit):
        if want and os.path.basename(f) not in want:
            continue
        if not want and not hit[f]:
            continue
        ex = executable(f)
        h = hit[f] & ex
        print("== {}: {} of {} lines".format(os.path.basename(f), len(h), len(ex)))
        if not want:
            continue
        for nm, a0, a1, is_cls in functions(f):
            body = {x for x in ex if a0 <= x <= a1}
            ran = body & h
            if is_cls:
                continue
            if not ran - {a0}:
                print("   NEVER  {} ({}-{})".format(nm, a0, a1))
            else:
                miss = sorted(body - h)
                print("   ran    {} ({}-{}){}".format(nm, a0, a1, ": not run {}".format(miss) if (a.lines and miss) else ": {} lines not run".format(len(miss)) if miss else ""))


if __name__ == "__main__":
    main()
