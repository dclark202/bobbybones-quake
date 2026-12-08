"""Stage 4's tool: split the game's one module into files by part, with no change of behaviour.

    python -m tests.replay.split <game_dir> --plan <plan.json> [--dry]

The plan (json): {"module": "duel_env_ffa", "base": [[file, last line], ...], "parts": {file: {"class": name, "doc": text,
"methods": [name, ...]}}, "rest": file}.

- The module's own code before its last class (constants, tables, helpers, the small classes) is cut at the plan's lines into files
  that follow each other: each starts with `from <the file before> import *` and ends with `__all__` naming every one of its globals
  (the private ones too), so the last one holds the whole namespace, in the original order. A module-level function whose body
  reads a name defined only in a later file is refused (it would not find it).
- The methods of the game's class go, verbatim, into part classes (one file each); the methods the plan does not name go into
  "rest". Every part file starts with `from <the last base file> import *`. A property's getter and setter stay together.
- The module itself becomes the class assembled from the parts (its own class-level statements and docstring kept), re-exporting
  the whole namespace, so `import duel_env_ffa` sees what it saw.
Every file is checked to parse; the plan must name each method at most once."""
import argparse
import ast
import builtins
import json
import os


def free_names(fn):
    """the names a function reads that it does not bind itself"""
    bound = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    if fn.args.vararg:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        bound.add(fn.args.kwarg.arg)
    for t in ast.walk(fn):
        if isinstance(t, ast.Name) and isinstance(t.ctx, (ast.Store, ast.Del)):
            bound.add(t.id)
        elif isinstance(t, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in t.names)
        elif isinstance(t, (ast.FunctionDef, ast.ClassDef)) and t is not fn:
            bound.add(t.name)
        elif isinstance(t, ast.ExceptHandler) and t.name:
            bound.add(t.name)
        elif isinstance(t, ast.arg):
            bound.add(t.arg)
    return {t.id for t in ast.walk(fn) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)} - bound - set(dir(builtins))


def defined(stmts):
    out = set()
    for n in stmts:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in n.names)
        else:
            for t in ast.walk(n):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    out.add(t.id)
    return out


TAIL = '\n\n__all__ = [_k for _k in dir() if not _k.startswith("__")]      # (every global, the private ones too: the next file imports them all)\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game_dir")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.plan, encoding="utf-8"))
    mod = P["module"]
    path = os.path.join(a.game_dir, mod + ".py")
    src = open(path, encoding="utf-8").read()
    lines = src.split("\n")
    tree = ast.parse(src)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef)][-1]
    assert cls is tree.body[-1], "the game's class must be the module's last statement"
    head_end = (cls.decorator_list[0].lineno if cls.decorator_list else cls.lineno) - 1    # (lines before the class: 1 .. head_end)
    # the comment lines right above the class belong to it
    while head_end > 0 and lines[head_end - 1].lstrip().startswith("#"):
        head_end -= 1
    files = {}
    # ---- the base files
    cuts = [int(x[1]) for x in P["base"]]
    assert cuts == sorted(cuts) and cuts[-1] >= head_end, "the base files must cover lines 1 to {}".format(head_end)
    prev, start = None, 0
    seen = set()
    docmod = ast.get_docstring(tree)
    for (fname, last) in P["base"]:
        last = min(int(last), head_end)
        body = lines[start:last]
        stmts = [n for n in tree.body if n.lineno - 1 >= start and n.end_lineno <= last]
        part_defs = defined(stmts)
        for n in stmts:
            if isinstance(n, ast.FunctionDef):
                later = {x for x in free_names(n) if x not in seen | part_defs}
                assert not later, "{}: {} reads {} defined in a later file".format(fname, n.name, sorted(later))
        seen |= part_defs
        hdr = ['"""(carry stage 4) the game\'s shared names, part {}: lines {} to {} of the module as it stood before the split."""'.format(
            fname, start + 1, last)]
        if prev:
            hdr.append("from {} import *  # noqa: F401,F403  (the files before this one, in order)".format(prev))
        text = "\n".join(hdr + body) + TAIL
        if start == 0:                                       # (the module's own docstring and future imports stay at the top)
            text = "\n".join(body) + TAIL
        files[fname] = text
        prev, start = fname, last
    base_last = prev
    # ---- the parts
    methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
    named = {}
    for f, spec in P["parts"].items():
        for mname in dict.fromkeys(spec["methods"]):
            assert mname in methods, "no method " + mname
            assert mname not in named, "{} named twice".format(mname)
            named[mname] = f
    rest = P["rest"]
    groups = {}
    for m in cls.body:
        if isinstance(m, ast.FunctionDef):
            f = named.get(m.name, rest)
            groups.setdefault(f, []).append(m)
    # a property: its setter goes where its getter is
    for f, ms in list(groups.items()):
        for m in ms:
            for d in m.decorator_list:
                if isinstance(d, ast.Attribute) and d.attr == "setter":
                    gf = [g for g, xs in groups.items() if any(x.name == m.name and x is not m for x in xs)]
                    assert gf and gf[0] == f, "a property's setter apart from its getter: " + m.name
    order = list(P["parts"]) + ([rest] if rest not in P["parts"] else [])
    part_cls = {}
    for f in order:
        ms = groups.get(f, [])
        if not ms:
            continue
        cname = P["parts"].get(f, {}).get("class") or "".join(w.capitalize() for w in f.split("_")) + "Part"
        doc = P["parts"].get(f, {}).get("doc") or "the game's methods of this part"
        out = ['"""(carry stage 4) {}: methods of the game (DuelEnv), moved here verbatim from the one module."""'.format(doc),
               "from {} import *  # noqa: F401,F403  (the game's shared names)".format(base_last), "", "",
               "class {}:".format(cname), '    """{}"""'.format(doc), ""]
        for m in ms:
            a0 = (m.decorator_list[0].lineno if m.decorator_list else m.lineno) - 1
            k = a0 - 1
            while k >= cls.lineno and lines[k].strip().startswith("#") and lines[k].startswith("    #"):
                k -= 1
            out.extend(lines[k + 1:m.end_lineno])
            out.append("")
        files[f] = "\n".join(out) + "\n"
        part_cls[f] = cname
    # ---- the module: the class from its parts
    others = [n for n in cls.body if not isinstance(n, ast.FunctionDef)]
    body_lines = []
    for n in others:
        a0 = n.lineno - 1
        body_lines.extend(lines[a0:n.end_lineno])
    bases = ", ".join(part_cls[f] for f in order if f in part_cls)
    mod_doc = '"""{}"""'.format((docmod or "").replace('"""', "'''")) if docmod else ""
    text = [mod_doc, "from {} import *  # noqa: F401,F403  (the game's shared names, re-exported)".format(base_last)]
    for f in order:
        if f in part_cls:
            text.append("from {} import {}  # noqa: E402".format(f, part_cls[f]))
    text += ["", "", "class {}({}):".format(cls.name, bases)]
    text += body_lines if body_lines else ["    pass"]
    files[mod] = "\n".join(text) + TAIL
    for f, t in files.items():
        ast.parse(t)
        print("{:28s} {:6d} lines".format(f + ".py", t.count("\n")))
    if not a.dry:
        for f, t in files.items():
            open(os.path.join(a.game_dir, f + ".py"), "w", encoding="utf-8", newline="").write(t)


if __name__ == "__main__":
    main()
