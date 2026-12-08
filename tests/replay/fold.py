"""Stage 3's tool: fold the branches a module's settings decide (an `if` whose test is a known constant, an `x if T else y` whose T is).

    python -m tests.replay.fold <module.py> --names A,B,C [--values <json>] [--dry]

The values of the named module-level constants come from the module itself, imported under the settings file (a name is folded only
if the module never assigns it inside a function and assigns it once at module level, so its value is the same for every line that
reads it). Each fold edits the source text, keeping comments: a true `if` keeps its body (dedented), a false one keeps its `else`
(an `elif` becomes the `if`), a false one without `else` is removed (`pass` where its block would be empty). Nested folds are done in
passes, outermost first. Prints every fold (line, the test, the outcome) so the cut list can name them."""
import argparse
import ast
import json
import os
import sys

UNKNOWN = object()


class Ev(ast.NodeVisitor):
    """a test's value from the known constants, or UNKNOWN"""

    def __init__(self, known):
        self.k = known

    def ev(self, n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            return self.k.get(n.id, UNKNOWN)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "S":
            return self.k.get("S." + n.attr, UNKNOWN)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
            return self.k.get("self." + n.attr, UNKNOWN)      # (an attribute the game sets once at its build: --self G=2,lab=None)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            v = self.ev(n.operand)
            return UNKNOWN if v is UNKNOWN else (not v)
        if isinstance(n, ast.BoolOp):
            vals = [self.ev(x) for x in n.values]
            if isinstance(n.op, ast.And):
                if any(v is not UNKNOWN and not v for v in vals):
                    return False                       # (one false operand: the whole is falsy; only the truth value is used)
                return True if all(v is not UNKNOWN for v in vals) else UNKNOWN
            if any(v is not UNKNOWN and v for v in vals):
                return True
            return False if all(v is not UNKNOWN for v in vals) else UNKNOWN
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = self.ev(n.left), self.ev(n.comparators[0])
            if a is UNKNOWN or b is UNKNOWN:
                return UNKNOWN
            op = n.ops[0]
            try:
                return {ast.Eq: lambda: a == b, ast.NotEq: lambda: a != b, ast.Gt: lambda: a > b, ast.GtE: lambda: a >= b,
                        ast.Lt: lambda: a < b, ast.LtE: lambda: a <= b, ast.Is: lambda: a is b, ast.IsNot: lambda: a is not b,
                        ast.In: lambda: a in b, ast.NotIn: lambda: a not in b}[type(op)]()
            except Exception:
                return UNKNOWN
        return UNKNOWN


def truth(v):
    if v is UNKNOWN:
        return UNKNOWN
    return bool(v)


def indent_of(s):
    return len(s) - len(s.lstrip(" "))


def bound_names(fn):
    """the names a function binds locally (its parameters, assignments, loops, imports, with, except, comprehensions)"""
    out = set()
    a = fn.args
    for x in a.args + a.kwonlyargs + a.posonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
        out.add(x.arg)
    gl = set()
    for t in ast.walk(fn):
        if isinstance(t, (ast.Global, ast.Nonlocal)):
            gl.update(t.names)
        elif isinstance(t, ast.Name) and isinstance(t.ctx, (ast.Store, ast.Del)):
            out.add(t.id)
        elif isinstance(t, (ast.Import, ast.ImportFrom)):
            out.update((al.asname or al.name).split(".")[0] for al in t.names)
        elif isinstance(t, ast.ExceptHandler) and t.name:
            out.add(t.name)
        elif isinstance(t, (ast.FunctionDef, ast.ClassDef)) and t is not fn:
            out.add(t.name)
    return out - gl


class Scoped(Ev):
    def __init__(self, known, shadow):
        super().__init__(known)
        self.shadow = shadow

    def ev(self, n):
        if isinstance(n, ast.Name) and n.id in self.shadow:
            return UNKNOWN
        return super().ev(n)


def find_folds(tree, ev, lines):
    """the outermost foldable nodes: (kind, node, outcome); a name a function binds itself is not the module's constant there"""
    out = []

    def walk(node, inside_fold, shadow):
        for ch in ast.iter_child_nodes(node):
            sh = shadow
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                sh = shadow | (bound_names(ch) if not isinstance(ch, ast.Lambda) else {x.arg for x in ch.args.args})
            e = Scoped(ev.k, sh)
            f = None
            if isinstance(ch, ast.If):
                v = truth(e.ev(ch.test))
                if v is not UNKNOWN and ch.body and ch.body[0].lineno > ch.test.end_lineno:
                    f = ("if", ch, v)
            elif isinstance(ch, ast.IfExp):
                v = truth(e.ev(ch.test))
                if v is not UNKNOWN:
                    f = ("ifexp", ch, v)
            if f is not None and not inside_fold:
                out.append(f)
                walk(ch, True, sh)
            else:
                walk(ch, inside_fold, sh)
    walk(tree, False, frozenset())
    return out


def apply_if(lines, node, v, elif_of=None):
    """edit lines (a list, 0-based) for an `if` node folded to v; returns (start, end, new_lines) to splice"""
    i0 = node.lineno - 1                                    # the `if` (or `elif`) line
    ind = indent_of(lines[i0])
    hdr_end = node.test.end_lineno - 1                      # the header's last line (with its colon)
    end = node.end_lineno - 1
    is_elif = lines[i0].lstrip().startswith("elif")
    # where the else part starts: the `else:` / `elif` line at the if's indentation after the body
    else_i = None
    if node.orelse:
        b_end = node.body[-1].end_lineno - 1
        for k in range(b_end + 1, node.orelse[0].lineno):
            t = lines[k]
            if indent_of(t) == ind and (t.lstrip().startswith("else") or t.lstrip().startswith("elif")):
                else_i = k
                break
        if else_i is None:                                  # (an elif: the orelse is an If on the `elif` line itself)
            else_i = node.orelse[0].lineno - 1
    if v:
        body = lines[hdr_end + 1:(else_i if else_i is not None else end + 1)]
        new = dedent(body, indent_of(lines[node.body[0].lineno - 1]) - ind)
        if is_elif:                                          # (a true elif: it becomes the else of the if before it)
            new = [" " * ind + "else:" + "  # (" + ast.unparse(node.test)[:80] + ": always)"] + dedent(body, 0)
    else:
        if else_i is None:
            new = []
            if is_elif:
                new = []
        else:
            el = lines[else_i]
            if el.lstrip().startswith("elif"):
                if is_elif:
                    new = lines[else_i:end + 1]              # (elif X: (false) elif Y: ...: the rest stands)
                else:
                    first = el.replace("elif", "if", 1)
                    new = [first] + lines[else_i + 1:end + 1]
            else:
                body = lines[else_i + 1:end + 1]
                sub = node.orelse[0]
                if is_elif:
                    new = lines[else_i:end + 1]              # (elif X: (false) else: ...: the else stays)
                else:
                    new = dedent(body, indent_of(lines[sub.lineno - 1]) - ind)
    return i0, end, new


def dedent(block, by):
    out = []
    for t in block:
        if not t.strip():
            out.append(t)
        elif indent_of(t) >= by:
            out.append(t[by:])
        else:
            out.append(t.lstrip())                           # (a comment less indented: kept at the left)
    return out


def apply_ifexp(lines, node, v):
    keep = node.body if v else node.orelse
    seg = segment(lines, keep)
    return node, "(" + seg + ")" if needs_paren(keep) else seg


def needs_paren(n):
    return not isinstance(n, (ast.Name, ast.Constant, ast.Attribute, ast.Call, ast.Subscript, ast.Tuple, ast.List, ast.Dict))


def segment(lines, n):
    if n.lineno == n.end_lineno:
        return lines[n.lineno - 1][n.col_offset:n.end_col_offset]
    parts = [lines[n.lineno - 1][n.col_offset:]] + lines[n.lineno:n.end_lineno - 1] + [lines[n.end_lineno - 1][:n.end_col_offset]]
    return "\n".join(parts)


def one_pass(src, known, log):
    tree = ast.parse(src)
    ev = Ev(known)
    lines = src.split("\n")
    folds = find_folds(tree, ev, lines)
    if not folds:
        return src, 0
    # text edits from the bottom up (outermost folds do not overlap)
    folds.sort(key=lambda f: (f[1].lineno, f[1].col_offset), reverse=True)
    for kind, node, v in folds:
        test_txt = ast.unparse(node.test)
        if kind == "if":
            a, b, new = apply_if(lines, node, v)
            # an empty block left behind: pass
            if not new and not lines[a].lstrip().startswith("elif"):
                parent_has_other = block_has_other(tree, node)
                if not parent_has_other:
                    new = [" " * indent_of(lines[a]) + "pass"]
            log.append(dict(line=node.lineno, kind="if", test=test_txt[:160], outcome=bool(v), removed=b - a + 1 - len(new)))
            lines[a:b + 1] = new
        else:
            n0, txt = apply_ifexp(lines, node, v)
            l0, c0, l1, c1 = n0.lineno - 1, n0.col_offset, n0.end_lineno - 1, n0.end_col_offset
            head, tail = lines[l0][:c0], lines[l1][c1:]
            repl = (head + txt + tail).split("\n")
            log.append(dict(line=n0.lineno, kind="ifexp", test=test_txt[:160], outcome=bool(v), removed=(l1 - l0 + 1) - len(repl)))
            lines[l0:l1 + 1] = repl
    return "\n".join(lines), len(folds)


def subst_bools(src, known, log):
    """every read of a known constant whose value is True or False (a module constant not bound locally where it is read, or a
    setting S.NAME) becomes the literal: the switch stops being a name (its definition is then dead, its setting unread)"""
    tree = ast.parse(src)
    lines = src.split("\n")
    edits = []

    def walk(node, shadow):
        for ch in ast.iter_child_nodes(node):
            sh = shadow
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sh = shadow | bound_names(ch)
            elif isinstance(ch, ast.Lambda):
                sh = shadow | {x.arg for x in ch.args.args}
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load) and ch.id not in sh and isinstance(known.get(ch.id), bool):
                edits.append((ch.lineno, ch.col_offset, ch.end_col_offset, str(known[ch.id]), ch.id))
            elif isinstance(ch, ast.Attribute) and isinstance(ch.ctx, ast.Load) and isinstance(ch.value, ast.Name) and ch.value.id == "S" \
                    and "S" not in sh and isinstance(known.get("S." + ch.attr), bool) and ch.lineno == ch.end_lineno:
                edits.append((ch.lineno, ch.col_offset, ch.end_col_offset, str(known["S." + ch.attr]), "S." + ch.attr))
            else:
                walk(ch, sh)
    walk(tree, frozenset())
    for ln, c0, c1, txt, nm in sorted(edits, reverse=True):
        s = lines[ln - 1]
        lines[ln - 1] = s[:c0] + txt + s[c1:]
        log.append(dict(line=ln, kind="literal", test=nm, outcome=txt == "True", removed=0))
    return "\n".join(lines), len(edits)


def block_has_other(tree, node):
    for p in ast.walk(tree):
        for fld in ("body", "orelse", "finalbody", "handlers"):
            blk = getattr(p, fld, None)
            if isinstance(blk, list) and node in blk:
                return len(blk) > 1
    return True


def constants(path, names, module_name):
    """{name: value} of module-level names assigned once at module level and never inside a function (from the imported module)"""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    mod_assign, fn_global = {}, set()
    for n in tree.body:
        for t in ast.walk(n) if not isinstance(n, (ast.FunctionDef, ast.ClassDef)) else ():
            if isinstance(t, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                tg = t.targets if isinstance(t, ast.Assign) else [t.target]
                for x in tg:
                    for y in ast.walk(x):
                        if isinstance(y, ast.Name) and isinstance(y.ctx, ast.Store):
                            mod_assign[y.id] = mod_assign.get(y.id, 0) + 1
    upd_in_fn = False
    for t in ast.walk(tree):
        if isinstance(t, ast.Global):
            fn_global.update(t.names)
    for n in tree.body:                                      # (globals().update(...) at module level: its names are set once there;
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):   # one inside a function would set them at run time: then none is folded)
            for t in ast.walk(n):
                if isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute) and t.func.attr == "update" and \
                        isinstance(t.func.value, ast.Call) and getattr(t.func.value.func, "id", "") == "globals":
                    upd_in_fn = True
    mod_updates = 0
    for n in tree.body:
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and \
                n.value.func.attr == "update" and isinstance(n.value.func.value, ast.Call) and getattr(n.value.func.value.func, "id", "") == "globals":
            mod_updates += 1
    import importlib
    M = importlib.import_module(module_name)
    out, why = {}, {}
    for nm in names:
        if nm.startswith("S."):
            if nm[2:] in M.S:
                out[nm] = getattr(M.S, nm[2:])
            continue
        if nm in fn_global:
            why[nm] = "assigned inside a function"
            continue
        if mod_assign.get(nm, 0) == 0 and mod_updates and not upd_in_fn and hasattr(M, nm):
            pass                                             # (set by a module-level globals().update)
        elif mod_assign.get(nm, 0) != 1:
            why[nm] = "assigned {} times at module level".format(mod_assign.get(nm, 0))
            continue
        v = getattr(M, nm)
        if isinstance(v, (bool, int, float, str, type(None))):
            out[nm] = v
        else:
            why[nm] = "not a plain value"
    return out, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--module", required=True, help="the module's import name (its folder is on sys.path)")
    ap.add_argument("--names", required=True, help="comma list of module constants (and S.NAME settings) to fold by")
    ap.add_argument("--log", default=None)
    ap.add_argument("--self", default="", help="attributes of the game object set once at its build, e.g. G=2,lab=None")
    ap.add_argument("--literals", action="store_true", help="also make every read of a known on/off constant its literal")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.path)))
    names = [x for x in a.names.split(",") if x]
    known, why = constants(a.path, names, a.module)
    for kv in (a.self or "").split(","):                    # (attributes of the game object set once when it is built)
        if "=" in kv:
            k_, v_ = kv.split("=", 1)
            known["self." + k_] = ast.literal_eval(v_)
    for k, w in why.items():
        print("not folded by {}: {}".format(k, w))
    src = open(a.path, encoding="utf-8", newline="").read()
    log, total = [], 0
    while True:
        src, n = one_pass(src, known, log)
        total += n
        if n == 0:
            break
        ast.parse(src)
    if a.literals:                                           # (then the folds the literals open)
        src, nl = subst_bools(src, known, log)
        ast.parse(src)
        print("{} reads of an on/off constant made literal".format(nl))
        while True:
            src, n = one_pass(src, {}, log)
            total += n
            if n == 0:
                break
            ast.parse(src)
    print("{} folds; {} lines removed".format(total, sum(x["removed"] for x in log)))
    if not a.dry:
        open(a.path, "w", encoding="utf-8", newline="").write(src)
    if a.log:
        json.dump(dict(known={k: repr(v) for k, v in known.items()}, folds=log), open(a.log, "w"), indent=1)


if __name__ == "__main__":
    main()
