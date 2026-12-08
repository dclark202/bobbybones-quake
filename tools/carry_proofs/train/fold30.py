"""The carry's folding tool for the trainer (W-045): the branches 3.0c's own values decide, folded in the trainer's source text.

    python fold30.py <trainer.py> --known <known.json> --module <module.json> [--out <folded.py>] [--log <log.json>]

What is known (the values 3.0c trained with at its end, as its own process held them: probe.py's known.json, known_module.py's):
  a.X                  the trainer's arguments after the live file's first read (an argument the code also writes, e.g. by the live
                       file, is known only with --live-cut: its writer is gone)
  os.environ.get("K"[, d]), os.environ["K"], "K" in os.environ      the trainer's environment
  getattr(E_, "X"[, d]), E_.X                                         the simulator module's plain values
  a name main() binds once, at its top level, to an expression of known values (found again after every pass)
What is folded: an `if`/`elif` whose test is known (its body or its else kept), an `x if T else y` whose T is known, an `assert` whose
test is known true (removed); then a name bound to a known True/False is replaced by the literal where it is read, and an assignment
of main()'s top level whose name nothing reads and whose value calls nothing with an effect is removed. Repeated until nothing changes.
Every fold is logged with the names its test read, so each argument's fate is on record (read still, folded, never read)."""
import argparse
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))
from tests.replay.fold import UNKNOWN, apply_if, apply_ifexp, block_has_other, bound_names, indent_of  # noqa: E402

PURE = {"bool", "int", "float", "str", "len", "abs", "min", "max", "tuple", "round", "list", "sorted", "set", "frozenset"}
STR_M = {"split", "strip", "lower", "upper", "startswith", "endswith", "replace", "get"}


class Ev:
    def __init__(self, K, shadow=frozenset()):
        self.K, self.shadow, self.used = K, shadow, set()

    def val(self, n):
        K = self.K
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in self.shadow:
                return UNKNOWN
            if n.id in K["local"]:
                self.used.add(n.id)
                return K["local"][n.id]
            return {"True": True, "False": False, "None": None}.get(n.id, UNKNOWN)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and (n.value.id not in self.shadow or n.value.id == "E_"):
            if n.value.id == "a" and n.attr in K["args"]:
                self.used.add("a." + n.attr)
                return K["args"][n.attr]
            if n.value.id == "E_" and n.attr in K["module"]:
                self.used.add("E_." + n.attr)
                return K["module"][n.attr]
            return UNKNOWN
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id in K["cells"] and n.value.id not in self.shadow                 and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, int):
            c = K["cells"][n.value.id]
            if 0 <= n.slice.value < len(c) and c[n.slice.value] is not UNKNOWN:
                self.used.add(n.value.id)
                return c[n.slice.value]
            return UNKNOWN
        if isinstance(n, ast.Subscript) and self._environ(n.value):
            k = self.val(n.slice)
            if isinstance(k, str):
                self.used.add("env." + k)
                return K["env"].get(k, UNKNOWN)
            return UNKNOWN
        if isinstance(n, ast.UnaryOp):
            v = self.val(n.operand)
            if v is UNKNOWN:
                return UNKNOWN
            try:
                return {ast.Not: lambda: not v, ast.USub: lambda: -v, ast.UAdd: lambda: +v}[type(n.op)]()
            except Exception:
                return UNKNOWN
        if isinstance(n, ast.BoolOp):
            v = UNKNOWN
            for x in n.values:
                v = self.val(x)
                if v is UNKNOWN:
                    return UNKNOWN
                if isinstance(n.op, ast.And) and not v:
                    return v
                if isinstance(n.op, ast.Or) and v:
                    return v
            return v
        if isinstance(n, ast.BinOp):
            x, y = self.val(n.left), self.val(n.right)
            if x is UNKNOWN or y is UNKNOWN:
                return UNKNOWN
            try:
                return {ast.Add: lambda: x + y, ast.Sub: lambda: x - y, ast.Mult: lambda: x * y, ast.Div: lambda: x / y,
                        ast.FloorDiv: lambda: x // y, ast.Mod: lambda: x % y, ast.Pow: lambda: x ** y}[type(n.op)]()
            except Exception:
                return UNKNOWN
        if isinstance(n, ast.Compare):
            left = self.val(n.left)
            if left is UNKNOWN:
                return UNKNOWN
            for op, c in zip(n.ops, n.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and self._environ(c):
                    if not isinstance(left, str):
                        return UNKNOWN
                    self.used.add("env." + left)
                    r = left in self.K["env"]
                    r = r if isinstance(op, ast.In) else not r
                else:
                    right = self.val(c)
                    if right is UNKNOWN:
                        return UNKNOWN
                    try:
                        r = {ast.Eq: lambda: left == right, ast.NotEq: lambda: left != right, ast.Gt: lambda: left > right,
                             ast.GtE: lambda: left >= right, ast.Lt: lambda: left < right, ast.LtE: lambda: left <= right,
                             ast.Is: lambda: left is right, ast.IsNot: lambda: left is not right, ast.In: lambda: left in right,
                             ast.NotIn: lambda: left not in right}[type(op)]()
                    except Exception:
                        return UNKNOWN
                    left = right
                if not r:
                    return False
            return True
        if isinstance(n, ast.IfExp):
            t = self.val(n.test)
            if t is UNKNOWN:
                return UNKNOWN
            return self.val(n.body if t else n.orelse)
        if isinstance(n, (ast.Tuple, ast.List)):
            vs = [self.val(x) for x in n.elts]
            return UNKNOWN if any(v is UNKNOWN for v in vs) else (tuple(vs) if isinstance(n, ast.Tuple) else list(vs))
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "getattr" and len(n.args) in (2, 3) and isinstance(n.args[0], ast.Name) \
                    and n.args[0].id == "E_" and isinstance(n.args[1], ast.Constant):   # (E_ is the simulator module wherever it is bound)
                k = n.args[1].value
                if k in self.K["module"]:
                    self.used.add("E_." + k)
                    return self.K["module"][k]
                if k in self.K["module_absent"]:
                    self.used.add("E_." + k)
                    return self.val(n.args[2]) if len(n.args) == 3 else UNKNOWN
                return UNKNOWN
            if isinstance(f, ast.Attribute) and f.attr == "get" and self._environ(f.value) and n.args:
                k = self.val(n.args[0])
                if not isinstance(k, str):
                    return UNKNOWN
                self.used.add("env." + k)
                if k in self.K["env"]:
                    return self.K["env"][k]
                return self.val(n.args[1]) if len(n.args) > 1 else None
            if n.keywords:
                return UNKNOWN
            args = [self.val(x) for x in n.args]
            if any(v is UNKNOWN for v in args):
                return UNKNOWN
            if isinstance(f, ast.Name) and f.id in PURE and f.id not in self.shadow:
                try:
                    return __builtins__[f.id](*args) if isinstance(__builtins__, dict) else getattr(__builtins__, f.id)(*args)
                except Exception:
                    return UNKNOWN
            if isinstance(f, ast.Attribute) and f.attr in STR_M:
                o = self.val(f.value)
                if isinstance(o, (str, dict)) and not (isinstance(o, dict) and f.attr != "get"):
                    try:
                        return getattr(o, f.attr)(*args)
                    except Exception:
                        return UNKNOWN
            return UNKNOWN
        return UNKNOWN

    def _environ(self, n):
        return isinstance(n, ast.Attribute) and n.attr == "environ" and isinstance(n.value, ast.Name) and n.value.id == "os" \
            and "os" not in self.shadow

    def truth(self, n):
        """the test's truth value where it is decided even with unknown parts (x and False is falsy, x or True truthy)"""
        if isinstance(n, ast.BoolOp):
            ts = [self.truth(x) for x in n.values]
            if isinstance(n.op, ast.And):
                if any(t is False for t in ts):
                    return False
                return True if all(t is True for t in ts) else UNKNOWN
            if any(t is True for t in ts):
                return True
            return False if all(t is False for t in ts) else UNKNOWN
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            t = self.truth(n.operand)
            return UNKNOWN if t is UNKNOWN else (not t)
        v = self.val(n)
        if v is UNKNOWN:
            return UNKNOWN
        try:
            return bool(v)
        except Exception:
            return UNKNOWN


def main_fn(tree):
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            return n
    raise SystemExit("no main()")


def store_counts(fn):
    """{name: how many times it is bound anywhere inside fn (nested functions included)}"""
    c = {}
    for t in ast.walk(fn):
        if isinstance(t, ast.Name) and isinstance(t.ctx, (ast.Store, ast.Del)):
            c[t.id] = c.get(t.id, 0) + 1
        elif isinstance(t, (ast.Import, ast.ImportFrom)):
            for al in t.names:
                k = (al.asname or al.name).split(".")[0]
                c[k] = c.get(k, 0) + 1
        elif isinstance(t, (ast.FunctionDef, ast.ClassDef)) and t is not fn:
            c[t.name] = c.get(t.name, 0) + 1
        elif isinstance(t, ast.AugAssign) and isinstance(t.target, ast.Name):
            c[t.target.id] = c.get(t.target.id, 0) + 1
    return c


def arg_writes(tree):
    """the arguments the code writes (a.X = ..., setattr(a, "X", ...))"""
    out = set()
    for t in ast.walk(tree):
        tg = t.targets if isinstance(t, ast.Assign) else ([t.target] if isinstance(t, (ast.AugAssign, ast.AnnAssign)) else [])
        for x in tg:
            for y in ast.walk(x):
                if isinstance(y, ast.Attribute) and isinstance(y.value, ast.Name) and y.value.id == "a" and isinstance(y.ctx, ast.Store):
                    out.add(y.attr)
    return out


def propagate(fn, K):
    """main()'s names bound once (outside its nested functions) to a known value"""
    cnt = store_counts(fn)
    nested = set()
    for t in ast.walk(fn):
        if isinstance(t, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)) and t is not fn:
            nested.update(id(x) for x in ast.walk(t))
    stmts = [t for t in ast.walk(fn) if isinstance(t, ast.Assign) and id(t) not in nested]   # (bound once anywhere in main() itself: the
    changed = True                                                                        # one value it ever holds)
    # (a one-number cell: X = [v, ...] bound once, read only as X[i] with i a number, never written: X[i] is v's value)
    uses = {}
    for t in ast.walk(fn):
        if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load):
            uses.setdefault(t.id, []).append(t)
    sub_ok = {id(t.value) for t in ast.walk(fn) if isinstance(t, ast.Subscript) and isinstance(t.ctx, ast.Load)
              and isinstance(t.value, ast.Name) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, int)}
    while changed:
        changed = False
        for st in stmts:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and isinstance(st.value, ast.List):
                nm = st.targets[0].id
                if cnt.get(nm) == 1 and nm not in K["cells"] and all(id(u) in sub_ok for u in uses.get(nm, [])):
                    vs = [Ev(K).val(x) for x in st.value.elts]
                    if all(v is not UNKNOWN and isinstance(v, (bool, int, float, str, type(None))) for v in vs):
                        K["cells"][nm] = vs
                        changed = True
    changed = True
    while changed:
        changed = False
        for st in stmts:
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                tg = st.targets[0]
                if isinstance(tg, ast.Name) and cnt.get(tg.id) == 1 and tg.id not in K["local"]:
                    v = Ev(K).val(st.value)
                    if v is not UNKNOWN and isinstance(v, (bool, int, float, str, type(None), tuple)):
                        K["local"][tg.id] = v
                        changed = True
                elif isinstance(tg, ast.Tuple) and isinstance(st.value, ast.Tuple) and len(tg.elts) == len(st.value.elts):
                    for x, y in zip(tg.elts, st.value.elts):
                        if isinstance(x, ast.Name) and cnt.get(x.id) == 1 and x.id not in K["local"]:
                            v = Ev(K).val(y)
                            if v is not UNKNOWN and isinstance(v, (bool, int, float, str, type(None), tuple)):
                                K["local"][x.id] = v
                                changed = True


def find_folds(tree, K):
    out = []

    def walk(node, inside, shadow):
        for ch in ast.iter_child_nodes(node):
            sh = shadow
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.name != "main":
                sh = shadow | bound_names(ch)
            elif isinstance(ch, ast.Lambda):
                sh = shadow | {x.arg for x in ch.args.args}
            elif isinstance(ch, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                sh = shadow | {y.id for g in ch.generators for y in ast.walk(g.target) if isinstance(y, ast.Name)}
            f = None
            if not inside:
                e = Ev(K, sh)
                if isinstance(ch, ast.If):
                    v = e.truth(ch.test)
                    if v is not UNKNOWN and ch.body and ch.body[0].lineno > ch.test.end_lineno:
                        f = ("if", ch, v, e.used)
                elif isinstance(ch, ast.IfExp):
                    v = e.truth(ch.test)
                    if v is not UNKNOWN:
                        f = ("ifexp", ch, v, e.used)
                elif isinstance(ch, ast.Assert):
                    v = e.truth(ch.test)
                    if v is True:
                        f = ("assert", ch, v, e.used)
            if f is not None:
                out.append(f)
                walk(ch, True, sh)
            else:
                walk(ch, inside, sh)
    walk(tree, False, frozenset())
    return out


def one_pass(src, K, log):
    tree = ast.parse(src)
    propagate(main_fn(tree), K)
    lines = src.split("\n")
    folds = find_folds(tree, K)
    folds.sort(key=lambda f: (f[1].lineno, f[1].col_offset), reverse=True)
    done = 0
    taken = []                                                # (line spans edited this pass: a fold inside one waits for the next)
    for kind, node, v, used in folds:
        span = (node.lineno, node.end_lineno)
        if any(not (span[1] < s[0] or span[0] > s[1]) for s in taken):
            continue
        taken.append(span)
        test_txt = ast.unparse(node.test)
        if kind == "if":
            a0, b0, new = apply_if(lines, node, v)
            if not new and not lines[a0].lstrip().startswith("elif") and not block_has_other(tree, node):
                new = [" " * indent_of(lines[a0]) + "pass"]
            log.append(dict(line=node.lineno, kind="if", test=test_txt[:200], outcome=bool(v), names=sorted(used), removed=b0 - a0 + 1 - len(new)))
            lines[a0:b0 + 1] = new
        elif kind == "ifexp":
            n0, txt = apply_ifexp(lines, node, v)
            l0, c0, l1, c1 = n0.lineno - 1, n0.col_offset, n0.end_lineno - 1, n0.end_col_offset
            repl = (lines[l0][:c0] + txt + lines[l1][c1:]).split("\n")
            log.append(dict(line=n0.lineno, kind="ifexp", test=test_txt[:200], outcome=bool(v), names=sorted(used), removed=(l1 - l0 + 1) - len(repl)))
            lines[l0:l1 + 1] = repl
        else:
            a0, b0 = node.lineno - 1, node.end_lineno - 1
            if lines[a0][:node.col_offset].strip() or lines[b0][node.end_col_offset:].strip().split("#")[0].strip():
                continue                                      # (an assert sharing its line with another statement: left)
            new = [] if block_has_other(tree, node) else [" " * indent_of(lines[a0]) + "pass"]
            log.append(dict(line=node.lineno, kind="assert", test=test_txt[:200], outcome=True, names=sorted(used), removed=b0 - a0 + 1 - len(new)))
            lines[a0:b0 + 1] = new
        done += 1
    return "\n".join(lines), done


def literals(src, K, log):
    """main()'s names bound to a known True/False: the literal where they are read (outside a scope that binds the name itself)"""
    tree = ast.parse(src)
    fn = main_fn(tree)
    lines = src.split("\n")
    edits = []
    bools = {k for k, v in K["local"].items() if isinstance(v, bool)}

    def walk(node, shadow):
        for ch in ast.iter_child_nodes(node):
            sh = shadow
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                sh = shadow | (bound_names(ch) if not isinstance(ch, ast.Lambda) else {x.arg for x in ch.args.args})
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load) and ch.id in bools and ch.id not in sh:
                edits.append((ch.lineno, ch.col_offset, ch.end_col_offset, str(K["local"][ch.id]), ch.id))
            else:
                walk(ch, sh)
    walk(fn, frozenset())
    for ln, c0, c1, txt, nm in sorted(edits, reverse=True):
        s = lines[ln - 1]
        lines[ln - 1] = s[:c0] + txt + s[c1:]
        log.append(dict(line=ln, kind="literal", test=nm, outcome=txt == "True", names=[nm], removed=0))
    return "\n".join(lines), len(edits)


SIDE_FREE = (ast.Name, ast.Constant, ast.Attribute, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Tuple, ast.List,
             ast.Subscript, ast.Load, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context, ast.Slice)


def side_free(n):
    for t in ast.walk(n):
        if isinstance(t, ast.Call):
            f = t.func
            if isinstance(f, ast.Name) and f.id in PURE | {"getattr"}:
                continue
            if isinstance(f, ast.Attribute) and (f.attr in STR_M or f.attr == "get"):
                continue
            return False
        elif not isinstance(t, SIDE_FREE + (ast.keyword,)):
            return False
    return True


def dead_assigns(src, log):
    """main()'s top-level `name = <no effect>` whose name nothing in main() reads"""
    tree = ast.parse(src)
    fn = main_fn(tree)
    loads = {t.id for t in ast.walk(fn) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)}
    lines = src.split("\n")
    cut = []
    for st in fn.body:
        if isinstance(st, ast.Assign) and all(isinstance(t, ast.Name) for t in st.targets) and \
                not any(t.id in loads for t in st.targets) and side_free(st.value):
            a0, b0 = st.lineno - 1, st.end_lineno - 1
            if lines[a0][:st.col_offset].strip() or ";" in lines[b0][st.end_col_offset:].split("#")[0]:
                continue
            cut.append((a0, b0, ",".join(t.id for t in st.targets)))
    for a0, b0, nm in sorted(cut, reverse=True):
        log.append(dict(line=a0 + 1, kind="unread", test=nm, outcome=None, names=[nm], removed=b0 - a0 + 1))
        del lines[a0:b0 + 1]
    return "\n".join(lines), len(cut)


def knowns(known_json, module_json, live_cut, src_tree):
    K0 = json.load(open(known_json))
    mod = json.load(open(module_json))
    names = set(mod.pop("__names__", []))
    mod = {k: (tuple(v[1]) if isinstance(v, list) and len(v) == 3 and v[0] == "ndarray" else (tuple(v) if isinstance(v, list) else v))
           for k, v in mod.items()}
    writes = arg_writes(src_tree)
    args = {k: (tuple(v) if isinstance(v, list) else v) for k, v in K0["args"].items() if live_cut or k not in writes}
    absent = {t.args[1].value for t in ast.walk(src_tree) if isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and t.func.id == "getattr"
              and len(t.args) >= 2 and isinstance(t.args[0], ast.Name) and t.args[0].id == "E_" and isinstance(t.args[1], ast.Constant)
              and t.args[1].value not in names}
    return dict(args=args, env=K0["env"], module=mod, module_absent=absent, local={}, cells={}), writes


def run(src, K, log):
    while True:
        total = 0
        while True:
            src, n = one_pass(src, K, log)
            total += n
            if n == 0:
                break
        src, n = literals(src, K, log)
        total += n
        src, n = dead_assigns(src, log)
        total += n
        ast.parse(src)
        if total == 0:
            return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--known", required=True)
    ap.add_argument("--module", required=True)
    ap.add_argument("--args", default="", help="a JSON file of argument values laid over the known ones (3.0c's own, where the proof's run "
                                               "used smaller ones)")
    ap.add_argument("--not-args", default="", help="comma list of arguments left unknown (values a run sets: they stay settings)")
    ap.add_argument("--live-cut", action="store_true", help="the live file's writers are cut: the arguments they wrote are known too")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default=None)
    o = ap.parse_args()
    src = open(o.path, encoding="utf-8").read()
    K, writes = knowns(o.known, o.module, o.live_cut, ast.parse(src))
    if o.args:
        K["args"].update({k: (tuple(v) if isinstance(v, list) else v) for k, v in json.load(open(o.args)).items()})
    for k in [x for x in o.not_args.split(",") if x]:
        K["args"].pop(k, None)
    log = []
    n0 = src.count("\n")
    src = run(src, K, log)
    open(o.out, "w", encoding="utf-8", newline="\n").write(src)
    print("{} -> {} lines; {} folds ({} if, {} ifexp, {} assert, {} literal, {} unread)".format(
        n0, src.count("\n"), len(log), *[sum(1 for x in log if x["kind"] == k) for k in ("if", "ifexp", "assert", "literal", "unread")]))
    if o.log:
        json.dump(dict(folds=log, locals={k: repr(v) for k, v in K["local"].items()}, args_written=sorted(writes)), open(o.log, "w"), indent=0)


if __name__ == "__main__":
    main()
