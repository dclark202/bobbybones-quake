"""The inputs' declarations against the code that makes them and the teacher's statement (a plain script; exit 1 on a failure).

    python tests/test_inputs_declared.py

- every declared input is in exactly one group (no group and no input within a group declared twice);
- every group has exactly one function (a method `_in_...` defined once in game/), and every such method is a declared group's;
- every input of a "teacher only" group is made in game/inputs_teacher_only.py, and that module makes nothing else;
- the game declares exactly the 918 inputs list 30e reads (teacher/train/inputs_30e.py: list 30d's 907, teacher/train/inputs_30d.py,
  and the eleven "weapon choice" inputs 3.0e added), none twice; 3.0c's list (teacher/inputs_30c.py, under the game's names now: OLD_NOW) is
  907, its eight inputs 3.0d deleted (the seven 'ways', the gauntlet's ammo) are not declared any more, the rest are."""
import ast
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "game"))
sys.path.insert(0, ROOT)
import inputs_declared as D  # noqa: E402
from teacher import inputs_30c as T  # noqa: E402
from teacher.train import inputs_30d as T30D  # noqa: E402
from teacher.train import inputs_30e as T30E  # noqa: E402

bad = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        bad.append(what)


pairs = [(g.name, x.name) for g in D.GROUPS for x in g.inputs]
check(len(set(g.name for g in D.GROUPS)) == len(D.GROUPS), "no group declared twice ({} groups)".format(len(D.GROUPS)))
check(len(set(pairs)) == len(pairs), "every declared input in exactly one group ({} inputs)".format(len(pairs)))
check(all(x.sense in D.SENSES for g in D.GROUPS for x in g.inputs), "every input's sense is one of " + ", ".join(D.SENSES))

defs = {}                                                    # method name -> [file, ...]
for f in sorted(glob.glob(os.path.join(ROOT, "game", "*.py"))):
    for node in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_in_"):
            defs.setdefault(node.name, []).append(os.path.basename(f))
for g in D.GROUPS:
    where = defs.get(g.function, [])
    check(len(where) == 1, "group {!r}: its function {} defined once (in {})".format(g.name, g.function, ", ".join(where) or "nowhere"))
    if g.teacher_only:
        check(where == ["inputs_teacher_only.py"], "teacher-only group {!r} made in game/inputs_teacher_only.py".format(g.name))
    elif where:
        check(where != ["inputs_teacher_only.py"], "group {!r} (not teacher-only) made outside the teacher-only module".format(g.name))
extra = sorted(set(defs) - {g.function for g in D.GROUPS})
check(not extra, "every _in_ method is a declared group's function" + (": not declared: " + ", ".join(extra) if extra else ""))

st = [tuple(x) for x in T30D.OLD_NOW]                       # (list 30c under the game's names now: three renamed for 3.0d, inputs_30d RENAMED)
check(len(st) == 907, "the teacher's statement names 907 inputs ({})".format(len(st)))
check(len(set(st)) == len(st), "the teacher's statement names no input twice")
undeclared = [x for x in st if x not in set(pairs)]
check(sorted(undeclared) == sorted(T30D.DELETED), "every name of 3.0c's list is declared but the eight 3.0d deleted, which are not"
      + (": " + repr([x for x in undeclared if x not in T30D.DELETED][:5]) if sorted(undeclared) != sorted(T30D.DELETED) else ""))
check(len(T.TEACHER_NAMES) == len(st), "list 30c's own names beside every statement name")
check(all(x in set(tuple(y) for y in T.STATEMENT) and x not in set(pairs) for x in T30D.RENAMED)
      and all(v in set(pairs) for v in T30D.RENAMED.values()), "the three renamed inputs: the old names gone from the game, the new declared")
unnamed = [x for x in pairs if x not in set(st)]
print("declared inputs the teacher's statement does not name: {}".format(len(unnamed)) + ("".join("\n      " + repr(x) for x in unnamed)))
st30d = [tuple(x) for x in T30D.STATEMENT]                  # (3.0d, W-059 stage 2b: 3.0d's statement, teacher/train/inputs_30d.py)
st30e = [tuple(x) for x in T30E.STATEMENT]                  # (3.0e: list 30d's and the ten "weapon choice" inputs, teacher/train/inputs_30e.py)
check(len(st30e) == 918 and len(set(st30e)) == 918 and set(st30e) == set(pairs) and len(pairs) == 918,
      "the game declares exactly list 30e's 918 inputs ({} declared), none twice".format(len(pairs)))
check(len(st30d) == 907 and len(set(st30d)) == 907 and set(st30d) == set(pairs) - set(T30E.NEW),
      "list 30d's 907 are the declared inputs but 3.0e's eleven")
check(sorted(unnamed) == sorted(T30D.NEW + T30E.NEW), "no declared input outside the teacher's statement but 3.0d's eight new ones and 3.0e's eleven")
try:
    T.Statement([st[0], ("no such group", "no such input")])
    check(False, "a statement naming an undeclared input is refused")
except KeyError:
    check(True, "a statement naming an undeclared input is refused")
try:
    T.Statement([st[0], st[0]])
    check(False, "a statement naming an input twice is refused")
except AssertionError:
    check(True, "a statement naming an input twice is refused")
print("teacher-only inputs: {}".format(sum(len(g.inputs) for g in D.GROUPS if g.teacher_only)))
print("INPUTS DECLARED: " + ("ALL CHECKS PASS" if not bad else "{} FAILED".format(len(bad))))
sys.exit(1 if bad else 0)
