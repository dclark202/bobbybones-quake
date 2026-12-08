"""folded.json (W-045): the folds' tests that a kept trainer setting decides, so the settings loader refuses a value that would have taken
a branch the carry deleted.

    python teacher/train/proof/make_folded.py <fold1.json> <fold2.json> [--out teacher/train/folded.json]

From the fold logs (fold30.py: each folded `if`, `x if T else y` and `assert`, its test, the way it was kept, the names it read; and the
values of the trainer's other names at 3.0c's values, "locals"): every test that reads at least one setting still in
settings/train30.toml and whose every other name has a plain value in the log. Each is checked against the settings file: it must give
the way the fold kept; a test the file's value takes the other way of is left out and listed ("contradicted": the value the fold
was made at was a command's, the code that reads the setting was edited by hand since; each is for review). For each setting, a value that flips one
of its tests is searched among plain neighbours (the other truth value; 0, 1, -1, the value +-1, x2, -x, +-1e9; "" and "x") and written
as "refuse_example" (the loader's test uses it)."""
import argparse
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
sys.path.insert(0, TRAIN)
import settings30  # noqa: E402


def plain(s):
    try:
        return True, ast.literal_eval(s)
    except Exception:                                        # noqa: BLE001
        return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folds", nargs="+")
    ap.add_argument("--out", default=settings30.FOLDED)
    o = ap.parse_args()
    import tomllib
    vals, _ = settings30._flatten(tomllib.load(open(settings30.DEFAULT, "rb")), settings30.DEFAULT)   # (the file's values; the names
    settings30.check(vals)                                                                            # checked, the folds not yet)
    contra = []
    by, n_in, skipped = {}, 0, {"no setting": 0, "other name unknown": 0, "not readable": 0}
    for path in o.folds:
        d = json.load(open(path, encoding="utf-8"))
        loc = {}
        for k, v in d["locals"].items():
            ok, x = plain(v)
            if ok:
                loc[k] = x
        for f in d["folds"]:
            n_in += 1
            names = f["names"]
            sets = sorted({n[2:] for n in names if n.startswith("a.") and n[2:] in vals})
            if not sets:
                skipped["no setting"] += 1
                continue
            others = {}
            bad = False
            for n in names:
                if n.startswith("a."):
                    if n[2:] not in vals:
                        bad = True                         # (a setting the carry cut: not a setting any more)
                    continue
                if n in loc:
                    others[n] = loc[n]
                else:
                    bad = True
            if bad:
                skipped["other name unknown"] += 1
                continue
            outcome = bool(f["outcome"])
            try:
                got = settings30._ev(f["test"], vals, others)
            except Exception:                              # noqa: BLE001
                skipped["not readable"] += 1
                continue
            if got != outcome:                             # (the file's value is not the one the fold was made at: the code that reads
                contra.append(dict(line=f["line"], test=f["test"], kept=outcome, file={s: vals[s] for s in sets}, log=os.path.basename(path)))
                continue                                   # it was edited by hand since (listed for review; not a refusal)
            for s in sets:
                e = [f["test"], outcome, others]
                if e not in by.setdefault(s, []):
                    by[s].append(e)
    ex = {}
    for s, tests in sorted(by.items()):
        v = vals[s]
        if isinstance(v, bool):
            cands = [not v]
        elif isinstance(v, (int, float)):
            cands = [c for c in (0, 1, -1, v + 1, v - 1, 2 * v, -v, 1e9, -1e9, 0.5) if c != v]
            if isinstance(v, int):
                cands = [int(c) for c in cands if float(c).is_integer()]
        elif isinstance(v, str):
            cands = [c for c in ("", "x", "1", "0") if c != v]
        else:
            cands = []
        for c in cands:
            w = dict(vals)
            w[s] = c
            try:
                flips = any(settings30._ev(t, w, oth) != out for t, out, oth in tests)
            except Exception:                              # noqa: BLE001  (a test it leads into names the log has not: refused too)
                flips = True
            if flips:
                ex[s] = c
                break
    json.dump(dict(about="the folds' tests a kept trainer setting decides (teacher/train/proof/make_folded.py from {}); "
                         "settings30.check_folded refuses a value that changes one".format(", ".join(os.path.basename(p) for p in o.folds)),
                   by_setting=by, fixed={k: vals[k] for k in by}, refuse_example=ex,
                   contradicted=contra), open(o.out, "w", encoding="utf-8", newline="\n"), indent=1, sort_keys=True)
    print("folds read {}; settings with folded tests {} ({} tests); a refusing value found for {}; skipped {}".format(
        n_in, len(by), sum(len(t) for t in by.values()), len(ex), skipped))
    print("no refusing value among the neighbours: {}".format(sorted(set(by) - set(ex))))
    print("tests the settings file's value takes the other way of ({}, left out, for review):".format(len(contra)))
    for c in contra:
        print("  {log} line {line}: {test} (kept {kept}; the file {file})".format(**c))


if __name__ == "__main__":
    main()
