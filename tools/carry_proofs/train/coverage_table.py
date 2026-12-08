"""The first repository's files that run when its trainer trains (W-045's inventory): the coverage files driver.py wrote, merged.

    python coverage_table.py <coverage folder> <tree> [--json <out.json>]

Per file under <tree> that ran: its lines, its statement lines (the lines that hold the start of a statement: what can be executed),
how many of them ran, in the trainer's process and in the workers. Printed as a table, largest first."""
import argparse
import ast
import glob
import json
import os


def statement_lines(path):
    try:
        t = ast.parse(open(path, encoding="utf-8").read())
    except (SyntaxError, UnicodeDecodeError):
        return set()
    return {n.lineno for n in ast.walk(t) if isinstance(n, ast.stmt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cov")
    ap.add_argument("tree")
    ap.add_argument("--json", default=None)
    o = ap.parse_args()
    main_hit, work_hit = {}, {}
    for f in glob.glob(os.path.join(o.cov, "cov_*.json")):
        d = json.load(open(f))
        tgt = main_hit if d["main"] else work_hit
        for p, ls in d["hit"].items():
            tgt.setdefault(p, set()).update(ls)
    tree = os.path.normcase(os.path.abspath(o.tree))
    rows = []
    for p in sorted(set(main_hit) | set(work_hit)):
        st = statement_lines(p)
        n = sum(1 for _ in open(p, encoding="utf-8", errors="replace"))
        hm, hw = main_hit.get(p, set()) & st, work_hit.get(p, set()) & st
        rows.append(dict(file=os.path.relpath(p, tree).replace("\\", "/"), lines=n, statements=len(st), ran_trainer=len(hm),
                         ran_workers=len(hw), ran=len(hm | hw), ran_lines=sorted(hm | hw)))
    rows.sort(key=lambda r: -r["lines"])
    print("{:45s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s}".format("file", "lines", "stmts", "ran", "trainer", "workers"))
    for r in rows:
        print("{:45s} {:7d} {:7d} {:7d} {:7d} {:7d}".format(r["file"], r["lines"], r["statements"], r["ran"], r["ran_trainer"], r["ran_workers"]))
    print("{:45s} {:7d} {:7d} {:7d}".format("total ({} files)".format(len(rows)), sum(r["lines"] for r in rows),
                                             sum(r["statements"] for r in rows), sum(r["ran"] for r in rows)))
    if o.json:
        json.dump(rows, open(o.json, "w"), indent=0)


if __name__ == "__main__":
    main()
