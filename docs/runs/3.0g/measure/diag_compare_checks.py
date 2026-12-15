"""3.0g, the diagnosis after update 20 (WORKLOG W-197), item 2: every number the checks' check.json files hold, flattened, he and the
opponent side by side, for several checks; the readouts that moved most between two of them.

    .venv/bin/python docs/runs/3.0g/measure/diag_compare_checks.py A=<check folder> B=<check folder> [C=...] [--top 80] [--base A --vs B]

Two sources a check: summary.seats.<side>.* (the maps pooled as checks/run.py summary pools them) and maps.<map>.<side>.* averaged over
the ten maps, each map alike (the per-map readouts the summary does not pool: damage, stack, frags by weapon, fights by distance...).
Raw counters (view_raw, wsplit_raw, wsplit_f_raw, d30_raw, st_raw) and texts are left out. Opened for reading only."""
import argparse
import json
import math
import os

SKIP = {"view_raw", "wsplit_raw", "wsplit_f_raw", "d30_raw", "st_raw", "device", "by_style_raw"}


def flat(x, p, out):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in SKIP:
                continue
            flat(v, p + "." + str(k) if p else str(k), out)
    elif isinstance(x, list):
        if len(x) <= 12 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
            for i, v in enumerate(x):
                out[p + "[{}]".format(i)] = float(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[p] = float(x)


def side_numbers(doc, side):
    """{path: value} for one side: 'S.' the pooled summary, 'M.' the ten maps' mean"""
    out = {}
    flat(doc["summary"]["seats"]["he" if side == "he" else "opponent"], "", s_ := {})
    out.update({"S." + k: v for k, v in s_.items()})
    per = {}
    for mp, m in doc["maps"].items():
        f = {}
        flat(m["he" if side == "he" else "opponent"], "", f)
        for k, v in f.items():
            per.setdefault(k, []).append(v)
    for k, vs in per.items():
        if len(vs) == len(doc["maps"]):
            out["M." + k] = sum(vs) / len(vs)
    return out


def by_map(doc, side, key):
    return {mp: m["he" if side == "he" else "opponent"].get(key) for mp, m in doc["maps"].items()}


def load(folder):
    with open(os.path.join(folder, "check.json"), encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checks", nargs="+", help="NAME=<check folder>")
    ap.add_argument("--base", default=None)
    ap.add_argument("--vs", default=None)
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--keys", default="", help="comma-separated substrings: print every path containing one, for every check")
    ap.add_argument("--bymap", default="", help="comma-separated per-map fields of maps.<map>.<side>: a table by map")
    o = ap.parse_args()
    docs = {}
    for c in o.checks:
        n, f = c.split("=", 1)
        docs[n] = load(f)
    names = list(docs)
    base, vs = o.base or names[0], o.vs or names[-1]
    num = {n: {s: side_numbers(d, s) for s in ("he", "opp")} for n, d in docs.items()}
    if o.bymap:
        fields = o.bymap.split(",")
        maps = list(docs[base]["maps"])
        print("map | " + " | ".join("{} record | ".format(n) + " | ".join("{} {} he / opp".format(n, f) for f in fields) for n in names))
        for mp in maps:
            cells = []
            for n in names:
                m = docs[n]["maps"][mp]
                cells.append("{}-{}".format(m["won"], m["lost"]))
                for f in fields:
                    cells.append("{} / {}".format(_f(m["he"].get(f)), _f(m["opponent"].get(f))))
            print(mp, "|", " | ".join(cells))
        return
    if o.keys:
        subs = o.keys.split(",")
        keys = sorted(k for k in num[base]["he"] if any(s in k for s in subs))
        print("path | " + " | ".join("{} he / opp".format(n) for n in names))
        for k in keys:
            print(k, "|", " | ".join("{} / {}".format(_f(num[n]["he"].get(k)), _f(num[n]["opp"].get(k))) for n in names))
        return
    rows = []
    for k, a in num[base]["he"].items():
        b = num[vs]["he"].get(k)
        if b is None:
            continue
        sc = max(abs(a), abs(b), 1e-9)
        rel = (b - a) / sc
        if abs(a) < 1e-6 and abs(b) < 1e-6:
            continue
        rows.append((abs(rel), k, rel))
    rows.sort(reverse=True)
    print("the {} readouts of his side that moved most from {} to {} (relative to the larger), each check he | opponent:".format(o.top, base, vs))
    print("path | rel | " + " | ".join(names))
    for _, k, rel in rows[:o.top]:
        print("{} | {:+.2f} | {}".format(k, rel, " | ".join("{} | {}".format(_f(num[n]["he"].get(k)), _f(num[n]["opp"].get(k))) for n in names)))


def _f(v):
    if v is None:
        return "-"
    if v == 0:
        return "0"
    if abs(v) >= 100:
        return "{:.1f}".format(v)
    return "{:.4g}".format(v)


if __name__ == "__main__":
    main()
