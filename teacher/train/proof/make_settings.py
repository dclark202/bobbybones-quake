"""Writes settings/train30.toml (W-045): every name the carried trainer reads as a.<name>, at the value 3.0c held at its end.

    python make_settings.py --values <args_30c_end.json> --known <known.json> --help-json <arg_help.json> --out settings/train30.toml
                            [--set name=value ...]

The values: 3.0c's arguments after its live file's first read (probe.py's known.json), laid over by --values (3.0c's own command for
what the proof ran smaller, and the live file's trainer values at 3.0c's end, made settings by livecut.py), then by --set (the names
new here). Each line carries the first sentence of the first repository's own help text for the argument (or the live dial's
name) and the value's kind. Grouped by the name's first word where three or more names share it."""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import settings30  # noqa: E402

NEW = {   # the names new here: what they are (the first repository's trainer had them as environment or paths)
    "runs_dir": "the folder the run folders are made in, under the repository's root (outside git) [path]",
    "gpu_mem_fraction": "the share of the graphics card's memory the trainer may hold (was GPU_MEM_FRACTION in 3.0c's command) [share]",
    "seed": "the trainer's own random streams' seed (torch and numpy; the games are seeded 3000 + worker as always) [number]",
    "trainer_cpu_mask": "the cores the trainer and its workers run on, a hex mask (3.0c: C03C3, its 8 performance cores; start.ps1's /affinity) [mask]",
    "check_every": "the checks (200 games against the control) every this many updates (CLAUDE.md rule 21) [updates]",
}


def kind(v):
    if isinstance(v, bool):
        return "on or off"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "text"
    return "list"


def tv(v):
    if v is None:
        raise ValueError("None has no TOML form")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    return "[" + ", ".join(tv(x) for x in v) + "]"


def first_sentence(h):
    h = re.sub(r"\s+", " ", h or "").strip()
    m = re.match(r"(.{20,220}?[.;:])(\s|$)", h)
    out = (m.group(1) if m else h[:220]).replace('"', "'")
    return out or "(no note in the code)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", required=True)
    ap.add_argument("--known", required=True)
    ap.add_argument("--help-json", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", required=True)
    o = ap.parse_args()
    names = settings30.read_names()
    K = json.load(open(o.known))["args"]
    K.update(json.load(open(o.values)))
    for kv in o.set:
        k, v = kv.split("=", 1)
        K[k] = json.loads(v)
    H = json.load(open(o.help_json))
    missing = [n for n in names if n not in K]
    if missing:
        raise SystemExit("no value for {}".format(missing))
    groups = {}
    for n in sorted(names):
        p = n.split("_")[0]
        groups.setdefault(p, []).append(n)
    parts = {}
    for p, ns in groups.items():
        parts.setdefault(p if len(ns) >= 3 else "general", []).extend(ns)
    out = ["# The trainer of 3.0c's network (teacher/train/trainer30.py): every value it reads, one file (CLAUDE.md rule 6; the game's are",
           "# settings/game.toml's). Written by teacher/train/proof/make_settings.py (W-045) from the values 3.0c held at its end: its command's",
           "# arguments after its live file's first read, and its live file's trainer values at its end (each named for its live dial, in lower",
           "# case). The names are the first repository's argument names (the carry copies the trainer, it does not rename it). The loader",
           "# (teacher/train/settings30.py) refuses a missing or an unknown name, and a value that would take a branch the carry deleted",
           "# (teacher/train/folded.json). A value that changes during a run is a schedule in the run's own file, not an edit here.",
           "# Descriptions are the first sentence of the first repository's help text for the argument ('(code's note)')."]
    for p in sorted(parts, key=lambda x: (x == "general", x)):
        out += ["", "[{}]".format(p)]
        for n in parts[p]:
            v = K[n]
            if isinstance(v, tuple):
                v = list(v)
            if n in NEW:
                d = NEW[n]
            elif n in H:
                d = "(code's note) {} [{}]".format(first_sentence(H[n]["help"]), kind(v))
            else:
                d = "(3.0c's live dial {}, its value at 3.0c's end) [{}]".format(n.upper(), kind(v))
            out.append("{:<28s} = {:<24s} # {}".format(n, tv(v), d) if len(tv(v)) <= 24 else "# {}\n{} = {}".format(d, n, tv(v)))
    open(o.out, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    print("{} names in {} parts -> {}".format(len(names), len(parts), o.out))


if __name__ == "__main__":
    main()
