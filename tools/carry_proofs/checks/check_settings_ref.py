"""The settings file of the game the first repository's checks played (for the proofs that compare this repository's checks with
them: stages 5 and 6 of the carry), made from settings/game.toml and two dumps of the game module's globals (tools/carry_proofs/checks/dump_globals.py):
the first repository's game under its check's environment, and this game under game.toml.

The first repository's checks played every name training set except its TRAINING_ONLY list, which they left at the code's default
(docs/design/CARRY_CUTS.md, "What stays a setting because training and the checks differ"); KEY_SETS, a per-player name, is one of them.
So for every name of the settings file whose module value differs between the two dumps, this writes the check's value in the file's own
form (an on/off as true / false, a number in the file's type, a text the code parses as "" where the check's value is empty). The result
is checked by dumping this game's globals under it: every name of the file must then equal the first repository's.

    python -m tools.carry_proofs.checks.check_settings_ref <ref.pkl> <here.pkl> <out.toml>
"""
import os
import pickle
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def eq(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    return a == b


def literal(old_lit, ref):
    """the check's value written in the form the file holds the name"""
    o = old_lit.strip()
    if o in ("true", "false"):
        return "true" if bool(ref) else "false"
    if o.startswith('"'):
        if isinstance(ref, str):
            return '"{}"'.format(ref)
        if isinstance(ref, (dict, tuple, list)) and len(ref) == 0:
            return '""'
        if isinstance(ref, np.ndarray) and (ref.size == 0 or np.all(ref == 0) or np.all(ref == 1)):
            return '""'                                       # (the code's parse of an unset text: all zeros or all ones)
        raise ValueError("no text form for {!r}".format(ref))
    if "." in o or "e" in o.lower():
        return repr(float(ref))
    return str(int(ref))


def main():
    sys.path.insert(0, os.path.join(HERE, "game"))           # (the pickles name the game's own types)
    ref_p, here_p, out = sys.argv[1:4]
    with open(ref_p, "rb") as fh:
        r = pickle.load(fh)
    with open(here_p, "rb") as fh:
        h = pickle.load(fh)
    with open(os.path.join(HERE, "settings", "game.toml"), encoding="utf-8") as fh:
        text = fh.read()
    lines = text.split("\n")
    names = {m.group(1): i for i, ln in enumerate(lines) for m in [re.match(r"^([A-Z][A-Z0-9_]*) = ", ln)] if m}
    changed = []
    for k in sorted(h):
        if k in r and k in names and not eq(h[k], r[k]):
            if isinstance(r[k], str) and os.path.isabs(r[k].replace("\\", "/")) and os.path.basename(r[k]) == os.path.basename(str(h[k])):
                continue                                      # (a data file's place on the machine: the same file)
            i = names[k]
            m = re.match(r"^([A-Z][A-Z0-9_]*) = (\"[^\"]*\"|\S+)(.*)$", lines[i])
            new = literal(m.group(2), r[k])
            lines[i] = "{} = {}{}".format(k, new, m.group(3))
            changed.append((k, m.group(2), new))
    head = ("# THE FIRST REPOSITORY'S CHECK'S GAME (made by tools/carry_proofs/checks/check_settings_ref.py for the carry's proofs; not the game of this\n"
            "# repository): settings/game.toml with these {} names at the value 3.0c's checks played: {}\n").format(
                len(changed), ", ".join(k for k, _, _ in changed))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(head + "\n".join(lines))
    for k, a, b in changed:
        print("{}: {} -> {}".format(k, a, b))
    print(len(changed), "names ->", out)


if __name__ == "__main__":
    main()
