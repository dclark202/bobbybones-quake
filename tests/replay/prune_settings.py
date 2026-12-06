"""Stage 3's third tool: take out of settings/game.toml every value the game no longer reads (after a cut), with its comment.

    python -m tests.replay.prune_settings [--root <repository>] [--dry]

A value's line goes, and the comment lines right above it that belong to it (a comment line of its own, as the writer puts a long
value's description). Prints the names taken out."""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.root)
    import settings
    used = set(settings.read_names(os.path.join(a.root, "game")))
    p = os.path.join(a.root, "settings", "game.toml")
    lines = open(p, encoding="utf-8").read().split("\n")
    out, gone = [], []
    for ln in lines:
        m = re.match(r"^([A-Z][A-Z0-9_]*)\s*=", ln)
        if m and m.group(1) not in used:
            gone.append(m.group(1))
            while out and out[-1].startswith("# (code's note)"):     # (its description on the line above)
                out.pop()
            continue
        out.append(ln)
    print("{} values taken out: {}".format(len(gone), ", ".join(gone)))
    if not a.dry:
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(out))


if __name__ == "__main__":
    main()
