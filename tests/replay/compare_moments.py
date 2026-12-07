"""Compare two games' saved moments by name (tests/replay/play.py --moments dumps): every field and per-seat array a moment holds,
on every frame both hashed. A name only the first game's moments hold is listed (an array the second game no longer has); a name
both hold with another value is a difference.

    python -m tests.replay.compare_moments <dumps of the game before> <dumps of the game after>"""
import json
import os
import re
import sys


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    gone, new, bad, n = set(), set(), [], 0
    for f in sorted(os.listdir(a_dir)):
        if not f.endswith(".moments.json") or not os.path.exists(os.path.join(b_dir, f)):
            continue
        A, B = json.load(open(os.path.join(a_dir, f))), json.load(open(os.path.join(b_dir, f)))
        for t in sorted(set(A) & set(B), key=int):
            for k, h in A[t].items():
                n += 1
                if k not in B[t]:
                    gone.add(re.sub(r"^b\d+\.\d+\.", "", k))
                elif B[t][k] != h:
                    bad.append("{} frame {}: {}".format(f, t, k))
            for k in B[t]:
                if k not in A[t]:
                    new.add(re.sub(r"^b\d+\.\d+\.", "", k))
    print("{} moment entries compared; differing {}; names only before: {}; names only after: {}".format(
        n, len(bad), ", ".join(sorted(gone)) or "none", ", ".join(sorted(new)) or "none"))
    for x in bad[:20]:
        print("  " + x)
    print("MOMENTS: " + ("IDENTICAL by name" if not bad else "DIFFERENT"))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
