"""Compare the narrowed attributes (tests/replay/narrowed.py) of two replays, frame by frame: the game before the change, its
attributes put through narrowed.py (play.py --watch <folder> --project --game-root <the tree before>), against the game after it
(play.py --watch <folder>). Every attribute both hold on a frame must hash alike.

    python -m tests.replay.compare_watch <folder of the game before> <folder of the game after>"""
import json
import os
import sys


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    n, bad, per = 0, [], {}
    files = sorted(f for f in os.listdir(a_dir) if f.endswith(".watch.json"))
    for f in files:
        if not os.path.exists(os.path.join(b_dir, f)):
            bad.append("{}: no replay of the game after".format(f))
            continue
        A, B = json.load(open(os.path.join(a_dir, f))), json.load(open(os.path.join(b_dir, f)))
        if set(A) != set(B):
            bad.append("{}: the frames differ ({} against {})".format(f, len(A), len(B)))
        for t in sorted(set(A) & set(B), key=int):
            for k, h in A[t].items():
                if k not in B[t]:
                    bad.append("{} frame {}: {} only before".format(f, t, k))
                    continue
                n += 1
                per[k] = per.get(k, 0) + 1
                if B[t][k] != h:
                    bad.append("{} frame {}: {}".format(f, t, k))
    print("{} recordings, {} attribute-frames compared ({}); differing {}".format(
        len(files), n, ", ".join("{} {}".format(k, v) for k, v in sorted(per.items())), len(bad)))
    for x in bad[:20]:
        print("  " + x)
    print("NARROWED: " + ("IDENTICAL after the projection" if not bad and n else "DIFFERENT"))
    sys.exit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
