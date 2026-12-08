"""Compare two games' whole state frame by frame (play.py --states dumps): the game before a change (with --project: its narrowed
attributes put through tests/replay/narrowed.py) against the game after it, replayed from the same recordings. Every attribute both
games hold must hash alike on every frame (but `_pvs_key`, a per-process cache key); an attribute only one game holds is listed by name (gone, or new), not failed.

    python -m tests.replay.compare_states <dumps of the game before> <dumps of the game after>"""
import json
import os
import sys

NOT_COMPARED = ("_pvs_key",)        # a cache key holding id() of the state array: differs between any two processes (play.py NOT_COMPARED)


def frames(runs):
    """{frame: hash} from the run-length form ([hash, first frame, frames])"""
    out = {}
    for h, t0, n in runs:
        for t in range(t0, t0 + n):
            out[t] = h
    return out


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    gone, new, bad, n, nrec = set(), set(), {}, 0, 0
    for f in sorted(os.listdir(a_dir)):
        if not f.endswith(".states.json"):
            continue
        if not os.path.exists(os.path.join(b_dir, f)):
            bad.setdefault("(no replay of the game after)", []).append(f)
            continue
        nrec += 1
        A, B = json.load(open(os.path.join(a_dir, f))), json.load(open(os.path.join(b_dir, f)))
        gone |= set(A) - set(B)
        new |= set(B) - set(A)
        for k in sorted(set(A) & set(B) - set(NOT_COMPARED)):
            fa, fb = frames(A[k]), frames(B[k])
            if set(fa) != set(fb):
                bad.setdefault(k, []).append("{}: frames {} against {}".format(f, len(fa), len(fb)))
            for t in sorted(set(fa) & set(fb)):
                n += 1
                if fa[t] != fb[t]:
                    bad.setdefault(k, []).append("{} frame {}".format(f, t))
                    break
    print("{} recordings, {} attribute-frames compared; attributes differing: {}".format(nrec, n, len(bad)))
    for k, v in sorted(bad.items()):
        print("  {}: {}".format(k, "; ".join(v[:4])))
    print("attributes only before: {}".format(", ".join(sorted(gone)) or "none"))
    print("attributes only after: {}".format(", ".join(sorted(new)) or "none"))
    print("STATES: " + ("IDENTICAL by attribute" if not bad and n else "DIFFERENT"))
    sys.exit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
