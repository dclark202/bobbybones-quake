"""(3.0g G1b) Makes game/match_layout.py: what each piece of the game's state is to one match (game/match_walk.py's paths). Two games of
the trainer's own set-up (teacher/train/game30.py new_game) are played, each in a process of its own (the engine's library is one a
process), one of 3 matches and one of 4, by the checks' player (checks/torch_seats.py: the start save of 3.0g on the even seats,
its aim label and side tables on, 3.0d's end on the odd ones), for --frames frames on
each map of --maps; every path's signature is kept at every --every-th frame. A path is classified by its shapes in the two games of each map, and kept
where every map that has it in both games gives it the same kind:

  seat@k    an array whose axis k is the seats (6 in the game of 3, 8 in the game of 4)
  match@k   an array whose axis k is the matches (3, 4)
  seatlist  a list with an element a seat
  game      the same in both games (the map's tables, the settings, the game-wide counters, numbers, strings, None)
  ?         none of these (a shape that changes within a game, a value seen in one game only): classified by hand in game/match_copy.py

    python -m tests.g30.match_layout_make [--maps bloodrun,hektik] [--frames 3000] [--every 50] [--write]

Without --write it prints the table and what differs from the file."""
import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "game"))
START = os.path.join(ROOT, "data", "runs", "start_30g_b_from_30d")   # (3.0g H4: the actual 3.0g's start; 3.0f's no longer loads)
HE, OPP = os.path.join(START, "policy.pt"), os.path.join(START, "control_30d_end.pt")   # (his: the start save, its side tables and aim
#                                                              label on; the other: 3.0d's end under its own block)


def child(mp, m, frames, every, out):
    import numpy as np
    from tests.g30 import drive
    import match_walk as MW
    G = drive.CheckGame(mp, m, 7, HE, OPP)
    sigs = {}
    for f in range(frames):
        G.step()
        if f % every == 0 or f == frames - 1:
            for p, s in MW.walk(G.env).items():
                sigs.setdefault(p, set()).add(s)
    with open(out, "wb") as fh:
        pickle.dump(dict(n=G.env.n, M=G.env.M, sigs=sigs), fh)


def classify(a, b):
    """the kind of a path from its signatures in the game of 3 (a) and of 4 (b) -> kind"""
    na, ma, nb, mb = a["n"], a["M"], b["n"], b["M"]
    out = {}
    for p in sorted(set(a["sigs"]) | set(b["sigs"])):
        sa, sb = a["sigs"].get(p, set()), b["sigs"].get(p, set())
        if not sa or not sb:
            out[p] = "?"
            continue
        if sa == sb:
            out[p] = "game"
            continue
        arrs = [s for s in sa | sb if s[0] == "A"]
        lists = [s for s in sa | sb if s[0] == "L"]
        kind = "?"
        if arrs and len(arrs) == len(sa | sb) and len(sa) == 1 and len(sb) == 1:
            (_, sha, _), (_, shb, _) = next(iter(sa)), next(iter(sb))
            if len(sha) == len(shb):
                diff = [k for k in range(len(sha)) if sha[k] != shb[k]]
                if len(diff) == 1:
                    k = diff[0]
                    if (sha[k], shb[k]) == (na, nb):
                        kind = "seat@{}".format(k)
                    elif (sha[k], shb[k]) == (ma, mb):
                        kind = "match@{}".format(k)
        elif lists and len(sa) == 1 and len(sb) == 1 and next(iter(sa))[1] == na and next(iter(sb))[1] == nb:
            kind = "seatlist"
        out[p] = kind
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,hektik")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--child", nargs=4, default=None)
    a = ap.parse_args()
    if a.child:
        child(a.child[0], int(a.child[1]), a.frames, a.every, a.child[3])
        return
    tmp = tempfile.mkdtemp(prefix="g30_layout_")
    runs = {}
    procs = []
    for mp in a.maps.split(","):
        for m in (3, 4):
            out = os.path.join(tmp, "{}_{}.pkl".format(mp, m))
            runs[(mp, m)] = out
            procs.append(subprocess.Popen([sys.executable, "-m", "tests.g30.match_layout_make", "--frames", str(a.frames), "--every",
                                           str(a.every), "--child", mp, str(m), "-", out], cwd=ROOT,
                                          env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                                   CUDA_VISIBLE_DEVICES="-1")))
    if any(p.wait() != 0 for p in procs):
        raise SystemExit("a game's process failed")
    per_map = []
    for mp in a.maps.split(","):
        r3, r4 = (pickle.load(open(runs[(mp, m)], "rb")) for m in (3, 4))
        per_map.append((set(r3["sigs"]) | set(r4["sigs"]), set(r3["sigs"]) & set(r4["sigs"]), classify(r3, r4)))
    kinds = {}
    for p in sorted(set().union(*[seen for seen, _, _ in per_map])):
        ks = {k[p] for _, both, k in per_map if p in both}      # (a map's kind only where both its games had the path)
        kinds[p] = ks.pop() if len(ks) == 1 else "?"
    import match_layout as ML_old
    old = dict(ML_old.LAYOUT)
    changed = {p: (old.get(p), k) for p, k in kinds.items() if old.get(p) != k}
    gone = sorted(set(old) - set(kinds))
    print(json.dumps(dict(paths=len(kinds), by_kind={k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))},
                          changed=len(changed), gone=len(gone)), indent=1))
    for p, (o, k) in sorted(changed.items()):
        print("  {}: {} -> {}".format(p, o, k))
    for p in gone:
        print("  {}: {} -> (not seen)".format(p, old[p]))
    if a.write:
        with open(os.path.join(ROOT, "game", "match_layout.py"), "w", encoding="utf-8") as fh:
            fh.write('"""(3.0g G1b) What each piece of the game\'s state is to one match: written by tests/g30/match_layout_make.py (maps {}, {} '
                     'frames,\nthe games of 3 and of 4 matches; see its note for the kinds). Do not edit by hand: a path\'s kind by hand is '
                     'game/match_copy.py HAND."""\n\nLAYOUT = {{\n'.format(a.maps, a.frames))
            for p in sorted(kinds):
                fh.write("    {!r}: {!r},\n".format(p, kinds[p]))
            fh.write("}\n")
        print("written: game/match_layout.py")


if __name__ == "__main__":
    main()
