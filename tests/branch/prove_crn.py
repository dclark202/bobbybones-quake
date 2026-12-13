"""(W-162, step 5) Common random numbers hold: from 5 moments of a game, two copies reseeded with the same seed set (Game.reseed) and
forced alike (his target held at the enemy 80 frames) play 240 frames with the same actions and pay on every frame; a third copy
reseeded with another seed set does not (the reseeding reaches the dice). Feeds the decision: are a pair's two branches played on the
same dice, so that F - L is the choice's difference and not the dice's?

    python -m tests.branch.prove_crn [map] [seed]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))


def play(B, force):
    acts, pays = [], []
    for i in range(240):
        r, info, a = B.step(force=force if i < 80 else None)
        acts.append(a.copy())
        pays.append(np.asarray(r, np.float64).copy())
    return np.array(acts), np.array(pays)


def main():
    mp = sys.argv[1] if len(sys.argv) > 1 else "toxicity"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 701
    from tests.branch.game import Game, SAVE
    G = Game(SAVE, mp, seed)
    EN = int(G.E.EN_INTENT)
    ok = True
    for m in range(5):
        for _ in range(500):
            G.step()
        H = G.copy()
        out = []
        for k in (7, 7, 8):
            B = H.copy()
            B.reseed(k)
            out.append(play(B, EN))
        same = all(np.array_equal(out[0][j], out[1][j]) for j in range(2))
        differ = not np.array_equal(out[0][0], out[2][0])
        first = int(np.argmax((out[0][0] != out[2][0]).any(axis=(1,)))) if differ else None
        print("moment {} at frame {}: same seeds identical {}; another seed set differs {} (first frame {})".format(m, G.t, same, differ, first),
              flush=True)
        ok &= same and differ
    print("CRN {}".format("HOLDS" if ok else "FAILS"), flush=True)


if __name__ == "__main__":
    main()
