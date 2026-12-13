"""(W-162, step 2) The copy is the game: from 20 moments of a game of 3.0d's end against itself, a copy (tests/branch/game.py Game.copy)
and the original stepped 240 frames each with no forcing and the dice as they were must give, on every frame, the same actions, the
same pay (every seat, every pay term), and the same state: every attribute of the game hashed (tests/replay/common.py state_digest), both
sides' network memories, the held draw's state, the slow plan's odds, the lever, and the movement library's player bytes. Feeds the
decision: can the branches of the fight-or-leave measurement be played from copies (else the copy's drift is the noise floor)?

    python -m tests.branch.prove_copy [map] [seed] [out.json] [moments]"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def side_digest(D, pol):
    out = {}
    for k in ("h", "pl_odds", "fg_lev", "hd_g", "hd_on", "k_r", "pl_cnt"):
        v = getattr(pol, k, None)
        out[k] = D.digest(v.cpu().numpy() if isinstance(v, torch.Tensor) else v)
    out["H2S"] = D.digest({k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) for k, v in vars(pol.H2S).items()
                           if isinstance(v, (torch.Tensor, np.ndarray, int, float))})
    out["BS"] = D.digest({k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v) for k, v in vars(pol.BS).items()
                          if isinstance(v, (torch.Tensor, np.ndarray, int, float))})
    out["TOK"] = D.digest(pol.TOK)
    out["gv_hd_t"] = (pol.gv, pol.hd_t)
    return out


BY_ID = {
    "_en_ways_tables": lambda d: list(d.values()),
    "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
    "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
}


def trace(G, frames, D, slow):
    from tests.branch import game as GM
    rows = []
    for _ in range(frames):
        r, info, a = G.step()
        st = D.state_digest(G.env, slow=slow, full=False)
        st.pop("events_kept", None)                           # (as tests/e30/test_identical_30e.py: a cache keyed by place, and the
        st.pop("_pvs_key", None)                              # tables keyed by object identity hashed by their values; id() differs in
        for x, f_ in BY_ID.items():                           # a copy by construction)
            if getattr(G.env, x, None) is not None:
                st[x] = D.digest(f_(getattr(G.env, x)))
        rows.append(dict(act=D.digest(a), pay=[float(x) for x in r], terms=D.digest(info["pay_terms"]), rl=D.digest(info["r_long"]),
                         state=st, he=side_digest(D, G.pol), opp=side_digest(D, G.opp), lean=D.digest(G.drv.lean.cpu().numpy()),
                         c=D.digest(b"".join(GM.CS.save()))))
    return rows


def main():
    mp = sys.argv[1] if len(sys.argv) > 1 else "bloodrun"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 700
    out = sys.argv[3] if len(sys.argv) > 3 else None
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    from tests.replay import common as D
    from tests.branch.game import Game, SAVE
    G = Game(SAVE, mp, seed)
    slow = set()
    D.state_digest(G.env, slow=slow, full=True)
    for _ in range(400):
        G.step()
    res = []
    t0 = time.time()
    for m in range(M):
        H = G.copy()
        a = trace(G, 240, D, slow)
        b = trace(H, 240, D, slow)
        diffs = {}
        for t, (x, y) in enumerate(zip(a, b)):
            for key in ("act", "pay", "terms", "rl", "lean", "c"):
                if x[key] != y[key]:
                    diffs.setdefault(key, t)
            for grp in ("state", "he", "opp"):
                for k in x[grp]:
                    if x[grp][k] != y[grp].get(k):
                        diffs.setdefault(grp + ": " + k, t)
        res.append(dict(moment=m, frame=G.t - 240, frames=len(a), first_diff=diffs))
        print("moment {} at frame {}: {}".format(m, G.t - 240, diffs or "identical"), flush=True)
        for _ in range(60):
            G.step()
    ok = all(not r["first_diff"] for r in res)
    print("COPY {}: {} moments x 240 frames, {:.0f} s".format("IDENTICAL" if ok else "DIFFERS", len(res), time.time() - t0), flush=True)
    if out:
        with open(out, "w") as fh:
            json.dump(dict(map=mp, seed=seed, ok=ok, moments=res, slow_skipped=sorted(slow)), fh, indent=1)


if __name__ == "__main__":
    main()
