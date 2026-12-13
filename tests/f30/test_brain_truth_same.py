"""(3.0f S4b; CLAUDE.md rule 20, "off = identical") The brain truth's columns (game/brain_truth_30f.py, called by aux()) read the game and
change nothing it plays with: the same seeded game (3.0d's end playing itself through the checks' player, tests/f30/brain_drive.py, the
side tables on) played twice in this tree, each in a process of its own (below normal, no window), once as built and once with
brain_truth_30f.cols made to write only zeros (no trace, no clock of its own): on every frame the actions, every input group, the pay, the
done flags, the old columns of info["aux"] and every attribute of the game (tests/replay/common.py state_digest; the slow ones every 200th
frame; the attributes keyed by objects' ids by their values or left out, as tests/f30/test_layouts_replay.py) equal, but the truth's own
clocks (bt_cd, bt_shot_t). Feeds the decision: may the new truth columns be made in every training game?
(The shot count, game/fair_records.py fr_shot, writes only its own two arrays from the record the fair records already keep: its numbers
are reported, its arrays left out of the comparison as the truth's clocks are.)

    python -m tests.f30.test_brain_truth_same [--frames 800] [--map campgrounds]"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

OWN = ("bt_cd", "bt_shot_t", "fr_shot", "fr_prev_shot_age")
LEAVE = ("events_kept", "item_rows", "_pvs_key")             # (keyed by objects' ids, other in every process: as tests/f30/test_layouts_replay.py)
BY_ID = {
    "_en_ways_tables": lambda d: list(d.values()),
    "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
    "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
}


def child(mp, seed, frames, quiet, out_path):
    import numpy as np
    from tests.f30.brain_drive import BrainGame, save_path
    from tests.replay import common as D
    box = {}

    def hook(E):
        import brain_truth_30f as BT
        box["cols"] = E.AUX_30F
        if quiet:
            def cols(env, out, C_, *a, **k):
                for c in box["cols"]:
                    out[:, C_[c]] = 0.0
            BT.cols = cols
    G = BrainGame(save_path(), mp, seed, hook=hook)
    E = G.E
    old = [i for i, c in enumerate(E.AUX_COLS) if c not in E.AUX_30F]
    slow, rec = set(), []
    for t in range(frames):
        r, info, a = G.step()
        st = D.state_digest(G.env, slow, full=(t % 200 == 0))
        for k in OWN + LEAVE:
            st.pop(k, None)
        for k, f_ in BY_ID.items():
            if k in st and st[k] != D.SKIPPED and getattr(G.env, k, None) is not None:
                st[k] = D.digest(f_(getattr(G.env, k)))
        rec.append(dict(a=D.digest(np.asarray(a)), g=D.digest(G.groups), r=D.digest(np.asarray(r)), d=D.digest(np.asarray(G.prev_done)),
                        aux=D.digest(np.asarray(info["aux"])[:, old]), st=st, shot=float(np.asarray(G.env.fr_shot).sum())))
    with open(out_path, "w") as f:
        json.dump(rec, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=800)
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--child", default="")
    o = ap.parse_args()
    C.setup()
    if o.child:
        q, path = o.child.split("|")
        import torch
        torch.set_num_threads(2)
        child(o.map, o.seed, o.frames, q == "1", path)
        return
    work = tempfile.mkdtemp(prefix="bt_same_")
    procs, paths = [], []
    for q in ("0", "1"):
        p = os.path.join(work, "rec_{}.json".format(q))
        paths.append(p)
        procs.append(subprocess.Popen([sys.executable, "-m", "tests.f30.test_brain_truth_same", "--frames", str(o.frames), "--map", o.map,
                                       "--seed", str(o.seed), "--child", q + "|" + p], cwd=ROOT, creationflags=C.child_flags()))
    codes = [pr.wait() for pr in procs]
    if any(codes):
        C.check(False, "the two games ran ({})".format(codes))
        C.finish()
    A, B = (json.load(open(p)) for p in paths)
    bad = {k: 0 for k in ("a", "g", "r", "d", "aux", "st")}
    attrs = set()
    for x, y in zip(A, B):
        for k in bad:
            if k == "st":
                dif = [n for n in set(x["st"]) | set(y["st"]) if x["st"].get(n) != y["st"].get(n)]
                attrs |= set(dif)
                bad[k] += int(bool(dif))
            else:
                bad[k] += int(x[k] != y[k])
    names = dict(a="the actions", g="every input group", r="the pay", d="the done flags", aux="info['aux']'s old columns",
                 st="every attribute of the game")
    for k, v in bad.items():
        C.check(v == 0 and len(A) == o.frames, "{}: {} equal on {} of {} frames{}".format(
            o.map, names[k], len(A) - v, len(A), "" if v == 0 else " (differ: {})".format(sorted(attrs)[:8])))
    C.check(sum(x["shot"] for x in A) > 0, "{}: the shot count carried {:.0f} perceived shots".format(o.map, sum(x["shot"] for x in A)))
    C.finish()


if __name__ == "__main__":
    main()
