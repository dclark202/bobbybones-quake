"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md change 2 and "Before the start" 2) The two seats of a match play alike. Feeds the decision: may
3.0d-rr keep him in the even seat of every match (does the even seat itself win or lose frags, from the spawns or the order in which the
game moves the seats)?

    python -m tests.rr.test_seats_alike [--games 20] [--maps <the ten>] [--procs 12] [--save data/runs/start_30drr_from_30d/control_30d_end.pt]

3.0d's end against itself (the same save on both sides, each side under its own saved block: one network, one block), through the checks'
own jobs (checks/run.py build_jobs, checks/arena.py), the games split as a check splits them but every game with the first side ("he")
on the even seats (no swap), --games a map. Passed: the even seat's share of the frags, the maps pooled, has 0.5 inside its 95% range
(1,000 resamples of whole games); each map's share and range are printed. The pickups' order: in a frame where both seats touch the same
item, the even seat (the first in the game's own loop, game_step._items_pickups) takes it; the frags measure what that and the spawns
are worth together."""
import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

CONTROL = os.path.join("data", "runs", "start_30drr_from_30d", "control_30d_end.pt")


def share_range(kills, rng):
    """(the even seat's share of the frags, its 95% range) from kills [games, 2] (even, odd)"""
    import numpy as np
    k = np.asarray(kills, np.float64)
    s = lambda x: float(x[:, 0].sum() / max(1.0, x.sum()))   # noqa: E731
    boot = [s(k[rng.integers(0, len(k), len(k))]) for _ in range(1000)]
    return s(k), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--maps", default=None)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--save", default=CONTROL)
    ap.add_argument("--work", default=None)
    o = ap.parse_args()
    main_root = C.setup()
    import numpy as np
    from checks import run as CR
    save = o.save if os.path.isabs(o.save) else os.path.join(main_root, o.save)
    work = o.work or tempfile.mkdtemp(prefix="seats_alike_")
    os.makedirs(work, exist_ok=True)
    ns = argparse.Namespace(he=save, opp=save, maps=o.maps or ",".join(CR.MAPS), games=o.games, batch=10, minutes=10.0, seed=100,
                            settings=os.path.join(ROOT, "settings", "game.toml"), player="he")
    jobs, _ = CR.build_jobs(ns, work)
    for j in jobs:
        j["swap"] = False                                    # (he on the even seats in every game)
    t0 = time.time()
    CR.run_jobs(jobs, o.procs, lambda s: print(s, flush=True))
    by_map, every = {}, []
    for j in jobs:
        if not os.path.exists(j["_out"]):
            C.check(False, "a job did not finish: {}.log".format(j["_out"]))
            continue
        r = json.load(open(j["_out"]))
        by_map.setdefault(j["map"], []).extend(r["kills"])
        every.extend(r["kills"])
    rng = np.random.default_rng(0)
    for mp, k in sorted(by_map.items()):
        s, lo, hi = share_range(k, rng)
        print("{}: {} games, frags even {} odd {}, the even seat's share {:.3f} (95% {:.3f} to {:.3f})".format(
            mp, len(k), int(np.sum(k, 0)[0]), int(np.sum(k, 0)[1]), s, lo, hi), flush=True)
    s, lo, hi = share_range(every, rng)
    tot = np.sum(every, 0)
    C.check(len(every) > 0 and lo <= 0.5 <= hi,
            "the maps pooled: {} games ({:.0f} min), frags even {} odd {}, the even seat's share {:.3f} (95% {:.3f} to {:.3f})".format(
                len(every), (time.time() - t0) / 60.0, int(tot[0]), int(tot[1]), s, lo, hi))
    print("work folder: {}".format(work), flush=True)
    C.finish()


if __name__ == "__main__":
    main()
