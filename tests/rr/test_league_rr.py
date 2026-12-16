"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md change 2; CLAUDE.md rule 8) The league's names do what they say: league_share (the share of each
worker's matches that are league matches), anchor_p (the chance the league's opponent is an anchor) and the draw of an opponent when the
league holds only anchors. Feeds the decision: may 3.0d-rr start with league_share 1 and anchor_p 1 (is every match his even seat against
3.0d's end in the odd seat, from the first rollout, his own snapshots never drawn)?

    python -m tests.rr.test_league_rr

1. league_layout (teacher/train/setup_league30.py): share 0.5 gives the layout before 3.0d-rr to the seat (the second half of each
   worker's matches); share 1 makes every match a league match; share 0 none; the league seats are whole matches; a share outside 0..1
   is refused.
2. league_draw (teacher/train/pre_rollout30.py): with only anchors an opponent is drawn, an anchor, from the first rollout; with anchor_p 1
   and snapshots beside them, an anchor in all of 20,000 draws (his snapshots never); with anchor_p 0.24, the share of anchors within
   0.24 +- 0.012 (3 standard errors on 20,000 draws); nothing drawn with an empty league; one random number a draw when both exist and
   none otherwise (the trainer's random stream as before).
3. The trainer's settings: league_share and no_lg are declared in settings/train30.toml with the defaults before 3.0d-rr (0.5, false);
   3.0d-rr's run file sets league_share 1, anchor_p 1, no_lg true, steps 480 (the card's 576 did not fit the graphics card: run.toml's
   note); its start folder's league holds one file, anchor_30d_end.pt,
   the control's bytes, and no snapshot."""
import filecmp
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_30drr_from_30d")


def old_layout(w_group, w_match):
    """the layout before 3.0d-rr (setup_league30.setup_league as it was): the second half of each worker's seats"""
    import numpy as np
    w_n = [g_ * m_ for g_, m_ in zip(w_group, w_match)]
    w_off = np.concatenate([[0], np.cumsum(w_n)]).astype(int)
    league = np.zeros(int(w_off[-1]), bool)
    for w in range(len(w_n)):
        league[w_off[w] + w_n[w] // 2:w_off[w + 1]] = True
    return league


def main():
    main_root = C.setup()
    import tomllib
    import numpy as np
    from teacher.train.setup_league30 import league_layout
    from teacher.train.pre_rollout30 import league_draw
    # 1. the layout
    for wg, wm in (([2] * 30, [168] * 30), ([2] * 3, [8] * 3), ([2, 2], [6, 10])):
        w_off, is_odd, league, m0 = league_layout(wg, wm, 0.5)
        C.check(np.array_equal(league, old_layout(wg, wm)) and m0 == [m // 2 for m in wm],
                "1. share 0.5, {} workers of {} matches: the layout before 3.0d-rr to the seat ({} league seats)".format(
                    len(wg), wm[0], int(league.sum())))
        _, is_odd, league, m0 = league_layout(wg, wm, 1.0)
        C.check(league.all() and m0 == [0] * len(wm) and int((league & is_odd).sum()) == sum(wm),
                "1. share 1: every seat a league seat, every match's odd seat the league's ({} of {})".format(
                    int((league & is_odd).sum()), sum(wm)))
        _, _, league, _ = league_layout(wg, wm, 0.0)
        C.check(not league.any(), "1. share 0: no league seat")
    _, _, league, m0 = league_layout([2, 2], [7, 7], 0.3)
    C.check(m0 == [5, 5] and int(league.sum()) == 8 and league[10:14].all() and league[24:28].all(),
            "1. share 0.3 of 7 matches: the last round(2.1) = 2 matches of each worker (first league match {})".format(m0))
    for bad in (-0.1, 1.5):
        try:
            league_layout([2], [4], bad)
            C.check(False, "1. share {} refused".format(bad))
        except SystemExit:
            C.check(True, "1. share {} refused".format(bad))
    # 2. the draw

    class Rand:
        def __init__(self, seed):
            self.r, self.n = np.random.default_rng(seed), 0

        def __call__(self):
            self.n += 1
            return self.r.random()
    r = Rand(1)
    C.check(league_draw(0, 1, 0.24, r) == (True, True) and r.n == 0,
            "2. only anchors (anchor_p 0.24): drawn, an anchor, no random number used ({})".format(r.n))
    C.check(league_draw(0, 0, 1.0, r) == (False, False) and r.n == 0, "2. an empty league: nothing drawn")
    C.check(league_draw(3, 0, 1.0, r) == (True, False) and r.n == 0, "2. only snapshots: drawn, a snapshot, no random number used")
    r = Rand(2)
    d = [league_draw(8, 1, 1.0, r) for _ in range(20000)]
    C.check(all(x == (True, True) for x in d) and r.n == 20000,
            "2. anchor_p 1 with 8 snapshots and 1 anchor: {} anchors of 20000 draws, one random number each ({})".format(
                sum(x[1] for x in d), r.n))
    r = Rand(3)
    sh = np.mean([league_draw(8, 1, 0.24, r)[1] for _ in range(20000)])
    C.check(abs(sh - 0.24) < 3 * np.sqrt(0.24 * 0.76 / 20000), "2. anchor_p 0.24: anchors' share {:.4f} of 20000 draws".format(sh))
    # 3. the settings and the run's files
    tr = tomllib.load(open(os.path.join(ROOT, "settings", "train30.toml"), "rb"))
    flat = {k: v for sec in tr.values() if isinstance(sec, dict) for k, v in sec.items()}
    C.check(flat.get("league_share") == 0.5 and flat.get("no_lg") is False,
            "3. settings/train30.toml: league_share {}, no_lg {}".format(flat.get("league_share"), flat.get("no_lg")))
    rr = tomllib.load(open(os.path.join(ROOT, "docs", "runs", "3.0d-rr", "run.toml"), "rb"))
    s_ = rr["settings"]
    C.check(s_.get("league_share") == 1.0 and s_.get("anchor_p") == 1.0 and s_.get("no_lg") is True and s_.get("steps") == 480
            and rr["run"]["updates"] == 80 and rr["run"]["start"] == START.replace(os.sep, "/"),
            "3. docs/runs/3.0d-rr/run.toml: league_share {}, anchor_p {}, no_lg {}, steps {}, updates {}, start {}".format(
                s_.get("league_share"), s_.get("anchor_p"), s_.get("no_lg"), s_.get("steps"), rr["run"]["updates"], rr["run"]["start"]))
    st = os.path.join(main_root, START)
    snaps = sorted(os.path.basename(f) for f in glob.glob(os.path.join(st, "snapshots", "*.pt")))
    C.check(snaps == ["anchor_30d_end.pt"] and filecmp.cmp(os.path.join(st, "snapshots", "anchor_30d_end.pt"),
                                                          os.path.join(st, "control_30d_end.pt"), shallow=False),
            "3. the start folder's league: {} (the control's bytes)".format(snaps))
    C.finish()


if __name__ == "__main__":
    main()
