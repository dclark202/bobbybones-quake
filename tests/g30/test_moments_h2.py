"""(3.0g H2; CLAUDE.md rule 8; BUILD.md "The second build", H2 moments) The weapon moments' classes and their draw (teacher/train/moments30g.py).
Feeds the decision: are about 0.40 of weapon moments sampled before contact, by his own belief, and are in-view moments beyond lightning's
reach drawn g30_weapon_far times as readily?

    python -m tests.g30.test_moments_h2

 1. weapon_class on a made-up game of four matches: before contact only where the enemy is not in his view, alive by the truth, noticed or
    heard within g30_pre_recent frames (the game's seen_t) and believed within g30_pre_near units (the game's known; the enemy's true place
    far from it does not matter); in view near / beyond by the true distance against the lightning gun's reach (W_RANGE, 768)
 2. the draw (sample, its eligibility given): with seats of both classes eligible on every frame, the share of weapon moments before
    contact settles at g30_weapon_precontact (0.40) over the worker's running count; among in-view seats one beyond reach is drawn
    g30_weapon_far (3) times as readily as one near; with no seat before contact, in-view moments only; each moment carries its class
No game is played. CPU, seconds."""
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def main():
    C.setup()
    import numpy as np
    from teacher.train import moments30g as M
    from game_base1_const import DT
    # 1. four matches (seats 2m, 2m + 1); his seats the even ones
    n = 8
    st = np.zeros((n, 7), np.float32)
    known = np.zeros((n, 3), np.float32)
    seen = np.full(n, 9.0, np.float32)
    hp = np.full(n, 100.0, np.float32)
    view = np.zeros(n, bool)
    st[1, :3] = (3000, 0, 0)                                 # match 0: not in view, believed 500 away, seen 1.9 s ago -> before contact
    known[0] = (500, 0, 0)                                   # (his belief, not the truth 3000 away)
    seen[0] = 1.9
    st[3, :3] = (600, 0, 0)                                  # match 1: not in view, believed near but seen 2.1 s ago -> none; seat 3 too
    known[2] = (600, 0, 0)
    seen[2] = 81 * DT
    st[4, :3] = (0, 0, 0)                                    # match 2: in view at 700 -> near; seat 5 sees him too, near
    st[5, :3] = (700, 0, 0)
    view[4] = view[5] = True
    st[7, :3] = (800, 0, 0)                                  # match 3: in view at 800 -> beyond; and (seat 7's belief of 6 recent and
    view[6] = True                                           # near but the enemy dead: none)
    known[7] = (800, 0, 0)
    seen[7] = 0.5
    hp[6] = 0.0
    F = SimpleNamespace(has=np.zeros((n, 9), bool), state=st, known=known, seen_t=seen, hp=hp)
    ix = {"en_in_view": 0}
    aux = view.astype(np.float32)[:, None]
    cls = M.weapon_class(F, aux, ix, 80, 900.0)
    want = [M.PRE, -1, -1, -1, M.NEAR, M.NEAR, M.FAR, -1]
    C.check(cls.tolist() == want, "1. the classes {} (want {}): before contact by his belief (seen_t, known) and the enemy alive; in view "
            "near and beyond lightning's 768".format(cls.tolist(), want))
    # 2. the draw: 3 matches of each class on one worker's 30 matches, every frame eligible; moments counted as the trainer counts them
    M_ = 30
    nn = 2 * M_
    cls2 = np.full(nn, -1, np.int64)
    cls2[0:20:2] = M.PRE                                     # matches 0..9 before contact, 10..19 in view near, 20..29 in view beyond
    cls2[20:40:2] = M.NEAR
    cls2[40:60:2] = M.FAR
    orig_e, orig_c = M.eligible, M.weapon_class

    def elig(F_, aux_, ix_, alive, base, pad, on, w2, wcls=None, far=1.0):
        out = {k: np.zeros(nn, bool) for k in M.KINDS}
        out["weapon"] = np.asarray(base, bool) & (np.asarray(wcls) >= 0)
        wgt = np.where(np.asarray(wcls) == M.FAR, float(far), 1.0)
        return out, wgt
    M.eligible = elig
    rng = np.random.default_rng(5)
    Fd = SimpleNamespace(has=np.zeros((nn, 9), bool), ammo=np.zeros((nn, 9)), weapon=np.zeros(nn, np.int64), hp=np.full(nn, 100.0))
    msg = dict(on=dict(weapon=True, fire=False, strafe=False), cap=dict(fire=0.2, strafe=0.15), w2=3.0, L=dict(weapon=120, fire=60, strafe=16),
               kf=[0.0, 0.0, 0.0], mine=(np.arange(nn) % 2 == 0), allowed=np.ones(M_, bool), group=np.zeros(M_, np.int64),
               swgt=np.zeros(nn), pre=0.4, wpre=[0.0, 0.0], far=3.0, recent=80, near=900.0)
    pad = np.full((nn, 9), 5.0)
    got = []
    try:
        for which in ("both", "view_only"):
            c_ = cls2.copy()
            if which == "view_only":
                c_[c_ == M.PRE] = -1
            M.weapon_class = lambda F_, a_, i_, r_, n_, c_=c_: c_
            wpre = [0.0, 0.0]
            cnt = np.zeros(3)
            bad_cls = 0
            for _ in range(800):
                msg["free"] = [[0, 1, 2]]
                msg["wpre"] = list(wpre)
                mom, _w = M.sample(Fd, None, ix, msg, pad, rng)
                for m in mom:
                    c = int(m["cls"])
                    bad_cls += int(c != int(c_[m["seat"]]))
                    cnt[c] += 1
                    wpre = [wpre[0] + float(c == M.PRE), wpre[1] + 1.0]
            got.append((which, cnt.copy(), bad_cls))
    finally:
        M.eligible, M.weapon_class = orig_e, orig_c
    (_, c1, b1), (_, c2, b2) = got
    pre_share = c1[M.PRE] / c1.sum()
    far_ratio = (c1[M.FAR] / 10) / max(c1[M.NEAR] / 10, 1e-9)
    far_ratio2 = (c2[M.FAR] / 10) / max(c2[M.NEAR] / 10, 1e-9)
    C.check(abs(pre_share - 0.40) < 0.005 and b1 == 0, "2. before contact {:.4f} of {} weapon moments (wanted 0.40); each moment's class its "
            "seat's".format(pre_share, int(c1.sum())))
    C.check(2.4 < far_ratio < 3.7 and 2.4 < far_ratio2 < 3.7, "2. an in-view seat beyond reach drawn {:.2f} and {:.2f} times as readily as a "
            "near one (wanted 3)".format(far_ratio, far_ratio2))
    C.check(c2[M.PRE] == 0 and c2.sum() == 800 and b2 == 0, "2. no seat before contact: in-view moments only ({})".format(c2.tolist()))
    C.finish()


if __name__ == "__main__":
    main()
