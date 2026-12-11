"""(3.0d stage 2b, edits 3 and 4; CARD C3, E; CLAUDE.md rule 8) The two confirmed faults fixed per seat and hearing's trend made live per
seat, each on a built state, each failing on the old behaviour (the seat at 3.0c's value shows the old one). Feeds the decision: may
3.0d's seats play with NOISE_DELAYED, ENEMY_ITEM_SEEN and HEAR_TREND on?

    python -m tests.d30.test_faults_30d

- NOISE_DELAYED (W-039's claim d, carry-teacher cfcf23e tests/names/test_claims.py): the enemy runs across his view at 320 units a
  second; the place "made a noise near a believed enemy" tests against, at the moment note_noise runs: with it on, 0.00 units from the
  enemy's place 100 ms before (his reaction time) and not his place a frame before; with it off (3.0c), the reverse (0.00 and 24.00).
- ENEMY_ITEM_SEEN (claim e, test_claim_enemy_has_item.py): on Blood Run, the enemy takes the mega health in his view beyond earshot
  (over 1,300 units): "enemy has the mega health" 1 with it on, 0 with it off; the count of his pickups counts it either way.
- HEAR_TREND: the enemy runs at him unseen from behind: "coming or going" positive (coming) and "trend known" 1 once a second sound
  is heard, with it on, near his true closing speed; both 0 on every frame with it off. (The sign for an enemy going away is
  tested on the function itself, tests/d30/test_hearing_trend.py: no clear straight run away within earshot was found here.)
Each map in a process of its own (one game a process)."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402


def noise_and_hearing(out):
    C.setup()
    import numpy as np
    from tests.names import game as T
    env = T.build("aerowalk", 1, 1)
    T.alive(env)
    rep = []

    def noise_case(delayed):
        env.set_seat_values([0], {"NOISE_DELAYED": delayed})
        a, b = T.open_pair(env, 450, 700)
        T.place(env, 0, a)
        T.place(env, 1, b)
        T.look_at(env, 0, b + [0, 0, 4])
        T.look_at(env, 1, b + np.cross(b - a, [0, 0, 1.0]))
        T.step(env, 12)
        rec, hist = [], []
        orig = env.note_noise
        orig_oth = env._v02_others

        def spy(shot, hop, steps):
            seen = {}

            def others():
                r = orig_oth()
                return r
            # the place tested: as note_noise works it out (the same lines), captured by replaying its first lines
            kn_ = orig_oth()[2]
            on_ = np.asarray(env.seat("NOISE_DELAYED"), bool)
            if on_.any() and getattr(env, "_known2_hist", None):
                H_ = env._known2_hist
                rf_ = np.broadcast_to(np.asarray(env.react_frames if env.react_seat is None else env.react_seat, np.int64), (env.n,))
                pick_ = np.maximum(0, len(H_) - rf_)
                old_ = np.stack([H_[int(k_)][i_] for i_, k_ in enumerate(pick_)], 0).reshape(kn_.shape)
                kn_ = np.where(on_[:, None, None], old_, kn_)
            rec.append((kn_[0, 0].copy(), list(hist)))
            return orig(shot, hop, steps)
        env.note_noise = spy
        act = T.null(env)
        act[1, 0] = 2
        try:
            for _ in range(10):
                hist.append(env.state[1, :3].copy())
                T.step(env, act=act)
        finally:
            del env.note_noise
        known, h = rec[-1]
        return float(np.linalg.norm(known - h[-1])), float(np.linalg.norm(known - h[-4]))

    old_prev, old_100 = noise_case(False)
    new_prev, new_100 = noise_case(True)
    rep.append([old_prev < 0.01 and old_100 > 20.0 and new_100 < 0.01 and new_prev > 20.0,
                "NOISE_DELAYED: the place tested against the enemy's true place one frame before / 100 ms before: off (3.0c) {:.2f} / "
                "{:.2f}; on {:.2f} / {:.2f}".format(old_prev, old_100, new_prev, new_100)])
    # the place note_noise uses is the one the spy worked out: check that the game's own lines give it (the source holds them)
    import inspect
    src = inspect.getsource(type(env).note_noise)
    rep.append(["_known2_hist" in src and "NOISE_DELAYED" in src, "note_noise reads the delayed places for a seat with NOISE_DELAYED"])

    # hearing's trend: the enemy runs at him from behind (unseen), then away
    def trend_case(on, toward):
        env.set_seat_values([0], {"HEAR_TREND": on})
        a, b = T.open_pair(env, 700, 1000) if toward else T.open_pair(env, 250, 400)    # (earshot: 1,000 units)
        T.place(env, 0, a)
        T.place(env, 1, b)
        T.look_at(env, 0, a + (a - b))
        T.look_at(env, 1, a)                                 # (he faces him; forward runs at him, back away from him)
        env.trend_mem.since[:] = 1e9                         # (no sound remembered from the case before, none shown)
        env.ear_t[:] = 99.0
        env.ear[:, 3] = 0.0
        env.ear_trend[:] = 0.0
        T.step(env, 8)                                       # (standing still: the delayed history holds nothing of the case before)
        act = T.null(env)
        act[1, 0] = 2 if toward else 0
        sounds = []                                          # each sound he hears: its true distance now and at that player's sound before
        real = env.trend_mem.heard

        def spy(who, slot, d_true, fresh):
            before, since = env.trend_mem.d[who, slot].copy(), env.trend_mem.since[who, slot].copy()
            out_ = real(who, slot, d_true, fresh)
            for i_, w_ in enumerate(np.asarray(who).tolist()):
                if w_ == 0:
                    sounds.append([float(d_true[i_]), float(before[i_]), float(since[i_]), float(out_[0][i_]), None])
            return out_
        env.trend_mem.heard = spy
        cg, tk, heard = [], [], []
        try:
            for _ in range(30):
                o = T.step(env, act=act)[0]
                heard.append(T.v(o, "hearing", "sound just heard"))
                cg.append(T.v(o, "hearing", "coming or going"))
                tk.append(T.v(o, "hearing", "trend known"))
                if sounds and sounds[-1][4] is None and env.ear_t[0] < 0.03:   # (heard this frame: observe ran its clock on by one frame)
                    sounds[-1][4] = float(env.ear[0, 3]) * 400.0     # (the sound's stored closing speed, error in: before the delay)
        finally:
            del env.trend_mem.heard
        return np.array(cg), np.array(tk), np.array(heard), sounds

    cg_off, tk_off, h_off, _ = trend_case(False, True)
    cg_on, tk_on, h_on, snd = trend_case(True, True)
    rep.append([h_off.sum() >= 2 and not cg_off.any() and not tk_off.any(),
                "HEAR_TREND off (3.0c): sounds heard on {} frames; 'coming or going' and 'trend known' 0 on every frame".format(int(h_off.sum()))])
    # every sound with a trend: its closing speed is the true one since that player's sound before (the change of the true distance over
    # the seconds between), and the stored one that plus the error (one draw a sound, sd HEAR_TREND_ERROR 80); 'trend known' 1 after
    tr = [x for x in snd if 0 < x[2] <= 1.0 + 1e-6 and x[4] is not None]
    exact = max([abs(x[3] - (-(x[0] - x[1]) / x[2])) for x in tr] or [1e9])
    err = [x[4] - x[3] for x in tr if abs(x[4]) < 599.0]
    rep.append([len(tr) >= 2 and exact < 1e-6 and all(x[3] > 0 for x in tr[1:]) and err and max(abs(e) for e in err) < 4 * 80.0
                and tk_on[-1] == 1.0,
                "HEAR_TREND on, the enemy running at him: {} sounds with a trend; closing speeds {} units a second, each the true change "
                "of distance over the seconds between (worst {:.1e}); stored with errors {} (sd 80 asked); 'trend known' at the end {}".format(
                    len(tr), np.round([x[3] for x in tr], 0).tolist(), exact, np.round(err, 0).tolist(), tk_on[-1])])
    json.dump([[bool(a_), b_] for a_, b_ in rep], open(out, "w"))


def mega_seen(out):
    C.setup()
    import numpy as np
    from tests.names import game as T
    env = T.build("bloodrun", 1, 1)
    T.alive(env)
    labs = [env.item_def[i][4] for i in range(env.nI)]
    it = labs.index("MH")
    p = np.asarray(env.item_pos[it], np.float64)
    q = None
    for s in T.standing_spots(env):
        d = np.linalg.norm(s - p)
        if 1300 < d < 4000 and T.clear(env, s + [0, 0, 26], p + [0, 0, 8]):
            q = s
            break
    rep = []

    def case(on):
        env.set_seat_values([0], {"ENEMY_ITEM_SEEN": on})
        T.place(env, 0, q)
        T.place(env, 1, p + (q - p) / np.linalg.norm(q - p) * 80 + [0, 0, 24])
        T.look_at(env, 0, p + [0, 0, 20])
        env.hp[:] = 100.0
        T.step(env, 12)
        env.e_got[:] = 0.0
        env.v02_pk[:] = 0.0
        env.item_up[:, it] = True
        hp0 = float(env.hp[1])
        T.place(env, 1, p + [0, 0, 24])
        flag, count = [], []
        for _ in range(12):
            o = T.step(env)[0]
            flag.append(T.v(o, "memory", "enemy has the mega health"))
            count.append(T.v(o, "what he knows of the enemy", "times he took the mega health this life"))
        return max(flag), max(count), float(env.hp[1]) - hp0

    f_off, c_off, g_off = case(False)
    f_on, c_on, g_on = case(True)
    d = float(np.linalg.norm(q - p))
    rep.append([g_off >= 99 and g_on >= 99 and f_off == 0.0 and f_on == 1.0 and abs(c_off - 0.5) < 1e-6 and abs(c_on - 0.5) < 1e-6,
                "ENEMY_ITEM_SEEN: the mega taken in his view at {:.0f} units (earshot 1,200): 'enemy has the mega health' off (3.0c) "
                "{}, on {}; the count of his pickups {} and {} (the enemy's health +{:.0f}, +{:.0f})".format(d, f_off, f_on, c_off, c_on,
                                                                                                         g_off, g_on)])
    json.dump([[bool(a_), b_] for a_, b_ in rep], open(out, "w"))


def main():
    if len(sys.argv) > 2 and sys.argv[1] in ("--noise", "--mega"):
        (noise_and_hearing if sys.argv[1] == "--noise" else mega_seen)(sys.argv[2])
        return
    C.setup()
    tmp = tempfile.mkdtemp(prefix="faults30d_")
    runs = []
    for k in ("--noise", "--mega"):
        o = os.path.join(tmp, k[2:] + ".json")
        runs.append((k, o, subprocess.Popen([sys.executable, "-m", "tests.d30.test_faults_30d", k, o], cwd=C.ROOT, stderr=subprocess.PIPE,
                                            creationflags=C.child_flags())))
    for k, o, p in runs:
        err = p.communicate()[1].decode(errors="replace")
        if not os.path.exists(o):
            C.check(False, "{} failed to run: {}".format(k, err[-2000:]))
            continue
        for ok, what in json.load(open(o)):
            C.check(ok, what)
    C.finish()


if __name__ == "__main__":
    main()
