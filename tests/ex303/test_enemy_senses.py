"""(ex_3.0_3, DEVIATIONS.md 36, WORKLOG.csv W-244; CLAUDE.md rules 8, 10 and 12) What he senses, remembers and is told of the enemy holds what its name
says, for a seat whose SEES_ENEMY_RIGHT and PREDICTS_ENEMY_RIGHT are on. Feeds the decision: may ex_3.0_3's seats start with these inputs?

    python -m tests.ex303.test_enemy_senses [--frames 3000] [--maps campgrounds,hektik,toxicity,sinister] [--start folder]

Real games (a process a map, 8 matches, tests/g30/drive.py): ex_3.0_3's start on the even seats (both values on), 3.0d's end on the odd (both off). Each rule is held
against the game's own state on every frame, on the even seats; how often the odd seats' inputs break it is counted beside (the faults, DEVIATIONS.md 36: a
check that finds none there would prove nothing, and fails).

1. The speed he reads is never newer than the place he sees.
2. A dead enemy is forgotten: from the frame the death reaches him until he is seen or heard again nobody is believed anywhere, and no speed is remembered;
   dead himself, he sees nobody.
3. The enemy's lightning on him, "dodge": the share that hit of the beam he noticed, each frame's beam by that frame's noticing, as late as his sight.
4. The rows: "crosshair on the point" of the rocket and the plasma ball never contradicts the aim error beside it; the grenade's "inside the reach" is known wherever it
   reads 1, and its crosshair flag is the one after the turn reads.
5. "The floor under the meeting point" (rocket, plasma): 0 where the enemy's path stands on the ground, above 0 where it is in the air.
6. The lightning gun reaches him from 768 units of his box.
7. (Campgrounds, a scene) The middle of a crouched enemy (4 below his origin) is what the group "enemy" 's aim error is to; off, 8 units higher.
8. An instant weapon's aim error is from where his eye is when the shot leaves: nearer the truth than from where it is now.
9. An enemy just lost from sight is believed on his path: nearer the truth than on a straight line, lost in the air.
10. "Where the brain expects the enemy": the brain's places, turned to his view.
11. Dead, the rocket after the turn has no splash of his own; "intention" 's time until the item is back is never more than its respawn time.
12. (no game) The clock of "launched by him": a lift from the ground, one in mid-air, one on the frame he lands; none by a jump, and none carried over a round.
13. (Campgrounds, a scene) His sight 40 units aside of the enemy: "crosshair on the point" of the rocket and the plasma ball is 1 with his view on the place his aim
   error is to, 0 with it on the true one; off, the other way round.
14. "Backstop: splash on him" is above 0 only where the game's own rocket along his view hurts the enemy (no wall between)."""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def child(mp, frames, out_path, start):
    root = C.setup()
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    st = start or os.path.join(root, "data", "runs", "start_ex303_from_30d")
    G = CheckGame(mp, 8, 11, os.path.join(st, "policy.pt"), os.path.join(st, "control_30d_end.pt"))
    env, E = G.env, G.E
    import weapon_rows as WR
    from inputs_weapon_choice import box_dist
    n, ix = env.n, WR.IX
    n_, even = np.arange(n), np.arange(n) % 2 == 0
    R = {}

    def note(key, who, bad, **more):
        """key: [frames asked, broken] for the even seats and for the odd"""
        a = R.setdefault(key, np.zeros((2, 2)))
        for side, s in enumerate((even, ~even)):
            a[side] += (int((who & s).sum()), int((who & bad & s).sum()))
    lg = dict(right=np.zeros(n), old=np.zeros(n), hit=np.zeros(n), q=[])
    dodge = env._in_dodge

    def watched(F):
        fire = np.asarray(env.dg_fire_lg, bool)[:n][np.asarray(F.enemy)]
        hits = np.asarray(env.dg_lghit, np.float64)[:n].copy()
        acq, vis = np.asarray(env.acquired, bool)[:n].copy(), np.asarray(F.visible, bool)[:n]
        out = dodge(F)
        keep = np.exp(-E.DT / E.DG_TAU_LG)
        for k, see in (("right", acq), ("old", vis)):
            lg[k] = lg[k] * keep + np.maximum(((fire & see) | (hits > 0)).astype(float), hits)
        lg["hit"] = lg["hit"] * keep + hits
        share = {k: np.where(lg[k] >= 0.5, np.minimum(lg["hit"] / np.maximum(lg[k], 1e-6), 1.0), 0.0) for k in ("right", "old")}
        lg["q"].append(share["right"])
        while len(lg["q"]) > env._delay_history_frames:
            lg["q"].pop(0)
        if len(lg["q"]) == env._delay_history_frames:
            then = np.stack(lg["q"])[env._sight_delay_rows, n_]
            note("lightning", then > 0, np.abs(then - out[:, 6]) > 2e-3)
        return out
    env._in_dodge = watched
    gone, gone_n, was_up = np.zeros(n, bool), np.zeros(n, int), np.ones(n, bool)
    seen_was = np.zeros(n)
    lost = dict(air=np.zeros(n, bool), since=np.full(n, 99))
    bel, shot_eye, prev = [], [], None
    for t in range(frames):
        G.step()
        F, foe = env._rk_F, np.asarray(env.foe)[:n]
        vis, up = np.asarray(F.visible, bool)[:n], np.asarray(env.hp[:n]) > 0
        pos = np.asarray(env.state[:n, :3], np.float64)
        eye = np.asarray(F.eye, np.float64)[:n]
        if prev is not None:                                 # 8.
            ok = prev["up"] & up & (np.linalg.norm(pos - prev["pos"], axis=1) < 40)
            left = prev["eye"] + (pos - prev["pos"]) / 3.0
            shot_eye.append(np.stack([np.linalg.norm(left - prev["eye"], axis=1)[ok], np.linalg.norm(left - prev["leaves"], axis=1)[ok]], 1))
        prev = dict(up=up, pos=pos, eye=eye, leaves=env._shot_eye(F, n_))
        if t < 12:
            continue
        note("speed", vis, env.vel_age_frames < env.sight_delay_frames)          # 1.
        # ---- 2.
        died = was_up & ~up
        gone[died[foe]], gone_n[died[foe]] = True, 0
        gone &= ~((np.asarray(env.seen_t)[:n] < seen_was) & ~died[foe])          # (seen or heard again)
        seen_was = np.array(env.seen_t[:n])
        note("forgets the dead", gone | died[foe], (np.asarray(env.seen_t)[:n] < 8.9))
        gone_n += 1
        late = gone & (gone_n > env._delay_history_frames + 1)
        note("believes a dead man", late, np.asarray(env.v02_bel_ok, bool)[:n] | (np.abs(env.last_vel[:n]).max(1) > 0))
        note("sees while dead", ~up, np.asarray(env.visible, bool)[:n])
        was_up = up.copy()
        # ---- 4. and 5.
        W, K, aim = env.wrows, env.wrows_known, env.waim
        tables = np.asarray(env.seat("SIDE_TABLES"), bool)[:n]
        for w in (E.RL, E.PG):
            known = (aim[:, w, 4] > 0.5)
            a, b = np.abs(aim[:, w, 0]) / np.maximum(aim[:, w, 2], 1e-6), np.abs(aim[:, w, 1]) / np.maximum(aim[:, w, 3], 1e-6)
            on = W[:, w, ix["crosshair on the point"]] > 0.5
            note("on the point", known, ((a < 0.6) & (b < 0.6) & ~on) | (((a > 1.3) | (b > 1.3)) & on))
            s = np.nonzero(known & even)[0]
            if len(s):
                M = env.shot_meets(F, s, w)
                col = W[s, w, ix["the floor under the meeting point"]]
                stands = np.array([not env.enemy_path(F, int(i))[0].falls and env.enemy_path(F, int(i))[0].t >= 0 for i in s])
                feet = M["place"][:, 2] - 24.0 - M["floor_z"]
                q = np.zeros(n, bool)
                q[s[stands & (feet < 1.0)]] = True
                bad = np.zeros(n, bool)
                bad[s] = col != 0
                note("floor, on the ground", q, bad)
                q[:] = False
                q[s[(feet > 8.0)]] = True
                bad[s] = col <= 0
                note("floor, in the air", q, bad)
        note("grenade's reach known", W[:, E.GL, ix["inside the reach"]] > 0.5, (K[:, E.GL, ix["inside the reach"]] < 0.5) & tables)
        g = aim[:, E.GL, 4] > 0.5
        note("grenade on the point", g, (W[:, E.GL, ix["crosshair on the point"]] > 0.5) != ((np.abs(aim[:, E.GL, 0]) <= aim[:, E.GL, 2]) & (np.abs(aim[:, E.GL, 1]) <= aim[:, E.GL, 3])))
        # ---- 14.
        s = np.nonzero(vis & up & (np.asarray(env.weapon)[:n] == E.RL))[0]
        if len(s):
            way = np.asarray(F.view_dir, np.float32)[s]
            L = env.rocket_meets_him(F, s, way, np.asarray(env._backstop_frac(s, np.asarray(F.eye, np.float32)[s], way), np.float64) * E.RAIM_FAR)
            q, bad = np.zeros(n, bool), np.zeros(n, bool)
            q[s] = np.asarray(G.groups["rocket aim"])[s, 4] > 0.02
            bad[s] = np.asarray(L["points"]) <= 0
            note("backstop: splash on him", q, bad)
        # ---- 6.
        duck = np.asarray(env._enemy_as_seen["duck"], bool)[:n]
        near = box_dist(eye, np.asarray(F.known, np.float64)[:n], duck) <= 768.0
        s = vis & up
        note("lightning's reach", s, (W[:, E.LG, ix["inside the reach"]] > 0.5) != near)
        # ---- 9.
        lost["since"] = np.where(vis, 0, lost["since"] + 1)
        lost["air"] = np.where(vis, np.asarray(env._enemy_as_seen["air"], bool)[:n], lost["air"])
        slot = env._slot(foe)
        seen_last = env.v02_ht[n_, slot] > env.v02_bt[n_, slot]
        s = (lost["since"] >= 12) & (lost["since"] <= 24) & up & up[foe] & seen_last & env.v02_bel_ok[:n]
        line = np.asarray(F.known, np.float64)[:n] + env.last_vel[:n] * np.minimum(env.v02_bt_now[:n], 1.0)[:, None]
        for i in np.nonzero(s)[0]:
            bel.append((i % 2, lost["air"][i], np.linalg.norm(env.v02_bel[i] - pos[foe[i]]), np.linalg.norm(line[i] - pos[foe[i]])))
        # ---- 10.
        bf = env.__dict__.get("brain_fut")
        if bf is not None and getattr(env, "brain_ok", None) is not None:
            ok = np.asarray(env.brain_ok, bool)[:n]
            x = np.asarray(G.groups["where the brain expects the enemy"])
            d = np.asarray(bf, np.float64)[:n, 0] - eye
            y = np.asarray(F.yaw, np.float64)[:n]
            fwd, left = np.cos(y) * d[:, 0] + np.sin(y) * d[:, 1], -np.sin(y) * d[:, 0] + np.cos(y) * d[:, 1]
            want = np.degrees(np.arctan2(left, fwd))
            got = np.degrees(np.arctan2(x[:, 1], x[:, 0]))
            note("the brain's place", ok & (np.hypot(d[:, 0], d[:, 1]) > 100) & (np.hypot(d[:, 0], d[:, 1]) < 1400), np.abs((got - want + 180) % 360 - 180) > 1.0)
        # ---- 11.
        s = np.nonzero(~up & even)[0]
        if len(s):
            bad = np.zeros(n, bool)
            bad[s] = env.rocket_after(s, np.zeros(len(s)), np.zeros(len(s)))[:, 2] != 0
            note("own splash while dead", ~up & even, bad)
        most = max(float(x[2]) for x in env.item_def.values()) if isinstance(env.item_def, dict) else max(float(x[2]) for x in env.item_def)
        note("the item's clock", n_ >= 0, np.asarray(G.groups["intention"])[:, 5] * 30.0 > most + 1e-3)
    with open(out_path, "wb") as fh:
        pickle.dump(dict(R=R, bel=np.array(bel, np.float64).reshape(-1, 4), eye=np.concatenate(shot_eye)), fh)


def crouched():
    """7."""
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    from tests.ex303.test_columns_ex303 import Scene, look
    from tests.f30.test_side_tables import _line, null
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    A, B = next(ln for ln in (_line(E, g, d) for d in (300.0, 400.0, 480.0)) if ln is not None)
    off = []
    for on in (True, False):
        S = Scene(E, WR, error=(0, 0, 0))
        S.g.set_seat_values([0], {"SEES_ENEMY_RIGHT": on})
        go = S.g.step
        S.g.step = lambda a: go(np.where((np.arange(len(a)) == 1)[:, None] & (np.arange(a.shape[1]) == 2)[None, :], 2, a))      # (the enemy crouches)
        for _ in range(16):
            S.step(A, B, view=look(A, B + np.array([0, 0, -4.0], np.float32)))
        o = S.g.observe()
        off.append((float(o["enemy"][0, 14] * 15.0), bool(S.g._enemy_as_seen["duck"][0])))
    d = np.degrees(np.arctan2(8.0, np.linalg.norm(B - A)))
    C.check(off[0][1] and abs(off[0][0]) < 0.1 and abs(off[1][0] + d) < 0.3, "7. his view on the middle of a crouched enemy: the group \"enemy\" reads {:.2f} degrees off it; with "
            "SEES_ENEMY_RIGHT off {:.2f} (8 units higher: {:.2f})".format(off[0][0], off[1][0], -d))


def on_the_point():
    """13."""
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    from tests.ex303.test_columns_ex303 import Scene, look
    from tests.f30.test_side_tables import _line, null
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    A, B = next(ln for ln in (_line(E, g, d) for d in (300.0, 400.0, 480.0)) if ln is not None)
    way = (B - A)[:2] / np.linalg.norm((B - A)[:2])
    aside = np.array([-way[1], way[0], 0.0], np.float32) * 40.0
    got = {}
    for on in (True, False):
        for place, at in (("told", B + aside), ("true", B)):
            S = Scene(E, WR, error=(0, 0, 0))
            S.g._sight_error = lambda known, eye, visible, n_seats, rf, fp: (S.seen(known, aside, None), np.array(known, np.float32))   # (the aim's place, the world's)
            S.g.set_seat_values([0], {"PREDICTS_ENEMY_RIGHT": on})
            for _ in range(16):
                S.step(A, B, view=look(A, at))
            S.g.observe()
            got[on, place] = [int(S.g.wrows[0, w, WR.IX["crosshair on the point"]]) for w in (E.RL, E.PG)] + [int(min(S.g.waim[0, w, 4] for w in (E.RL, E.PG)))]
    C.check(got[True, "told"] == [1, 1, 1] and got[True, "true"] == [0, 0, 1] and got[False, "told"] == [0, 0, 1] and got[False, "true"] == [1, 1, 1],
            "13. his sight 40 units aside: \"crosshair on the point\" (rocket, plasma; the point known) with his view on the place he is told {}, on the true one {}; with "
            "PREDICTS_ENEMY_RIGHT off {} and {}".format(got[True, "told"], got[True, "true"], got[False, "told"], got[False, "true"]))


def lifts():
    """12."""
    import numpy as np
    import duel_env_ffa as E
    import rocket_row as RR

    def play(story, rounds_at=None):
        """story: a frame each: (the enemy on the ground, his upward speed, his rocket hits him on this frame) -> the clock as the game has it, a frame each"""
        S = types.SimpleNamespace(n=2, hp=np.array([100.0, 100.0]), ra=np.zeros((2, 4), bool), rw=np.full((2, 4), E.RL), rp=np.zeros((2, 4, 3)),
                                  fire_cd=np.zeros(2), weapon=np.full(2, E.RL), fb=np.zeros((2, 8)), state=np.zeros((2, 7)), opp_hist=[0] * 6,
                                  sight_delay_frames=np.zeros(2, int))
        S.state[0, 0] = 600.0
        F, out = types.SimpleNamespace(enemy=np.array([1, 0])), []
        for t, (ground, vz, hit) in enumerate(story):
            if rounds_at == t:
                RR.GameRocketRowPart._rocket_round(S, np.array([True, True]))
            S.state[1, 6], S.state[1, 5] = float(ground), vz
            S.ra[0, 0] = not hit and t + 1 < len(story) and story[t + 1][2]          # (in the air by him on the frame before the hit)
            S.fb[0, 0] = 1.0 if hit else 0.0
            RR.GameRocketRowPart._rocket_lift(S, F)
            out.append(float(S.rk_lift[0]))
        return out
    g, dt = 800.0 * E.DT, E.DT
    fall = lambda v, k: [(False, v - g * j, False) for j in range(k)]   # noqa: E731
    stand = [(True, 0.0, False)] * 3
    a = play(stand + [(True, 0.0, True)] + fall(380.0, 8) + stand)
    C.check(a[3] == 0 and all(abs(x - dt * (j + 2)) < 1e-9 or abs(x - dt * (j + 1)) < 1e-9 for j, x in enumerate(a[4:12])) and a[-1] == 0, "12. thrown up from the ground: the clock runs "
            "from the hit and ends on the ground ({})".format([round(x, 3) for x in a]))
    a = play(stand + fall(270.0, 6) + [(False, 270 - g * 6 + 300.0, True)] + fall(270 - g * 7 + 300.0, 4))
    C.check(max(a[:9]) == 0 and min(a[9:]) > 0, "12. a jump is not a launch; hit again in mid-air and thrown higher: the clock runs from that hit ({})".format([round(x, 3) for x in a]))
    a = play(stand + fall(-100.0, 5) + [(False, 350.0, True)] + fall(330.0, 4))
    C.check(max(a[:8]) == 0 and min(a[8:]) > 0, "12. thrown up on the frame he would land: launched ({})".format([round(x, 3) for x in a]))
    a = play(stand + fall(270.0, 6) + [(False, 270 - g * 6 + 20.0, True)] + fall(270 - g * 7 + 20.0, 4))
    C.check(max(a) == 0, "12. hit in mid-air without being thrown higher (20 units a second): not launched")
    a = play(stand + [(True, 0.0, True)] + fall(380.0, 8), rounds_at=8)
    C.check(a[7] > 0 and max(a[8:]) == 0, "12. a new round: the clock does not run on")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--maps", default="campgrounds,hektik,toxicity,sinister")
    ap.add_argument("--start", default="")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], a.frames, a.child[1], a.start)
    C.setup()
    import numpy as np
    work = tempfile.mkdtemp(prefix="enemy_senses_")
    maps = [m.strip() for m in a.maps.split(",")]
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    ps = []
    for m in maps:
        with open(os.path.join(work, m + ".log"), "w") as fh:
            ps.append(subprocess.Popen([sys.executable, "-m", "tests.ex303.test_enemy_senses", "--frames", str(a.frames), "--start", a.start, "--child", m,
                                        os.path.join(work, m + ".pkl")], cwd=ROOT, env=env_, stdout=fh, stderr=subprocess.STDOUT, creationflags=C.child_flags()))
    for p in ps:
        p.wait()
    C.check(all(p.returncode == 0 for p in ps), "the games of {} played (logs and numbers: {})".format(maps, work))
    Rs = [pickle.load(open(os.path.join(work, m + ".pkl"), "rb")) for m in maps if os.path.exists(os.path.join(work, m + ".pkl"))]
    both = {}
    for r in Rs:
        for k, v in r["R"].items():
            both[k] = both.get(k, 0) + v
    # (rule, at least so many moments, the share that may break it, whether 3.0d's seats are asked too and must break it)
    for num, k, least, share, old in ((1, "speed", 2000, 0, True), (2, "forgets the dead", 50, 0, True), (2, "believes a dead man", 50, 0, True), (2, "sees while dead", 50, 0, True),
                                      (3, "lightning", 50, 0, True), (4, "on the point", 2000, 0.005, False), (4, "grenade's reach known", 50, 0, False),
                                      (4, "grenade on the point", 50, 0, True), (5, "floor, on the ground", 1000, 0, False), (5, "floor, in the air", 200, 0, False),
                                      (6, "lightning's reach", 2000, 0, True), (10, "the brain's place", 500, 0, True),
                                      (11, "own splash while dead", 50, 0, False), (11, "the item's clock", 5000, 0, False), (14, "backstop: splash on him", 200, 0, True)):
        v = both.get(k, np.zeros((2, 2)))
        C.check(v[0, 0] >= least and v[0, 1] <= share * v[0, 0] and (not old or v[1, 1] > 0), "{}. {}: {:.0f} moments of his seats, {:.0f} break it; 3.0d's seats: {:.0f} of {:.0f}".format(
            num, k, v[0, 0], v[0, 1], v[1, 1], v[1, 0]))
    e = np.concatenate([r["eye"] for r in Rs])
    C.check(e[:, 1].mean() < 0.25 * e[:, 0].mean(), "8. where his eye is when a shot leaves: {:.2f} units from where it is now, {:.2f} from where the aim is worked out ({} frames)".format(
        e[:, 0].mean(), e[:, 1].mean(), len(e)))
    B = np.concatenate([r["bel"] for r in Rs])
    for air in (1, 0):
        b = B[(B[:, 0] == 0) & (B[:, 1] == air)]
        o = B[(B[:, 0] == 1) & (B[:, 1] == air)]
        C.check(len(b) >= 100 and (b[:, 2].mean() < b[:, 3].mean() if air else True), "9. 0.3 to 0.6 s after he was lost {}: believed {:.0f} units from where he is; on a straight line {:.0f} "
                "({} frames; 3.0d's seats {:.0f})".format("in the air" if air else "on the ground", b[:, 2].mean(), b[:, 3].mean(), len(b), o[:, 2].mean() if len(o) else 0))
    crouched()
    lifts()
    on_the_point()
    C.finish()


if __name__ == "__main__":
    main()
