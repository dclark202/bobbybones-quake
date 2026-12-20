"""(ex_3.0_3, DEVIATIONS.md 34 and 35, WORKLOG.csv W-238; CLAUDE.md rules 8, 10 and 12) PREDICTS_ENEMY_RIGHT does what its name says: every input that
tells where the enemy he sees will be reads one path of the enemy (game/enemy_ahead.py), and a shot fired at the point it gives meets him there.
Feeds the decision: may ex_3.0_3's seats read these inputs, beside 3.0d's seats reading their own older sums?

    python -m tests.ex303.test_predicts_enemy [--frames 2500] [--maps bloodrun,toxicity,campgrounds,aerowalk,sinister,lostworld] [--start folder]

Real games (a process a map, 8 matches of the trainer's set-up through the checks' player, tests/g30/drive.py): ex_3.0_3's start on the even
seats under its own block (the value on), 3.0d's end on the odd (off). Every fourth frame, for every seat that sees the enemy, each point is asked
for with the value off and on; the game is not changed by it. The shots are then flown by the game's own code (tests/ex303/own_shots.py) at
these points, without the sight error (which both have), against the recorded enemy. "Now" is the frame the inputs are read on.

1. What a shot has flown: the game's own rocket, plasma ball and grenade at the end of each frame after now, against enemy_ahead.arrives and
   grenade_turn.
2. The seats: the even play with the value on, the odd off (their saves' own blocks).
3. Each seat alone: with the seats' values mixed at random, each seat's numbers equal the ones it gets asked alone, to the bit.
4. One point: the rocket's and plasma's rows, their raw errors for the trigger after the turn (waim) and the group "lead" hold the seat's own
   point; the rocket's older aim error columns and R9 to R12 read one meeting point; the rail's row and the instant weapons' the path now; the rocket's
   floor point in the hand and off it the same.
5. The flown shots, the enemy on the ground and in the air apart, by the flight's length: direct hits, damage a shot, how near the shot passed to
   the middle of his box (units, and degrees from his eye): the rocket and the plasma ball at the meeting point, the rocket at the floor point and
   at the landing point, the grenade.
6. The places: now, when the rail can fire, in half a second (the two players' distance), the crosshair's crossing, against where he truly was.
   (That a seat with the value off reads each older sum to the bit: tests.f30.test_cf_identical for 3.0d's end, tests.ex302.test_replay_ex301 for
   ex_3.0_2's with its side tables.)

Scenes (Campgrounds):
7. What he cannot see: the enemy hidden: the weapon rows' columns of where he is seen are 0 and unknown, the same when the hidden enemy is
   elsewhere; his seen place held still while the true enemy stands 60 units aside: no number of his rows moves."""
import argparse
import copy
import os
import pickle
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

NAME = "PREDICTS_ENEMY_RIGHT"
BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1.1), (0.0, 1.1))
KINDS = (("rocket, direct", 0), ("plasma ball, direct", 1), ("rocket, the floor point", 2), ("rocket, the landing point", 3), ("grenade", 4))
FAR = 1000.0                                                 # units: the enemy's distance asked for at most


class With:
    """the seats' value as given while inside (the table alone: the game does not step)"""

    def __init__(self, env, v):
        self.env, self.v = env, v

    def __enter__(self):
        import numpy as np
        self.was = self.env.seat_settings[NAME]
        self.env.seat_settings[NAME] = np.broadcast_to(np.asarray(self.v, bool), (self.env.n,)).copy()

    def __exit__(self, *a):
        self.env.seat_settings[NAME] = self.was


def same(a, b):
    """the number of numbers that differ between two answers (dicts of one row a seat)"""
    import numpy as np
    return int(sum((np.asarray(a[k]) != np.asarray(b[k])).sum() for k in a))


def mixed(mix, on, off):
    import numpy as np
    return {k: np.where(mix.reshape((-1,) + (1,) * (np.ndim(on[k]) - 1)), on[k], off[k]) for k in on}


def direction(yaw_deg, pitch_deg):
    import numpy as np
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])


def child(mp, frames, out_path, given):
    root = C.setup()
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    start = given or os.path.join(root, "data", "runs", "start_ex303_from_30d")
    G = CheckGame(mp, 8, 5, os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt"))
    env, E = G.env, G.E
    import enemy_ahead as EA                                 # (after the game's settings are loaded)
    import weapon_rows as WR
    from inputs_weapon_choice import ready_seconds
    from tests.ex303.own_shots import OwnShots
    n, DT = env.n, E.DT
    rng = np.random.default_rng(1)
    ix, ax = WR.IX, WR.ADD_IX
    aim = ix["aim error left-right, coarse"]
    cols = [aim, aim + 1, aim + 2, aim + 3, ix["flight time to him now"], ix["the floor under the meeting point"]]
    R = dict(own=np.asarray(env.seat(NAME)).tolist(), alone_n=0, alone_bad=0, row_n=0, row_bad=0, hand_n=0, hand_bad=0, one_n=0, one_worst=0.0,
             rail_n=0, rail_worst=0.0, floor_n=0, floor_bad=0)
    S, duck, hp, shots, tags, places, secs = [], [], [], [], [], [], [0.0, 0]
    import time
    for t in range(frames):
        G.step()
        S.append(np.array(env.state[:n, :7]))
        duck.append(np.array(env.duck[:n]))
        hp.append(np.array(env.hp[:n]))
        F = env._rk_F
        n_ = np.arange(n)
        sees = np.asarray(F.visible, bool)[:n] & (env.hp[:n] > 0)
        mine = np.asarray(env.seat(NAME), bool)[:n]
        # ---- 4. what the rows hold, at each seat's own value (every frame)
        s = np.nonzero(sees)[0]
        if len(s) and t > 8:
            for w in (E.RL, E.PG):
                L = env._lead(F, np.full(n, w), s)
                got = env._lead_cols(L)
                has = (env.has[s, w] | np.asarray(env.seat("SIDE_TABLES"), bool)[s]) & (env.wrows[s, w, ix["the aim point is known"]] > 0.5)
                row = env.wrows[s][:, w][:, cols].copy()
                got = np.array(got)
                got[mine[s], 5] = row[mine[s], 5]            # (his own rows' floor column is from the enemy's feet: tests/ex303/test_enemy_senses.py 5)
                R["row_n"] += int(has.sum())
                R["row_bad"] += int((row[has] != got[has].astype(row.dtype)).sum()) + int(
                    (env.waim[s, w, 0][has] != L["yaw_off_deg"][has].astype(np.float32)).sum()
                    + (env.waim[s, w, 1][has] != L["pitch_off_deg"][has].astype(np.float32)).sum())
                h = env.weapon[s] == w
                R["hand_n"] += int(h.sum())
                R["hand_bad"] += int((np.asarray(G.groups["lead"])[s][h] != env._lead_cols(L)[h].astype(G.groups["lead"].dtype)).sum())
            for i in s[mine[s]]:
                A, K = env.wrows_add[i, E.RL], env.wrows_known[i, E.RL, WR.WIDTH:]
                r8, r9 = A[ax["rocket: seconds until he lands"]], A[ax["rocket: the air shot's margin"]]
                if K[ax["rocket: the air shot's margin"]] > 0.5 and r8 < 1.0 and abs(r9) < 1.0:
                    R["one_n"] += 1                          # (R8 less the older column's flight is R9: one meeting point)
                    R["one_worst"] = max(R["one_worst"], abs(float(r8 - env.wrows[i, E.RL, ix["flight time to him now"]] * 1.5 - r9)))
                if env.wrows_known[i, E.RG, WR.WIDTH + ax["rail ready: aim error left-right, coarse"]] > 0.5:
                    path, age, err = env.enemy_path(F, int(i))
                    mid = np.array([0, 0, float(EA.box_middle(env._enemy_as_seen["duck"][i]))])
                    ready = ready_seconds(env.weapon, np.asarray(env.cool[:n], np.float64), env.fire_cd, np.ones((n, E.NW), bool), np.ones((n, E.NW)), (E.RG,),
                                          float(E.SWITCH))[i, 0]
                    leaves = env._shot_eye(F, np.array([i]))     # (from where his eye is when the shot leaves)
                    now = env.turn_to(F, [i], (path.at(age) + err + mid)[None], leaves)
                    then = env.turn_to(F, [i], (path.at(age + ready) + err + mid)[None], leaves)
                    R["rail_n"] += 1
                    R["rail_worst"] = max(R["rail_worst"], abs(float(now[0][0] - env.waim[i, E.RG, 0])), abs(float(now[1][0] - env.waim[i, E.RG, 1])),
                                          abs(float(np.clip(then[0][0] / 30, -1, 1) - env.wrows_add[i, E.RG, ax["rail ready: aim error left-right, coarse"]])) * 30,
                                          abs(float(np.clip(then[1][0] / 15, -1, 1) - env.wrows_add[i, E.RG, ax["rail ready: aim error up-down, coarse"]])) * 15)
        if t % 4 or not len(s) or t < 8:
            continue
        # ---- 5. the points, off and on, without the sight error
        F0 = copy.copy(F)
        F0.known_for_aim = F.known
        was_err, env._aim_vs_world_deg = env._aim_vs_world_deg, np.zeros_like(env._aim_vs_world_deg)
        s = s[np.linalg.norm(np.asarray(F.known, np.float64)[s] - np.asarray(F.eye, np.float64)[s], axis=1) <= FAR]
        if not len(s):
            env._aim_vs_world_deg = was_err
            continue
        foe, air = np.asarray(F.enemy)[s], np.asarray(env._enemy_as_seen["air"], bool)[:n][s]
        eyes, known = np.asarray(F.eye, np.float32)[s], np.asarray(F.known, np.float32)[s]
        view = np.degrees(np.asarray(F.yaw, np.float64)[:n]), np.degrees(np.asarray(F.pitch, np.float64)[:n])
        keep_gl = env._wr.get("grenade")

        def ask(seats_):
            j_ = np.searchsorted(s, seats_)
            out = [env._lead(F0, np.full(n, w), seats_) for w in (E.RL, E.PG)]
            out.append(env.rocket_floor_seen(F0, seats_, eyes[j_], known[j_]))
            gl = env._grenade_aim(F0)
            return out + [{k: np.asarray(v)[seats_] for k, v in gl.items()}]
        with With(env, False):
            off = ask(s)
        with With(env, True):
            F0 = copy.copy(F0)
            t0 = time.perf_counter()
            on = ask(s)
            secs[0] += time.perf_counter() - t0
            secs[1] += len(s)
        mix = rng.random(n) < 0.5                            # 3.
        with With(env, mix):
            F0 = copy.copy(F0)
            M, j = ask(s), int(rng.integers(len(s)))
            F0 = copy.copy(F0)
            O = ask(s[j:j + 1])
        for a, b, m, o in zip(on, off, M, O):
            R["alone_bad"] += same(m, mixed(mix[s], a, b)) + same(o, {k: np.asarray(v)[j:j + 1] for k, v in m.items()})
        R["alone_n"] += len(s)
        lands, _, land_s = env.enemy_lands(F0, s)
        env._wr_keep("grenade", keep_gl)
        env._aim_vs_world_deg = was_err
        for j in range(len(s)):
            i, f = int(s[j]), int(foe[j])
            eye = eyes[j].astype(np.float64)
            for v, A in ((0, off), (1, on)):
                for q, (w, at) in enumerate(((E.RL, A[0]["meet"][j]), (E.PG, A[1]["meet"][j]), (E.RL, A[2]["floor_point"][j]))):
                    d = np.asarray(at, np.float64) - eye
                    shots.append((t, i, f, w, d / np.linalg.norm(d)))
                    tags.append((v, q, bool(air[j]), float(on[q]["flight_s"][j])))       # (both told apart by the flight's true length)
                if A[3]["discriminant"][j] >= 0:
                    shots.append((t, i, f, E.GL, direction(view[0][i] + A[3]["yaw_off_deg"][j], view[1][i] + A[3]["pitch_off_deg"][j])))
                    tags.append((v, 4, bool(air[j]), float(on[3]["flight_s"][j])))
            if air[j]:                                       # (the landing point has one value: the rocket's own columns, read by no one before ex_3.0_3)
                d = lands[j] + np.array([0, 0, -24.0 + E.PF_LIFT]) - eye
                fl = float(EA.arrives(E.RL, np.linalg.norm(d)))
                if abs(float(land_s[j]) - fl) <= 0.05:       # (fired when the row's margin says now)
                    shots.append((t, i, f, E.RL, d / np.linalg.norm(d)))
                    tags.append((1, 3, True, fl))
        # ---- 6. the places
        T = env._wr["tables"]
        ready = ready_seconds(env.weapon, np.asarray(env.cool[:n], np.float64), env.fire_cd, np.ones((n, E.NW), bool), np.ones((n, E.NW)), (E.RG,),
                              float(E.SWITCH))[:, 0]
        delay = np.asarray(env.sight_delay_frames, np.float64)[:n]
        now_off = np.asarray(env._seen_now(F0, np.float64(1.0), delay), np.float64)
        ready_off = np.asarray(env._seen_now(F0, np.float64(1.0), delay + ready / DT), np.float64)
        carry = 0.5 + delay * DT
        half_off = np.linalg.norm(np.asarray(T["place"], np.float64) + carry[:, None] * np.asarray(F.enemy_vel, np.float64)[:n]
                                  - (np.asarray(F.eye, np.float64)[:n] + 0.5 * np.asarray(F.vel, np.float64)[:n]), axis=1)
        for j, i in enumerate(int(x) for x in s):
            if not mine[i]:
                continue
            cross = {}
            for v, p0 in ((0, now_off), (1, None)):
                if v:
                    way = env.enemy_ahead(F0, np.full(len(WR.CROSS_T), i), WR.CROSS_T)
                else:
                    way = WR.straight_on(p0[[i]], np.asarray(F.enemy_vel, np.float64)[[i]], air[[j]])[0]
                cross[v] = [float(x[0]) for x in WR.crossing(way[None] + np.array([0, 0, 4.0]), np.asarray(F.eye, np.float64)[[i]], np.asarray(F.yaw, np.float64)[[i]],
                                                             np.asarray(F.pitch, np.float64)[[i]], np.array([28.0]))]
            places.append(dict(t=t, i=i, f=int(foe[j]), air=bool(air[j]), now=(now_off[i], env.enemy_ahead(F0, [i], 0.0)[0]), ready_s=float(ready[i]),
                               ready=(ready_off[i], env.enemy_ahead(F0, [i], float(ready[i]))[0]), half=(float(half_off[i]), float(T["dist_half"][i])), cross=cross,
                               eye=np.asarray(F.eye, np.float64)[i].copy(), yaw=float(F.yaw[i]), pitch=float(F.pitch[i])))
    S, duck, hp = np.stack(S), np.stack(duck), np.stack(hp)
    gun = OwnShots(E, mp)
    fired = gun.fly(S, duck, hp, shots, seconds=2.6)
    rows = []
    for (v, q, a_, fl), x, r in sorted(zip(tags, shots, fired), key=lambda z: (z[0][0], z[0][1], z[1][0], z[1][1])):
        if r["dead"] or r["end"] is None:
            continue
        rows.append((v, q, a_, fl, r["direct"], r["dealt"], *passed(E, S, duck, x, r), x[0], x[1]))
    both = {}                                                # (a moment counts where both its shots flew: the same moments off and on)
    for x in rows:
        both.setdefault((x[1], x[8], x[9]), set()).add(x[0])
    R["shots"] = np.array([x for x in rows if x[1] == 3 or len(both[x[1], x[8], x[9]]) == 2], np.float64)
    # ---- 6. against the truth
    P = []
    for p in places:
        t, f, i = p["t"], p["f"], p["i"]
        k_ = int(round(p["ready_s"] / DT))
        if t + 41 >= len(S) or t + k_ >= len(S) or (hp[t:t + 41, [f, i]] <= 0).any() or np.abs(np.diff(S[t:t + 41][:, [f, i], :3], axis=0)).max() > 60:
            continue                                         # (a death or a teleporter in the second after: no place to hold him to)
        truth_half = np.linalg.norm(S[t + 20, f, :3].astype(np.float64) - (S[t + 20, i, :3].astype(np.float64) + [0, 0, E.VIEW_H_DUCK if duck[t + 20, i] else E.VIEW_H]))
        true_way = S[t:t + 41, f, :3].astype(np.float64)[None] + np.array([0, 0, 4.0])
        c = [float(x[0]) for x in WR.crossing(true_way, p["eye"][None], np.array([p["yaw"]]), np.array([p["pitch"]]), np.array([28.0]))]
        P.append([p["air"], k_] + [np.linalg.norm(p["now"][v] - S[t, f, :3]) for v in (0, 1)] + [np.linalg.norm(p["ready"][v] - S[t + k_, f, :3]) for v in (0, 1)]
                 + [abs(p["half"][v] - truth_half) for v in (0, 1)] + [p["cross"][v][0] for v in (0, 1)] + [c[0]])
    R["places"] = np.array(P, np.float64)
    R["ms_a_seat"] = secs[0] / max(secs[1], 1) * 1000.0
    R["flown"] = flown(E, EA, gun) if mp == "campgrounds" else None
    with open(out_path, "wb") as fh:
        pickle.dump(R, fh)


def passed(E, S, duck, shot, r):
    """(5) how near the shot came to the middle of the enemy's box, frame by frame as the game tests it (the shot's frame of flight against where the enemy
    ends that frame) -> (units, degrees from the shooter's eye)"""
    import numpy as np
    t, i, f, _w, _d = shot
    eye = S[t, i, :3].astype(np.float64) + [0, 0, E.VIEW_H_DUCK if duck[t, i] else E.VIEW_H]
    at, best = eye, (1e9, 1.0)
    for k, p in enumerate(r["path"], 1):
        mid = S[t + k, f, :3].astype(np.float64) + [0, 0, -4.0 if duck[t + k, f] else 4.0]
        if k == 1 and r["end"] == 1:                         # (burst in its first stretch: the point it got to is not kept)
            p = eye + np.asarray(shot[4]) * 56.0
        u = p - at
        x = at + u * np.clip(((mid - at) @ u) / max(float(u @ u), 1e-9), 0.0, 1.0)
        best = min(best, (float(np.linalg.norm(x - mid)), float(np.linalg.norm(mid - eye))))
        at = p
    return best[0], np.degrees(2 * np.arcsin(min(1.0, best[0] / best[1] / 2)))


def flown(E, EA, gun):
    """(1) each weapon's shot over open ground: the largest difference between the units it has flown at the end of each frame and what arrives says, and for
    the grenade between the second it passes the point asked for and what grenade_turn says, and how far from it it passes"""
    import numpy as np
    from tests.f30.test_side_tables import _line, null
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    out = {}
    for d in (400.0, 480.0):
        ln = _line(E, g, d)
        if ln is None:
            continue
        A, B = (np.asarray(x, np.float64) for x in ln)
        S = np.zeros((60, 2, 7), np.float32)
        S[:, 0, :3], S[:, 1, :3], S[:, :, 6] = A, B + [0, 0, 3000.0], 1.0          # (the enemy out of the way)
        eye = A + [0, 0, E.VIEW_H]
        to = B + [0, 0, 10.0] - eye
        flat = np.zeros((60, 2), bool)
        for w in (E.RL, E.PG):
            r = gun.fly(S, flat, np.full((60, 2), 100.0), [(0, 0, 1, w, to / np.linalg.norm(to))], seconds=1.0)[0]
            for k, p in enumerate(r["path"][:r["end"] - 1 if r["end"] else None], 1):
                out[w] = max(out.get(w, 0.0), abs(float(EA.arrives(w, np.linalg.norm(p - eye))) - k * E.DT) * float(E.P_SPEED[w]))
        up, fl, reach = EA.grenade_turn(to, 0.0)
        yaw = np.arctan2(to[1], to[0])
        r = gun.fly(S, flat, np.full((60, 2), 100.0), [(0, 0, 1, E.GL, direction(np.degrees(yaw), np.degrees(up)))], seconds=1.4)[0]
        p = np.array([eye] + r["path"])
        when = fl - EA.PRESTEP_S[E.GL]
        k = int(when / E.DT)
        at = p[k] + (when / E.DT - k) * (p[k + 1] - p[k])
        out["gl"] = max(out.get("gl", 0.0), float(np.linalg.norm(at - (eye + to))))
    return out


def scenes():
    """7"""
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    from tests.ex303.test_columns_ex303 import Scene, look
    from tests.f30.test_side_tables import _hidden, _line, null
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    A, B = [ln for ln in (_line(E, g, d) for d in (300.0, 400.0, 480.0)) if ln is not None][1]
    n_fix = WR.N_FIXED
    seen_cols = [j for nm, j in WR.IX.items() if j >= n_fix and nm.startswith(("aim error", "the aim point", "flight time", "the floor under", "crosshair on"))]
    seen_add = [j for nm, j in WR.ADD_IX.items() if nm.startswith(("rail ready", "rocket: ")) and nm != "rocket: how long it has been ready"]

    def run(where, still=None, vel=None):
        S = Scene(E, WR, error=(0, 0, 0), still=still)
        S.g.set_seat_values([0], {NAME: True})
        view = look(A, B + np.array([30.0, 0, -24.0], np.float32))
        for _ in range(16):
            S.step(A, where, vel=vel, view=view)
        o = S.g.observe()
        return S.g.wrows[0].copy(), S.g.wrows_add[0].copy(), np.concatenate([o["lead"][0], o["rocket aim"][0], o["grenade arc"][0], S.g.waim[0].ravel(), S.g.waim_floor[0]]), \
            np.asarray(S.g.erows[0]).copy(), bool(S.g.visible[0])
    hid = _hidden(E, Scene(E, WR).g, A)
    a, b = run(hid), run(hid + np.array([40.0, 25.0, 0], np.float32))
    zero = max(np.abs(a[0][[E.RL, E.PG, E.RG]][:, seen_cols]).max(), np.abs(a[1][:, seen_add]).max())
    C.check(not a[4] and not b[4] and zero == 0 and all(np.array_equal(x, y) for x, y in zip(a[:4], b[:4])), "7. the enemy hidden: the rows' columns of where he is seen 0, "
            "and every row, group and raw error the same with the hidden enemy 47 units away")
    d = (B - A) / np.linalg.norm(B - A)
    side = np.array([-d[1], d[0], 0.0], np.float32) * np.float32(60.0)
    for nm, up, vel in (("on the ground", 0.0, (0, 200.0, 0)), ("in the air", 60.0, (80.0, 0, 60.0))):
        p = B + np.array([0, 0, up], np.float32)
        a, b = run(p, still=p, vel=vel), run(p + side, still=p, vel=vel)
        moved = [nm_ for nm_, x, y in zip(("his rows", "the added columns", "the groups and raw errors", "the enemy's rows"), a[:4], b[:4]) if not np.array_equal(x, y)]
        C.check(a[4] and b[4] and np.abs(a[0][E.RL, seen_cols]).max() > 0 and not moved, "7. his seen place held still, the true enemy 60 units aside, {}: no number "
                "moves (moved: {})".format(nm, moved))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2500)
    ap.add_argument("--maps", default="bloodrun,toxicity,campgrounds,aerowalk,sinister,lostworld")
    ap.add_argument("--start", default="")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], a.frames, a.child[1], a.start)
    C.setup()
    import numpy as np
    work = tempfile.mkdtemp(prefix="predicts_enemy_")
    maps = [m.strip() for m in a.maps.split(",")]
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    ps = []
    for m in maps:
        with open(os.path.join(work, m + ".log"), "w") as fh:
            ps.append(subprocess.Popen([sys.executable, "-m", "tests.ex303.test_predicts_enemy", "--frames", str(a.frames), "--start", a.start, "--child", m,
                                        os.path.join(work, m + ".pkl")], cwd=ROOT, env=env_, stdout=fh, stderr=subprocess.STDOUT, creationflags=C.child_flags()))
    for p in ps:
        p.wait()
    C.check(all(p.returncode == 0 for p in ps), "the games of {} played (logs and numbers: {})".format(maps, work))
    Rs = [pickle.load(open(os.path.join(work, m + ".pkl"), "rb")) for m in maps if os.path.exists(os.path.join(work, m + ".pkl"))]
    tot = lambda k: sum(r[k] for r in Rs)   # noqa: E731
    fl = next(r["flown"] for r in Rs if r["flown"])
    C.check(len(fl) == 3 and max(fl.values()) <= 1.5, "1. what the game's own shots have flown at each frame's end, against the sum here: {} units apart at most "
            "(rocket, plasma ball, the grenade from the point asked for)".format([round(x, 2) for x in fl.values()]))
    C.check(all(r["own"][0::2] == [True] * 8 and r["own"][1::2] == [False] * 8 for r in Rs), "2. the even seats play with {} on (ex_3.0_3's start's block), the odd "
            "with it off (3.0d's end's)".format(NAME))
    C.check(tot("alone_n") >= 3000 and tot("alone_bad") == 0, "3. mixed seats: each of {} gets its own value's rocket, plasma, floor and grenade points, asked together or "
            "alone (differing {})".format(tot("alone_n"), tot("alone_bad")))
    C.check(tot("row_n") >= 5000 and tot("row_bad") == 0 and tot("hand_n") > 100 and tot("hand_bad") == 0, "4. the weapon rows and the raw errors hold the seat's own point "
            "({} rows, differing {}); the group \"lead\" ({} with the weapon in hand, differing {})".format(tot("row_n"), tot("row_bad"), tot("hand_n"), tot("hand_bad")))
    C.check(tot("one_n") >= 300 and max(r["one_worst"] for r in Rs) <= 1e-5, "4. the rocket's older flight column and R8, R9 read one meeting point: {} rows, {:.7f} s apart at "
            "most".format(tot("one_n"), max(r["one_worst"] for r in Rs)))
    C.check(tot("rail_n") >= 3000 and max(r["rail_worst"] for r in Rs) <= 1e-3, "4. the rail's row reads the path now and when it can fire: {} rows, {:.5f} degrees apart at "
            "most".format(tot("rail_n"), max(r["rail_worst"] for r in Rs)))
    print("   the five points cost {:.2f} ms a seat that sees him".format(np.mean([r["ms_a_seat"] for r in Rs])))
    Q = np.concatenate([r["shots"] for r in Rs])
    worse = []
    for nm, q in KINDS:
        print("\n5. {}:".format(nm))
        for air in (0, 1):
            for lo, hi in BINS:
                line, keep = "   {}, flight {:.1f} to {:.1f} s".format("in the air " if air else "on the ground", lo, hi), {}
                for v in (0, 1):
                    k = (Q[:, 0] == v) & (Q[:, 1] == q) & (Q[:, 2] == air) & (Q[:, 3] >= lo) & (Q[:, 3] < hi)
                    if k.sum() < 60:
                        continue
                    x = Q[k]
                    keep[v] = (x[:, 4].mean(), x[:, 5].mean(), np.median(x[:, 6]), x[:, 5].std() / np.sqrt(len(x)), x[:, 4].std() / np.sqrt(len(x)), len(x))
                    line += "; {}: {:5d} shots, direct {:4.1f}%, damage a shot {:4.1f}, passed him by {:5.1f} units, {:4.1f} degrees (middle)".format(
                        ("off", "on")[v], len(x), 100 * x[:, 4].mean(), x[:, 5].mean(), np.median(x[:, 6]), np.median(x[:, 7]))
                if keep:
                    print(line)
                if len(keep) == 2 and keep[1][1] < keep[0][1]:
                    worse.append("{}, {}, {} to {} s: damage a shot {:.1f} off, {:.1f} on (one standard error {:.1f})".format(
                        nm, "in the air" if air else "on the ground", lo, hi, keep[0][1], keep[1][1], float(np.hypot(keep[0][3], keep[1][3]))))
                if (lo, hi) == BINS[-1] and len(keep) == 2:
                    k = [Q[(Q[:, 0] == v) & (Q[:, 1] == q) & (Q[:, 2] == air) & (Q[:, 3] < hi), 5] for v in (0, 1)]
                    gain, se = float((k[1] - k[0]).mean()), float((k[1] - k[0]).std() / np.sqrt(len(k[0])))    # (moment by moment)
                    C.check(gain > 2.0 * se and keep[1][2] < keep[0][2], "5. {}, {}: damage a shot {:.1f} off, {:.1f} on (one standard error {:.1f}); direct {:.1%} off, {:.1%} on".format(
                        nm, "in the air" if air else "on the ground", keep[0][1], keep[1][1], se, keep[0][0], keep[1][0]))
    print("\n5. where on is worse than off: {}".format(worse or "nowhere"))
    P = np.concatenate([r["places"] for r in Rs])
    print()
    for nm, j, sel in (("now (the instant weapons' aim point)", 2, P[:, 1] >= 0), ("when the rail can fire, a reload or a switch away", 4, P[:, 1] >= 4),
                       ("the distance in half a second", 6, P[:, 1] >= 0)):
        for air in (0, 1):
            x = P[sel & (P[:, 0] == air)]
            a0, a1 = x[:, j], x[:, j + 1]
            C.check(len(x) >= 100 and a1.mean() <= a0.mean(), "6. {}, {}: {} moments, off by {:.1f} units in the middle, {:.1f} on average, off; {:.1f} and {:.1f} on".format(
                nm, "in the air" if air else "on the ground", len(x), np.median(a0), a0.mean(), np.median(a1), a1.mean()))
    for air in (0, 1):
        x = P[P[:, 0] == air]
        C.check(len(x) >= 100, "6. the crossing, {}: the second he first crosses the crosshair (1: not within a second) wrong by {:.3f} s on average off, {:.3f} on; it says "
                "rightly whether he does in {:.1%} off, {:.1%} on".format("in the air" if air else "on the ground", np.abs(x[:, 8] - x[:, 10]).mean(),
                                                                       np.abs(x[:, 9] - x[:, 10]).mean(), ((x[:, 8] < 1) == (x[:, 10] < 1)).mean(), ((x[:, 9] < 1) == (x[:, 10] < 1)).mean()))
    scenes()
    C.finish()


if __name__ == "__main__":
    main()
