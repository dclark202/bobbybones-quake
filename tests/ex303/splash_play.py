"""(ex_3.0_3, WORKLOG.csv W-244) The splash spot over recorded play, one map: what tests/ex303/test_splash_spot.py judges. ex_3.0_3's start against 3.0d's end (8 matches,
tests/g30/drive.py), each of his seats given a loaded rocket launcher (not put in his hand). Every fourth frame, for each seat that has places of the enemy (seen within 1,000 units, or hidden
and believed): the spot's worth against the best of a brute search (425 or 513 lines) valued by the same function; rockets fired by the game's own code (own_shots.py) at the spot and, the
enemy seen, at the floor point and at the meeting point, or hidden, at the floor under the believed place. Every frame: how far the spot's direction and the spot itself
moved since the frame before, and the likeliest place's."""
import os
import pickle
import time

import numpy as np

KINDS = ("seen, on the ground", "seen, in the air", "hidden")
AIMS = ("the splash spot", "the floor point", "the meeting point", "the brute search's spot")


def brute(env, i, row, hidden):
    """(the best worth of a fine grid of lines around the likeliest place, its direction): spot_worth's own value of each"""
    S_ = env.sp_frame[1]
    eye = env.sp["eye"][row]
    to = S_["middle"][i] - eye
    y0, p0 = np.arctan2(to[1], to[0]), np.arctan2(-to[2], np.hypot(to[0], to[1]))
    hy, hp, st = (40, 28, 3) if hidden else (24, 16, 2)
    Y, P = np.meshgrid(y0 + np.radians(np.arange(-hy, hy + .1, st)), np.clip(p0 + np.radians(np.arange(-hp, hp + .1, st)), -1.5, 1.5))
    import splash_spot as SS
    way = np.concatenate([SS.way_of(Y.ravel(), P.ravel()), (to / np.linalg.norm(to))[None]])
    V = env.spot_worth(np.full(len(way), row), way)
    w = np.where(V["kills"], -np.inf, V["worth"])
    return float(w.max()), way[int(w.argmax())]


def play(mp, frames, out_path, start, every=4, seed=5):
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    G = CheckGame(mp, 8, seed, os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt"))
    env, E = G.env, G.E
    from tests.ex303.own_shots import OwnShots
    n, RL = env.n, E.RL
    his = np.arange(0, n, 2)
    cost, spots = [0.0, 0.0, 0, 0], env.splash_spots
    obs = env.observe

    def timed(F):
        if env.__dict__.get("sp_frame") is not None and env.sp_frame[0] is F:
            return spots(F)
        a = time.perf_counter()
        r = spots(F)
        cost[0] += time.perf_counter() - a
        cost[2] += int(r["places"].sum())
        cost[3] += 1
        return r

    def observed(*a, **k):
        b = time.perf_counter()
        r = obs(*a, **k)
        cost[1] += time.perf_counter() - b
        return r
    env.splash_spots, env.observe = timed, observed
    S, duck, hp, shots, rows, steps, last = [], [], [], [], [], [], {}
    for t in range(frames):
        env.has[his, RL], env.ammo[his, RL] = True, 20.0
        G.step()
        S.append(np.array(env.state[:n, :7]))
        duck.append(np.array(env.duck[:n]))
        hp.append(np.array(env.hp[:n]))
        if t < 8:
            continue
        F = env._rk_F
        R = env.sp_frame[1]
        now = {}
        for i in np.nonzero(R["places"])[0]:
            if i % 2 or not R["has"][i]:
                continue
            row = int(R["row"][i])
            to, mid = R["point"][i] - env.sp["eye"][row], R["middle"][i] - env.sp["eye"][row]
            now[int(i)] = (to / np.linalg.norm(to), mid / np.linalg.norm(mid), R["point"][i].copy(), bool(R["hidden"][i]), float(R["worth"][i]))
            if int(i) in last:
                a, b = last[int(i)], now[int(i)]
                if a[3] == b[3]:
                    ang = [float(np.degrees(np.arccos(np.clip(a[q] @ b[q], -1, 1)))) for q in (0, 1)]
                    steps.append((int(b[3]), ang[0], ang[1], float(np.linalg.norm(a[2] - b[2])), b[4]))
        last = now
        if t % every:
            continue
        for i in np.nonzero(R["places"])[0]:
            i = int(i)
            if i % 2:
                continue
            row, f, hid = int(R["row"][i]), int(F.enemy[i]), bool(R["hidden"][i])
            eye = env.sp["eye"][row]
            true = float(np.linalg.norm(S[-1][f, :3] - eye))
            if not hid and np.linalg.norm(np.asarray(F.known[i]) - eye) > 1000.0:
                continue
            best, best_way = brute(env, i, row, hid)
            kind = 2 if hid else int(bool(env._enemy_as_seen["air"][i]))
            tag = dict(kind=kind, worth=float(R["worth"][i]) if R["has"][i] else 0.0, brute=max(best, 0.0), true=true, age=float(env.v02_bt_now[i]), map=mp,
                       off=float(np.linalg.norm(env.sp["Q"][row, 0, 0] - S[-1][f, :3])), flight=float(R["flight_s"][i]), has=bool(R["has"][i]), shots=[])
            unit = lambda p: (p - eye) / np.linalg.norm(p - eye)   # noqa: E731
            aims = []
            if R["has"][i]:
                aims.append((0, unit(R["point"][i])))
            if hid:
                src, ok = env._bel_src("splash24", np.array([i]))
                bel = np.asarray(env.v02_bel if src is None else src, np.float32)[[i]]
                P = env.rocket_floor_believed(F, np.array([i]), eye[None].astype(np.float32), bel)
                if P["clear"][0] > 0.5:
                    aims.append((1, unit(np.asarray(P["floor_point"][0], np.float64))))
            else:
                Fl, M = env.shot_meets(F, [i], RL, floor=True), env.shot_meets(F, [i], RL)
                aims += [(1, unit(Fl["point"][0] + Fl["error"][0])), (2, unit(M["point"][0] + M["error"][0]))]
            if hp[-1][f] <= 0:
                continue
            if best > 0:
                aims.append((3, best_way))
            V = env.spot_worth(np.full(len(aims), row), np.stack([w for _, w in aims])) if aims else None
            tag["told"] = {} if V is None else {a: float(x) for (a, _), x in zip(aims, V["worth"])}
            for a, way in aims:
                tag["shots"].append((a, len(shots)))
                shots.append((t, i, f, RL, way))
            rows.append(tag)
    fired = OwnShots(E, mp).fly(np.stack(S), np.stack(duck), np.stack(hp), shots, seconds=1.6)
    for r in rows:
        r["shots"] = {a: (None if fired[q]["dead"] or (fired[q]["end"] is None and len(fired[q]["path"]) < 60) else (fired[q]["dealt"], fired[q]["direct"], fired[q]["own"]))
                      for a, q in r["shots"]}
    pickle.dump(dict(rows=rows, steps=np.array(steps), cost=cost, frames=frames), open(out_path, "wb"))
