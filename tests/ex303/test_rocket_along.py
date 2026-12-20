"""(ex_3.0_3, DEVIATIONS.md 36, WORKLOG.csv W-244; CLAUDE.md rules 8 and 12) What the rockets' inputs say a rocket does, against the game's own rocket.
Feeds the decision: may ex_3.0_3 start with these columns (R1, R2, R12, R16, the floor point and its clear line, the facts after the turn)?

    python -m tests.ex303.test_rocket_along [--frames 2500] [--maps bloodrun,toxicity,campgrounds,aerowalk,hektik,sinister,lostworld,cure] [--start folder]

Real games (a process a map, 8 matches, tests/g30/drive.py): ex_3.0_3's start against 3.0d's end. Every fourth frame, for each of his seats that sees the enemy within 1,000
units, rockets are fired by the game's own code (tests/ex303/own_shots.py), without his sight error, at the meeting point, at the floor point, along his view and
up to 6 degrees beside the meeting point.

1. Against the predicted path (the enemy put on the path the inputs use, game/enemy_ahead.py): R2 x 100 is the damage dealt, R1 0 where the rocket hits him directly.
2. Against the recorded enemy: on how many shots R2 x 100 is within 10 points of the damage dealt; of the direct hits, how many R2 reads 0 on; the same by the
   rule before W-244 (the burst where the line meets the wall, whoever stands before it): the check fails on that rule.
3. The floor point of an enemy who stands over a ledge's edge (the floor under the middle of his box lies more than a step lower than the one that holds him): the damage of a
   rocket at the floor that holds his box, against one at the floor under his middle (the rule before).
4. With his sight error in: where "floor point: clear" and "a clear line to the landing point" read 1, a rocket fired at the point his aim is told bursts within 30
   units of it, and where they read 0 it does not; "a clear line to the meeting point" the same for reaching the point. The rule before (24 units of slack short of
   the point, nothing beyond it) is counted beside."""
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

FAR = 1000.0
AIMS = ("the meeting point", "the floor point", "his view", "beside the meeting point")


def start_folder(root, given):
    return given or os.path.join(root, "data", "runs", "start_ex303_from_30d")


def on_path(S, E, env, F0, shot, n_frames):
    """a recording of the two players in which the enemy runs the path the inputs use: the shooter where he was, the enemy on path.on_frames"""
    import numpy as np
    t, i, f = shot[:3]
    path, age, _ = env.enemy_path(F0, i)
    way = path.on_frames(age, n_frames)
    out = np.zeros((n_frames + 1, 2, 7), np.float32)
    out[:, 0] = S[t, i, :7]
    out[:, 1, :3] = way
    return out


def child(mp, frames, out_path, start):
    root = C.setup()
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    st = start_folder(root, start)
    G = CheckGame(mp, 8, 5, os.path.join(st, "policy.pt"), os.path.join(st, "control_30d_end.pt"))
    env, E = G.env, G.E
    import rocket_flight as RF
    import weapon_rows as WR
    from enemy_ahead import arrives
    from tests.ex303.own_shots import OwnShots
    n, ax = env.n, WR.ADD_IX
    rng = np.random.default_rng(3)
    S, duck, hp, shots, tags, pred = [], [], [], [], [], []
    clear = []                                               # (4: which flag, what it read, by the rule before, the point, the burst's distance)
    for t in range(frames):
        G.step()
        S.append(np.array(env.state[:n, :7]))
        duck.append(np.array(env.duck[:n]))
        hp.append(np.array(env.hp[:n]))
        F = env._rk_F
        if t % 4 or t < 8:
            continue
        s = np.nonzero(np.asarray(F.visible, bool)[:n] & (env.hp[:n] > 0))[0]
        s = s[s % 2 == 0]
        s = s[np.linalg.norm(np.asarray(F.known, np.float64)[s] - np.asarray(F.eye, np.float64)[s], axis=1) <= FAR]
        if not len(s):
            continue
        eye = np.asarray(F.eye, np.float64)[s]
        # ---- 4. his own flags, his sight error in
        M = env.shot_meets(F, s, E.RL)
        Fl = env.shot_meets(F, s, E.RL, floor=True)
        A, K = env.wrows_add[s][:, E.RL], env.wrows_known[s][:, E.RL, WR.WIDTH:]

        def burst_at(q, point):
            to = point - eye[q]
            d = float(np.linalg.norm(to))
            far = float(env._backstop_frac(s[[q]], eye[[q]].astype(np.float32), (to / d)[None].astype(np.float32))[0]) * E.RAIM_FAR
            return far - d
        lands, errs, _ = env.enemy_lands(F, s)
        for q, i in enumerate(s):
            p = M["point"][q] + M["error"][q]
            clear.append((0, bool(A[q, ax["rocket: a clear line to the meeting point"]]), bool(env._v02_clear(eye[[q]].astype(np.float32), M["point"][[q]].astype(np.float32))[0]), burst_at(q, p)))
            if env.weapon[i] == E.RL:
                p = Fl["point"][q] + Fl["error"][q]
                clear.append((1, bool(G.groups["rocket aim"][i, 13] > 0.5), bool(env._v02_clear(eye[[q]].astype(np.float32), Fl["point"][[q]].astype(np.float32))[0]), burst_at(q, p)))
            if K[q, ax["rocket: a clear line to the landing point"]] > 0.5:
                p = lands[q] + np.array([0, 0, -24.0 + E.PF_LIFT])
                clear.append((2, bool(A[q, ax["rocket: a clear line to the landing point"]]), bool(env._v02_clear(eye[[q]].astype(np.float32), p[None].astype(np.float32))[0]), burst_at(q, p + errs[q])))
        # ---- 1. to 3. without the sight error
        F0 = copy.copy(F)
        F0.known_for_aim = F.known
        M, Fl = env.shot_meets(F0, s, E.RL), env.shot_meets(F0, s, E.RL, floor=True)
        mid_z, mid_ok = env.floor_under(s, Fl["place"])
        crouch = np.asarray(env._enemy_as_seen["duck"], bool)[:n]
        for q, i in enumerate(s):
            i, f = int(i), int(F.enemy[s[q]])
            unit = lambda p: (p - eye[q]) / np.linalg.norm(p - eye[q])   # noqa: E731
            side = unit(M["point"][q]) + np.concatenate([rng.uniform(-1, 1, 3)]) * np.tan(np.radians(6.0))
            aims = [unit(M["point"][q]), unit(Fl["point"][q]), np.asarray(F.view_dir, np.float64)[i], side / np.linalg.norm(side)]
            ledge = bool(Fl["floor_found"][q] and (not mid_ok[q] or Fl["floor_z"][q] - mid_z[q] > 18.0) and abs(Fl["place"][q, 2] - 24.0 - Fl["floor_z"][q]) < 2.0)
            if ledge:                                        # (the rule before: the floor under his middle)
                aims.append(unit(np.array([Fl["place"][q, 0], Fl["place"][q, 1], mid_z[q] + E.PF_LIFT])))
            way = np.array(aims, np.float32)
            k = len(way)
            wall = np.asarray(env._backstop_frac(np.full(k, i), np.repeat(eye[[q]].astype(np.float32), k, 0), way), np.float64) * E.RAIM_FAR
            J = env.rocket_meets_him(F0, np.full(k, i), way, wall)
            old_at = env.enemy_ahead(F0, np.full(k, i), arrives(E.RL, wall)).astype(np.float32)
            _, p_, r_ = RF.splash_on(env.w, env.sight, (eye[q] + way * wall[:, None]).astype(np.float32), old_at, np.full(k, crouch[i]))
            path, age, _ = env.enemy_path(F0, i)
            for a in range(k):
                shots.append((t, i, f, E.RL, way[a].astype(np.float64)))
                tags.append((a, ledge, bool(env._enemy_as_seen["air"][i]), float(wall[a]), float(J["points"][a]), bool(J["direct"][a]), float(p_[a] * r_[a]), float(M["flight_s"][q])))
                if len(pred) < 3000 and rng.random() < 0.25:
                    pred.append((len(shots) - 1, path.on_frames(age, 110).copy(), np.asarray(F.pos[i]).copy(), bool(env.duck[i]), bool(crouch[i])))
    S, duck, hp = np.stack(S), np.stack(duck), np.stack(hp)
    gun = OwnShots(E, mp)
    fired = gun.fly(S, duck, hp, shots, seconds=2.6)
    rows = [tag + (r["dealt"], r["direct"]) for tag, r in zip(tags, fired) if not r["dead"] and r["end"] is not None]
    # ---- 1. the enemy on the path: each shot's own short recording, one after another
    L = 112
    P = np.zeros((L * len(pred), 2, 7), np.float32)
    Pd, Ph, ps = np.zeros((L * len(pred), 2), bool), np.full((L * len(pred), 2), 100.0), []
    for j, (q, way, pos, d0, d1) in enumerate(pred):
        P[L * j:L * (j + 1), 0, :3], P[L * j:L * (j + 1), 1, :3] = pos, np.concatenate([way, way[-1:]])
        Pd[L * j:L * (j + 1), 0], Pd[L * j:L * (j + 1), 1] = d0, d1
        ps.append((L * j, 0, 1, E.RL, shots[q][4]))
    onp = [tags[pred[j][0]] + (r["dealt"], r["direct"]) for j, r in enumerate(gun.fly(P, Pd, Ph, ps, seconds=2.6)) if r["end"] is not None]
    with open(out_path, "wb") as fh:
        pickle.dump(dict(rows=np.array(rows, np.float64), onp=np.array(onp, np.float64), clear=np.array(clear, np.float64)), fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2500)
    ap.add_argument("--maps", default="bloodrun,toxicity,campgrounds,aerowalk,hektik,sinister,lostworld,cure")
    ap.add_argument("--start", default="")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], a.frames, a.child[1], a.start)
    C.setup()
    import numpy as np
    work = tempfile.mkdtemp(prefix="rocket_along_")
    maps = [m.strip() for m in a.maps.split(",")]
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    ps = []
    for m in maps:
        with open(os.path.join(work, m + ".log"), "w") as fh:
            ps.append(subprocess.Popen([sys.executable, "-m", "tests.ex303.test_rocket_along", "--frames", str(a.frames), "--start", a.start, "--child", m,
                                        os.path.join(work, m + ".pkl")], cwd=ROOT, env=env_, stdout=fh, stderr=subprocess.STDOUT, creationflags=C.child_flags()))
    for p in ps:
        p.wait()
    C.check(all(p.returncode == 0 for p in ps), "the games of {} played (logs and numbers: {})".format(maps, work))
    Rs = [pickle.load(open(os.path.join(work, m + ".pkl"), "rb")) for m in maps if os.path.exists(os.path.join(work, m + ".pkl"))]
    # columns: 0 aim, 1 ledge, 2 air, 3 wall, 4 R2 x 100, 5 direct as told, 6 the rule before, 7 flight, 8 dealt, 9 direct
    X = np.concatenate([r["onp"] for r in Rs])
    off = np.abs(X[:, 4] - X[:, 8])
    C.check(len(X) >= 2000 and (off <= 3.0).mean() >= 0.98 and (X[:, 5] == X[:, 9]).mean() >= 0.98, "1. the enemy on the predicted path, {} shots: R2 x 100 within 3 points of the damage "
            "dealt on {:.1%}, the direct hit told rightly on {:.1%} (worst {:.0f} points)".format(len(X), (off <= 3.0).mean(), (X[:, 5] == X[:, 9]).mean(), off.max()))
    X = np.concatenate([r["rows"] for r in Rs])
    X = X[X[:, 0] < 4]
    for j, nm in enumerate(AIMS):
        for air in (0, 1):
            x = X[(X[:, 0] == j) & (X[:, 2] == air)]
            if len(x):
                print("   2. at {}, {}: {} shots, dealt {:.1f} on average; told {:.1f}, the rule before {:.1f}; within 10 points {:.1%}, the rule before {:.1%}".format(
                    nm, "in the air" if air else "on the ground", len(x), x[:, 8].mean(), x[:, 4].mean(), x[:, 6].mean(), (np.abs(x[:, 4] - x[:, 8]) <= 10).mean(),
                    (np.abs(x[:, 6] - x[:, 8]) <= 10).mean()))
    d = X[X[:, 9] > 0.5]
    now, was = (np.abs(X[:, 4] - X[:, 8]) <= 10).mean(), (np.abs(X[:, 6] - X[:, 8]) <= 10).mean()
    C.check(len(d) >= 500 and now > was and (d[:, 4] == 0).mean() < 0.5 * (d[:, 6] == 0).mean(), "2. against the recorded enemy, {} shots: R2 x 100 within 10 points of the damage on "
            "{:.1%} ({:.1%} by the rule before); of {} direct hits it reads 0 on {:.1%} ({:.1%})".format(len(X), now, was, len(d), (d[:, 4] == 0).mean(), (d[:, 6] == 0).mean()))
    X = np.concatenate([r["rows"] for r in Rs])
    g = X[(X[:, 0] == 1) & (X[:, 2] == 0)]
    new, old = g[g[:, 1] > 0.5], X[X[:, 0] == 4]
    C.check(len(old) >= 40 and new[:, 8].mean() > old[:, 8].mean(), "3. an enemy who stands over a ledge's edge ({} of {} moments on the ground, {:.1%}): a rocket at the floor that holds "
            "him deals {:.1f}, at the floor under his middle {:.1f} (elsewhere on the ground {:.1f})".format(len(new), len(g), len(new) / len(g), new[:, 8].mean(), old[:, 8].mean(),
                                                                                                             g[g[:, 1] < 0.5, 8].mean()))
    Q = np.concatenate([r["clear"] for r in Rs])
    for j, nm in enumerate(("a clear line to the meeting point", "floor point: clear", "a clear line to the landing point")):
        q = Q[Q[:, 0] == j]
        there = (q[:, 3] >= -0.6) if j == 0 else (np.abs(q[:, 3]) <= 30.0)
        told, before = q[:, 1] > 0.5, q[:, 2] > 0.5
        C.check(len(q) >= 100 and (told == there).mean() >= 0.995, "4. {}: {} readings, 1 on {:.1%}, right on {:.2%}; the rule before right on {:.1%} (it read 1 on {} shots that "
                "do not get there)".format(nm, len(q), told.mean(), (told == there).mean(), (before == there).mean(), int((before & ~there).sum())))
    C.finish()


if __name__ == "__main__":
    main()
