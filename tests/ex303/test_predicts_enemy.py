"""(ex_3.0_3, DEVIATIONS.md 34, WORKLOG.csv W-235; CLAUDE.md rules 8, 10 and 12) LEAD_FALL does what its name says: the meeting point his
rocket and plasma ball are aimed by (game/inputs_groups.py _lead) carries an enemy seen in the air over the sight delay with the fall of that
time. Feeds the decision: may ex_3.0_3's seats read this point, beside 3.0d's seats reading their own?

    python -m tests.ex303.test_lead_fall [--frames 2500] [--maps bloodrun,toxicity,campgrounds,aerowalk]

Real games (a process a map, 8 matches of the trainer's set-up through the checks' player, tests/g30/drive.py): ex_3.0_3's start on the even
seats under its own block (LEAD_FALL on), 3.0d's end on the odd (off). On every frame, for every seat that sees the enemy, the point is
asked for with the value off and on, at the rocket's speed and at the plasma ball's; the game is not changed by it. "Now" is the frame the
inputs are read on.

1. The seats: the even play under LEAD_FALL on, the odd under off (their saves' own blocks).
2. The numbers: the point worked out here, from where the enemy truly was and how fast he moved four frames (100 ms) before and nothing
   later, on + his fall over those frames, off + none, within 0.1 units (the floor under it traced here).
3. On the ground (as seen): every number the same to the bit, on and off.
4. Each seat alone: with the seats' values mixed at random, each seat's numbers equal the ones it gets asked alone, to the bit.
5. Who reads it: the rocket's and the plasma gun's rows (the four aim errors, the flight time, the floor under the point), their raw errors
   for the trigger after the turn (waim) and the group "lead" of a seat with one of them in hand hold this point at the seat's own value.
6. The meeting: enemies in the air from before he was seen until the shot arrives, nothing but their own fall on the way up and down (their
   speed up falls by 20 a frame). A shot that flies from his eye now along the point at its speed, against where the engine's own fall put
   the enemy then: up-and-down and whole miss, units and degrees, by the flight's length. Off, the point is too high; on, the middle
   up-and-down miss is within 1 unit and the whole miss smaller.
   The same for the game's own rocket and plasma ball: printed. They are ahead of that shot (on the frame after now the rocket is already 56
   units along its way, the plasma ball 114, not 25 and 50: about 31 ms), which the point leaves out, on and off (DEVIATIONS.md 35).
7. The rocket row's own columns R9 to R12 lead from the place carried beforehand (rocket_row.py): with his sight error left out of both and
   his sight delay four frames, the two points are equal within 0.02 units wherever neither is raised by the floor rule (the floor under the
   carried place, _seen_now; under the meeting point, _lead, looked for from 16 units above the seen place or the carried one); every other
   difference is the sight error, the floor rule, or a fifth frame of delay (his focus spent), each printed.

Scenes (Campgrounds):
8. An enemy launched with no key pressed, the engine alone moving him: on every frame he is seen in the air, the point on lies within 1.5
   units of where the engine has him when the shot has flown as long as the point says; off, above it by 400 x (d x d + 2 x d x flight).
9. What he cannot see: the enemy hidden: the aim-error columns 0 and unknown, the same when the hidden enemy is elsewhere; his seen place held still
   while the true enemy moves 60 units: no number moves."""
import argparse
import os
import pickle
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

SPEED = dict(rl=1000.0, pg=2000.0)
KEYS = ("yaw_off_deg", "pitch_off_deg", "floor_pitch_deg", "floor_frac", "flight_s", "meet")
D_FRAMES = 4                                                 # the reaction delay (REACT_MS 100)
BINS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.7), (0.0, 0.7))


class With:
    """the seats' LEAD_FALL as given while inside (the table alone: the game does not step)"""

    def __init__(self, env, v):
        self.env, self.v = env, v

    def __enter__(self):
        import numpy as np
        self.was = self.env.seat_settings["LEAD_FALL"]
        self.env.seat_settings["LEAD_FALL"] = np.broadcast_to(np.asarray(self.v, bool), (self.env.n,)).copy()

    def __exit__(self, *a):
        self.env.seat_settings["LEAD_FALL"] = self.was


def point_here(env, seat, known, vel, eye, speed, air, fall):
    """(2) the meeting point worked out here: known, vel the enemy's true place and velocity four frames ago; the three steps _lead
    takes -> (the point, its height before the floor under it raised it)"""
    import numpy as np
    d = D_FRAMES * 0.025
    at = known + np.array([0.0, 0.0, 4.0])

    def place(tau):                                          # (where he is tau seconds from now)
        p = at + vel * (d + tau)
        p[2] = at[2] + (vel[2] * (d + tau) - (400.0 * (d + tau) ** 2 if fall else 400.0 * tau ** 2) if air else 0.0)
        return p
    fl = np.linalg.norm(place(0.0) - eye) / speed
    for _ in range(3):
        p = place(min(fl, 3.0))
        fl = np.linalg.norm(p - eye) / speed
    top = max(p[2], known[2]) + 16.0
    half = 0.0 if env.seat("SENSE_POINT")[seat] else 1.0
    a = np.array([p[0], p[1], top], np.float32)
    fr = float(env.w.trace(a, a - np.array([0, 0, 1024.0], np.float32), np.full(3, -half, np.float32), np.full(3, half, np.float32),
                           mask=env.sight)["fraction"])
    z = p[2]
    if fr < 1.0:
        p[2] = max(z, top - fr * 1024.0 + 28.0)
    return p, z


def child(mp, frames, out_path):
    root = C.setup()
    import copy
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    start = os.path.join(root, "data", "runs", "start_ex303_from_30d")
    G = CheckGame(mp, 8, 5, os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt"))
    env, E = G.env, G.E
    import weapon_rows as WR                                 # (after the game's settings are loaded)
    n = env.n
    W = dict(rl=E.RL, pg=E.PG)
    aim = WR.IX["aim error left-right, coarse"]
    cols = [aim, aim + 1, aim + 2, aim + 3, WR.IX["flight time to him now"], WR.IX["the floor under the meeting point"]]
    rng = np.random.default_rng(1)
    R = dict(own=np.asarray(env.seat("LEAD_FALL")).tolist(), path=[], rows=[], formula=0, formula_n=0, formula_worst=0.0, ground_n=0, ground_bad=0,
             alone_n=0, alone_bad=0, row_n=0, row_bad=0, hand_n=0, hand_bad=0, floor_n=0)
    for t in range(frames):
        G.step()
        R["path"].append((np.array(env.state[:n, :7]), np.array(env.hp[:n])))
        F = env._rk_F
        air = np.asarray(env._enemy_as_seen["air"], bool)[:n]
        seen = np.asarray(F.visible, bool)[:n] & (env.hp[:n] > 0)
        s = np.nonzero(seen)[0]
        if not len(s) or t < 8:
            continue
        foe, a_ = np.asarray(F.enemy)[s], air[s]
        L = {}
        for w in SPEED:
            sp = np.full(n, SPEED[w], np.float32)
            for v in (0, 1):
                with With(env, v):
                    L[w, v] = env._lead(F, sp, s)
            g = ~a_
            R["ground_n"] += int(g.sum())
            R["ground_bad"] += int(sum((np.asarray(L[w, 0][k])[g] != np.asarray(L[w, 1][k])[g]).sum() for k in KEYS))
            mix = rng.random(n) < 0.5                        # 4. mixed seats, and each alone
            with With(env, mix):
                M = env._lead(F, sp, s)
                j = int(rng.integers(len(s)))
                O = env._lead(F, sp, s[j:j + 1])
            for k in KEYS:
                want = np.where(mix[s].reshape((-1,) + (1,) * (np.ndim(M[k]) - 1)), L[w, 1][k], L[w, 0][k])
                R["alone_bad"] += int((np.asarray(M[k]) != want).sum() + (np.asarray(O[k])[0] != np.asarray(M[k])[j]).sum())
            R["alone_n"] += len(s)
            own = env._lead(F, sp, s)                        # 5. the readers, at each seat's own value
            mine = np.asarray(env.seat("LEAD_FALL"), bool)[s]
            same = all(np.array_equal(np.asarray(own[k]), np.where(mine.reshape((-1,) + (1,) * (np.ndim(own[k]) - 1)), L[w, 1][k], L[w, 0][k])) for k in KEYS)
            got = env._lead_cols(own)
            has = (env.has[s, W[w]] | np.asarray(env.seat("SIDE_TABLES"), bool)[s]) & (env.wrows[s, W[w], WR.IX["the aim point is known"]] > 0.5)
            row = env.wrows[s][:, W[w]][:, cols]
            R["row_n"] += int(has.sum())
            R["row_bad"] += int(not same) + int((row[has] != got[has].astype(row.dtype)).sum()) + int(
                (env.waim[s, W[w], 0][has] != own["yaw_off_deg"][has].astype(np.float32)).sum()
                + (env.waim[s, W[w], 1][has] != own["pitch_off_deg"][has].astype(np.float32)).sum())
            h = env.weapon[s] == W[w]
            R["hand_n"] += int(h.sum())
            R["hand_bad"] += int((np.asarray(G.groups["lead"])[s][h] != got[h].astype(G.groups["lead"].dtype)).sum())
        keep = np.nonzero(a_)[0]
        if not len(keep):
            continue
        old = np.asarray(env.sight_delay_frames, np.float64)[:n]       # 7. the rocket row's own point, as rocket_row.py makes it
        vel_now = np.array(F.enemy_vel, np.float32)
        vel_now[:n, 2] -= np.where(air, 800.0 * old * E.DT, 0.0).astype(np.float32)
        N = {}
        for nm, kn in (("as read", F.known_for_aim), ("no error", F.known)):
            F2 = copy.copy(F)
            F2.known_for_aim = kn
            pl = np.asarray(env._seen_now(F2, np.float64(1.0), old.copy()), np.float32)
            N[nm] = env._lead(F2, np.full(n, 1000.0, np.float32), s, now=(pl, vel_now))["meet"]
            if nm == "no error":
                raw = np.asarray(kn, np.float64)[:, 2] + np.asarray(F.enemy_vel, np.float64)[:, 2] * old * E.DT - 400.0 * (old * E.DT) ** 2
                floored = np.abs(pl[:, 2] - raw) > 0.01
        before = R["path"][t - D_FRAMES][0]
        for j in keep:
            i, f = int(s[j]), int(foe[j])
            eye = np.asarray(F.eye, np.float64)[i]
            raised = False
            if env.sight_delay_frames[i] == D_FRAMES:        # 2. (with a fifth frame his seen place is older than the carry)
                for (w, v), l_ in L.items():
                    want, z = point_here(env, i, before[f, :3].astype(np.float64), before[f, 3:6].astype(np.float64), eye, SPEED[w], True, v == 1)
                    miss = float(np.abs(want - l_["meet"][j]).max())
                    R["formula_n"] += 1
                    R["formula"] += int(miss <= 0.1)
                    R["formula_worst"] = max(R["formula_worst"], miss)
                    if (w, v) == ("rl", 1):
                        raised = l_["meet"][j][2] - z > 0.05 or N["no error"][j][2] - z > 0.05
            R["rows"].append(dict(t=t, seat=i, foe=f, eye=eye, delay=int(env.sight_delay_frames[i]), floored=bool(floored[i] or raised), now=N["as read"][j],
                                  now_clean=N["no error"][j], **{w: [(np.array(L[w, v]["meet"][j]), float(L[w, v]["flight_s"][j])) for v in (0, 1)]
                                                                 for w in SPEED}))
    with open(out_path, "wb") as fh:
        pickle.dump(R, fh)


def meetings(R, w, game):
    """(6) each row's miss off and on: [k, 2, 4] (whole, up-and-down + the point too high, degrees, the shot's flight), for the shot that leaves his eye
    now (game False) or the game's own (True), against the recorded enemy; the rows whose enemy only falls until it arrives"""
    import numpy as np
    S = np.stack([p[0] for p in R["path"]]).astype(np.float64)
    hp = np.stack([p[1] for p in R["path"]])
    K, step = 32, SPEED[w] * 0.025
    k = np.arange(K)
    flown = k * step if not game else np.where(k > 0, (56.0 if w == "rl" else 114.0) + (k - 1) * step, 0.0)
    out = []
    for r in R["rows"]:
        t, i, f = r["t"], r["seat"], r["foe"]
        if t + K > len(S):
            continue
        back = S[t - 5:t + 1, f]
        if (back[:, 6] > 0.5).any() or (np.abs(np.diff(back[:, 5]) + 20.0) > 1.0).any():
            continue
        P = S[t:t + K, f]
        stop = np.nonzero((P[1:, 6] > 0.5) | (np.abs(np.diff(P[:, 5]) + 20.0) > 1.0) | (hp[t + 1:t + K, f] <= 0))[0]
        last = stop[0] if len(stop) else K - 1               # (the last frame of free fall)
        base = r["eye"] + ((S[t + 1, i, :3] - S[t, i, :3]) / 3.0 if game else 0.0)     # (the game's leaves at the first of the next frame's moves)
        mid = P[:, :3] + np.array([0.0, 0.0, 4.0])
        far = np.linalg.norm(mid - base, axis=1)
        hit = np.nonzero(flown >= far)[0]
        if not len(hit) or hit[0] == 0 or hit[0] > last:
            continue
        h = hit[0]
        q = (far[h - 1] - flown[h - 1]) / ((flown[h] - flown[h - 1]) - (far[h] - far[h - 1]))
        at = mid[h - 1] + q * (mid[h] - mid[h - 1])
        rr = np.linalg.norm(at - base)
        row = []
        for v in (0, 1):
            u = np.asarray(r[w][v][0], np.float64) - r["eye"]
            m = base + u / np.linalg.norm(u) * rr - at
            row.append((np.linalg.norm(m), m[2], np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(m) / rr / 2))), (h - 1 + q) * 0.025))
        out.append(row)
    return np.array(out).reshape(-1, 2, 4)


def scenes():
    """8 and 9"""
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    from tests.ex303.test_columns_ex303 import Scene, look
    from tests.f30.test_side_tables import _hidden, _line, null
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    lines = [ln for ln in (_line(E, g, d) for d in (300.0, 400.0, 480.0)) if ln is not None]
    both = {0: [], 1: []}
    for A, B in lines:
        for vel in ((60, 40, 420), (-80, 60, 330), (0, 100, 520)):
            S = Scene(E, WR, error=(0, 0, 0))
            g = S.g
            view = look(A, B + np.array([0, 0, 30.0], np.float32))
            for _ in range(14):
                S.step(A, B, view=view)
            path, asked = [], []
            for f in range(60):
                S.step(A, B if f == 0 else None, vel=vel, view=view)
                path.append(np.asarray(g.state[1, :7], np.float64).copy())
                if f > 5 and g.visible[0] and g._enemy_as_seen["air"][0] and g.sight_delay_frames[0] == D_FRAMES:
                    for w in SPEED:
                        for v in (0, 1):
                            with With(g, v):
                                L = g._lead(g._rk_F, np.full(g.n, SPEED[w], np.float32), np.array([0]))
                            asked.append((f, v, SPEED[w], np.array(L["meet"][0], np.float64), S.eye()))
                if f > 6 and path[-1][6] > 0.5:
                    break
            P = np.stack(path)
            for f, v, speed, meet, eye in asked:
                fl = np.linalg.norm(meet - eye) / speed
                x = f + fl / E.DT
                k = int(x)
                Q = P[f - D_FRAMES:k + 2]                    # (nothing but his fall: no floor, ceiling or wall met)
                if k + 1 >= len(P) or (Q[:, 6] > 0.5).any() or (np.abs(np.diff(Q[:, 5]) + 20.0) > 0.5).any() or np.ptp(Q[:, 3:5], axis=0).max() > 0.5:
                    continue
                at = P[k, :3] + (x - k) * (P[k + 1, :3] - P[k, :3]) + np.array([0.0, 0.0, 4.0])
                d = D_FRAMES * E.DT
                both[v].append((meet[2] - at[2], 400.0 * (d * d + 2 * d * fl), float(np.linalg.norm(meet - at))))
    on, off = both[1], both[0]
    n_rows, worst = len(on), max(x[2] for x in on)
    gap = max(abs(x[0] - x[1]) for x in off)
    C.check(n_rows >= 60 and worst <= 1.5, "8. a launched enemy the engine alone moves, {} points (rocket and plasma): on, the point lies within {:.2f} units "
            "of him when the shot gets there (up and down: {:.2f} at most)".format(n_rows, worst, max(abs(x[0]) for x in on)))
    C.check(gap <= 3.0 and np.median([x[0] for x in off]) > 10.0, "8. off, the point lies above him by a middle {:.1f} units (at most {:.1f}), "
            "400 x (d x d + 2 x d x flight) within {:.2f}".format(np.median([x[0] for x in off]), max(x[0] for x in off), gap))
    A, B = lines[1]
    ix = [WR.IX["aim error left-right, coarse"] + j for j in range(4)] + [WR.IX["flight time to him now"], WR.IX["the floor under the meeting point"],
                                                                       WR.IX["the aim point is known"]]

    def run(where, still=None, vel=None):
        S = Scene(E, WR, error=(0, 0, 0), still=still)
        S.g.set_seat_values([0], {"LEAD_FALL": True})
        view = look(A, B + np.array([30.0, 0, -24.0], np.float32))
        o = None
        for _ in range(16):
            S.step(A, where, vel=vel, view=view)
        o = S.g.observe()["lead"][0].copy()
        return np.concatenate([np.asarray(S.g.wrows[0, [E.RL, E.PG]][:, ix]).ravel(), o, S.g.waim[0, [E.RL, E.PG]].ravel()]), bool(S.g.visible[0])
    hid = _hidden(E, Scene(E, WR).g, A)
    a, sa = run(hid)
    b, sb = run(hid + np.array([40.0, 25.0, 0], np.float32))
    C.check(not sa and not sb and np.abs(a).max() == 0 and np.array_equal(a, b), "9. the enemy hidden: the rocket's and plasma's aim columns, the group "
            "\"lead\" and the raw errors 0, the same with the hidden enemy 47 units away")
    up, lift = B + np.array([0, 0, 60.0], np.float32), (0, 0, 60.0)
    d = (B - A) / np.linalg.norm(B - A)
    a, sa = run(up, still=up, vel=lift)
    b, sb = run(up + np.array([-d[1], d[0], 0.0], np.float32) * np.float32(60.0), still=up, vel=lift)
    C.check(sa and sb and np.abs(a).max() > 0 and np.array_equal(a, b), "9. his seen place held still, the true enemy 60 units aside, in the air: no number moves")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2500)
    ap.add_argument("--maps", default="bloodrun,toxicity,campgrounds,aerowalk")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], a.frames, a.child[1])
    C.setup()
    import numpy as np
    work = tempfile.mkdtemp(prefix="lead_fall_")
    maps = [m.strip() for m in a.maps.split(",")]
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    ps = []
    for m in maps:
        with open(os.path.join(work, m + ".log"), "w") as fh:
            ps.append(subprocess.Popen([sys.executable, "-m", "tests.ex303.test_lead_fall", "--frames", str(a.frames), "--child", m,
                                        os.path.join(work, m + ".pkl")], cwd=ROOT, env=env_, stdout=fh, stderr=subprocess.STDOUT, creationflags=C.child_flags()))
    for p in ps:
        p.wait()
    C.check(all(p.returncode == 0 for p in ps), "the games of {} played (logs: {})".format(maps, work))
    Rs = [pickle.load(open(os.path.join(work, m + ".pkl"), "rb")) for m in maps if os.path.exists(os.path.join(work, m + ".pkl"))]
    tot = lambda k: sum(r[k] for r in Rs)   # noqa: E731
    C.check(all(r["own"][0::2] == [True] * 8 and r["own"][1::2] == [False] * 8 for r in Rs),
            "1. the even seats play with LEAD_FALL on (ex_3.0_3's start's block), the odd with it off (3.0d's end's)")
    C.check(tot("formula_n") >= 5000 and tot("formula") == tot("formula_n"), "2. the point from where the enemy was and how he moved 100 ms before, worked "
            "out here: {} of {} within 0.1 units (largest difference {:.3f})".format(tot("formula"), tot("formula_n"), max(r["formula_worst"] for r in Rs)))
    C.check(tot("ground_n") >= 5000 and tot("ground_bad") == 0, "3. an enemy on the ground: the same to the bit on and off, {} points (differing "
            "numbers {})".format(tot("ground_n"), tot("ground_bad")))
    C.check(tot("alone_n") >= 5000 and tot("alone_bad") == 0, "4. mixed seats: each of {} gets its own value's numbers, asked together or alone (differing "
            "{})".format(tot("alone_n"), tot("alone_bad")))
    C.check(tot("row_n") >= 5000 and tot("row_bad") == 0 and tot("hand_n") > 100 and tot("hand_bad") == 0, "5. the weapon rows and the raw errors hold the "
            "seat's own point ({} rows, differing {}); the group \"lead\" ({} with the weapon in hand, differing {})".format(
                tot("row_n"), tot("row_bad"), tot("hand_n"), tot("hand_bad")))
    for w in SPEED:
        for game in (False, True):
            M = np.concatenate([meetings(r, w, game) for r in Rs])
            print("\n6. {}, {}:".format("rocket" if w == "rl" else "plasma ball", "the game's own" if game else "flown from his eye now at {:.0f} a second".format(SPEED[w])))
            for lo, hi in BINS:
                q = (M[:, 0, 3] >= lo) & (M[:, 0, 3] < hi)
                if q.sum() < 20:
                    continue
                print("   flight {:.1f} to {:.1f} s, {:5d} moments: ".format(lo, hi, int(q.sum())) + "; ".join(
                    "{}: whole {:.1f} / {:.1f} units, {:.1f} / {:.1f} degrees, up and down {:+.1f} / {:.1f}".format(
                        "on " if v else "off", *np.percentile(M[q, v, 0], [50, 90]), *np.percentile(M[q, v, 2], [50, 90]), np.median(M[q, v, 1]),
                        np.percentile(np.abs(M[q, v, 1]), 90)) for v in (0, 1)) + "   (middle / 90th of 100)")
            if not game:
                z0, z1 = np.median(M[:, 0, 1]), np.median(M[:, 1, 1])
                C.check(len(M) >= 200 and abs(z1) <= 2.5 and z0 >= 8.0 and np.median(M[:, 1, 0]) < 0.7 * np.median(M[:, 0, 0]),
                        "6. {} moments: the middle up-and-down miss {:+.1f} units off, {:+.1f} on; the whole miss {:.1f} off, {:.1f} on".format(
                            len(M), z0, z1, np.median(M[:, 0, 0]), np.median(M[:, 1, 0])))
            else:
                print("   the game's own shot is about 31 ms ahead of the point's: the middle up-and-down miss {:+.1f} units off, {:+.1f} on".format(
                    np.median(M[:, 0, 1]), np.median(M[:, 1, 1])))
    rows = [x for r in Rs for x in r["rows"]]
    g = np.array([np.abs(x["rl"][1][0] - x["now_clean"]).max() for x in rows])
    e = np.array([np.linalg.norm(x["rl"][1][0] - x["now"]) for x in rows])
    five, floor = np.array([x["delay"] != D_FRAMES for x in rows]), np.array([x["floored"] for x in rows])
    near = np.array([x["rl"][1][1] < 0.6 for x in rows])
    plain = ~five & ~floor
    print()
    C.check(plain.sum() >= 1000 and (g[plain] <= 0.02).all(), "7. the rocket row's own point, his sight error left out of both, four frames of delay, "
            "neither raised by a floor: {} points, the two equal within {:.4f} units".format(int(plain.sum()), g[plain].max()))
    print("   what is left, flights under 0.6 s (middle / 90th of 100, units): the sight error alone {:.1f} / {:.1f} ({:.0%} of moments); the floor rule "
          "{:.1f} / {:.1f} ({:.0%}); a fifth frame of delay {:.1f} / {:.1f} ({:.0%})".format(
              *np.percentile(e[plain & near], [50, 90]), plain[near].mean(), *np.percentile(g[floor & ~five & near], [50, 90]), (floor & ~five)[near].mean(),
              *np.percentile(g[five & near], [50, 90]), five[near].mean()))
    scenes()
    C.finish()


if __name__ == "__main__":
    main()
