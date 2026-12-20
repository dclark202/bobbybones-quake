"""(ex_3.0_2; CLAUDE.md rule 8) ex_3.0_2's 17 weapon-row columns (game/weapon_rows.py ADD: "rail ready: ...", "where he appears: ...")
hold what their names say, in scripted scenes of a real game (Campgrounds, one match, side tables on), and are zero and unknown on every
other row. Feeds the decision: may the network read them (ex_3.0_2's start, its readers at zero)?

    python -m tests.ex302.test_columns_ex302

1. A crossing enemy (A7, A8): he stands still at a spawn, his view held on a level, open run 250 to 700 units off; the enemy runs across
   it, forward held (the game moving him, 320 units a second). His senses' errors are taken out of the scenes 1 and 2 (his sight's error
   on the place, his read of the speed: they are his senses', tested with them), so his seen place is the true place as old as his sight
   delay. On every frame the enemy is noticed: A7 x 1 s against the frames until the enemy's true box (his recorded run, the box's
   apparent half width 15 x (|cos| + |sin|) and half height 28 about the middle, from his eye) first holds his still view, within one
   frame; A8 x 0.25 s against how long it holds it; once he has run past the view's point, away from it, A7 at "none" (1) and A8 0.
2. The rail ready (A1 to A6), the same run, his view on a point a quarter of the way in: (a) the rocket launcher in his hand (the rail
   would fire after the switch, 0.425 s); (b) the rail in his hand and ready; (c) the rail's reload about 1 s left. On every frame seen:
   A1 to A4 (x 30, 2, 15, 2, clipped at 1) the turn and pitch from his view to the enemy's true middle (4 above his origin) on the
   recorded run that many seconds on (the rail row's own "seconds until it could fire"), within 0.05 degree; A5, A6 the box's half width
   and half height there in degrees / 2 (clipped at 1); in (b) A1 to A4 equal to the rail's own aim error columns.
3. Out of sight (B1 to B9): the enemy hidden; the brain's answer handed to the game (brain_next_in) as the seat runner holds it (a
   direction in his facing at the brain's tick, his yaw then, the distance, known): B1 x 30, B3 x 15 the direction's turn and pitch from his
   view now (worked out here from the answer, the tick's yaw and his view), within 0.05 degree, on the rail's and the rockets' rows; known 1
   there. B5 to B8: the floor under the point at the answer's distance along that direction from his eye (traced here, 1,024 down from 16
   above it, lifted 2): its turn and pitch from his view, within 0.05 degree; B9 x 2 its distance / 1,000 within 0.001 s. With the answer
   not known, or the enemy in view: all of B unknown and 0.
4. Every scene, every frame: the new columns and their known flags are 0 on every row the name does not name (A: all but the rail's; B1 to
   B4: all but the rail's and the rockets'; B5 to B9: all but the rockets')."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402
from tests.f30.test_side_tables import _aim, _line, _hidden, null  # noqa: E402

V_SPEED = 320.0                                             # (his running speed on the ground: forward held)
HALF = 250.0                                                # (half the run's length, units)
MASK_PLAYER = 1 | 0x10000 | 0x2000000                       # (what stops a player's box: spot_facts.py)


def cols(WR, env, seat, w, names):
    import numpy as np
    A = env.wrows_add[seat, w]
    K = env.wrows_known[seat, w, WR.WIDTH:]
    return np.array([A[WR.ADD_IX[nm]] for nm in names]), np.array([K[WR.ADD_IX[nm]] for nm in names])


def others_zero(WR, env, bad):
    """4: the new columns and flags zero on the rows their names do not name"""
    import numpy as np
    from game_base3 import RG, RL
    for nm in WR.EX302_COLS:
        j = WR.ADD_IX[nm]
        rows = (RG,) if nm in WR.RAIL_READY_COLS else ((RG, RL) if nm in WR.APPEAR_COLS else (RL,))
        other = [w for w in range(9) if w not in rows]
        v = np.abs(env.wrows_add[:, other, j]).max()
        k = np.abs(env.wrows_known[:, other, WR.WIDTH + j]).max()
        if v != 0 or k != 0:
            bad.append((nm, float(v), float(k)))


def run_line(E, g):
    """a scene for a running enemy: a spawn A and a floor point B 250 to 700 units off on an open line from A's eye, with a level, open run
    of HALF each way across that line through B (a player's box clear along it, the floor under it) -> (A, B, across [3]), the one whose
    run A sees most of"""
    import numpy as np
    from game_base1_aim import MINS, MAXS
    mins, maxs = np.asarray(MINS, np.float32), np.asarray(MAXS, np.float32)
    best = (-1, None)
    for A in np.asarray(g.spawns, np.float32)[:, :3]:
        eye = A + np.array([0, 0, 26.0], np.float32)
        for k in range(72):
            th = 2 * np.pi * k / 72
            d = np.array([np.cos(th), np.sin(th), 0.0], np.float32)
            for dist in (250.0, 400.0, 500.0, 600.0, 700.0):
                B = A + d * np.float32(dist)
                if g.w.trace(eye, B + np.array([0, 0, 26.0], np.float32), mask=g.sight)["fraction"] < 1.0:
                    continue
                tb = g.w.trace(B, B - np.array([0, 0, 256.0], np.float32), mins, maxs, mask=MASK_PLAYER)
                if tb["startsolid"] or tb["fraction"] >= 1.0:
                    continue
                B = np.asarray(tb["endpos"], np.float32) + np.array([0, 0, 0.25], np.float32)
                perp = np.array([-d[1], d[0], 0.0], np.float32)
                P0, P1 = B - perp * np.float32(HALF), B + perp * np.float32(HALF)
                t = g.w.trace(P0, P1, mins, maxs, mask=MASK_PLAYER)
                if t["startsolid"] or t["allsolid"] or t["fraction"] < 1.0:
                    continue
                pts = [(P0 + (P1 - P0) * np.float32(x)).astype(np.float32) for x in np.linspace(0, 1, 21)]
                if any(g.w.trace(p, p - np.array([0, 0, 2.0], np.float32), mins, maxs, mask=MASK_PLAYER)["fraction"] >= 1.0 for p in pts):
                    continue
                seen = sum(g.w.trace(eye, p + np.array([0, 0, 26.0], np.float32), mask=g.sight)["fraction"] >= 1.0 for p in pts)
                if seen > best[0]:
                    best = (seen, (A, B, perp))
    return best[1]


def run_scene(E, g, A, B, perp, frames, setup=None, view_at=None):
    """he held at A (his view on view_at, B's middle by default); the enemy runs across from B - HALF x perp at V_SPEED (forward held, the
    game moving him); setup(g) before each step -> per frame after the step: dict(p, eye, yaw, pitch, vis) and the game after it (yielded)"""
    import numpy as np
    at = (B + np.array([0, 0, 4.0], np.float32)) if view_at is None else view_at
    start = (B - perp * np.float32(HALF)).astype(np.float32)
    g.w.reset(1, start, tuple(float(x) for x in perp * np.float32(V_SPEED)), 0.0)
    yaw1 = float(np.degrees(np.arctan2(perp[1], perp[0])))
    yaw0 = None
    for f in range(frames):
        g.w.reset(0, A, (0, 0, 0), 0.0)
        g.state = g.w.state()
        if yaw0 is None:                                     # (his view on `at` from his eye at A)
            yaw0, pitch0 = _aim(g, 0, at)
        g.yaw[0], g.pitch[0] = yaw0, pitch0
        g.yaw[1], g.pitch[1] = yaw1, 0.0
        g.duck[:] = False
        if setup is not None:
            setup(g)
        a = null(E, g.n)
        a[1, 0] = 2                                          # (forward)
        g.step(a)
        yield g, dict(f=f, p=np.asarray(g.state[1, :3], np.float64).copy(), eye=np.asarray(g._eye(g.state)[0], np.float64).copy(),
                      yaw=float(g.yaw[0]), pitch=float(g.pitch[0]), vis=bool(g.visible[0]))


def view_errs(eye, yaw, pitch, p):
    """(here, apart from the game) the turn and pitch, degrees, from the view (yaw, pitch) at eye to the middle of a box at p (4 above it),
    the box's apparent half width and half height (28) there"""
    import numpy as np
    to = p + np.array([0, 0, 4.0]) - eye
    b = np.arctan2(to[1], to[0])
    dist = np.linalg.norm(to)
    ey = (np.degrees(b) - yaw + 180.0) % 360.0 - 180.0
    ep = np.degrees(-np.arctan2(to[2], np.hypot(to[0], to[1]))) - pitch
    hw = np.degrees(np.arctan2(15.0 * (abs(np.cos(b)) + abs(np.sin(b))), dist))
    hh = np.degrees(np.arctan2(28.0, dist))
    return ey, ep, hw, hh


def err_cols_diff(v, ey, ep):
    """(here, apart from the game) the largest difference, degrees, between four aim error columns v (left-right coarse / 30 and fine / 2,
    up-down coarse / 15 and fine / 2, each clipped at 1) and the turn ey and pitch ep they should hold"""
    import numpy as np
    want = np.clip([ey / 30.0, ey / 2.0, ep / 15.0, ep / 2.0], -1.0, 1.0)
    return float(np.max(np.abs(np.asarray(v, np.float64) - want) * np.array([30.0, 2.0, 15.0, 2.0])))


def true_cross(o, P, f, dt):
    """(here, apart from the game) from frame f on the enemy's true run P [frames, 3]: the frames until his box first holds the still view
    of frame f, and how many frames it holds it (None, 0: not within the run's frames left or 1 s)"""
    first, n_in = None, 0
    for k in range(0, min(len(P) - f, int(round(1.0 / dt)) + 1)):
        ey, ep, hw, hh = view_errs(o["eye"], o["yaw"], o["pitch"], P[f + k])
        inside = abs(ey) <= hw and abs(ep) <= hh
        if inside and first is None:
            first = k
        if first is not None:
            if inside:
                n_in += 1
            else:
                break
    return first, n_in


def main():
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    import weapon_rows as WR
    from game_base3 import RG, RL
    from inputs_weapon_choice import READY_CAP
    bad_other = []
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    L = _line(E, g, 500.0)
    C.check(L is not None, "an open line of 500 units on Campgrounds")
    A, B = L
    S = run_line(E, g)
    C.check(S is not None, "a level, open run across an open line on Campgrounds")
    RA, RB, perp = S
    nfr = int(2 * HALF / V_SPEED / E.DT)
    a7 = WR.EX302_COLS.index("rail ready: seconds until the enemy crosses the crosshair")

    # ---- 1. the crossing (A7, A8): the rail in his hand, ready; his view held on the run's middle
    def fresh():
        g_ = E.new_game("campgrounds", 1, 81)
        # (the scenes test the columns' geometry, not his senses' errors: his sight's error on the place and his read of the speed are
        # taken out here, so his seen place is the true place as old as his sight delay and its velocity the true one)
        g_._sight_error = lambda known, eye, visible, n_seats, rf, fp: (np.asarray(known, np.float32), np.asarray(known, np.float32))
        g_._vel_percept = lambda v: np.asarray(v, np.float32)
        g_.step(null(E, g_.n))
        g_.has[:] = True
        g_.ammo[:] = E.AMMO_MAX
        g_.hp[:] = 200.0
        return g_

    def ready(g_):
        g_.cool[0] = 0.0
        g_.fire_cd[0] = 0.0
        g_.weapon[0] = RG
    rec = []
    for g_, o in run_scene(E, fresh(), RA, RB, perp, nfr, setup=ready):
        others_zero(WR, g_, bad_other)
        o["v"], o["k"] = cols(WR, g_, 0, RG, (WR.EX302_COLS[a7], WR.EX302_COLS[a7 + 1]))
        rec.append(o)
    P = np.array([o["p"] for o in rec])
    sp = np.linalg.norm(np.diff(P, axis=0), axis=1) / E.DT
    res = dict(a7=[], a8=[], after=0, after_bad=0)
    for f, o in enumerate(rec):
        if not o["vis"] or o["k"].min() < 0.5 or f + int(round(1.0 / E.DT)) >= len(rec):
            continue
        first, n_in = true_cross(o, P, f, E.DT)
        if first is None:
            res["after"] += 1
            res["after_bad"] += int(not (o["v"][0] == 1.0 and o["v"][1] == 0.0))
        else:
            res["a7"].append(abs(o["v"][0] * 1.0 - first * E.DT))
            res["a8"].append(abs(min(o["v"][1], 1.0) * 0.25 - min(n_in * E.DT, 0.25)))
    C.check(len(res["a7"]) > 5 and max(res["a7"]) <= E.DT + 1e-3,
            "1. A7 on {} frames with the enemy seen running across at {:.0f} units a second: against the true run's first frame inside the "
            "view, largest difference {:.4f} s (one frame {} s)".format(len(res["a7"]), float(np.median(sp)), max(res["a7"]) if res["a7"] else -1,
                                                                         E.DT))
    C.check(res["a8"] and max(res["a8"]) <= E.DT + 1e-3,
            "1. A8: how long the crossing holds against the true run's, largest difference {:.4f} s".format(max(res["a8"]) if res["a8"] else -1))

    # ---- 2. the rail ready (A1 to A6): the place when the rail can fire
    names = ("rail ready: aim error left-right, coarse", "rail ready: aim error left-right, fine", "rail ready: aim error up-down, coarse",
             "rail ready: aim error up-down, fine", "rail ready: the target's half width", "rail ready: the target's half height")
    inst = ("aim error left-right, coarse", "aim error left-right, fine", "aim error up-down, coarse", "aim error up-down, fine")
    view_at = (RB - perp * np.float32(HALF * 0.5) + np.array([0, 0, 4.0], np.float32)).astype(np.float32)
    for case, wpn, cool in (("a", RL, 0.0), ("b", RG, 0.0), ("c", RG, 1.0)):
        def setup(g_, wpn=wpn, cool=cool):
            g_.weapon[0] = wpn
            g_.cool[0] = cool
            g_.fire_cd[0] = 0.0
        rec = []
        for g_, o in run_scene(E, fresh(), RA, RB, perp, nfr, setup=setup, view_at=view_at):
            others_zero(WR, g_, bad_other)
            o["v"], o["k"] = cols(WR, g_, 0, RG, names)
            o["lead"] = float(g_.wrows[0, RG, WR.IX["seconds until it could fire"]]) * READY_CAP
            o["inst"] = np.array([g_.wrows[0, RG, WR.IX[nm]] for nm in inst])
            o["a78"] = cols(WR, g_, 0, RG, (WR.EX302_COLS[a7], WR.EX302_COLS[a7 + 1]))[0]
            rec.append(o)
        P = np.array([o["p"] for o in rec])
        errs, size_err, inst_err, leads = [], [], [], set()
        for f, o in enumerate(rec):
            L_ = int(round(o["lead"] / E.DT))
            if not o["vis"] or o["k"].min() < 0.5 or f + L_ >= len(rec) or f < 8:
                continue
            leads.add(round(o["lead"], 3))
            ey, ep, hw, hh = view_errs(o["eye"], o["yaw"], o["pitch"], P[f + L_])
            v = o["v"]
            errs.append(err_cols_diff(v[:4], ey, ep))
            size_err.append(max(abs(v[4] - min(hw / 2.0, 1.0)), abs(v[5] - min(hh / 2.0, 1.0))) * 2.0)
            if case == "b" and float((P[f] - view_at) @ perp) > 60.0:      # (he has run past the view's point, away from it)
                res["after"] += 1
                res["after_bad"] += int(not (o["a78"][0] == 1.0 and o["a78"][1] == 0.0))
            if case == "b":
                inst_err.append(float(np.abs(o["inst"] - v[:4]).max()))
        C.check(len(errs) > 5 and max(errs) <= 0.05, "2{}. {} in hand (the rail's seconds until it could fire {}): A1 to A4 on {} seen frames "
                "against the enemy's true place that many seconds on, largest difference {:.3f} degrees".format(
                    case, "the rocket launcher" if wpn == RL else "the rail", sorted(leads), len(errs), max(errs) if errs else -1))
        C.check(size_err and max(size_err) <= 0.05, "2{}. A5, A6: the box's half width and height there, largest difference {:.4f} "
                "degrees".format(case, max(size_err) if size_err else -1))
        if case == "b":
            C.check(res["after"] > 5 and res["after_bad"] == 0, "1. once he has run past his view's point, away from it ({} frames): A7 at "
                    "none (1) and A8 0 on every one (bad {})".format(res["after"], res["after_bad"]))
            C.check(inst_err and max(inst_err) <= 1e-5, "2b. the rail ready: A1 to A4 equal to the rail's own aim error columns (largest "
                    "difference {:.2e})".format(max(inst_err) if inst_err else -1))

    # ---- 3. out of sight (B1 to B9)
    g3 = E.new_game("campgrounds", 1, 81)
    g3.step(null(E, g3.n))
    B_hid = _hidden(E, g3, A)
    C.check(B_hid is not None, "a spawn out of his sight")
    bnames = ("where he appears: aim error left-right, coarse", "where he appears: aim error left-right, fine",
              "where he appears: aim error up-down, coarse", "where he appears: aim error up-down, fine")
    fnames = ("where he appears: floor point error left-right, coarse", "where he appears: floor point error left-right, fine",
              "where he appears: floor point error up-down, coarse", "where he appears: floor point error up-down, fine",
              "where he appears: rocket flight time to the floor point")
    yaw_tick = 37.0
    b_err, f_err, t_err, n3, nf, unknown_bad = [], [], [], 0, 0, 0
    for k in range(30):
        g3.w.reset(0, A, (0, 0, 0), 0.0)
        g3.w.reset(1, B_hid, (0, 0, 0), 0.0)
        g3.state = g3.w.state()
        yaw_d, pitch_d = _aim(g3, 0, B + np.array([0, 0, 4.0], np.float32))
        g3.yaw[0], g3.pitch[0] = yaw_d + 3.0 * np.sin(k), pitch_d + 1.0
        # the answer: the open line's far point, as a direction in his facing at a tick whose yaw was yaw_tick, a little off each frame
        eye = np.asarray(g3._eye(g3.state)[0], np.float64)
        tgt = np.asarray(B, np.float64) + np.array([0, 0, 10.0 + 4.0 * np.cos(k)])
        to = tgt - eye
        yr = np.radians(np.degrees(np.arctan2(to[1], to[0])) - yaw_tick)
        h = np.hypot(to[0], to[1])
        dvec = np.array([h * np.cos(yr), h * np.sin(yr), to[2]]) * (0.5 + k % 3)       # (any length)
        known = k % 10 != 9
        ans = dict(d=np.tile(dvec, (g3.n, 1)), yaw_tick=np.full(g3.n, yaw_tick), dist=np.full(g3.n, np.linalg.norm(to) / 1000.0),
                   known=np.full(g3.n, known), now=np.tile(tgt, (g3.n, 1)), half=np.tile(tgt, (g3.n, 1)), sd=np.full((g3.n, 2), 40.0), age=np.zeros(g3.n))
        g3.brain_next_in(ans)
        g3.step(null(E, g3.n))
        others_zero(WR, g3, bad_other)
        if g3.visible[0]:
            continue
        eye = np.asarray(g3._eye(g3.state)[0], np.float64)
        yaw_now, pitch_now = float(g3.yaw[0]), float(g3.pitch[0])
        dy = (yaw_tick + np.degrees(np.arctan2(dvec[1], dvec[0])) - ((yaw_now + 180.0) % 360.0 - 180.0) + 180.0) % 360.0 - 180.0
        dp = -np.degrees(np.arctan2(dvec[2], np.hypot(dvec[0], dvec[1]))) - pitch_now
        for w in (RG, RL):
            v, kk = cols(WR, g3, 0, w, bnames)
            if not known:
                unknown_bad += int(kk.max() != 0 or np.abs(v).max() != 0)
                continue
            n3 += 1
            b_err.append(max(err_cols_diff(v, dy, dp), 0.0 if kk.min() == 1.0 else 99.0))
        if not known:
            continue
        u = np.array([np.cos(np.radians(yaw_tick + np.degrees(np.arctan2(dvec[1], dvec[0])))) * np.hypot(dvec[0], dvec[1]),
                      np.sin(np.radians(yaw_tick + np.degrees(np.arctan2(dvec[1], dvec[0])))) * np.hypot(dvec[0], dvec[1]), dvec[2]])
        u = u / np.linalg.norm(u)
        entry = eye + u * (np.linalg.norm(to))
        top = (entry + np.array([0, 0, 16.0])).astype(np.float32)
        fr = float(g3.w.trace(top, top - np.array([0, 0, 1024.0], np.float32), mask=g3.sight)["fraction"])
        fz = top[2] - fr * 1024.0 if fr < 1.0 else entry[2] - 24.0
        fp = np.array([entry[0], entry[1], fz + 2.0])
        clear = float(g3.w.trace(eye.astype(np.float32), fp.astype(np.float32), mask=g3.sight)["fraction"]) >= 0.999
        v, kk = cols(WR, g3, 0, RL, fnames)
        if not clear:
            continue
        nf += 1
        tf = fp - eye
        fy = (np.degrees(np.arctan2(tf[1], tf[0])) - yaw_now + 180.0) % 360.0 - 180.0
        fpch = np.degrees(-np.arctan2(tf[2], np.hypot(tf[0], tf[1]))) - pitch_now
        f_err.append(max(err_cols_diff(v[:4], fy, fpch), 0.0 if kk.min() == 1.0 else 99.0))
        t_err.append(abs(v[4] * 2.0 - min(np.linalg.norm(tf) / 1000.0, 2.0)))
    C.check(n3 > 20 and max(b_err) <= 0.05, "3. B1 to B4 on the rail's and the rockets' rows ({} row-frames out of sight, the answer known): "
            "against the answer's direction from his view, largest difference {:.4f} degrees, known on every one".format(
                n3, max(b_err) if b_err else -1))
    C.check(nf > 10 and max(f_err) <= 0.05 and max(t_err) <= 0.001, "3. B5 to B9 on the rockets' row ({} frames with a clear line to the floor "
            "point): the floor point's turn and pitch, largest difference {:.4f} degrees; the flight time, {:.5f} s".format(
                nf, max(f_err) if f_err else -1, max(t_err) if t_err else -1))
    C.check(unknown_bad == 0, "3. the answer not known: B unknown and 0 on both rows (bad {})".format(unknown_bad))
    # the enemy in view: B unknown
    g3.w.reset(0, A, (0, 0, 0), 0.0)
    seen_bad = 0
    for k in range(20):
        g3.w.reset(0, A, (0, 0, 0), 0.0)
        g3.w.reset(1, B, (0, 0, 0), 0.0)
        g3.state = g3.w.state()
        g3.yaw[0], g3.pitch[0] = _aim(g3, 0, B + np.array([0, 0, 4.0], np.float32))
        g3.brain_next_in(ans)
        g3.step(null(E, g3.n))
        if g3.visible[0]:
            for w in (RG, RL):
                v, kk = cols(WR, g3, 0, w, bnames + fnames)
                seen_bad += int(kk.max() != 0 or np.abs(v).max() != 0)
    C.check(seen_bad == 0, "3. the enemy in his view: B unknown and 0 (bad {})".format(seen_bad))
    C.check(not bad_other, "4. on every frame of every scene the new columns and flags 0 on the rows their names do not name: bad {}".format(
        bad_other[:5]))
    C.finish()


if __name__ == "__main__":
    main()
