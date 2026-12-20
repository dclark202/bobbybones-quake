"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 2, "The splash spot"; CLAUDE.md rules 8 and 12) The rockets' row's columns S1 to S5 and the trigger's fourth rocket
fact hold what their names say. Feeds the decision: may ex_3.0_3's network read them?

    python -m tests.ex303.test_splash_spot [--maps campgrounds,bloodrun,toxicity,sinister] [--frames 1600] [--start folder]

A. Over recorded play (tests/ex303/splash_play.py: ex_3.0_3's start against 3.0d's end, his seats holding a loaded rocket launcher), every rocket the game's own:
  1. what a rocket aimed at the spot and leaving up to a few degrees off deals is at least 90% of a brute search's best (425 or 1,189 lines) on average: seen on the
     ground, in the air, hidden
  2. flown on the recorded play under 500 units it deals at least what the floor point does, on the ground and in the air, with less splash on himself; hidden, where
     it is told worth 20 or more, at least 12 a rocket, and more than the floor under the believed place
  3. it stands still enough to aim at: the median turn of its direction from frame to frame under 3 degrees
B. The same play, at moments across it:
  4. S3 (the worth) is the average over the places the enemy can be of what a rocket to the spot deals him, less 0.9 x his own splash: worked out here apart, 400
     rockets flown to places drawn at their weights and off by SPLASH_OFF, the game's splash rule: within 6 points on average, 15 on nine of ten
  5. S1, S2, S4, S5: his view turned by S1 and S2 (their scale undone) points at the spot; S5 of that view is S3 (and the fact after the turn the same, where the turn is
     the turn); his crosshair's own S5 is the worth of its line; S4 is the seconds until
     those rockets burst, on him or on the world, on average
  6. the surfaces: spots are found on the floor he stands by, on floors at another height (a ledge), on walls and on ceilings; every one is the first thing
     the line from his eye meets, and a rocket to one worth 5 or more hurts the enemy in some of the places he can be (the 400 rockets of 4) on 97 of 100 (a line
     that grazes an edge may pass it here and not there: a hundred-thousandth of a degree)
  7. an enemy in the air: one place at each moment, on his arc (gravity), no moves about him
  8. never a spot whose splash would kill him: the same moments with his health at 5 to 40 and no armor: the burst of every spot found leaves him alive
  9. a hidden enemy moved 300 units, crouched and at another health: not one number changes; nor where the brain has not answered in this life, or believed
     him 2.5 s ago or more: no spot and every column 0 and unknown
  10. S1 to S5 and their known flags are 0 on the other eight weapons' rows, and 0 and unknown without a loaded rocket launcher
  11. the group "splash places" of his seats: on exactly where the hidden enemy's spot is on a wall, a ceiling or a floor at another height, its direction the spot's"""
import argparse
import multiprocessing as mp_
import os
import pickle
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_ex303_from_30d")


def moments(mp, frames, start, out_path, seed=23):
    """B, one map -> the sums main judges"""
    import copy

    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    G = CheckGame(mp, 8, seed, os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt"))
    env, E = G.env, G.E
    import rocket_flight as RF
    import splash_spot as SS
    import weapon_rows as WR
    from inputs_weapon_choice import would_kill
    RL, n, rng = E.RL, env.n, np.random.default_rng(seed)
    his = np.arange(0, n, 2)
    ix = [WR.ADD_IX[c] for c in WR.ROCKET_SPOT + WR.ROCKET_PLACES]
    S1, S2, S3, S4, S5 = (WR.ADD_IX["rocket: " + c] for c in ("aim error to the splash spot left-right", "aim error to the splash spot up-down", "what the splash spot is worth",
                                                             "flight time to the splash spot", "what the spot under the crosshair is worth"))
    res = dict(worth=[], s1=[], s4=[], s5=[], cross=[], surface=np.zeros((2, 5), int), first=[], splashed=[], air=[0, 0], kills=[0, 0], moved=[0, 0], old=[0, 0], rows=[0, 0],
               none=[0, 0], places=[0, 0, 0], told=[])
    gap = float(np.log1p(45.0))

    def undo(x):
        return np.sign(x) * 2.0 * (np.exp(np.abs(x) * gap) - 1.0)

    def again(F, change):
        """splash_spots once more from this frame's state, the game changed by `change()` and put back"""
        keep = {k: copy.deepcopy(getattr(env, k)) for k in ("sp_kept", "state", "hp", "armor", "duck", "v02_bt_now", "bn_known")}
        had = env.sp_frame, env.sp
        env.sp_kept = copy.deepcopy(before)
        change()
        out = env.splash_spots(copy.copy(F))
        sp = env.sp
        for k, v in keep.items():
            setattr(env, k, v)
        env.sp_frame, env.sp = had
        return out, sp
    before = None
    obs0 = env._weapon_rows

    def rows(F):
        nonlocal before
        before = copy.deepcopy(env.__dict__.get("sp_kept"))
        return obs0(F)
    env._weapon_rows = rows
    for t in range(frames):
        armed = rng.random(len(his)) < 0.9
        env.has[his, RL], env.ammo[his, RL] = armed, np.where(armed, 20.0, 0.0)
        G.step()
        if t < 8 or t % 3:
            continue
        F, R, A, K = env._rk_F, env.sp_frame[1], env.wrows_add, env.wrows_known
        others = [w for w in range(9) if w != RL]
        k_ = [WR.WIDTH + c for c in ix]
        res["rows"][0] += 1
        res["rows"][1] += int((A[:, others][:, :, ix] != 0).any() or (K[:, others][:, :, k_] != 0).any())
        bare = ~np.asarray(env.has[:n, RL], bool) | (env.hp[:n] <= 0)
        res["none"][0] += int(bare.sum())
        res["none"][1] += int((A[bare][:, RL, ix] != 0).any(1).sum() + (K[bare][:, RL, k_] != 0).any(1).sum())
        P = env.sp
        # 11. the splash places
        g = G.groups["splash places"]
        hold = np.asarray(env.weapon[:n]) == RL
        for i in his:
            if hold[i] and R["has"][i] and R["hidden"][i]:
                on = env.burst_on(R["point"][i], R["middle"][i][2:3] - 28.0)[0] >= 2
                res["places"][0] += int(on)
                res["places"][1] += int((g[i, 0] > 0) != on)
                if on:
                    to = R["point"][i] - P["eye"][R["row"][i]]
                    turn = (np.degrees(np.arctan2(to[1], to[0])) - float(env.yaw[i]) + 180.0) % 360.0 - 180.0
                    res["places"][2] += int(abs(np.clip(turn / 30.0, -1, 1) - g[i, 1]) > 0.02 and abs(turn) < 170)
            elif hold[i]:
                res["places"][1] += int(g[i, 0] > 0)
        if R["hidden"].any():                                # 9.
            hid = np.nonzero(R["hidden"])[0]
            foe = np.asarray(F.enemy)[hid]

            def shift():
                env.state = np.array(env.state)
                env.state[foe, :3] += np.array([300.0, -300.0, 64.0])
                env.duck[foe] = ~np.asarray(env.duck[foe], bool)
                env.hp[foe] = 7.0
                # (his own numbers stay: a pair both of whose seats are hidden from each other is left out)
            both = np.isin(hid, foe)
            same, _ = again(F, lambda: None)
            o, _ = again(F, shift)
            ok = ~both
            res["moved"][0] += int(ok.sum())
            res["moved"][1] += int(sum(not all(np.array_equal(same[k][i], o[k][i]) for k in ("has", "places", "point", "worth", "flight_s", "middle")) for i in hid[ok]))
            for ch in (lambda: env.v02_bt_now.__setitem__(hid, 2.5), lambda: env.bn_known.__setitem__(hid, False)):
                o, _ = again(F, ch)
                res["old"][0] += len(hid)
                res["old"][1] += int((o["has"][hid] | o["places"][hid]).sum())
        hp = rng.integers(5, 41, n).astype(np.float64)       # 8.

        def weak():
            env.hp[:n] = np.where(env.hp[:n] > 0, hp, env.hp[:n])
            env.armor[:n] = 0.0
            env.sp_kept["has"][:] = False
        o, sp = again(F, weak)
        s_ = np.nonzero(o["has"])[0]
        if len(s_):
            e_ = np.asarray(F.eye, np.float64)[s_]
            w_ = o["point"][s_] - e_
            w_ /= np.linalg.norm(w_, axis=1, keepdims=True)
            at = RF.snap_towards(o["point"][s_] + 0.5 * w_, e_ + 14.0 * w_)      # (the whole unit the game bursts it at)
            _, p, reached = RF.splash_on(env.w, env.sight, at.astype(np.float32), np.asarray(F.pos, np.float32)[s_], np.asarray(env.duck[:n], bool)[s_])
            p = np.where(reached, RF.taken_points(p, True), 0.0)
            res["kills"][0] += int((p > 0).sum())
            res["kills"][1] += int((would_kill(hp[s_], np.zeros(len(s_)), p, float(E.ARMOR_ABSORB)) & (p > 0)).sum())
        if t % 9:
            continue
        for i in np.nonzero(R["has"])[0]:
            i = int(i)
            row = int(R["row"][i])
            eye, at, worth = P["eye"][row], R["point"][i], float(R["worth"][i])
            to = at - eye
            dist = float(np.linalg.norm(to))
            way = to / dist
            Q, T, W = P["Q"][row], P["T"][row], P["W"][row]
            # 6. the surface
            kind = int(R["hidden"][i])
            sf = int(env.burst_on(at, R["middle"][i][2:3] - (28.0 if not P["duck"][row] else 20.0))[0])
            res["surface"][kind, sf] += 1
            res["first"].append(float(np.asarray(env.w.lines(eye[None].astype(np.float32), (at - way * 1.0)[None].astype(np.float32), mask=env.sight))[0]))
            # 4. the worth, worked out apart: places drawn, off by SPLASH_OFF, what a rocket there deals
            m = 400
            j = rng.choice(len(W), m, p=W)
            off = rng.normal(0.0, 1.0, (m, 3)) * np.array([SS.OFF_SIDE, SS.OFF_SIDE, SS.OFF_UP])
            wall = float(env.w.lines(eye[None].astype(np.float32), (eye + way * 8192.0)[None].astype(np.float32), mask=env.sight)[0]) * 8192.0
            dealt, own = np.zeros(m), np.zeros(m)
            places = lambda s: np.stack([np.interp(np.clip(s, T[0], T[2]), T, Q[:, jj, a]) for jj, a in ((jj, a) for jj in range(6) for a in range(3))]).reshape(6, 3)   # noqa: E731
            end = places(max(0.0, (wall - 31.0) / 1000.0))[j]
            top = 16.0 if P["duck"][row] else 32.0
            near_s = {int(jj): max(0.0, (float(np.linalg.norm(Q[1, jj] - eye)) - 31.0) / 1000.0) for jj in np.unique(j)}
            meet = np.stack([places(near_s[int(jj)])[jj] for jj in j]) + off
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (meet + np.array([-15, -15, -24.0]) - eye) / way, (meet + np.array([15, 15, top]) - eye) / way
            nr, fr = np.nanmax(np.minimum(a, b), 1), np.nanmin(np.maximum(a, b), 1)
            hit = (nr <= fr) & (fr > 0) & (np.maximum(nr, 0) < wall)
            burst = eye + way * (wall - 1.0)
            _, pts, reached = RF.splash_on(env.w, env.sight, np.repeat(burst[None], m, 0).astype(np.float32), end.astype(np.float32), np.full(m, bool(P["duck"][row])))
            dealt = np.where(hit, 100.0, np.where(reached, pts, 0.0))
            where = np.where(hit[:, None], eye + way * np.maximum(nr, 0)[:, None], burst)
            _, pts, reached = RF.splash_on(env.w, env.sight, where.astype(np.float32), np.repeat(P["pos"][row][None], m, 0).astype(np.float32), np.full(m, bool(P["own_duck"][row])))
            own = np.where(reached, RF.taken_points(pts, True), 0.0)
            res["worth"].append(worth - (dealt - 0.9 * own).mean())
            if worth >= 5.0:
                res["splashed"].append(bool(dealt.mean() > 0))
            # 5. the view turned by S1, S2
            turn, up = undo(float(A[i, RL, S1])), undo(float(A[i, RL, S2]))
            yaw, pit = float(env.yaw[i]), float(env.pitch[i])
            e_turn = (np.degrees(np.arctan2(way[1], way[0])) - yaw + 180) % 360 - 180
            e_up = np.degrees(np.arctan2(-way[2], np.hypot(way[0], way[1]))) - pit
            if abs(e_turn) < 88 and abs(e_up) < 88:
                res["s1"].append(max(abs(abs(turn) - abs(e_turn)), abs(abs(up) - abs(e_up))))
                v = float(env.spot_along(np.array([i]), np.array([yaw + e_turn]), np.array([pit + e_up]))[0])
                af = float(env.rocket_after(np.array([i]), np.array([e_turn]), np.array([e_up]))[0, 3])
                res["s5"].append(max(abs(v - float(A[i, RL, S3])) if worth <= 100 else 0.0, abs(v - af)))
            res["s4"].append(abs(float(A[i, RL, S4]) - min(1.0, np.maximum((np.where(hit, np.maximum(nr, 0), wall) - 31.0) / 1000.0, 0.025).mean())))
            c = float(env.spot_worth(np.array([row]), SS.way_of(np.radians([yaw]), np.radians([pit])))["worth"][0]) / 100.0
            res["cross"].append(abs(float(A[i, RL, S5]) - c))
            if not kind and env._enemy_as_seen["air"][i]:    # 7.
                z = Q[:, 0, 2]
                bend = z[0] - 2 * z[1] + z[2]
                res["air"][0] += 1
                still = np.linalg.norm(Q[2, 0, :2] - Q[1, 0, :2]) < 1e-6 or abs(bend + 8.0) > 1.0   # (he lands on the way, or meets a wall)
                res["air"][1] += int(not (W[0] == 1.0 and np.allclose(Q[:, 1:], Q[:, :1]) and (still or abs(bend + 8.0) <= 1.0)))
                res["told"].append(abs(bend + 8.0) <= 1.0)
    pickle.dump(res, open(out_path, "wb"))


def main():
    import numpy as np
    from tests.ex303 import splash_play as SP
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="campgrounds,bloodrun,toxicity,sinister")
    ap.add_argument("--frames", type=int, default=1600)
    ap.add_argument("--start", default=os.path.join(C.main_checkout(), START))
    o = ap.parse_args()
    C.setup()
    tmp, ctx, maps = tempfile.mkdtemp(prefix="splash_"), mp_.get_context("spawn"), o.maps.split(",")
    jobs = [ctx.Process(target=SP.play, args=(m, o.frames, os.path.join(tmp, "a_" + m), o.start)) for m in maps]
    jobs += [ctx.Process(target=moments, args=(m, o.frames, o.start, os.path.join(tmp, "b_" + m))) for m in maps]
    for p in jobs:
        p.start()
    for p in jobs:
        p.join()
    A = [pickle.load(open(os.path.join(tmp, "a_" + m), "rb")) for m in maps]
    rows, steps = [r for d in A for r in d["rows"]], np.concatenate([d["steps"] for d in A])
    share, flown = {}, {}
    for k, nm in enumerate(SP.KINDS):
        R = [r for r in rows if r["kind"] == k and r["brute"] >= 5.0]
        share[nm] = (len(R), float(np.mean([r["steady"] for r in R]) / np.mean([r["brute"] for r in R])))
        R = [r for r in rows if r["kind"] == k and r["true"] < 500 and all(v is not None for v in r["shots"].values()) and (k < 2 or r["worth"] >= 20)]
        flown[nm] = {"moments": len(R)}
        for a, an in enumerate(SP.AIMS):
            v = [r["shots"].get(a) or (0.0, False, 0.0) for r in R]
            flown[nm][an] = dict(dealt=round(float(np.mean([x[0] for x in v])), 1), hits=round(float(np.mean([x[0] > 0 for x in v])), 2), own=round(float(np.mean([x[2] for x in v])), 1))
        print("   {} under 500 units: {}".format(nm, flown[nm]), flush=True)
    C.check(all(n >= 100 and s >= 0.9 for n, s in share.values()), "1. what a rocket aimed at the spot deals, off by his hand, over the brute search's best: {}".format({k: (n, round(s, 3)) for k, (n, s) in share.items()}))
    sp, fl = SP.AIMS[0], SP.AIMS[1]
    g, a, h = (flown[k] for k in SP.KINDS)
    C.check(g[sp]["dealt"] >= g[fl]["dealt"] and a[sp]["dealt"] >= a[fl]["dealt"] and g[sp]["own"] <= g[fl]["own"] and a[sp]["own"] <= a[fl]["own"] and h[sp]["dealt"] >= 12.0 and h[sp]["dealt"] > h[fl]["dealt"],
            "2. flown: on the ground {} a rocket (the floor point {}), in the air {} ({}), hidden and told 20 or more {} ({})".format(
                g[sp]["dealt"], g[fl]["dealt"], a[sp]["dealt"], a[fl]["dealt"], h[sp]["dealt"], h[fl]["dealt"]))
    md = [float(np.median(steps[steps[:, 0] == k, 1])) for k in (0, 1)]
    over = [float((steps[steps[:, 0] == k, 1] > 5.0).mean()) for k in (0, 1)]
    C.check(max(md) < 3.0, "3. its direction turns {:.1f} degrees a frame seen, {:.1f} hidden (medians; over 5 degrees on {:.0%} and {:.0%}; the enemy's likeliest place itself {:.1f} and {:.1f})".format(
        *md, *over, *(float(np.median(steps[steps[:, 0] == k, 2])) for k in (0, 1))))
    B = [pickle.load(open(os.path.join(tmp, "b_" + m), "rb")) for m in maps]
    cat = lambda k: np.concatenate([np.asarray(b[k], float) for b in B])   # noqa: E731
    tot = lambda k: np.sum([b[k] for b in B], 0)             # noqa: E731
    w = cat("worth")
    C.check(len(w) > 300 and np.abs(w).mean() < 6.0 and np.percentile(np.abs(w), 90) < 15.0, "4. S3 against 400 rockets drawn over the places at {} moments: off by {:.1f} on average ({:+.1f} mean, "
            "{:.1f} at nine of ten)".format(len(w), np.abs(w).mean(), w.mean(), np.percentile(np.abs(w), 90)))
    s1, s5, s4, cr = cat("s1"), cat("s5"), cat("s4"), cat("cross")
    C.check(len(s1) > 300 and s1.max() < 0.1 and np.percentile(s5, 99) < 0.06 and s4.mean() < 0.02 and np.percentile(s4, 95) < 0.06 and cr.max() < 1e-4, "5. S1, S2 turn his view to the spot within {:.3f} degrees, S5 there is S3 within {:.3f} "
            "(99 of 100), S4 the 400 rockets' mean flight within {:.3f} s on average, {:.3f} (95 of 100), the crosshair's own S5 within {:.1e} ({} moments)".format(s1.max(), np.percentile(s5, 99), s4.mean(), np.percentile(s4, 95), cr.max(), len(s1)))
    sf = tot("surface")
    first, hit = cat("first"), cat("splashed")
    C.check((sf.sum(0)[1:] >= 5).all() and first.min() >= 0.999 and hit.mean() >= 0.97, "6. spots on the floor he stands by, another height, a wall, a ceiling: seen {}, hidden {}; the first thing the line meets on all ({:.4f}); some of the "
            "400 rockets hurt him on {:.0%}".format(sf[0][1:].tolist(), sf[1][1:].tolist(), first.min(), hit.mean()))
    air = tot("air")
    C.check(air[0] > 50 and air[1] == 0 and cat("told").sum() >= 20, "7. {} moments of an enemy in the air: one place, on his arc ({} falling all the way, the others landed or "
            "met a wall first), wrong {}".format(air[0], int(cat("told").sum()), air[1]))
    kl = tot("kills")
    C.check(kl[0] > 50 and kl[1] == 0, "8. of {} spots whose burst reaches himself at 5 to 40 health, {} would kill him".format(kl[0], kl[1]))
    mv, old = tot("moved"), tot("old")
    C.check(mv[0] > 300 and mv[1] == 0 and old[1] == 0, "9. {} moments of a hidden enemy moved, crouched, hurt: {} changed a number; an old belief or no answer of the brain: {} spots of {}".format(mv[0], mv[1], old[1], old[0]))
    rw, no = tot("rows"), tot("none")
    C.check(rw[1] == 0 and no[0] > 100 and no[1] == 0, "10. other weapons' rows not 0 on {} of {} frames; without a loaded launcher not 0 on {} of {}".format(rw[1], rw[0], no[1], no[0]))
    pl = tot("places")
    C.check(pl[0] >= 10 and pl[1] == 0 and pl[2] == 0, "11. the group \"splash places\": on at {} moments with the spot on a wall, ledge or ceiling, wrong on {}, its direction wrong on {}".format(*pl))
    C.finish()


if __name__ == "__main__":
    main()
