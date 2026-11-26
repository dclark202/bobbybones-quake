"""2.3b: the races of RACE_B in the simulator, tested (BUILD.md "Tests"; docs/runs/2.3/2.3b/CARD.md changes 2, 3, 5, 6, 7):
  pay     on a racing seat's frames only the terms race, progress and dmg_taken pay (every other term exactly 0) and the frame's pay is their sum;
          on every other frame race and progress are exactly 0 (RACE_P 0.5 with whole games, random keys); IN THE AIR the progress term is exactly 0
          on every frame a racing seat ends in the air without reaching the destination (the remaining time held at its take-off value)
  finish  THE PAY'S ACCOUNTS: a seat carried along the walker's way frame by frame (placed on each point of it in turn, then on the destination) from a
          course's start: the course's pay summed (race + progress) against A x K x (R - T), T his time; with no reference (R = W, K = 1) and with a
          reference file at R = 0.8 W (K = 1.25). And ANY FINISH BEATS ANY DEATH OR TIME-OUT: on every course of the list, the worst finish (at the
          limit's last frame) against the best death (on the destination's doorstep: all the progress, the clock to the limit)
  draws   at each course's start: speed 0 .. 600, pitch 0 .. 89; a rocket course: the rocket launcher in hand with 10 rockets, the gauntlet and the
          machine gun beside it, health 100 .. 200, armor 0 .. 150; every other course: the machine gun in hand, the gauntlet, health 100, armor 0, no
          plasma; the courses drawn by their weights (a named jump 5 x a course's)
  farm    from rest at the start of courses near a ledge (a drop of 64 units or more within 96 units): STANDING, JUMPING IN PLACE (jump held 4
          frames of every 16), CIRCLING (forward with the view turning), OFF A LEDGE AND BACK (forward until he has dropped 48 units or more, then carried back
          to the start, then standing), DYING AT ONCE (health 1, the rocket launcher at his feet, fired): each for the whole course (to its end); the
          course's pay summed (race + progress + dmg_taken). PASS: none nets above 0 and dying nets the least of all on each course
  ref     the reference file: written with R for some courses (version 7), read at the simulator's start (K = W / R at those courses' starts, W
          elsewhere), written again (version 8, other times): read again (the reads counted, the version summed) and the new K used
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3b/race_test.py [pay|finish|draws|farm|ref|all] [--out f.json]"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
A_TEST = 0.7                                                  # (the tests' A: any value above 0; not the run's)


def cmd_env(path, root):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", root).replace("%~dp0..\\..\\..\\..", root)
    return out


def setup(extra):
    root = os.environ.get("QLBOT_ROOT") or ROOT
    ev = cmd_env(os.path.join(HERE, "train.cmd"), root)
    ev.update(cmd_env(os.path.join(HERE, "aim2_env.cmd"), root))
    ev.update(RACE_REF="", RACE_LOG="0", RACE_LOG_DIR="", RACE_A=str(A_TEST))
    ev.update(extra)
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import duel_env_ffa as E
    return E


def env_of(E, mp, matches=8, seed=3):
    data = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps")
    env = E.DuelEnv(os.path.join(data, mp + ".bsp"), n_matches=matches, seed=seed, loadout="all", nav=os.path.join(data, "nav_{}_sim.json".format(mp)))
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    env.round_t[:] = 1e9
    return env


def idle(E, env):
    a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
    a[:, 0], a[:, 1] = 1, 1                                   # (forward and side keys at "none")
    a[:, 3], a[:, 4] = int(np.abs(E.TURN).argmin()), int(np.abs(E.PITCH).argmin())
    return a


def t_pay(out):
    E = setup({"RACE_P": "0.5"})
    PT = list(E.PAY_TERMS)
    keep = [PT.index(k_) for k_ in ("race", "progress", "dmg_taken")]
    rp = [PT.index("race"), PT.index("progress")]
    ip = PT.index("progress")
    res = {}
    for mp in ("aerowalk", "campgrounds", "bloodrun"):
        env = env_of(E, mp)
        rng = np.random.default_rng(7)
        worst_other, worst_sum, game_race, n_race, n_game, air_n, air_worst = 0.0, 0.0, 0.0, 0, 0, 0, 0.0
        for t in range(2400):
            rc_ = np.repeat(env.rc_m, env.n // env.M)[:env.n].copy()     # (the matches racing on the frame about to be played)
            leg0 = env.rc_leg[:env.n].copy()
            act = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
            o, r, d, info = env.step(act)
            P = np.asarray(info["pay_terms"], np.float64)
            oth = np.delete(P, keep, axis=1)
            if rc_.any():
                worst_other = max(worst_other, float(np.abs(oth[rc_]).max()))
                worst_sum = max(worst_sum, float(np.abs(P[rc_][:, keep].sum(1) - np.asarray(r, np.float64)[rc_]).max()))
                n_race += int(rc_.sum())
                air_ = rc_ & (env.w.state()[:env.n, 6] < 0.5) & (env.rc_leg[:env.n] == leg0) & (leg0 >= 0) & np.repeat(env.rc_m, env.n // env.M)[:env.n]
                if air_.any():                                # (in the air, the same course going on: no progress pay)
                    air_n += int(air_.sum())
                    air_worst = max(air_worst, float(np.abs(P[air_, ip]).max()))
            if (~rc_).any():
                game_race = max(game_race, float(np.abs(P[~rc_][:, rp]).max()))
                n_game += int((~rc_).sum())
        R = env.stats["race"]
        res[mp] = dict(race_frames=n_race, other_frames=n_game, other_terms_on_race_frames_max_abs=worst_other,
                       race_pay_minus_sum_of_three_max=worst_sum, race_and_progress_on_other_frames_max_abs=game_race,
                       air_frames=air_n, progress_in_the_air_max_abs=air_worst,
                       stretches=int(R[0]), courses=int(R[2]), finished=int(R[3]), died=int(R[6]), lava=int(R[27]), timed_out=int(R[5]))
        print("pay {}: {}".format(mp, json.dumps(res[mp])), flush=True)
    ok = all(v["other_terms_on_race_frames_max_abs"] == 0.0 and v["race_and_progress_on_other_frames_max_abs"] == 0.0 and v["race_pay_minus_sum_of_three_max"] < 1e-5
             and v["race_frames"] > 0 and v["other_frames"] > 0 and v["air_frames"] > 0 and v["progress_in_the_air_max_abs"] == 0.0 for v in res.values())
    out["pay"] = dict(res, passed=ok)
    return ok


def course_pay(E, env, i, n_frames, act_fn, before=None):
    """seat i on its course: n_frames frames (or until the course ends): the pay of race, progress and dmg_taken summed -> (sum, frames, how it ended)"""
    PT = list(E.PAY_TERMS)
    k3 = [PT.index(k_) for k_ in ("race", "progress", "dmg_taken")]
    leg0, tot, fr = int(env.rc_leg[i]), 0.0, 0
    R = env.stats["race"]
    c0 = R[[3, 5, 6, 27]].copy()
    TAKEOFF[0], gr0, LAST_T[0] = 0, bool(env.w.state()[i, 6] > 0.5), float(env.rc_phi[i])
    for t in range(n_frames):
        if before is not None:
            before(t)
        o, r, d, info = env.step(act_fn(t))
        P = np.asarray(info["pay_terms"], np.float64)
        tot += float(P[i, k3].sum())
        fr += 1
        g1 = bool(env.w.state()[i, 6] > 0.5)
        TAKEOFF[0] += int(gr0 and not g1 and env.w.state()[i, 5] > 100.0)
        gr0 = g1
        dc_ = R[[3, 5, 6, 27]] - c0
        if dc_.any():
            return tot, fr, ("lava" if dc_[3] > 0 else "finished" if dc_[0] > 0 else "timed out" if dc_[1] > 0 else "died")
        if int(env.rc_leg[i]) != leg0:
            return tot, fr, "cut"
        LAST_T[0] = float(env.rc_phi[i])                      # (the remaining time as paid, before the frame that ends the course)
    return tot, fr, "running"


TAKEOFF, LAST_T = [0], [0.0]


def only_seat(env, i):
    for j_ in range(env.n):                                   # (the other seats: no course, standing)
        if j_ != i:
            env.rc_leg[j_] = -1


def t_finish(out):
    ref_ = os.path.join(tempfile.mkdtemp(prefix="fin23b_"), "ref.json")
    rows = []
    for mode in ("no reference", "reference 0.8 W"):
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "_finish1", mode, ref_], capture_output=True, text=True, creationflags=NOWIN,
                            env=dict(os.environ))
        if r_.returncode != 0:
            print(r_.stdout[-2000:] + r_.stderr[-2000:], flush=True)
            out["finish"] = dict(passed=False, error=(r_.stdout + r_.stderr)[-1500:])
            return False
        rows += json.loads(r_.stdout.strip().splitlines()[-1])
    for x_ in rows:
        print("finish {map} course {leg} ({kind}), {mode}: T {T:.3f} s, W {W:.3f}, R {R:.3f}, K {K:.4f}: summed {summed:.6f}, A K (R - T) {want:.6f}, "
              "gap {gap:.2e}".format(**x_), flush=True)
    gap = max(x_["gap"] for x_ in rows)
    # any finish against any death or time-out, on every course of the list (the formula: progress telescopes to A (W - T at the end))
    legs = json.load(open(os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]
    worst_margin, n_ = np.inf, 0
    for mp_, d_ in legs.items():
        for L_ in d_["legs"]:
            W_ = L_["W"] if L_["W"] is not None else float(np.linalg.norm(np.subtract(L_["d"], L_["s"]))) / 320.0
            lim_ = min(25.0, max(6.0, 2.0 * W_))
            for Rf_ in (0.5, 1.0, 2.0):                      # (a reference at half, at, at twice the walker's)
                K_ = 1.0 / Rf_
                fin_ = A_TEST * (W_ - K_ * (lim_ - 0.025))    # (the slowest finish: on the limit's last frame)
                die_ = A_TEST * (W_ - 0.0) - A_TEST * K_ * lim_   # (the best death: on the doorstep, every second of progress kept)
                worst_margin = min(worst_margin, fin_ - die_)
                n_ += 1
    ok = gap < 1e-4 and len(rows) >= 8 and worst_margin > 0.0
    out["finish"] = dict(rows=rows, gap_max=gap, finish_minus_death_min=worst_margin, cases=n_, passed=bool(ok))
    print("finish: the identity's largest gap {:.2e} over {} courses; any finish against any death or time-out: the smallest margin {:.5f} (A x K x one "
          "frame at the least) over {} cases: {}".format(gap, len(rows), worst_margin, n_, "PASS" if ok else "FAIL"), flush=True)
    return ok


def finish1(mode, ref_):
    sys.path.insert(0, os.path.join(ROOT, "tools", "run"))
    import race_legs as RL_
    extra = {"RACE_ALL": "1", "RACE_FIX": "1", "RACE_REPS": "1"}
    legs = json.load(open(os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]
    if mode != "no reference":
        doc = {"version": 3, "maps": {}}
        for mp in ("campgrounds", "toxicity"):
            doc["maps"][mp] = {}
            for l_, L_ in enumerate(legs[mp]["legs"]):
                W_ = L_["W"] if L_["W"] is not None else float(np.linalg.norm(np.subtract(L_["d"], L_["s"]))) / 320.0
                doc["maps"][mp][str(l_)] = 0.8 * W_
        json.dump(doc, open(ref_, "w", encoding="utf-8"))
        extra["RACE_REF"] = ref_
    E = setup(extra)
    rows = []
    for mp in ("campgrounds", "toxicity"):
        env = env_of(E, mp, matches=2)
        env.step(idle(E, env))
        R = env.route
        picks = [[l_ for l_, L_ in enumerate(env.rc_legs) if L_["W"] is not None and L_["kind"] == k_][j_] for k_ in (0, 1, 2, 3) for j_ in (0, 7)]   # (two of each kind the walker can do)
        for l_ in picks:
            i = 0
            env.rc_fixq = l_
            env._rc_leg(i)
            only_seat(env, i)
            L_ = env.rc_legs[l_]
            a_ = int(R.locate(np.asarray(L_["s"], np.float32)[None])[0])
            b_ = int(R.locate(np.asarray(L_["d"], np.float32)[None])[0])
            pa_ = RL_.walk_path(R, a_, b_)
            pts = [R.nodes[p_] for p_, _ in pa_[1:]] + [np.asarray(L_["d"], np.float32)]
            K0, W0 = float(env.rc_K[i]), float(L_["Wb"])
            Rr = W0 / K0

            def before(t, pts=pts, i=i):
                p_ = pts[min(t, len(pts) - 1)]
                env.w.reset(i, (float(p_[0]), float(p_[1]), float(p_[2])), (0.0, 0.0, 0.0), float(env.yaw[i]))
                env.state = env.w.state()
            tot, fr, how = course_pay(E, env, i, len(pts) + 40, lambda t: idle(E, env), before=before)
            T_ = fr * E.DT
            want = A_TEST * K0 * (Rr - T_)
            rows.append(dict(map=mp, leg=l_, kind=E.RC_KIND[L_["kind"]] if L_["kind"] != 2 else "rocket", mode=mode, how=how, frames=fr, T=T_, W=W0, R=Rr, K=K0,
                             summed=tot, want=want, gap=abs(tot - want)))
    print(json.dumps(rows))


def t_draws(out):
    E = setup({"RACE_ALL": "1"})
    rows = []
    for mp in ("toxicity", "aerowalk", "campgrounds"):
        env = env_of(E, mp, matches=16)
        orig = env._rc_leg

        def rec(i, env=env, orig=orig, mp=mp):
            orig(i)
            if env.rc_leg[i] >= 0:
                s = env.w.state()
                L_ = env.rc_legs[int(env.rc_leg[i])]
                rows.append(dict(map=mp, kind=L_["kind"], named=L_["kind"] == 4, speed=float(np.hypot(s[i, 3], s[i, 4])), pitch=float(env.pitch[i]),
                                 hp=float(env.hp[i]), armor=float(env.armor[i]), hand=int(env.weapon[i]), rl=float(env.ammo[i, E.RL]),
                                 owned=sorted(int(w_) for w_ in np.nonzero(env.has[i])[0]), pg=bool(env.has[i, E.PG])))
        env._rc_leg = rec
        rng = np.random.default_rng(1)
        for t in range(1600):
            env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    rk_ = [r_ for r_ in rows if r_["kind"] == 2]
    ot_ = [r_ for r_ in rows if r_["kind"] != 2]
    f_ = lambda rr, n_: np.array([r_[n_] for r_ in rr], np.float64)   # noqa: E731
    by_ = {k_: sum(1 for r_ in rows if r_["kind"] == j_) for j_, k_ in enumerate(("item", "floor", "rocket", "long", "named"))}
    nm_ = {mp: (sum(1 for r_ in rows if r_["map"] == mp and r_["named"]), sum(1 for r_ in rows if r_["map"] == mp)) for mp in ("aerowalk", "campgrounds", "toxicity")}
    res = dict(courses=len(rows), by_kind=by_, named_by_map={k_: "{} of {}".format(*v_) for k_, v_ in nm_.items()},
               speed=[round(float(f_(rows, "speed").min()), 1), round(float(f_(rows, "speed").max()), 1)],
               pitch=[round(float(f_(rows, "pitch").min()), 1), round(float(f_(rows, "pitch").max()), 1)],
               rocket=dict(n=len(rk_), hp=[round(float(f_(rk_, "hp").min()), 1), round(float(f_(rk_, "hp").max()), 1)],
                           armor=[round(float(f_(rk_, "armor").min()), 1), round(float(f_(rk_, "armor").max()), 1)],
                           hand_rl=bool(all(r_["hand"] == E.RL for r_ in rk_)), rockets=sorted({r_["rl"] for r_ in rk_}),
                           owned=sorted({tuple(r_["owned"]) for r_ in rk_})),
               other=dict(n=len(ot_), hp=sorted({r_["hp"] for r_ in ot_}), armor=sorted({r_["armor"] for r_ in ot_}),
                          hand_mg=bool(all(r_["hand"] == E.MG for r_ in ot_)), owned=sorted({tuple(r_["owned"]) for r_ in ot_})),
               plasma_ever=bool(any(r_["pg"] for r_ in rows)))
    ok = (0 <= res["speed"][0] and res["speed"][1] <= 601 and res["speed"][1] > 450 and 0 <= res["pitch"][0] and res["pitch"][1] <= 89.0
          and 100 <= res["rocket"]["hp"][0] and res["rocket"]["hp"][1] <= 200 and 0 <= res["rocket"]["armor"][0] and res["rocket"]["armor"][1] <= 150
          and res["rocket"]["hand_rl"] and res["rocket"]["rockets"] == [10.0] and res["rocket"]["owned"] == [tuple(sorted((E.G, E.MG, E.RL)))]
          and res["other"]["hp"] == [100.0] and res["other"]["armor"] == [0.0] and res["other"]["hand_mg"] and res["other"]["owned"] == [tuple(sorted((E.G, E.MG)))]
          and not res["plasma_ever"] and nm_["aerowalk"][0] > 0 and nm_["campgrounds"][0] > 0 and nm_["toxicity"][0] == 0)
    print("draws: {}".format(json.dumps(res)), flush=True)
    out["draws"] = dict(res, passed=bool(ok))
    return ok


def t_farm(out):
    E = setup({"RACE_ALL": "1", "RACE_FIX": "1", "RACE_REPS": "1"})
    res = []
    for mp in ("aerowalk", "campgrounds", "bloodrun", "toxicity"):
        env = env_of(E, mp, matches=4)
        env.step(idle(E, env))
        near = []
        for l_, L_ in enumerate(env.rc_legs):                # (courses whose start is near a ledge: a drop of 64 units or more within 96 units)
            p_ = np.asarray(L_["s"], np.float32)
            pts = np.array([[p_[0] + 96 * np.cos(a_), p_[1] + 96 * np.sin(a_), p_[2]] for a_ in np.linspace(0, 2 * np.pi, 12, endpoint=False)], np.float32)
            fr_ = env.w.rays(pts, np.array([[0, 0, -1.0]], np.float32), 512.0)[:, 0]
            if (fr_ * 512.0 > 24.0 + 64.0).any() and L_["kind"] != 4:
                near.append((l_, float(np.arctan2(*(pts[int(np.argmax(fr_))] - p_)[[1, 0]]))))
        pick = near[:: max(1, len(near) // 3)][:3]
        for l_, ledge_yaw in pick:
            for mode in ("stand", "jump", "circle", "ledge", "die"):
                i = 0
                env.rc_fixq = l_
                env._rc_leg(i)
                only_seat(env, i)
                p0_ = env.w.state()[i, :3].copy()
                yaw0 = float(np.degrees(ledge_yaw)) if mode == "ledge" else float(env.yaw[i])
                env.w.reset(i, tuple(float(x_) for x_ in p0_), (0.0, 0.0, 0.0), yaw0)    # (at rest, level)
                env._fresh(i, yaw0)
                env.pitch[i] = 89.0 if mode == "die" else 0.0
                env.state = env.w.state()
                if mode == "die":                             # (health 1, the rocket launcher at his feet: his own blast kills him)
                    env.hp[i], env.armor[i] = 1.0, 0.0
                    env.has[i, E.RL], env.ammo[i, E.RL], env.weapon[i] = True, 10.0, E.RL
                    env.cool[i], env.fire_cd[i] = 0.0, 0.0
                st_ = dict(dropped=False, back=False)
                W0_ = float(env.rc_legs[l_]["Wb"])
                lim_ = float(env.rc_lim[i])
                nfr_ = int(lim_ / E.DT) + 5

                def act_fn(t, mode=mode, i=i):
                    a = idle(E, env)
                    if mode == "circle":
                        a[i, 0] = 2
                        a[i, 3] = int(np.argsort(np.abs(np.asarray(E.TURN) - 4.0))[0])
                    if mode == "jump":
                        a[i, 2] = 1 if t % 16 < 4 else 0
                    if mode == "ledge" and not st_["dropped"]:
                        a[i, 0] = 2
                    if mode == "die":
                        a[i, 5] = 1
                    return a

                def before(t, mode=mode, i=i, p0_=p0_, yaw0=yaw0):
                    if mode == "ledge" and not st_["dropped"] and env.w.state()[i, 2] < p0_[2] - 48.0 and env.w.state()[i, 6] > 0.5:
                        st_["dropped"] = True                 # (down on the floor below: carried back to the start, then standing)
                        env.w.reset(i, tuple(float(x_) for x_ in p0_), (0.0, 0.0, 0.0), yaw0)
                        env.state = env.w.state()
                        st_["back"] = True
                tot, fr, how = course_pay(E, env, i, nfr_, act_fn, before=before)
                res.append(dict(map=mp, leg=l_, mode=mode, frames=fr, how=how, summed=round(tot, 5), limit=lim_, K=round(float(env.rc_K[i]), 4),
                                dropped=st_["dropped"] if mode == "ledge" else None, takeoffs=TAKEOFF[0], W=round(W0_, 3), T_end=round(LAST_T[0], 3)))
    for r_ in res:
        print("farm {map} course {leg} {mode}: {frames} frames, ended {how}{d}, take-offs {takeoffs}, remaining time W {W} -> {T_end} at the end, "
              "pay summed {summed}".format(d=" (dropped and carried back)" if r_["dropped"] else "", **r_), flush=True)
    worst = max(r_["summed"] for r_ in res)
    # dying at once against every mode that ends no further from the destination than it began (T at the end <= W: standing, jumping in place, a
    # loop or a drop that comes back): a mode that walks away and times out has given back progress as well, and can net less than dying
    cmp_ = []
    for m_, l_ in sorted({(r_["map"], r_["leg"]) for r_ in res}):
        d_ = next(r_ for r_ in res if r_["map"] == m_ and r_["leg"] == l_ and r_["mode"] == "die")
        for r_ in res:
            if r_["map"] == m_ and r_["leg"] == l_ and r_["mode"] != "die":
                cmp_.append(dict(map=m_, leg=l_, mode=r_["mode"], comparable=bool(r_["T_end"] <= r_["W"] + 1e-6 or r_["how"] == "finished"),
                                 dying_less=bool(d_["summed"] < r_["summed"])))
    die_worst = all(c_["dying_less"] for c_ in cmp_ if c_["comparable"])
    away_below = [c_ for c_ in cmp_ if not c_["comparable"] and not c_["dying_less"]]
    died_all = all(r_["how"] == "died" for r_ in res if r_["mode"] == "die")
    jumped = all(r_["takeoffs"] > 0 for r_ in res if r_["mode"] == "jump")
    ledged = sum(1 for r_ in res if r_["mode"] == "ledge" and r_["dropped"])
    ok = worst <= 0.0 and die_worst and died_all and jumped
    out["farm"] = dict(rows=res, worst=worst, dying_less_than_every_mode_ending_no_further=die_worst, comparisons=len([c_ for c_ in cmp_ if c_["comparable"]]),
                       walked_away_and_netted_less_than_dying=away_below, every_die_died=died_all, every_jump_took_off=jumped, ledge_drops=ledged, passed=bool(ok))
    print("farm: the most any mode netted {:.5f}; dying nets less than every mode that ends no further from the destination ({} comparisons): {}; "
          "modes that walked away, timed out and netted less than dying: {}; every 'die' died: {}; every 'jump' took off: {}; ledge runs that dropped: "
          "{}: {}".format(worst, len([c_ for c_ in cmp_ if c_["comparable"]]), die_worst, len(away_below), died_all, jumped, ledged, "PASS" if ok else "FAIL"),
          flush=True)
    return ok


def t_ref(out):
    tmp = tempfile.mkdtemp(prefix="ref23b_")
    ref_ = os.path.join(tmp, "ref.json")
    legs = json.load(open(os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]["hektik"]["legs"]
    W_ = [L_["W"] if L_["W"] is not None else float(np.linalg.norm(np.subtract(L_["d"], L_["s"]))) / 320.0 for L_ in legs]
    json.dump({"version": 7, "maps": {"hektik": {str(l_): 0.5 * W_[l_] for l_ in range(0, len(legs), 2)}}}, open(ref_, "w", encoding="utf-8"))
    E = setup({"RACE_ALL": "1", "RACE_REF": ref_})
    env = env_of(E, "hektik", matches=8)
    R = env.stats["race"]
    r0 = (int(R[21]), float(R[28]))
    seen = []
    orig = env._rc_leg

    def rec(i):
        orig(i)
        l_ = int(env.rc_leg[i])
        if l_ >= 0:
            seen.append((env.rc_ref_v, l_, float(env.rc_K[i]), float(env.rc_ghost[i]), W_[l_], float(env.rc_legs[l_]["Wb"])))
    env._rc_leg = rec
    rng = np.random.default_rng(5)
    for t in range(400):
        env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    json.dump({"version": 8, "maps": {"hektik": {str(l_): 2.0 * W_[l_] for l_ in range(1, len(legs), 2)}}}, open(ref_ + ".tmp", "w", encoding="utf-8"))
    os.replace(ref_ + ".tmp", ref_)
    time.sleep(2.2)
    for t in range(800):
        env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    r1 = (int(R[21]), float(R[28]))
    bad7 = [s_ for s_ in seen if s_[0] == 7 and abs(s_[2] - ((s_[5] / (0.5 * s_[4])) if s_[1] % 2 == 0 else 1.0)) > 1e-6]   # (K = the simulator's W / R)
    bad8 = [s_ for s_ in seen if s_[0] == 8 and abs(s_[2] - ((s_[5] / (2.0 * s_[4])) if s_[1] % 2 == 1 else 1.0)) > 1e-6]
    n7, n8 = sum(1 for s_ in seen if s_[0] == 7), sum(1 for s_ in seen if s_[0] == 8)
    ok = r0 == (1, 7.0) and r1 == (2, 15.0) and n7 > 20 and n8 > 20 and not bad7 and not bad8
    res = dict(reads_at_start=r0, reads_after=r1, courses_v7=n7, courses_v8=n8, wrong_K_v7=len(bad7), wrong_K_v8=len(bad8), passed=bool(ok))
    print("ref: {}".format(json.dumps(res)), flush=True)
    out["ref"] = res
    return ok


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_finish1":
        finish1(sys.argv[2], sys.argv[3])
        return
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    out = {}
    tests = dict(pay=t_pay, finish=t_finish, draws=t_draws, farm=t_farm, ref=t_ref)
    ok = True
    for k_ in (tests if what == "all" else [what]):
        if what == "all":                                   # (each test in its own process: the module's switches differ)
            p_ = os.path.join(tempfile.gettempdir(), "rt23b_{}.json".format(k_))
            r_ = subprocess.run([sys.executable, os.path.abspath(__file__), k_, "--out", p_], capture_output=True, text=True, creationflags=NOWIN, env=dict(os.environ))
            print(r_.stdout.strip(), flush=True)
            if r_.returncode != 0:
                print(r_.stderr[-2000:], flush=True)
            try:
                out.update(json.load(open(p_, encoding="utf-8")))
            except (OSError, ValueError):
                out[k_] = dict(passed=False, error="no result")
            ok &= r_.returncode == 0
        else:
            ok &= bool(tests[k_](out))
    if outp:
        json.dump(out, open(outp, "w", encoding="utf-8"), indent=1, default=str)
    print("ALL PASSED" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
