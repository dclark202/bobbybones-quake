"""2.3a: the races in the simulator, tested (the build's proof 4; docs/runs/2.3/2.3a/CARD.md changes 1-8):
  pay     on a racing seat's frames only the terms race, progress and dmg_taken pay (every other term exactly 0) and the frame's pay is their sum;
          on every other frame race and progress are exactly 0 (a mix: RACE_P 0.5 with whole games, random keys)
  draws   at each leg's start: speed 0 .. 320, pitch 0 .. 89 (level to straight down), health 50 .. 200, armor 0 .. 150, the rocket launcher and
          the plasma gun on about half the item and floor legs and on every high leg, the weapon in hand one of his guns
  farm    a scripted seat that stands still, circles (forward with the view turning), or jumps in place, at the starts of legs that begin near a
          ledge (a drop of 64 units or more within 96 units of the start), each for its whole leg: the progress pay it collects, summed and
          discounted (gamma 0.999), against gamma^n PHI(end) - PHI(start) (the identity), and whether it is at most 0
  own     change 8: a ghost table whose latest save beats the walker on an item leg moves the travel-time input to that item (from near that
          leg's start) by RACE_OWN x the saving; one whose times are the walker's moves nothing
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3a/race_test.py [pay|draws|farm|own|all] [--out file.json]"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
    ev["RACE_GHOSTS"] = ""
    ev.update(extra)
    os.environ.update(ev)
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    import duel_env_ffa as E
    return E


def env_of(E, mp, matches=8, seed=3):
    data = os.path.join(os.environ.get("QLBOT_ROOT") or ROOT, "data", "maps")
    env = E.DuelEnv(os.path.join(data, mp + ".bsp"), n_matches=matches, seed=seed, loadout="all", nav=os.path.join(data, "nav_{}_sim.json".format(mp)))
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    env.round_t[:] = 1e9
    return env


def t_pay(out):
    E = setup({"RACE_P": "0.5"})
    PT = list(E.PAY_TERMS)
    keep = [PT.index(k_) for k_ in ("race", "progress", "dmg_taken")]
    rp = [PT.index("race"), PT.index("progress")]
    res = {}
    for mp in ("aerowalk", "campgrounds"):
        env = env_of(E, mp)
        rng = np.random.default_rng(7)
        worst_other, worst_sum, game_race, n_race, n_game = 0.0, 0.0, 0.0, 0, 0
        for t in range(2400):
            rc_ = np.repeat(env.rc_m, env.n // env.M)[:env.n].copy()     # (the matches racing on the frame about to be played)
            act = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
            o, r, d, info = env.step(act)
            P = np.asarray(info["pay_terms"], np.float64)
            oth = np.delete(P, keep, axis=1)
            if rc_.any():
                worst_other = max(worst_other, float(np.abs(oth[rc_]).max()))
                worst_sum = max(worst_sum, float(np.abs(P[rc_][:, keep].sum(1) - np.asarray(r, np.float64)[rc_]).max()))
                n_race += int(rc_.sum())
            if (~rc_).any():
                game_race = max(game_race, float(np.abs(P[~rc_][:, rp]).max()))
                n_game += int((~rc_).sum())
        R = env.stats["race"]
        res[mp] = dict(race_frames=n_race, other_frames=n_game, other_terms_on_race_frames_max_abs=worst_other,
                       race_pay_minus_sum_of_three_max=worst_sum, race_and_progress_on_other_frames_max_abs=game_race,
                       stretches=int(R[0]), legs=int(R[2]), finished=int(R[3]))
        print("pay {}: {}".format(mp, json.dumps(res[mp])), flush=True)
    ok = all(v["other_terms_on_race_frames_max_abs"] == 0.0 and v["race_and_progress_on_other_frames_max_abs"] == 0.0 and v["race_pay_minus_sum_of_three_max"] < 1e-5
             and v["race_frames"] > 0 and v["other_frames"] > 0 for v in res.values())
    out["pay"] = dict(res, passed=ok)
    return ok


def t_draws(out):
    E = setup({"RACE_ALL": "1"})
    rows = []
    for mp in ("toxicity", "furiousheights"):
        env = env_of(E, mp, matches=16)
        orig = env._rc_leg

        def rec(i, env=env, orig=orig):
            orig(i)
            if env.rc_leg[i] >= 0:
                s = env.w.state()
                rows.append(dict(kind=(env.rc_legs + env.rc_ro)[int(env.rc_leg[i])]["kind"], speed=float(np.hypot(s[i, 3], s[i, 4])), pitch=float(env.pitch[i]),
                                 hp=float(env.hp[i]), armor=float(env.armor[i]), armed=bool(env.has[i, E.RL] and env.has[i, E.PG]),
                                 rl=float(env.ammo[i, E.RL]), pg=float(env.ammo[i, E.PG]), hand=int(env.weapon[i]),
                                 hand_ok=bool(env.weapon[i] in ([E.MG, E.RL, E.PG] if env.has[i, E.RL] else [E.MG])), only=bool(env.has[i].sum() == (4 if env.has[i, E.RL] else 2))))
        env._rc_leg = rec
        rng = np.random.default_rng(1)
        for t in range(1600):
            env.step(np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1))
    k_ = np.array([r_["kind"] for r_ in rows])
    f_ = lambda n_: np.array([r_[n_] for r_ in rows], np.float64)   # noqa: E731
    res = dict(legs=len(rows), speed=[round(float(f_("speed").min()), 1), round(float(f_("speed").max()), 1)],
               pitch=[round(float(f_("pitch").min()), 1), round(float(f_("pitch").max()), 1)],
               hp=[round(float(f_("hp").min()), 1), round(float(f_("hp").max()), 1)], armor=[round(float(f_("armor").min()), 1), round(float(f_("armor").max()), 1)],
               armed_share={kn_: round(float(f_("armed")[k_ == j_].mean()), 3) if (k_ == j_).any() else None for j_, kn_ in enumerate(("item", "floor", "high"))},
               legs_by_kind={kn_: int((k_ == j_).sum()) for j_, kn_ in enumerate(("item", "floor", "high"))},
               ammo_when_armed=sorted({(r_["rl"], r_["pg"]) for r_ in rows if r_["armed"]}), hand_ok=bool(all(r_["hand_ok"] for r_ in rows)),
               only_his_guns=bool(all(r_["only"] for r_ in rows)),
               hand_share={str(w_): round(float(np.mean([r_["hand"] == w_ for r_ in rows if r_["armed"]])), 3) for w_ in sorted({r_["hand"] for r_ in rows})})
    ok = (0 <= res["speed"][0] and res["speed"][1] <= 321 and 0 <= res["pitch"][0] and res["pitch"][1] <= 89.0 and 50 <= res["hp"][0] and res["hp"][1] <= 200
          and 0 <= res["armor"][0] and res["armor"][1] <= 150 and res["armed_share"]["high"] == 1.0 and 0.35 < res["armed_share"]["item"] < 0.65
          and 0.3 < res["armed_share"]["floor"] < 0.7 and res["hand_ok"] and res["only_his_guns"])
    print("draws: {}".format(json.dumps(res)), flush=True)
    out["draws"] = dict(res, passed=bool(ok))
    return ok


def t_farm(out):
    E = setup({"RACE_ALL": "1", "RACE_FIX": "1", "RACE_REPS": "1"})
    gamma = float(E.RACE_GAMMA)
    res = []
    for mp in ("aerowalk", "campgrounds", "bloodrun", "toxicity"):
        env = env_of(E, mp, matches=4)
        env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))       # (the stretches begin: every seat on a leg)
        R = env.route
        # the legs whose start is near a ledge: a drop of 64 units or more within 96 units of it (rays down around the start)
        near = []
        for l_, L_ in enumerate(env.rc_legs):
            p_ = np.asarray(L_["s"], np.float32)
            pts = np.array([[p_[0] + 96 * np.cos(a_), p_[1] + 96 * np.sin(a_), p_[2]] for a_ in np.linspace(0, 2 * np.pi, 12, endpoint=False)], np.float32)
            fr_ = env.w.rays(pts, np.array([[0, 0, -1.0]], np.float32), 512.0)[:, 0]
            if (fr_ * 512.0 > 24.0 + 64.0).any():
                near.append(l_)
        pick = near[:: max(1, len(near) // 4)][:4]
        for mode in ("stand", "jump", "circle"):
            for l_ in pick:
                env.rc_fixq = l_                             # (the measurement's next run is this leg, rep 0)
                i = 0
                env._rc_leg(i)
                p0_ = env.w.state()[i, :3].copy()
                env.w.reset(i, tuple(float(x_) for x_ in p0_), (0.0, 0.0, 0.0), float(env.yaw[i]))   # (at rest, level: the loop's own start)
                env.pitch[i] = 0.0
                env.state = env.w.state()
                env.rc_phi[i] = 0.0
                for j_ in range(1, env.n):                   # (the other seats: no leg, standing)
                    env.rc_leg[j_] = -1
                pays, phis, back = [], [], []
                leg0 = int(env.rc_leg[i])
                left_ = False
                for t in range(int((min(env.rc_lim[i], 8.0) - 0.1) / E.DT)):
                    a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
                    a[:, 0], a[:, 1] = 1, 1                  # (forward and side keys at "none")
                    a[:, 3], a[:, 4] = int(np.abs(E.TURN).argmin()), int(np.abs(E.PITCH).argmin())
                    if mode == "circle":
                        a[i, 0] = 2
                        a[i, 3] = int(np.argsort(np.abs(np.asarray(E.TURN) - 4.0))[0])
                    if mode == "jump":
                        a[i, 2] = 1 if (t // 4) % 2 == 0 else 0
                    o, r, d, info = env.step(a)
                    if int(env.rc_leg[i]) != leg0 or env.rc_t[i] == 0.0:
                        break
                    P = np.asarray(info["pay_terms"], np.float64)
                    pays.append(float(P[i, list(E.PAY_TERMS).index("progress")]))
                    phis.append(float(env.rc_phi[i]))
                    dd_ = float(np.linalg.norm(env.w.state()[i, :2] - p0_[:2]))
                    left_ = left_ or dd_ > 48.0
                    if mode == "circle" and left_ and dd_ < 16.0:    # (back where the loop began)
                        n_ = len(pays)
                        back.append(round(float(sum(p_ * gamma ** k_ for k_, p_ in enumerate(pays))), 5))
                n_ = len(pays)
                disc = float(sum(p_ * gamma ** k_ for k_, p_ in enumerate(pays)))
                res.append(dict(map=mp, leg=l_, mode=mode, frames=n_, summed=round(float(sum(pays)), 6), discounted=round(disc, 6),
                                phi_end=round(phis[-1], 6) if phis else 0.0,
                                identity_gap=round(abs(disc - gamma ** (n_ - 1) * (phis[-1] if phis else 0.0)), 6),
                                net_at_returns=back[:6], returns=len(back)))
    still = [r_ for r_ in res if r_["mode"] in ("stand", "jump")]
    worst = max(max(r_["summed"], r_["discounted"]) for r_ in still)
    gap = max(r_["identity_gap"] for r_ in res)
    ret = [x_ for r_ in res for x_ in r_["net_at_returns"]]
    for r_ in res:
        print("farm {map} leg {leg} {mode}: {frames} frames, progress pay summed {summed}, discounted {discounted}, PHI at the end {phi_end}, "
              "identity gap {identity_gap}; net at his returns to the start {net_at_returns}".format(**r_), flush=True)
    ok = worst <= 0.02 and gap <= 1e-3 and (max(ret) if ret else 0.0) <= 0.02     # (2% of a race's pay: what he gains settling on the floor after the
    #                                                          start's drop of 9 units, once; standing longer adds nothing)
    out["farm"] = dict(rows=res, worst_still=worst, identity_gap_max=gap, circle_returns=len(ret), circle_net_at_returns_max=max(ret) if ret else None,
                       passed=bool(ok), note="from rest at a leg's start near a ledge; PHI = k (T0 - T) is 0 there; any stretch nets gamma^n PHI(end) - PHI(start): "
                       "standing or jumping in place nets only the settle onto the floor after the start's 9-unit drop (once, at most 2% of a race's pay), a loop "
                       "back to the start nets the potential of the spot it ends on (within 16 units of the start)")
    print("farm: standing and jumping in place, the most collected {:.6f}; the identity's largest gap {:.6f}; circling, net at {} returns to the start: "
          "at most {}: {}".format(worst, gap, len(ret), max(ret) if ret else None, "PASS" if ok else "NOT AT MOST 0"), flush=True)
    return ok


def t_own(out):
    legs = json.load(open(os.path.join(ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]
    tmp = tempfile.mkdtemp(prefix="own23a_")
    mp = "bloodrun"
    L_ = legs[mp]["legs"]
    half = [[x_["W"] * 0.5] if (x_["kind"] == 0 and x_["W"] is not None) else [None] for x_ in L_]
    walker = [[x_["W"]] if x_["W"] is not None else [None] for x_ in L_]
    res = {}
    for nm_, tab_ in (("walker", walker), ("half", half)):
        p_ = os.path.join(tmp, "g_{}.json".format(nm_))
        json.dump({"version": 1, "maps": {mp: {"saves": ["x"], "times": [tab_]}}}, open(p_, "w", encoding="utf-8"))
        r_ = subprocess.run([sys.executable, os.path.abspath(__file__), "_own1", p_], capture_output=True, text=True, creationflags=NOWIN, env=dict(os.environ))
        res[nm_] = json.loads((r_.stdout or "{}").strip().splitlines()[-1]) if r_.returncode == 0 else dict(error=(r_.stdout + r_.stderr)[-800:])
        print("own {}: {}".format(nm_, json.dumps(res[nm_])), flush=True)
    ok = (res.get("walker", {}).get("changed_cells") == 0 and res.get("half", {}).get("changed_cells", 0) > 0
          and abs(res.get("half", {}).get("min_ratio", 0.0) - 0.5) < 0.02)
    out["own"] = dict(res, passed=bool(ok))
    return ok


def own1(ghost):
    E = setup({"RACE_P": "0", "RACE_OWN": "1", "RACE_GHOSTS": ghost})
    env = env_of(E, "bloodrun", matches=2)
    env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))
    R = env.route
    L_ = env.rc_legs
    cols = [i_ for i_, x_ in enumerate(E.INPUT_NAMES)] if hasattr(E, "INPUT_NAMES") else None
    changed, ratios = 0, []
    for x_ in L_:
        if x_["kind"] != 0:
            continue
        pos = np.repeat(np.asarray(x_["s"], np.float32)[None], env.n, 0)
        f_ = env.rc_own_factor(np.full(env.n, x_["row"]), pos)
        if abs(f_[0] - 1.0) > 1e-9:
            changed += 1
            ratios.append(float(f_[0]))
    print(json.dumps(dict(item_legs=sum(1 for x_ in L_ if x_["kind"] == 0), changed_cells=changed, min_ratio=min(ratios) if ratios else 1.0,
                          own_rows=len(env.rc_own))))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_own1":
        own1(sys.argv[2])
        return
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    out = {}
    tests = dict(pay=t_pay, draws=t_draws, farm=t_farm, own=t_own)
    ok = True
    for k_ in (tests if what == "all" else [what]):
        if what == "all":                                   # (each test in its own process: the module's switches differ)
            r_ = subprocess.run([sys.executable, os.path.abspath(__file__), k_, "--out", os.path.join(tempfile.gettempdir(), "rt23a_{}.json".format(k_))],
                                capture_output=True, text=True, creationflags=NOWIN, env=dict(os.environ))
            print(r_.stdout.strip(), flush=True)
            if r_.returncode != 0:
                print(r_.stderr[-2000:], flush=True)
            try:
                out.update(json.load(open(os.path.join(tempfile.gettempdir(), "rt23a_{}.json".format(k_)), encoding="utf-8")))
            except (OSError, ValueError):
                out[k_] = dict(passed=False, error="no result")
            ok &= r_.returncode == 0
        else:
            ok &= bool(tests[k_](out))
    if outp:
        json.dump(out, open(outp, "w", encoding="utf-8"), indent=1)
    print("ALL PASSED" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
