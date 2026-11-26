"""2.3b's plays of the start in the simulator (2.3a's play23a.py / 2.2e's play22e.py: every seat played by the checks' player, sim/test_suite.py) under
2.3b's command (train.cmd and aim2_env.cmd: aim4 for every seat, the command's delays; RACE_LOG 0 and RACE_REF unset in these plays: nothing is written
into the run's folder):
    scale <policy.pt> <out.json> [--maps ...] [--frames 2400] [--matches 16]
        CHANGE 4, THE SIZE A: (1) whole games (RACE_P 0): the hands' flat pay (each seat's frame pay less its win part, the pay split's "win_part")
        in absolute value, summed over the game seat-frames, a game seat-minute; (2) races only (RACE_ALL=1) at A = 1: the race pay's absolute
        (progress + clock + charge, the simulator's stats["race"][34]) summed over the racing seat-frames, a racing seat-minute. A = (1) / (2).
        Beside it: the race pay terms' sizes (the per-term sum of absolutes) a racing minute, and the races' own counts at A = 1
    rj <out.json> [--maps ...]
        THE SIMULATOR'S ROCKET JUMP (a fact of the physics for the rocket courses' line): a seat at rest on open floor, health 100 armor 0, looking
        straight down, jump pressed and the rocket fired on the same frame: the self damage, the highest upward speed, the height gained
    rocket <scale.json> <rj.json> <out.json>
        "THE SECONDS A 50-DAMAGE ROCKET JUMP MUST SAVE to pay": 50 x DMG_REWARD x DMG_TAKEN_W (the game's price of own damage) / A (a second saved pays
        A x K, K = 1 at the start); and the rocket courses that offer that: the rocket line (a ballistic flight from the start with the measured upward
        speed, 320 units a second across, 0.1 s to fire) against the walker's time; the courses the walker cannot do are counted apart
    QLBOT_ROOT=<checkout> CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3b/play23b.py {scale|rj|rocket} ...
    (the KEY_RATE measurement at update 0 is 2.3a's play23a.py hop under PLAY_CMD=<2.3b's train.cmd> with PLAY_SET=KEY_RATE=8 or 12,RACE_LOG=0,RACE_REF=)"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PLAY_CMD", os.path.join(HERE, "train.cmd"))
os.environ["PLAY_SET"] = ",".join(x_ for x_ in [os.environ.get("PLAY_SET", ""), "RACE_LOG=0", "RACE_REF="] if x_)
sys.path.insert(0, os.path.join(HERE, "..", "..", "2.2", "2.2e"))
import play22e as P22E  # noqa: E402  (its make_env: the command's delays, no drill)
P = P22E.P                                                   # (play22d)


def make_env(mp, matches, seed, pol, races=False):
    E, env = P22E.make_env(mp, matches, seed, pol)
    if "RACE_P" in getattr(E, "LIVE_VARS", ()):              # (games: no race; races: every round a race, RACE_ALL)
        E.live_set({"RACE_P": "0"})
    return E, env


def scale(a):
    if a.races:
        os.environ["PLAY_SET"] += ",RACE_ALL=1,RACE_A=1"
    P.setup()
    import test_suite as T
    now = P.full_names()
    out = dict(races=bool(a.races), maps=a.maps, frames=a.frames, matches=a.matches)
    S = dict(seat_frames=0, flat_abs=0.0, race_abs=0.0, racing_frames=0.0, terms_size={}, courses=0, finished=0, died=0, timed_out=0, lava=0,
             fin_t=0.0, fin_w=0.0, rockets=0.0)
    for mp in a.maps.split(","):
        pol = T.Policy(a.policy, seed=a.seed)
        idx = np.array([now.index(tuple(x_)) for x_ in pol.names])
        E, env = make_env(mp, a.matches, a.seed, pol)
        assert bool(getattr(E, "RACE_B", False)) and (not a.races or abs(float(E.RACE_A) - 1.0) < 1e-12), "the plays need RACE_B (and A = 1 for the races)"
        PT = list(E.PAY_TERMS)
        iw = PT.index("win_part")
        n = env.n
        obs = env.observe()
        h = pol.zeros(n)
        R0 = np.array(env.stats["race"], np.float64).copy()
        P0 = np.array(env.stats["rc_pt"], np.float64).copy()
        for t in range(a.frames):
            act, h = P.frame(E, env, pol, obs, h, idx, mp)
            rc_ = np.repeat(env.rc_m, env.n // env.M)[:n].copy()
            obs, r_, done, info = env.step(act)
            if not a.races:
                Pt = np.asarray(info["pay_terms"], np.float64)
                g_ = ~rc_ & (env.kind[np.arange(n) // (n // env.M)] == 0)
                S["flat_abs"] += float(np.abs(np.asarray(r_, np.float64)[g_] - Pt[g_, iw]).sum())
                S["seat_frames"] += int(g_.sum())
            d = np.asarray(done, bool)
            if d.any():
                pol.clear(h, d)
        R1 = np.array(env.stats["race"], np.float64) - R0
        P1 = np.array(env.stats["rc_pt"], np.float64) - P0
        S["race_abs"] += float(R1[34])
        S["racing_frames"] += float(R1[9])
        for k_, t_ in enumerate(PT):
            if P1[1, k_]:
                S["terms_size"][t_] = S["terms_size"].get(t_, 0.0) + float(P1[1, k_])
        S["courses"] += int(R1[2])
        S["finished"] += int(R1[3])
        S["died"] += int(R1[6])
        S["lava"] += int(R1[27])
        S["timed_out"] += int(R1[5])
        S["fin_t"] += float(R1[18])
        S["fin_w"] += float(R1[19])
        S["rockets"] += float(R1[13])
        print("{}: game seat-minutes {:.1f}, racing seat-minutes {:.1f}".format(mp, S["seat_frames"] * E.DT / 60.0, S["racing_frames"] * E.DT / 60.0), flush=True)
    dtm = 0.025 / 60.0
    if a.races:
        rm_ = S["racing_frames"] * dtm
        out.update(racing_seat_minutes=round(rm_, 2), race_abs_per_racing_min_at_A1=round(S["race_abs"] / max(1e-9, rm_), 5),
                   terms_size_per_racing_min={k_: round(v_ / max(1e-9, rm_), 5) for k_, v_ in S["terms_size"].items()},
                   courses=S["courses"], finished=S["finished"], died=S["died"], lava=S["lava"], timed_out=S["timed_out"],
                   finish_over_walker=round(S["fin_t"] / max(1e-9, S["fin_w"]), 4), rockets=S["rockets"])
    else:
        gm_ = S["seat_frames"] * dtm
        out.update(game_seat_minutes=round(gm_, 2), flat_abs_per_game_min=round(S["flat_abs"] / max(1e-9, gm_), 5))
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out), flush=True)


def rj(a):
    P.setup()
    import importlib
    E = importlib.import_module("duel_env_ffa")
    rows = []
    for mp in a.maps.split(","):
        data = os.path.join(P.DATA, "maps")
        env = E.DuelEnv(os.path.join(data, mp + ".bsp"), n_matches=1, seed=5, loadout="all", nav=os.path.join(data, "nav_{}_sim.json".format(mp)))
        env.kind_p = (1.0, 0.0, 0.0, 0.0)
        R = env.route
        live = np.nonzero(~R.dead)[0]
        rng = np.random.default_rng(3)
        done_ = 0
        for _try in range(400):
            if done_ >= 6:
                break
            p_ = R.nodes[int(live[int(rng.integers(len(live)))])]
            up_ = env.w.rays(np.asarray(p_, np.float32)[None], np.array([[0, 0, 1.0]], np.float32), 512.0)[0, 0]
            if up_ < 0.999:                                   # (open above: 512 units)
                continue
            i = 0
            env.w.reset(i, (float(p_[0]), float(p_[1]), float(p_[2])), (0.0, 0.0, 0.0), 0.0)
            env._fresh(i, 0.0)
            env.state = env.w.state()
            for _ in range(8):                                # (settle on the floor)
                env.step(idle(E, env))
            env.hp[i], env.armor[i] = 100.0, 0.0
            env.has[i, E.RL], env.ammo[i, E.RL], env.weapon[i] = True, 10.0, E.RL
            env.cool[i], env.fire_cd[i] = 0.0, 0.0
            env.pitch[i] = 89.0
            z0, vz, zmax, hp0 = float(env.w.state()[i, 2]), 0.0, -1e9, float(env.hp[i] + env.armor[i])
            for t in range(60):
                a_ = idle(E, env)
                if t < 3:
                    a_[i, 2], a_[i, 5] = 1, 1                 # (jump and fire together; the jump held three frames)
                env.pitch[i] = 89.0
                env.step(a_)
                s = env.w.state()
                vz = max(vz, float(s[i, 5]))
                zmax = max(zmax, float(s[i, 2]))
            rows.append(dict(map=mp, self_damage=round(hp0 - float(env.hp[i] + env.armor[i]), 1), up_speed=round(vz, 1), height=round(zmax - z0, 1)))
            done_ += 1
    sd_ = [r_["self_damage"] for r_ in rows if r_["up_speed"] > 300]
    vs_ = [r_["up_speed"] for r_ in rows if r_["up_speed"] > 300]
    out = dict(rows=rows, n=len(rows), jumped=len(vs_), self_damage_median=float(np.median(sd_)) if sd_ else None,
               up_speed_median=float(np.median(vs_)) if vs_ else None, height_median=float(np.median([r_["height"] for r_ in rows if r_["up_speed"] > 300])) if vs_ else None)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k_: v_ for k_, v_ in out.items() if k_ != "rows"}), flush=True)


def idle(E, env):
    a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
    a[:, 0], a[:, 1] = 1, 1
    a[:, 3], a[:, 4] = int(np.abs(E.TURN).argmin()), int(np.abs(E.PITCH).argmin())
    return a


def rocket(a):
    P.setup()
    import check_settings as CS
    sc_ = json.load(open(a.scale, encoding="utf-8"))
    rj_ = json.load(open(a.rj, encoding="utf-8"))
    A_ = float(sc_["A"])
    ev_, _ = CS.read_cmd(P.CMD)
    price_ = float(ev_.get("DMG_REWARD", 0.005)) if "DMG_REWARD" in ev_ else 0.005
    live_ = json.load(open(os.path.join(P.DATA, "sim_runs", "duel_gru_2_2e", "live.json"), encoding="utf-8"))
    dr_, dw_ = float(live_.get("DMG_REWARD", price_)), float(live_.get("DMG_TAKEN_W", 0.9))
    cost50_ = 50.0 * dr_ * dw_
    need_ = cost50_ / A_
    v_, g_ = float(rj_["up_speed_median"]), 800.0
    legs = json.load(open(os.path.join(P.ROOT, "sim", "race_legs.json"), encoding="utf-8"))["maps"]
    n_ok, n_walk, n_unreach, n_reach_line, rows = 0, 0, 0, 0, []
    for mp_, d_ in legs.items():
        for l_, L_ in enumerate(d_["legs"]):
            if L_["kind"] != 2:
                continue
            s_, e_ = np.asarray(L_["s"]), np.asarray(L_["d"])
            dxy_, dz_ = float(np.hypot(*(e_ - s_)[:2])), float((e_ - s_)[2])
            disc_ = v_ * v_ - 2.0 * g_ * dz_
            if disc_ < 0:
                line_ = None                                  # (one rocket jump does not rise that high)
            else:
                t_down_ = (v_ + np.sqrt(disc_)) / g_          # (back down to the destination's height: he lands on it then, if over it by then)
                line_ = (t_down_ if dxy_ / 320.0 <= t_down_ else dxy_ / 320.0) + 0.1   # (farther across: the time across at 320, optimistic)
            if L_["W"] is None:
                n_unreach += 1
                n_reach_line += line_ is not None
                rows.append(dict(map=mp_, course=l_, W=None, line=line_, saves=None))
                continue
            n_walk += 1
            sv_ = (L_["W"] - line_) if line_ is not None else None
            n_ok += sv_ is not None and sv_ >= need_
            rows.append(dict(map=mp_, course=l_, W=L_["W"], line=round(line_, 3) if line_ is not None else None, saves=round(sv_, 3) if sv_ is not None else None))
    sv_all = [r_["saves"] for r_ in rows if r_["saves"] is not None]
    out = dict(A=A_, own_damage_price_per_point=dr_ * dw_, rocket_jump_50_costs=round(cost50_, 5), seconds_it_must_save=round(need_, 3),
               rocket_line="a ballistic flight from the start: up at the simulator's measured rocket-jump speed {:.0f} u/s (play23b.py rj), gravity 800, "
                           "the time to come back down to the destination's height, or the time across at 320 u/s if longer (optimistic: as if he kept "
                           "his height), plus 0.1 s to fire".format(v_),
               rocket_courses_walker_can_do=n_walk, of_them_a_rocket_line_saves_enough=n_ok,
               saves_distribution=dict(median=float(np.median(sv_all)) if sv_all else None, p90=float(np.percentile(sv_all, 90)) if sv_all else None,
                                       max=float(np.max(sv_all)) if sv_all else None),
               rocket_courses_walker_cannot_do=n_unreach, of_them_in_one_rocket_jump_reach=n_reach_line,
               note="on a course the walker cannot do, the rocket jump (or a strafe jump) is the only way to finish; a finish there beats the time-out's "
                    "clock charge of A x K x the limit, so a rocket jump pays whenever it lands, at any of these damages")
    json.dump(dict(out, rows=rows), open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out), flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("scale", "rj", "rocket"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--maps", default="bloodrun,aerowalk,lostworld,sinister,furiousheights,battleforged,campgrounds,hektik,toxicity,cure")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--matches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--races", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "scale":
        a.policy, a.out = a.args
        scale(a)
    elif a.mode == "rj":
        a.out = a.args[0]
        rj(a)
    else:
        a.scale, a.rj, a.out = a.args
        rocket(a)


if __name__ == "__main__":
    main()
