"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md sections 3 and 5; CLAUDE.md rule 8) The fire-now-or-wait lesson's rocket rows are what the card says.
Feeds the decision: may the lesson teach ex_3.0_3's trigger?

    python -m tests.ex303.test_wait_ex303 [--map bloodrun] [--frames 2800] [--seed 8]

Real games: 3.0d's end plays itself, eight matches, every seat owning the rocket launcher and the gauntlet, the fire key pressed at random with
the enemy in view (so he often waits), health set to random numbers every second, a match's round ended now and then. This test keeps its own
log (the rockets that left, what each burst dealt by the game's damage book, deaths, rounds' ends, health and distance) and every 400 frames
("a rollout") takes the rows as the trainer does:
  1. every row's frame: the enemy within 500 units, both alive, the rockets in hand, and either the judged rocket damages him or the view is
     within 15 degrees of one of the three points (a frame whose judged flight the rollout's end cut short: unfinished); "fired" exactly where a rocket left on it
  2. every row he did not fire on: the next rocket he really fired within 32 frames, before his death and the round's end, with the frames
     waited to it; where none came, the frames to his death, the round's end or the window's close; what it dealt, its own splash and
     whether that killed him: that very rocket's, through to its burst, though it burst after the window, or while the enemy died
  3. a row whose window or rocket is still open when the rollout ends is unfinished (ok false), never a row with a 0; every other is ok
  4. his real rockets' "came ready again": by this test's own log of the frames his rocket could fire with the enemy near and the line clear
  5. the learner (cf_loss30f.rocket_wait_rows): a row only where his click trigger was asked, his choice was live, he did not fire and the row is
     finished; firing now worth (1.5 x dealt - 0.9 x own) / 100, less 1 where it kills him; waiting worth the same of the next rocket (0: none)
     less frames / 32 of the rocket time lost (none lost where none came); the damage he takes while he waits is in neither
  6. the lessons' weapons (set_lessons with the run file's own): with the rail in hand half the time, no lesson judges a rail frame; a weapon a lesson
     cannot judge is refused"""
import argparse
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

RUN = os.path.join("docs", "runs", "ex_3.0_3", "run.toml")
ROLL = 400


def lesson_sets():
    import tomllib
    with open(os.path.join(ROOT, RUN), "rb") as fh:
        s = tomllib.load(fh)["settings"]
    return tuple(tuple(x.strip() for x in s[k].split(",")) for k in ("lesson_aim_weapons", "lesson_click_weapons", "lesson_preaim_weapons"))


def real(mp, frames, seed):
    import numpy as np
    from tests.f30 import cf_drive as D
    G = D.CFGame(D.main_data(), mp, seed, games=8)
    env, E = G.env, G.E
    import cf_rocket as CR
    sets = lesson_sets()
    env.set_lessons(*sets)
    n = env.n
    rng = np.random.default_rng(seed)
    foe = np.arange(n) ^ 1
    log = dict(left={}, done={}, died={}, near={}, ready={}, hold={})
    burst, flying = {}, {}
    boom0, end0 = env._explode_ql, env._cf_rocket_end

    def boom(i, ep, direct_on, hit_dir, s, st, back):
        out = boom0(i, ep, direct_on, hit_dir, s, st, back)
        b = st["bursts"][-1]
        t0 = flying.pop((b["seat"], b["slot"]), None)
        if t0 is None:                                       # (burst on the frame it left, before this test's log of it)
            t0 = env.cf.t
        burst[(b["seat"], t0)] = dict(b)
        return out
    env._explode_ql = boom
    pre0 = env._cf_rocket_pre

    def pre(rec):
        pre0(rec)
        t, r = env.cf.t, env.cf.t % 256
        log["ready"][t] = np.array(env._rw_now["could"])
        log["hold"][t] = np.array(env.cf.held1[r]) == E.RL
        left = np.asarray(env.trig_shoots[:n], bool) & (np.asarray(env.trig_weapon[:n]) == E.RL) & (~np.asarray(env.ra[:n], bool)).any(1)
        log["left"][t] = left
        for s in np.nonzero(left)[0]:
            flying[(int(s), int((~env.ra[s]).argmax()))] = t
        p = np.asarray(rec.state[:n, :3], np.float64)
        log["near"][t] = (np.linalg.norm(p - p[foe], axis=1) <= 500.0) & (env.hp[:n] > 0) & (env.hp[foe] > 0)

    def end(rec):
        end0(rec)
        t = env.cf.t
        log["died"][t] = np.array(rec.died, bool)[:n] | ~np.asarray(env.cf.alive0[t % 256], bool)
        log["done"][t] = np.array(rec.done, bool)[:n]
        for k in [k for k in flying if not env.ra[k[0], k[1]]]:   # (taken out of the air)
            gone[(k[0], flying.pop(k))] = t
    gone = {}
    env._cf_rocket_pre, env._cf_rocket_end = pre, end
    res = dict(rows=0, fired=0, came=0, none=0, unfinished=0, cut_short=0, dealt=0, bad=[], place=0, again=0, shots=0)
    step0 = env.step

    def step(a):
        a = np.array(a)
        a[:, 5] = np.asarray(env.visible[:n], bool) & (rng.random(n) < 0.05)
        t = env.cf.t if env.cf is not None else 0
        if t % 40 == 0:
            env.hp[:n] = np.where(env.hp[:n] > 0, rng.integers(20, 150, n), env.hp[:n])
        if t % 90 == 50:
            env.round_t[int(rng.integers(0, n // 2))] = 0.0  # (a round's end)
        return step0(a)
    env.step = step
    last = None
    t_roll = env.cf.t + 1 if env.cf is not None else 0
    for f in range(frames):
        env.has[:] = False
        env.has[:, [E.RL, E.G]] = True
        env.ammo[:, E.RL] = 25
        env.weapon[:] = np.where(env.weapon == E.G, E.G, E.RL)
        G.step()
        t1 = env.cf.t + 1
        if t1 - t_roll < ROLL:
            continue
        L = env.cf_take(t_roll, t1)
        R, S = L["waits"], L["rockets"]
        last = (R, S, t_roll, t1)
        for j in range(len(R["t"])):
            t, s = int(R["t"][j]) + t_roll, int(R["seat"][j])
            row = {k: R[k][j] for k in R}
            why = None
            judged = t + 24 - 1 < t1                         # (its rocket's flight on the record before the rollout ended)
            if not (log["near"][t][s] and log["hold"][t][s] and (row["now_dealt"] > 0 or row["near"] or not judged)):
                why = "not near, not alive, not in hand or neither damaging nor near a point"
            if bool(row["fired"]) != bool(log["left"][t][s]):
                why = "fired"
            shot, k, closed = None, None, False
            if row["fired"]:
                shot, closed = t, True
            else:
                for d in range(1, 33):
                    if t + d >= t1:
                        break
                    if log["left"][t + d][s]:
                        shot, k, closed = t + d, d, True
                        break
                    if log["died"][t + d][s] or log["done"][t + d][s] or d == 32:
                        k, closed = d, True
                        res["cut_short"] += int(d < 32)
                        break
            b = burst.get((s, shot)) if shot is not None else None
            ended = shot is None or b is not None or (s, shot) in gone
            want_ok = closed and ended and judged
            res["rows"] += 1
            res["fired"] += int(row["fired"])
            if bool(row["ok"]) != bool(want_ok):
                why = "ok {} / {}".format(row["ok"], want_ok)
            if want_ok and not row["fired"]:
                res["came"] += int(shot is not None)
                res["none"] += int(shot is None)
                if bool(row["came"]) != (shot is not None) or int(row["k"]) != k:
                    why = "came {} k {} / {} {}".format(row["came"], row["k"], shot, k)
            if want_ok:
                w = (b["dealt"], b["own"], b["own_kill"]) if b is not None else (0, 0, False)
                if (float(row["then_dealt"]), float(row["then_own"]), bool(row["then_kill"])) != (float(w[0]), float(w[1]), bool(w[2])):
                    why = "dealt {} / {}".format((row["then_dealt"], row["then_own"], row["then_kill"]), w)
                res["dealt"] += int(w[0] > 0)
            else:
                res["unfinished"] += 1
            if why is not None and len(res["bad"]) < 8:
                res["bad"].append((t, s, why))
            res["place"] += int(why is not None)
        for j in range(len(S["t"])):                         # 4.
            t, s = int(S["t"][j]) + t_roll, int(S["seat"][j])
            res["shots"] += 1
            told = again = False
            for d in range(1, 49):
                if t + d >= t1:
                    break
                up = log["ready"][t + d][s] and log["hold"][t + d][s]
                shut = log["died"][t + d][s] or log["done"][t + d][s]
                if up and not shut:
                    told, again = True, bool(log["near"][t + d][s] and env.cf.clear[(t + d) % 256][s]) if t + d > env.cf.t - 256 else None
                    break
                if shut or d == 48:
                    told = True
                    break
            if t < env.cf.t - 200:                           # (the line to the enemy is kept 256 frames)
                continue
            res["again"] += 1
            if bool(S["again_done"][j]) != told or (told and bool(S["again"][j]) != bool(again)):
                res["bad"].append((t, s, "again {} {} / {} {}".format(S["again_done"][j], S["again"][j], told, again)))
        t_roll = t1
    return G, res, last


def learner(R, S):
    import numpy as np
    import torch
    from teacher.train import cf_loss30f as CF
    from teacher import torch_policy as TP
    n, T = 16, ROLL
    tt = lambda d: {k: torch.as_tensor(np.asarray(v)) for k, v in d.items()}   # noqa: E731
    R, S = tt(R), tt(S)
    for d in (R, S):
        d["dw"], d["tw"] = torch.full((len(d["t"]),), 1.5), torch.full((len(d["t"]),), 0.9)
    act = torch.zeros(T, n, 13, dtype=torch.long)
    t_, s_ = R["t"].long(), R["seat"].long()
    f = R["fired"].bool()
    act[t_[f], s_[f], CF.FIRE_J] = 1
    kind, ready, w = torch.ones(T, n), torch.ones(T, n), torch.ones(T, n)
    w[:, 1::2] = 0.0                                         # (the odd seats are not his)
    g = torch.Generator().manual_seed(0)
    ask = torch.rand(T, n, generator=g) < 0.9
    kind[~ask] = 0
    lock = torch.rand(T, n, generator=g) < 0.1
    act[..., CF.FIRE_J] = torch.where(lock, torch.full_like(act[..., 0], TP.KS_CODE), act[..., CF.FIRE_J])
    u = SimpleNamespace(F30L=dict(wait_rows=R, rocket_shots=S), F30R=dict(ready=ready, kind=kind), B_WPN=torch.zeros(T, n, dtype=torch.long), b_act=act, b_w=w)
    rows, rd = CF.rocket_wait_rows(None, u)
    lost = CF.rocket_time(S, w[S["t"].long(), S["seat"].long()] > 0)["a_reload"]
    want = []
    for j in range(len(t_)):
        t, s = int(t_[j]), int(s_[j])
        if s % 2 or not ask[t, s] or lock[t, s] or bool(f[j]) or not bool(R["ok"][j]):
            continue
        worth = lambda p: (1.5 * float(R[p + "dealt"][j]) - 0.9 * float(R[p + "own"][j])) / 100.0 - float(R[p + "kill"][j])   # noqa: E731
        want.append((t, s, worth("now_"), (worth("then_") - int(R["k"][j]) / 32.0 * lost if bool(R["came"][j]) else 0.0)))
    got = list(zip(rows["t"].tolist(), rows["seat"].tolist(), rows["vf"].tolist(), rows["vh"].tolist())) if rows is not None else []
    worst = max((max(abs(a[2] - b[2]), abs(a[3] - b[3])) for a, b in zip(got, want)), default=0.0)
    C.check(len(got) >= 20 and [x[:2] for x in got] == [x[:2] for x in want] and worst < 1e-5 and rd["cut"] > 0,
            "5. the learner's rows {} (wanted {}; {} unfinished ones left out; a reload's wait costs {:.3f}): firing now and waiting worth what the card "
            "says, largest difference {:.1e}".format(len(got), len(want), rd["cut"], lost, worst))


def rail_out(G):
    import numpy as np
    env, E = G.env, G.E
    del env.step
    t0 = env.cf.t + 1
    railed = 0
    for f in range(400):
        env.has[:] = True
        env.ammo[:] = E.AMMO_MAX
        env.weapon[:] = (E.RG, E.RL, E.RG, E.SG, E.MG)[(f // 40) % 5]
        G.step()
        railed += int((np.asarray(env.weapon[:env.n]) == E.RG).sum())
    L = env.cf_take(t0, env.cf.t + 1)
    aim = np.concatenate([e["weapon"] for e in L["cfa"].values()])
    C.check(railed > 1000 and len(aim) > 50 and not (aim == E.RG).any() and not (L["click"]["weapon"] == E.RG).any() and (aim == E.RL).any(),
            "6. the run file's lessons, the rail in hand on {} seat-frames: aim rows by weapon {}, fire-now-or-wait rows by weapon {}: none the rail's".format(
                railed, {E.WEAPONS[w]: int(c) for w, c in zip(*np.unique(aim, return_counts=True))},
                {E.WEAPONS[w]: int(c) for w, c in zip(*np.unique(L["click"]["weapon"], return_counts=True))}))
    try:
        env.set_lessons(("lg",), ("rl",), ("rl",))
        said = ""
    except ValueError as e:
        said = str(e)
    C.check("cannot judge" in said, "6. a weapon a lesson cannot judge is refused: {}".format(said[:90]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=2800)
    ap.add_argument("--seed", type=int, default=8)
    o = ap.parse_args()
    C.setup()
    G, r, last = real(o.map, o.frames, o.seed)
    print({k: v for k, v in r.items() if k != "bad"})
    for b in r["bad"][:10]:
        print("   ", b)
    C.check(r["rows"] >= 200 and not r["bad"] and r["came"] >= 10 and r["none"] >= 10 and r["cut_short"] >= 3 and r["dealt"] >= 5,
            "1. 2. {} rows ({} fired), each as this test's own log of the game: {} with a next rocket, {} with none ({} windows closed by a death or a "
            "round's end), {} whose rocket dealt something; wrong {}".format(r["rows"], r["fired"], r["came"], r["none"], r["cut_short"], r["dealt"], r["place"]))
    C.check(r["unfinished"] >= 3, "3. {} rows unfinished at a rollout's end are not ok".format(r["unfinished"]))
    C.check(r["again"] >= 20, "4. \"came ready again\" of {} real rockets as the log has it".format(r["again"]))
    learner(last[0], last[1])
    rail_out(G)
    C.finish()


if __name__ == "__main__":
    main()
