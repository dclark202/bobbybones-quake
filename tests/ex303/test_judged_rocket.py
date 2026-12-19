"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 3; CLAUDE.md rule 8) The judged rocket is the game's own rocket. Feeds the decision: may the
rocket lessons score a rocket he did not fire by it?

    python -m tests.ex303.test_judged_rocket [--map bloodrun] [--frames 4500] [--seed 5]

Real games: 3.0d's end plays itself on one map, eight matches, every seat owning only the rocket launcher and the gauntlet, the fire key
held down with the enemy in view, every fourth seat looking steeply down and firing (his own splash), health and armor set to random numbers every second. Every rocket
fired is flown again by rockets_judged from the frame it left along the view it left with, on the recorded frames:
  1. burst within the flight (24 frames): the same frame's flight, the same burst point to the bit, the same damage to the enemy and to
     himself, the same "his own splash kills him" (one the judged flight leaves out, bursting too far from both to matter: the game's dealt
     nothing; frames a third thing changed the stack between are counted apart)
  2. a rocket still flying after 24 frames: the judged one deals nothing
  3. many cells at once give the same answers as one at a time (a cell does not depend on the others)
  4. the wait lesson's record of each real rocket (cf_rocket.RocketWaits) holds what the game booked for that very rocket, by its own count
     of the hits (the damage book), on frames where one rocket burst
Scripted: 5. a rocket at his own feet that kills him is worth less than a miss (cf_aim_scores: the same cell a worth under any miss's)."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def real(mp, frames, seed):
    import numpy as np
    from tests.f30 import cf_drive as D
    G = D.CFGame(D.main_data(), mp, seed, games=8)
    env, E = G.env, G.E
    import cf_rocket as CR
    env.set_lessons(("rl", "mg", "sg", "hmg", "g"), ("rl", "sg"), ("rl",))
    n = env.n
    shots, bursts, judged = {}, [], []
    fire0, boom0 = env._shot_projectile, env._explode_ql

    def fire(rec, s, wpn, *a):
        k = (int(s), env.cf.t)
        if wpn == E.RL and (~env.ra[s]).any():
            shots[k] = dict(way=np.array(a[4][s], np.float32), slot=int((~env.ra[s]).argmax()))
        return fire0(rec, s, wpn, *a)

    def boom(i, ep, direct_on, hit_dir, s, st, back):
        hp, ar = np.array(env.hp), np.array(env.armor)
        out = boom0(i, ep, direct_on, hit_dir, s, st, back)
        b = dict(st["bursts"][-1], t=env.cf.t, hp=hp, ar=ar)
        bursts.append(b)
        return out
    env._shot_projectile, env._explode_ql = fire, boom
    live, pairs = {}, []
    step0, rng = env.step, np.random.default_rng(seed)
    down = np.arange(n) % 4 == 1

    def step(a):
        a = np.array(a)
        a[:, 5] = np.where(np.asarray(env.visible[:n], bool) | down, 1, a[:, 5])
        if env.cf is not None and env.cf.t % 40 == 0:
            env.hp[:n] = np.where(env.hp[:n] > 0, rng.integers(5, 150, n), env.hp[:n])
            env.armor[:n] = rng.integers(0, 100, n)
        env.pitch[:n] = np.where(down, rng.uniform(40.0, 85.0, n), env.pitch[:n])
        return step0(a)
    env.step = step
    res = dict(shots=0, late=0, late_bad=0, cut=0, n=0, at=0, frame=0, dealt=0, own=0, kill=0, kills=0, own_n=0, hits=0, direct=0, worst_at=0.0,
               worst_d=0.0, worst_o=0.0, apart=0, far=0, bad=[])
    for f in range(frames):
        env.has[:] = False
        env.has[:, [E.RL, E.G]] = True
        env.ammo[:, E.RL] = 25
        env.weapon[:] = np.where(env.weapon == E.G, E.G, E.RL)
        nb = len(bursts)
        G.step()
        t = env.cf.t
        for (s, tt), v in list(shots.items()):
            live[(s, v["slot"])] = dict(v, t=tt, s=s)
            pairs.append(live[(s, v["slot"])])
            del shots[(s, tt)]
            res["shots"] += 1
        for b in bursts[nb:]:
            v = live.pop((b["seat"], b["slot"]), None)
            if v is not None:
                v["burst"] = b
        for q in [q for q, v in live.items() if not env.ra[q[0], q[1]]]:
            live.pop(q)["gone"] = t
        for v in [v for v in pairs if v["t"] == t - CR.FLIGHT_FRAMES + 1]:
            J = env.rockets_judged([v["s"]], v["t"], v["way"][None, None])
            got = {k: J[k][0, 0] for k in J}
            b = v.get("burst")
            judged.append((v, got))
            if b is None:
                if "gone" in v:
                    res["cut"] += 1
                else:
                    res["late"] += 1
                    res["late_bad"] += int(got["frame"] != -1 or got["dealt"] != 0 or got["own"] != 0)
                continue
            res["n"] += 1
            res["hits"] += int(b["dealt"] > 0)
            res["direct"] += int(b["direct"])
            res["own_n"] += int(b["own"] > 0)
            far = got["frame"] < 0 and b["dealt"] == 0 and b["own"] == 0
            res["far"] += int(far)
            d_at = float(np.abs(got["at"] - b["at"]).max()) if not far else 0.0
            res["worst_at"] = max(res["worst_at"], d_at)
            res["worst_d"] = max(res["worst_d"], abs(float(got["dealt"]) - b["dealt"]))
            res["worst_o"] = max(res["worst_o"], abs(float(got["own"]) - b["own"]))
            r = b["t"] % 256
            same_stack = float(env.cf.rk_hp[r, v["s"]]) == float(b["hp"][v["s"]]) and float(env.cf.rk_armor[r, v["s"]]) == float(b["ar"][v["s"]])
            ok = (far or got["frame"] == b["t"] - v["t"], d_at == 0.0, got["dealt"] == b["dealt"], got["own"] == b["own"], bool(got["kill"]) == b["own_kill"])
            res["frame"] += int(ok[0])
            res["at"] += int(ok[1])
            res["dealt"] += int(ok[2])
            res["own"] += int(ok[3])
            res["kill"] += int(ok[4] or not same_stack)
            res["apart"] += int(not same_stack)
            res["kills"] += int(b["own_kill"])
            if not all(ok[:4]) or (not ok[4] and same_stack):
                if len(res["bad"]) < 6:
                    res["bad"].append((v["s"], v["t"], ok, {k: (got[k].tolist() if hasattr(got[k], "tolist") else got[k]) for k in got}, {k: b[k] for k in ("t", "at", "dealt", "own", "own_kill", "direct")}))
    # 3. the same rockets, many cells at once
    last = [v for v in pairs if v["t"] > env.cf.t - 200 and v["t"] <= env.cf.t - CR.FLIGHT_FRAMES + 1][:40]
    ways = np.stack([v["way"] for v in last])
    same = 0
    for v in last:
        many = env.rockets_judged([v["s"]], v["t"], ways[None])
        one = [env.rockets_judged([v["s"]], v["t"], w[None, None]) for w in ways]
        same += int(all(np.array_equal(many[k][0, j], one[j][k][0, 0]) for j in range(len(ways)) for k in many))
    res["many"], res["many_n"] = same, len(last)
    # 4. the wait lesson's record of the real rockets
    t1 = env.cf.t + 1
    R, S = env.cf.rw.take(t1 - 480, t1)
    want = {(v["s"], v["t"]): v for v in pairs}
    bad = 0
    for j in range(len(S["t"])):
        v = want.get((int(S["seat"][j]), int(S["t"][j]) + t1 - 480))
        b = None if v is None else v.get("burst")
        bad += int(v is None or (b is not None and not (S["dealt"][j] == b["dealt"] and S["own"][j] == b["own"] and bool(S["kill"][j]) == b["own_kill"]
                                                        and S["burst"][j])) or (b is None and S["dealt"][j] != 0))
    res["rec_n"], res["rec_bad"] = len(S["t"]), bad
    res["rows"] = {k: (int(np.sum(R[k])) if R[k].dtype == bool else len(R[k])) for k in ("t", "fired", "came", "ok", "near")}
    cfa = [e for e in env.cf.cfa.values() if len(e["dealt"])]
    res["aim_rows"] = sum(len(e["dealt"]) for e in cfa)
    res["aim_cells_dealt"] = float(np.mean([(e["dealt"] > 0).mean() for e in cfa])) if cfa else None
    return res


def scripted():
    import numpy as np
    import cf_common  # noqa: F401
    import cf_aim as CA
    import cf_rocket as CR
    k, cells = 1, CA.NT * CA.NP
    dealt, own = np.zeros((k, cells), np.uint8), np.zeros((k, cells), np.uint8)
    i, j = 10, 20                                            # (a cell whose rocket deals him 40 and herself 30, and the same with his death)
    for kill in (0, CR.KILL):
        dealt[0, i * CA.NP + j], own[0, i * CA.NP + j] = 40, 30 + kill
        e = dict(seats=np.array([0]), weapon=np.array([0]), hits=np.packbits(dealt > 0, axis=1), dealt=dealt.copy(), own=own.copy(),
                 err_turn=np.full((1, CA.NT), 60.0), err_pitch=np.full((1, CA.NP), 60.0), kind=np.array([CA.KIND_ROCKET]),
                 dw=np.array([1.5]), tw=np.array([0.9]))
        qt, qp = np.zeros((1, CA.NT)), np.zeros((1, CA.NP))
        qp[0, j], qt[0, i] = 1.0, 1.0
        st, sp = CA.cf_aim_scores(e, qt, qp)
        miss = -0.1 * np.log1p(np.hypot(60.0, 60.0) / 5.0)
        want = (1.5 * 40 - 0.9 * 30) / 100.0 - (1.0 if kill else 0.0)
        good = abs(st[0, i] - want) < 1e-9 and abs(sp[0, j] - want) < 1e-9 and abs(st[0, i + 1] - miss) < 1e-9
        C.check(good and (st[0, i] < miss if kill else st[0, i] > miss), "5. a rocket that deals him 40 and himself 30{}: worth {:.3f} (want "
                "{:.3f}), a miss by 85 degrees {:.3f}".format(" and kills him" if kill else "", st[0, i], want, st[0, i + 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    C.setup()
    r = real(a.map, a.frames, a.seed)
    print({k: v for k, v in r.items() if k != "bad"}, flush=True)
    for b in r["bad"]:
        print("   ", b, flush=True)
    C.check(r["n"] >= 500 and r["frame"] == r["n"] and r["at"] == r["n"], "1. {} real rockets burst within 24 frames ({} of them too far from both "
            "to deal anything): the judged one bursts on the same frame {} times, at the same point {} (largest difference {:.3f} units)".format(
                r["n"], r["far"], r["frame"], r["at"], r["worst_at"]))
    C.check(r["dealt"] == r["n"] and r["own"] == r["n"] and r["hits"] >= 30 and r["own_n"] >= 10, "1. the same damage to the enemy {} of {} ({} "
            "hits, {} direct, largest difference {:.1f}), to himself {} ({} with own splash, largest difference {:.1f})".format(
                r["dealt"], r["n"], r["hits"], r["direct"], r["worst_d"], r["own"], r["own_n"], r["worst_o"]))
    C.check(r["kill"] == r["n"] and r["kills"] >= 10, "1. the same \"his own splash kills him\" {} of {} ({} kills; {} where another hit on the same frame changed his "
            "stack first, counted apart)".format(r["kill"], r["n"], r["kills"], r["apart"]))
    C.check(r["late"] > 0 and r["late_bad"] == 0, "2. {} rockets flew past 24 frames: {} judged ones dealt or burst ({} taken out of the air by a "
            "round's end or a respawn)".format(r["late"], r["late_bad"], r["cut"]))
    C.check(r["many_n"] >= 10 and r["many"] == r["many_n"], "3. {} cells at once give each cell's own answer for {} of {} rockets".format(
        r["many_n"], r["many"], r["many_n"]))
    C.check(r["rec_n"] >= 50 and r["rec_bad"] == 0, "4. the record of {} real rockets: {} not what that rocket dealt".format(r["rec_n"], r["rec_bad"]))
    scripted()
    C.finish()


if __name__ == "__main__":
    main()
