"""(ex_3.0_3, docs/exploiters/ex_3.0_3.md section 3, "The same two lessons for a hidden enemy"; CLAUDE.md rule 8) The rockets' aim lesson and their
fire-now-or-wait lesson judge an enemy he has no clear line to as the card says. Feeds the decision: may the two lessons teach ex_3.0_3 rockets around corners?

    python -m tests.ex303.test_hidden_lessons [--maps bloodrun,campgrounds,toxicity,sinister] [--frames 3000] [--start folder]

Real games: ex_3.0_3's start against 3.0d's end, eight matches, his seats owning the rocket launcher and the gauntlet alone, the fire key pressed at random now
and then. Each map's game is played twice from the same random numbers, the hidden lessons on and off. The test keeps its own log (the line to the
enemy, his belief's age when he chose, the splash spot he read, distances). Against it:
  1. the aim's hidden rows (KIND_ROCKET_HID): no clear line on the choice's frame, believed under 2.5 s ago, the enemy within 500 units when the rocket leaves, at
     least one cell whose rocket hurts the enemy without killing himself; the rows in view (KIND_ROCKET) all have the clear line
  2. the miss curve of a hidden row: each cell's error is to the nearest such cell, found here by measuring to every one of them; the trainer's own sums
     (cf_loss30f.aim_scores, torch) give the game's (cf_aim.cf_aim_scores)
  3. the wait lesson's hidden rows: exactly the frames his rocket could fire with no clear line, believed, the enemy within 500 units, and a rocket now would
     deal him something or the view is within 15 degrees of the splash spot he read; among them rockets that would have dealt nothing
  4. a frame the pre-aim lesson judged and the flown rocket judges holds one row, the flown rocket's
  5. off: no hidden row; on or off the games are the same to the bit, and so is every row in view
  6. the learner: a hidden row's waiting is charged the rocket time lost of his rockets at hidden enemies, a row in view that of those in view; the two
     signals "aim" and "aim_hidden" ("click" and "click_hidden") push only on their own rows' frames, each with its own level"""
import argparse
import multiprocessing as mp_
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from tests.d30 import common as C  # noqa: E402

START = os.path.join("data", "runs", "start_ex303_from_30d")
LESSONS = (("rl", "mg", "sg", "hmg", "g"), ("rl", "sg"), ("rl",))


def play(mp, frames, start, hidden, seed=11):
    """one game -> dict: cfa {frame: entry}, waits, rockets (frames from the count's 0), log, digest of the places"""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from tests.g30.drive import CheckGame
    G = CheckGame(mp, 8, seed, os.path.join(start, "policy.pt"), os.path.join(start, "control_30d_end.pt"))
    env, E = G.env, G.E
    n, his = env.n, np.arange(0, env.n, 2)
    env.set_seat_values(his, {"AIM_LABEL": True})
    env.set_lessons(*LESSONS, hidden=hidden)
    rng = np.random.default_rng(seed)
    log, out, rolls, where = {}, dict(cfa={}, waits=[], rockets=[]), 0, []
    pre0, drop0, dropped = env._cf_rocket_pre, env._cf_drop_pre, [0]

    def pre(rec):
        bt = np.array(env.v02_bt_now[:n], np.float64)
        S_ = env.sp_frame[1]
        spot = (S_["has"].copy(), S_["point"].copy())
        pre0(rec)
        t, r = env.cf.t, env.cf.t % 256
        log[t] = dict(bt=bt, spot=spot, way=np.array(env._rw_now["way"]), could=np.array(env._rw_now["could"]), shots=np.array(env.cf.rk_shots[r]),
                      eye=np.array(env._eye(rec.state)[:n]), left=np.array(env.cf.rw.left[t % 512]), alive=np.array(env.cf.alive0[r] & env.cf.en_alive0[r]))

    def drop(t0, seats):
        e = env.cf.cfa.get(t0)
        if e is not None:
            dropped[0] += int((np.isin(e["seats"], seats) & (e["kind"] == 2)).sum())
        return drop0(t0, seats)
    env._cf_rocket_pre, env._cf_drop_pre = pre, drop
    step0 = env.step

    def step(a):
        a = np.array(a)
        a[his, 5] = rng.random(len(his)) < 0.06
        return step0(a)
    env.step = step
    for f in range(frames):
        env.has[his] = False
        env.has[np.ix_(his, [E.RL, E.G])] = True
        env.ammo[his, E.RL] = 25
        G.step()
        t = env.cf.t
        log[t].update(clear=np.array(env.cf.clear[t % 256]), shut=np.array(env.cf.me_died[t % 256] | env.cf.en_died[t % 256] | env.cf.done[t % 256]))
        where.append(env.state[:n, :3].tobytes())
        if t + 1 - rolls >= 400 or f == frames - 1:
            L = env.cf_take(rolls, t + 1)
            out["cfa"].update(L["cfa"])
            for nm in ("waits", "rockets"):
                out[nm].append({k: (v.astype(np.int64) + rolls if k == "t" else v) for k, v in L[nm].items()})
            rolls = t + 1
    for nm in ("waits", "rockets"):
        out[nm] = {k: np.concatenate([x[k] for x in out[nm]]) for k in out[nm][0]}
    import hashlib
    out.update(log=log, dropped=dropped[0], digest=hashlib.sha256(b"".join(where)).hexdigest(), dmg=np.asarray(env.seat("DMG_W"), np.float32)[0, E.RL], tw=float(env.dmg_taken_w))
    return out


def angle(a, b):
    import numpy as np
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1.0, 1.0))))


def judge(mp, frames, start, q):
    """a map's two games, checked; what main prints -> the queue"""
    import numpy as np
    on = play(mp, frames, start, True)
    got = mp_.get_context("spawn").Queue()
    p = mp_.get_context("spawn").Process(target=other, args=(mp, frames, start, got))
    p.start()
    off = got.get()
    p.join()
    import cf_aim as CA
    log, res = on["log"], dict(map=mp, aim=0, aim_seen=0, aim_bad=0, once=0, waits=0, wait_bad=0, missing=0, wasted=0, near_spot=0, curve=0.0, curve_n=0, learner=0.0)
    some = []
    for t, e in on["cfa"].items():
        key = list(zip(e["seats"].tolist()))
        res["once"] += len(key) - len(set(key))
        flown = np.nonzero(np.isin(e["kind"], CA.ROCKET_KINDS))[0]
        for j, i in enumerate(flown):
            s, lag = int(e["seats"][i]), int(e["lag"][i])
            L, leave = log[t], log[t + lag]
            apart = np.linalg.norm(leave["shots"][s] - leave["shots"][s ^ 1])
            if e["kind"][i] == CA.KIND_ROCKET:
                res["aim_seen"] += 1
                res["aim_bad"] += int(not L["clear"][s])
                continue
            res["aim"] += 1
            good = (e["dealt"][j] > 0) & (e["own"][j] < 128)
            res["aim_bad"] += int(L["clear"][s] or not L["bt"][s] < 2.5 or apart > 500.01 or not good.any())
            if len(some) < 40:
                some.append({k: e[k][[i]] for k in ("seats", "weapon", "kind", "err_turn", "err_pitch", "hits", "hitp")} | dict(
                    dealt=e["dealt"][[j]], own=e["own"][[j]], dw=e["dw"][[i]], tw=e["tw"][[i]]))
    # 2. the miss curve, and the trainer's sums
    import torch
    from teacher.train import cf_loss30f as CF
    rng = np.random.default_rng(0)
    for e in some:
        qt, qp = rng.dirichlet(np.ones(CA.NT))[None], rng.dirichlet(np.ones(CA.NP))[None]
        st, sp = CA.cf_aim_scores(e, qt, qp)
        a, b = e["err_turn"][0].astype(float), e["err_pitch"][0].astype(float)
        good = ((e["dealt"][0] > 0) & (e["own"][0] < 128)).reshape(CA.NT, CA.NP)
        gi, gj = np.nonzero(good)
        worth = np.zeros((CA.NT, CA.NP))
        for i in range(CA.NT):
            dt = np.abs(a[i] - a[gi])
            for j in range(CA.NP):
                c = i * CA.NP + j
                d, o = float(e["dealt"][0, c]), int(e["own"][0, c])
                miss = -0.1 * np.log(1 + np.hypot(np.minimum(dt, 360 - dt), b[j] - b[gj]).min() / 5.0)
                worth[i, j] = (float(e["dw"][0]) * d - float(e["tw"][0]) * (o & 127)) / 100 - (o >= 128) + (0 if d > 0 else miss)
        res["curve"] = max(res["curve"], np.abs(worth @ qp[0] - st[0]).max(), np.abs(qt[0] @ worth - sp[0]).max())
        res["curve_n"] += 1
        T = lambda x: torch.as_tensor(np.asarray(x))         # noqa: E731
        R = dict(dealt=T(e["dealt"]).reshape(1, CA.NT, CA.NP), own=T(e["own"]).reshape(1, CA.NT, CA.NP), dw=T(e["dw"]), tw=T(e["tw"]))
        hits = CF.unpack_bits(T(e["hits"]), CA.NT * CA.NP).reshape(1, CA.NT, CA.NP).double()
        lt, lp = CF.aim_scores(hits, T(a[None]), T(b[None]), T(qt), T(qp), kind=T(e["kind"]).long(), rocket=R)
        res["learner"] = max(res["learner"], float(np.abs(lt.numpy() - st).max()), float(np.abs(lp.numpy() - sp).max()))
    # 3. the wait rows
    W = on["waits"]
    have = {}
    for j in range(len(W["t"])):
        t, s = int(W["t"][j]), int(W["seat"][j])
        if not W["hid"][j]:
            res["wait_bad"] += int(not log[t]["clear"][s])
            continue
        have[(t, s)] = j
        L = log[t]
        res["waits"] += 1
        near = bool(L["spot"][0][s]) and angle(L["spot"][1][s] - L["eye"][s], L["way"][s].astype(float)) <= 16.0    # (a degree: the game
        #                                                      measures from the eye the spot was found from, this log a frame's move on)
        res["near_spot"] += int(near)
        res["wasted"] += int(W["now_dealt"][j] <= 0 and W["ok"][j])
        ok = not L["clear"][s] and L["bt"][s] < 2.5 and L["could"][s] and np.linalg.norm(L["shots"][s] - L["shots"][s ^ 1]) <= 500.0
        res["wait_bad"] += int(not ok or (W["ok"][j] and not (W["now_dealt"][j] > 0 or near)))
    for t, L in log.items():                                 # (none left out: those near the spot)
        for s in range(0, 16, 2):
            if (L["could"][s] and L["alive"][s] and not L["shut"][s] and not L["clear"][s] and L["bt"][s] < 2.5 and L["spot"][0][s]
                    and np.linalg.norm(L["shots"][s] - L["shots"][s ^ 1]) <= 500.0 and angle(L["spot"][1][s] - L["eye"][s], L["way"][s].astype(float)) <= 14.0):
                res["missing"] += int((t, s) not in have)
    res["dropped"] = on["dropped"]
    # 5. off
    res["off_hidden"] = off["hidden"]
    res["same_game"] = on["digest"] == off["digest"]
    res["same_seen"] = seen_rows(on) == off["seen"]
    res["rows"] = (on["waits"], on["rockets"], float(on["dmg"]), on["tw"])
    q.put(res)


def seen_rows(g):
    """a digest of every row in view of both lessons (and the pre-aim's where no flown rocket took its place)"""
    import hashlib
    import numpy as np
    import cf_aim as CA
    h = hashlib.sha256()
    for t in sorted(g["cfa"]):
        e = g["cfa"][t]
        keep = ~np.isin(e["kind"], (CA.KIND_PRE, CA.KIND_ROCKET_HID))
        order = np.argsort(e["seats"][keep], kind="stable")
        rk = e["kind"][np.isin(e["kind"], CA.ROCKET_KINDS)] == CA.KIND_ROCKET
        if not keep.any():
            continue
        for k in ("seats", "kind", "err_turn", "err_pitch", "hits"):
            h.update(e[k][keep][order].tobytes())
        h.update(e["dealt"][rk].tobytes())
    W = g["waits"]
    k = ~W["hid"]
    for nm in ("t", "seat", "now_dealt", "now_own", "then_dealt", "k", "ok", "near", "came"):
        h.update(np.asarray(W[nm][k]).tobytes())
    return h.hexdigest()


def other(mp, frames, start, q):
    import numpy as np
    g = play(mp, frames, start, False)
    import cf_aim as CA
    q.put(dict(hidden=int(sum((e["kind"] == CA.KIND_ROCKET_HID).sum() for e in g["cfa"].values())) + int(np.sum(g["waits"]["hid"])), digest=g["digest"], seen=seen_rows(g)))


def learner(W, S, dw, tw):
    """6. the learner's rows, and each signal's own frames"""
    import numpy as np
    import torch
    from teacher.train import cf_loss30f as CF
    T, n = int(max(W["t"].max(), S["t"].max())) + 1, 16
    tt = lambda d: {k: torch.as_tensor(np.asarray(v)) for k, v in d.items()}   # noqa: E731
    W, S = tt(W), tt(S)
    for d in (W, S):
        d["dw"], d["tw"] = torch.full((len(d["t"]),), dw), torch.full((len(d["t"]),), tw)
    act = torch.zeros(T, n, 13, dtype=torch.long)
    f = W["fired"].bool()
    act[W["t"].long()[f], W["seat"].long()[f], CF.FIRE_J] = 1
    u = SimpleNamespace(F30L=dict(wait_rows=W, rocket_shots=S), F30R=dict(ready=torch.ones(T, n), kind=torch.ones(T, n)), B_WPN=torch.zeros(T, n, dtype=torch.long),
                        b_act=act, b_w=torch.ones(T, n))
    rows, rd = CF.rocket_wait_rows(None, u)
    worth = lambda p, j: (dw * float(W[p + "dealt"][j]) - tw * float(W[p + "own"][j])) / 100.0 - float(W[p + "kill"][j])   # noqa: E731
    lost = {}
    for h in (False, True):                                  # (the rocket time lost, worked out here)
        near = (S["dist"] <= 500) & ((S["view"] > 0.5) if not h else ((S["view"] < 0.5) & (S["belief_s"] < 2.5)))
        d, a = near & S["burst"].bool(), near & S["again_done"].bool()
        w = (dw * S["dealt"].double() - tw * S["own"].double()) / 100.0 - S["kill"].double()
        lost[h] = float(w[d].mean()) * float(S["again_hid" if h else "again"].double()[a].mean()) if bool(d.any()) else 0.0
    lost[True] = max(lost[True], 0.0)
    want = [(int(W["t"][j]), int(W["seat"][j]), worth("now_", j), (worth("then_", j) - int(W["k"][j]) / 32.0 * lost[bool(W["hid"][j])] if bool(W["came"][j]) else 0.0), bool(W["hid"][j]))
            for j in range(len(W["t"])) if not bool(f[j]) and bool(W["ok"][j])]
    got = list(zip(rows["t"].tolist(), rows["seat"].tolist(), rows["vf"].tolist(), rows["vh"].tolist(), rows["hid"].tolist()))
    worst = max((max(abs(a[2] - b[2]), abs(a[3] - b[3])) for a, b in zip(got, want)), default=9.0)
    h = rd["hidden"]
    C.check([(x[0], x[1], x[4]) for x in got] == [(x[0], x[1], x[4]) for x in want] and worst < 1e-5 and h["rows"] >= 20,
            "6. the learner's {} wait rows ({} at a hidden enemy) worth what the card says, largest difference {:.1e}; a reload's wait costs {:.3f} in view, {:.3f} hidden".format(
                len(got), h["rows"], worst, lost[False], lost[True]))
    # a rocket into nothing is never worth more than waiting with none fired, at a dear rocket time too (his rockets made worth 1 each)
    S2 = dict(S, dealt=torch.full_like(S["dealt"], 100.0), own=torch.zeros_like(S["own"]), kill=torch.zeros_like(S["kill"]), again=torch.ones_like(S["again"]),
              again_hid=torch.ones_like(S["again_hid"]))
    u.F30L["rocket_shots"] = S2
    r2, rd2 = CF.rocket_wait_rows(None, u)
    u.F30L["rocket_shots"] = S
    none = torch.tensor([float(W["now_dealt"][j]) <= 0 and not bool(W["came"][j]) for j in range(len(W["t"])) if not bool(f[j]) and bool(W["ok"][j])])
    C.check(int(none.sum()) >= 20 and not bool((r2["vf"][none] > r2["vh"][none]).any()) and rd2["hidden"]["time"]["a_reload"] > 0.5,
            "6. a rocket that deals nothing, none following: {} rows, firing worth more on {}, a reload's wait costing {:.2f}".format(
                int(none.sum()), int((r2["vf"][none] > r2["vh"][none]).sum()), rd2["hidden"]["time"]["a_reload"]))
    print("   hidden: firing now worth {:.3f}, waiting {:.3f}; firing now worth more on {:.0%}, waiting on {:.0%}; the {} rows where a rocket now would deal nothing: firing {:.3f}, waiting {:.3f}".format(
        h["v_fire"], h["v_wait"], h["fire_better"], h["wait_better"], h["wasted"]["rows"], h["wasted"]["v_fire"], h["wasted"]["v_wait"]))
    print("   in view: firing now worth {:.3f}, waiting {:.3f}; firing now worth more on {:.0%}".format(rd["v_fire"], rd["v_wait"], rd["fire_better"]))
    # each signal its own rows and level
    Tn, N = 12, 4
    g = torch.Generator().manual_seed(1)
    P = {j: torch.softmax(torch.randn(Tn, N, k, generator=g), -1) for j, k in ((3, 61), (4, 35), (5, 2))}
    A = torch.zeros(Tn, N, 13, dtype=torch.long)
    adds = dict(aim=torch.zeros(Tn, N, 96, requires_grad=True), click=torch.zeros(Tn, N, 2, requires_grad=True))
    one = torch.ones(Tn, N)

    def aim_rows(t, i, kind):
        k = len(t)
        dealt = torch.zeros(k, 61, 35, dtype=torch.uint8)
        dealt[:, 20:25, 10:15] = 60
        return dict(t=torch.tensor(t), i=torch.tensor(i), et=torch.linspace(-60, 60, 61).repeat(k, 1), ep=torch.linspace(-30, 30, 35).repeat(k, 1), hits=(dealt > 0).float(),
                    weapon=torch.zeros(k), kind=torch.full((k,), kind), lag=torch.full((k,), 2),
                    rocket=dict(dealt=dealt, own=torch.zeros_like(dealt), dw=torch.full((k,), 1.5), tw=torch.full((k,), 0.9)))
    X = dict(P=P, r={j: one.clone() for j in P}, A=A, hm1={j: one.clone() for j in P}, wgt=one, wsum=one.sum(), a_lp=torch.randn(Tn, N, generator=g) * 1e-2,
             rows=dict(aim=aim_rows([1, 2], [0, 1], 3), aim_hidden=aim_rows([5, 6, 7], [2, 3, 0], 4),
                       click=dict(t=torch.tensor([1]), i=torch.tensor([0]), vf=torch.tensor([0.5]), vh=torch.tensor([0.1])),
                       click_hidden=dict(t=torch.tensor([8]), i=torch.tensor([1]), vf=torch.tensor([-0.2]), vh=torch.tensor([0.1]))), adds=adds)
    lev, acc = CF.Level(dict(aim=1.0, click=1.0, aim_hidden=0.5, click_hidden=0.5), 1e9, 1), CF.Pushes()
    a_, ctx = SimpleNamespace(f30_cap=1e9), SimpleNamespace(clip=0.2)
    frames = {}
    for nm, fn, ad in (("aim", CF.signal_loss, "aim"), ("aim_hidden", CF.signal_loss, "aim"), ("click", CF.click_loss, "click"), ("click_hidden", CF.click_loss, "click")):
        gr = torch.autograd.grad(fn(a_, ctx, X, acc, lev, name=nm), adds[ad])[0]
        frames[nm] = sorted((int(t), int(i)) for t, i in torch.nonzero(gr.abs().sum(-1) > 0).tolist())
    ratio = {k: acc.d[k]["levelled"] / acc.d[k]["usual"] for k in CF.SIGNALS}
    C.check(all(frames[k] == sorted(zip(X["rows"][k]["t"].tolist(), X["rows"][k]["i"].tolist())) for k in CF.SIGNALS)
            and all(abs(ratio[k] - lev.level[k]) < 1e-5 for k in CF.SIGNALS),
            "6. each signal pushes on its own rows' frames alone {}, at its own level {}".format(frames, {k: round(v, 3) for k, v in ratio.items()}))


def main():
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,campgrounds,toxicity,sinister")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--start", default=os.path.join(C.main_checkout(), START))
    o = ap.parse_args()
    ctx = mp_.get_context("spawn")
    jobs = []
    for mp in o.maps.split(","):
        q = ctx.Queue()
        p = ctx.Process(target=judge, args=(mp, o.frames, o.start, q))
        p.start()
        jobs.append((p, q))
    R = [q.get() for p, q in jobs]
    for p, _ in jobs:
        p.join()
    s = lambda k: sum(r[k] for r in R)                       # noqa: E731
    for r in R:
        print({k: v for k, v in r.items() if k != "rows"}, flush=True)
    C.setup()
    C.check(s("aim") >= 100 and s("aim_seen") >= 100 and s("aim_bad") == 0, "1. {} aim rows at a hidden enemy, {} in view: each where the card has it (wrong {})".format(s("aim"), s("aim_seen"), s("aim_bad")))
    C.check(s("curve_n") >= 20 and max(r["curve"] for r in R) < 1e-6 and max(r["learner"] for r in R) < 1e-6,
            "2. the miss curve of {} hidden rows slopes to the nearest cell that hurts him (largest difference {:.1e}); the trainer's sums the same ({:.1e})".format(
                s("curve_n"), max(r["curve"] for r in R), max(r["learner"] for r in R)))
    C.check(s("waits") >= 100 and s("wait_bad") == 0 and s("missing") == 0 and s("wasted") >= 30,
            "3. {} wait rows at a hidden enemy, {} near the splash spot, {} whose rocket now would deal nothing: wrong {}, left out {}".format(
                s("waits"), s("near_spot"), s("wasted"), s("wait_bad"), s("missing")))
    C.check(s("once") == 0, "4. no frame holds two aim rows of a seat ({} pre-aim rows gave way to the flown rocket's)".format(s("dropped")))
    C.check(s("off_hidden") == 0 and all(r["same_game"] and r["same_seen"] for r in R), "5. off: {} hidden rows; the games the same to the bit {}, the rows in view the same {}".format(
        s("off_hidden"), [r["same_game"] for r in R], [r["same_seen"] for r in R]))
    (W0, S0, dw, tw), T = R[0]["rows"], int(R[0]["rows"][0]["t"].max()) + 100
    W = {k: np.concatenate([r["rows"][0][k] + (T * j if k == "t" else 0) for j, r in enumerate(R)]) if k == "t" else np.concatenate([r["rows"][0][k] for r in R]) for k in W0}
    S = {k: np.concatenate([r["rows"][1][k] + (T * j if k == "t" else 0) for j, r in enumerate(R)]) if k == "t" else np.concatenate([r["rows"][1][k] for r in R]) for k in S0}
    learner(W, S, dw, tw)
    C.finish()


if __name__ == "__main__":
    main()
