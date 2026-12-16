"""(3.0g-nc; docs/runs/3.0g-nc/CARD.md "The click label"; CLAUDE.md rule 8) The click label does what its name says: on a frame his click
trigger could fire with the rail or the shotgun and he did not, fire is worth the damage the shot would have dealt and hold what his own next
shot of that weapon within one reload really dealt, and his click trigger is moved toward the better (game/cf_click.py,
teacher/train/cf_loss30f.py click_rows, click_loss). Feeds the decision: may 3.0g-nc and 3.0d-rr train with the click label?

    python -m tests.g30.test_click_label [--map bloodrun] [--frames 3000] [--seed 5] [--scripted-only]

Scripted frames (seconds):
  1. a frame a rail shot would hit (80), held, his next rail shot 10 frames later misses: v_fire 0.8, v_hold 0: the push is toward fire
  2. a frame a rail shot would miss, held, his next rail shot 20 frames later hits: v_hold 0.8 x gamma ** 20: the push is toward hold
  3. fired frames, frames his click trigger was not asked on, frames his fire finger was locked, the enemy's seats: never labelled
  4. the window: a rail shot 60 frames later counts, 61 does not (the frame then labelled 0); the shotgun's 40 and 41
  5. a round's end (or his death) closes the window: a shot on that frame counts, one after it does not
  6. the rollout's end: a frame whose window is still open is not labelled; one whose shot already came is
  7. the gradient on the click trigger's two scores equals p_k (v_k - E) x the frame's weight (scale 1, no cap, gate open)
  8. its memory cap is its own: _memory_cap with the click label's readout leaves the aim label's untouched
  8b. its level is its own, with its own minibatch floor (f30_click_level_min_frames): 3 frames a minibatch are levelled
Real frames (minutes; 3.0d's end playing itself, tests/f30/cf_drive.py), one pass a weapon where every seat owns only it and the gauntlet
(3.0d's end rarely holds either: 112 rail frames of 8,000 on Blood Run), and one pass of the plain game:
  9. on every frame he fired with the rail or the shotgun, v_fire equals the damage the game booked for his shot (damage_book by_w) and
     the game's own count of his hits (seat_wc: hits x 80, pellets x 5): the would-have-fired shot is the game's
 10. the candidates are exactly those of the definition worked out apart (the click trigger's own test fire_ready on the state before the
     frame, the weapon after the weapon key, both alive, no death, the round not over, the line clear)
 11. every finished held frame's v_hold and k equal the window worked out apart from the game's records of his shots and hits
 12. no candidate on a weapon that is not the rail or the shotgun (the plain game: lightning, rockets, machine gun, plasma frames)"""
import argparse
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def scripted():
    import numpy as np
    import torch
    import cf_common  # noqa: F401  (cf_common first: it brings in its parts)
    import cf_click as CK
    from teacher import torch_policy as TP
    from teacher.train import cf_loss30f as CF
    from teacher.train import ppo_epoch30 as PE
    RG, SG, LG = 1, 4, 2
    n = 2
    gam = 0.999

    def run(frames, n_frames):
        """frames: {f: dict(cand=, w=, fire=, fired=, sh_w=, sh_dmg=, close=)} per seat 0 (seat 1 nothing) -> ClickWindows"""
        W = CK.ClickWindows(n, 512)
        for f in range(n_frames):
            d = frames.get(f, {})
            z = np.zeros(n, bool)
            cand, fired, close = z.copy(), z.copy(), z.copy()
            w, fire, sh_w, sh_dmg = np.full(n, -1), np.zeros(n, np.float32), np.full(n, -1), np.zeros(n, np.float32)
            cand[0], fired[0], close[0] = d.get("cand", False), d.get("fired", False), d.get("close", False)
            w[0], fire[0], sh_w[0], sh_dmg[0] = d.get("w", -1), d.get("fire", 0.0), d.get("sh_w", -1), d.get("sh_dmg", 0.0)
            W.frame(f, cand, w, fire, fired, sh_w, sh_dmg, close)
        return W

    def one(W, t, n_frames):
        R = W.take(0, n_frames)
        k = np.nonzero((R["t"] == t) & (R["seat"] == 0))[0]
        return {kk: v[k[0]] for kk, v in R.items()} if len(k) else None

    # 1, 2: the two pushes
    W1 = run({0: dict(cand=True, w=RG, fire=80.0), 10: dict(sh_w=RG, sh_dmg=0.0)}, 80)
    W2 = run({0: dict(cand=True, w=RG, fire=0.0), 20: dict(sh_w=RG, sh_dmg=80.0)}, 80)
    r1, r2 = one(W1, 0, 80), one(W2, 0, 80)
    C.check(r1["ok"] and r1["k"] == 10 and r1["hold"] == 0.0 and r1["fire"] == 80.0 and r2["ok"] and r2["k"] == 20 and r2["hold"] == 80.0,
            "1-2. the windows: held at a would-hit frame, his rail 10 frames later missed: hold {} k {}; held at a would-miss frame, his rail "
            "20 frames later hit: hold {} k {}".format(r1["hold"], r1["k"], r2["hold"], r2["k"]))

    def fake_u(Ws, n_frames, extra=None):
        """the learner's stored frames for click_rows: one seat 0 of each ClickWindows Ws as a seat of its own (seats 0, 1, ...), plus an
        enemy seat that does not learn; extra(u) changes them"""
        T, N = n_frames, len(Ws) + 1
        parts = []
        for j, W in enumerate(Ws):
            R = W.take(0, n_frames)
            m = R["seat"] == 0
            parts.append({k: (v[m] if k != "seat" else np.full(int(m.sum()), j, np.int16)) for k, v in R.items()})
        R = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}
        R["t"], R["seat"] = R["t"].long(), R["seat"].long()
        u = SimpleNamespace(F30L=dict(click_rows=R), F30R=dict(ready=torch.ones(T, N, dtype=torch.bool), kind=torch.ones(T, N, dtype=torch.int8)),
                            B_WPN=torch.full((T, N), RG), b_act=torch.zeros(T, N, 13, dtype=torch.long), b_w=torch.ones(T, N))
        u.b_w[:, N - 1] = 0.0
        for j, W in enumerate(Ws):                           # (the weapon he held there, as the learner stored it)
            for t in range(T):
                if W.cand[t % 512, 0]:
                    u.B_WPN[t, j] = int(W.w[t % 512, 0])
        if extra is not None:
            extra(u)
        return u

    ctx = SimpleNamespace(gamma=gam, clip=0.2, N=3, dev=torch.device("cpu"), CHK_=[None, None])
    rows, rd = CF.click_rows(ctx, fake_u([W1, W2], 80))
    want_vh = 0.8 * gam ** 20
    C.check(rows is not None and len(rows["t"]) == 2 and abs(float(rows["vf"][0]) - 0.8) < 1e-6 and float(rows["vh"][0]) == 0.0
            and float(rows["vf"][1]) == 0.0 and abs(float(rows["vh"][1]) - want_vh) < 1e-6 and rd["w"]["rg"]["frames"] == 2,
            "1-2. click_rows: v_fire {:.3f}, v_hold {:.3f} (the miss); v_fire {:.3f}, v_hold {:.6f} = 0.8 x {} ** 20 = {:.6f}".format(
                float(rows["vf"][0]), float(rows["vh"][0]), float(rows["vf"][1]), float(rows["vh"][1]), gam, want_vh))

    def grads(rows, T, N, logits, scale=1.0, A5=None):
        z = torch.tensor(logits, dtype=torch.float32).reshape(1, 1, 2).expand(T, N, 2).clone().requires_grad_(True)
        P = torch.softmax(z, -1)
        A = torch.zeros(T, N, 13, dtype=torch.long)
        if A5 is not None:
            A[..., 5] = A5
        one = torch.ones(T, N)
        X = dict(P={5: P}, r={5: one.clone()}, A=A, hm1={5: one}, wgt=one, wsum=torch.tensor(float(T * N)), a_lp=torch.ones(T, N),
                 rows=dict(click=dict(t=rows["t"], i=rows["seat"], vf=rows["vf"], vh=rows["vh"])), adds=dict(click=z))
        lev = CF.Level(1.0, 1e6, 0)
        lev.st["click"]["s"] = scale                         # (the level in force: 1, to read the term's own gradient)
        acc = CF.Pushes()
        rdp = dict(p_fire=0.0, p_n=0.0)
        loss = CF.click_loss(SimpleNamespace(f30_cap=1e9), ctx, X, acc, lev, rdp)
        g = torch.autograd.grad(loss, z)[0]
        return g, P.detach(), rdp, acc
    g, P, rdp, acc = grads(rows, 80, 3, [0.3, -0.4])
    push_fire = -float(g[0, 0, 1])                           # (the descent's move of the fire score: minus the gradient)
    push_hold_case = -float(g[0, 1, 1])
    C.check(push_fire > 0 and push_hold_case < 0 and float(g[0, 0].sum()).__abs__() < 1e-9,
            "1-2. the push: the would-hit frame held then a miss moves his fire score up ({:+.3e}); the would-miss frame held then a hit "
            "moves it down ({:+.3e}); the two scores' moves sum to 0".format(push_fire, push_hold_case))
    # 7. the gradient is p_k (v_k - E) x the frame's weight
    wn = 1.0 / (80 * 3)
    ok7 = True
    for j in range(2):
        p = P[0, j].double()
        v = torch.tensor([float(rows["vh"][j]), float(rows["vf"][j])], dtype=torch.float64)
        E = float((p * v).sum())
        want = p * (v - E) * wn
        ok7 &= bool(torch.allclose(-g[0, j].double(), want, atol=1e-9, rtol=1e-5))
    others = g.clone()
    others[0, 0] = 0.0
    others[0, 1] = 0.0
    C.check(ok7 and float(others.abs().max()) == 0.0 and abs(rdp["p_fire"] - float(P[0, :2, 1].sum())) < 1e-6 and rdp["p_n"] == 2,
            "7. the gradient on the two scores = p_k (v_k - E) x the frame's weight on both labelled frames (to 1e-5), 0 on every other "
            "frame and seat; his p_fire readout {:.4f} over {} frames".format(rdp["p_fire"] / max(rdp["p_n"], 1), rdp["p_n"]))
    # 3. fired, not asked, locked, the enemy's seat: never labelled
    W3 = run({0: dict(cand=True, w=RG, fire=80.0, fired=True, sh_w=RG, sh_dmg=80.0), 5: dict(cand=True, w=RG, fire=80.0),
              6: dict(cand=True, w=RG, fire=80.0), 7: dict(cand=True, w=RG, fire=80.0), 70: dict(sh_w=RG, sh_dmg=0.0)}, 80)

    def mk3(u):
        u.F30R["ready"][6, 0] = False                        # (frame 6: his click trigger not asked as played)
        u.b_act[7, 0, 5] = TP.KS_CODE + 3                    # (frame 7: the fire finger locked, a key set)
    rows3, rd3 = CF.click_rows(ctx, fake_u([W3], 80, mk3))
    lab3 = sorted(int(t) for t in rows3["t"]) if rows3 is not None else []
    R3 = W3.take(0, 80)
    C.check(lab3 == [5] and rd3["not_asked"] == 1 and rd3["locked"] == 1 and rd3["fired_n"] == 1 and rd3["fired_max_err"] == 0.0
            and bool(R3["fired"][R3["t"] == 0][0]),
            "3. labelled frames {} of the candidates {}: the fired frame 0 not (fired, fire - real {}), frame 6 not asked ({}), frame 7 the "
            "finger locked ({})".format(lab3, sorted(int(t) for t in R3["t"]), rd3["fired_max_err"], rd3["not_asked"], rd3["locked"]))
    rows3b, _ = CF.click_rows(ctx, fake_u([W3], 80, lambda u: u.b_w.__setitem__((slice(None), 0), 0.0)))
    C.check(rows3b is None, "3. the same frames on a seat that does not learn (weight 0): none labelled")
    # 4. the window's edge
    res4 = {}
    for wpn, d in ((RG, 60), (RG, 61), (SG, 40), (SG, 41)):
        Wd = run({0: dict(cand=True, w=wpn, fire=0.0), d: dict(sh_w=wpn, sh_dmg=50.0)}, 120)
        res4[(wpn, d)] = one(Wd, 0, 120)
    C.check(res4[(RG, 60)]["hold"] == 50.0 and res4[(RG, 60)]["k"] == 60 and res4[(RG, 61)]["hold"] == 0.0 and res4[(RG, 61)]["k"] == -1
            and res4[(RG, 61)]["ok"] and res4[(SG, 40)]["hold"] == 50.0 and res4[(SG, 41)]["hold"] == 0.0 and res4[(SG, 41)]["ok"]
            and int(CK.WINDOW[RG]) == 60 and int(CK.WINDOW[SG]) == 40,
            "4. the window (rail {}, shotgun {} frames): a rail shot at +60 counts (hold {}), +61 not (hold {}, finished); the shotgun's "
            "+40 counts ({}), +41 not ({})".format(int(CK.WINDOW[RG]), int(CK.WINDOW[SG]), res4[(RG, 60)]["hold"], res4[(RG, 61)]["hold"],
                                                  res4[(SG, 40)]["hold"], res4[(SG, 41)]["hold"]))
    W4o = run({0: dict(cand=True, w=RG, fire=0.0), 5: dict(sh_w=LG, sh_dmg=6.0), 30: dict(sh_w=RG, sh_dmg=80.0)}, 80)
    C.check(one(W4o, 0, 80)["hold"] == 80.0 and one(W4o, 0, 80)["k"] == 30,
            "4. a shot of another weapon (the lightning at +5) does not close the rail's window: his rail at +30 counts")
    # 5. the round's end and his death
    W5a = run({0: dict(cand=True, w=RG, fire=80.0), 5: dict(close=True), 6: dict(sh_w=RG, sh_dmg=80.0)}, 80)
    W5b = run({0: dict(cand=True, w=RG, fire=80.0), 5: dict(close=True, sh_w=RG, sh_dmg=80.0)}, 80)
    a5, b5 = one(W5a, 0, 80), one(W5b, 0, 80)
    C.check(a5["ok"] and a5["hold"] == 0.0 and a5["k"] == -1 and b5["ok"] and b5["hold"] == 80.0 and b5["k"] == 5,
            "5. the round's end (or his death) at +5 closes the window: a rail at +6 does not count (hold {}), one on the closing frame does "
            "(hold {}, k {})".format(a5["hold"], b5["hold"], b5["k"]))
    # 6. the rollout's end
    W6 = run({0: dict(cand=True, w=RG, fire=80.0), 1: dict(cand=True, w=RG, fire=80.0), 3: dict(sh_w=RG, sh_dmg=0.0),
              20: dict(cand=True, w=RG, fire=80.0)}, 40)
    R6 = W6.take(0, 40)
    ok6 = {int(t): bool(o) for t, o in zip(R6["t"], R6["ok"])}
    rows6, rd6 = CF.click_rows(ctx, fake_u([W6], 40))
    C.check(ok6 == {0: True, 1: True, 20: False} and sorted(int(t) for t in rows6["t"]) == [0, 1] and rd6["cut"] == 1,
            "6. the rollout ends 20 frames after frame 20 (its window open, no shot yet): not labelled (cut {}); frames 0 and 1, whose shot "
            "came at frame 3, labelled".format(rd6["cut"]))
    # 8. its own memory cap
    zz = torch.randn(4, 3, 8, requires_grad=True)
    hs = torch.tanh(zz)
    pg = (hs * torch.randn(4, 3, 8)).sum()
    sig = (hs * torch.randn(4, 3, 8) * 10.0).sum()
    u = SimpleNamespace(G30_MEM=torch.zeros(5, dtype=torch.float64), G30_MEM_CLICK=torch.zeros(5, dtype=torch.float64))
    ex = PE._memory_cap(SimpleNamespace(a=SimpleNamespace(g30_mem_cap=0.5)), u, pg, sig, hs, 0.5, acc="G30_MEM_CLICK")
    gs = torch.autograd.grad(sig + ex, hs, retain_graph=True)[0]
    gu = torch.autograd.grad(pg, hs)[0]
    C.check(abs(float(gs.norm() / gu.norm()) - 0.5) < 1e-5 and float(u.G30_MEM.abs().sum()) == 0.0 and float(u.G30_MEM_CLICK[4]) == 1.0,
            "8. the click label's memory cap: its push on his memory left at {:.5f} x the usual pay's (cap 0.5), counted in its own readout, "
            "the aim label's readout untouched".format(float(gs.norm() / gu.norm())))
    # 8b. its own level, with its own minibatch floor (f30_click_level_min_frames)
    from teacher.train import settings30
    Ts = settings30.load()
    lev = CF.Level(1.0, 1e6, dict(aim=Ts.f30_level_min_frames, click=Ts.f30_click_level_min_frames))
    sc_c = [lev.scale("click", 0.01, 0.04, 3.0) for _ in range(4)]   # (a label 4 x too weak on 3 frames a minibatch: the warm update)
    sc_a = lev.scale("aim", 0.01, 0.04, 3.0)
    m = lev.end_update()
    C.check(Ts.f30_click_level_min_frames <= 3 < Ts.f30_level_min_frames and all(abs(s_ - 4.0) < 1e-9 and ok_ for s_, ok_ in sc_c)
            and sc_a == (1.0, False) and abs(m["click"][1] - 4.0) < 1e-9 and m["aim"][1] is None,
            "8b. the click label's own level (floor f30_click_level_min_frames {}): 3 frames a minibatch levelled (scale {}, in force after the "
            "warm update {}); the aim label's floor {} leaves the same minibatch unscaled ({})".format(
                Ts.f30_click_level_min_frames, sc_c[0][0], m["click"][1], Ts.f30_level_min_frames, sc_a))


def real(mp, frames, seed, only):
    """one pass of real frames; only: 'rg', 'sg' (every seat owns only it and the gauntlet) or '' (the plain game)"""
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "tests", "f30"))
    import cf_drive as D
    G = D.CFGame(D.main_data(), mp, seed)
    env, E = G.env, G.E
    import cf_common as CC
    import cf_click as CK
    from game_weapons import fire_ready
    n = env.n
    wonly = {"rg": E.RG, "sg": E.SG}.get(only)
    res = dict(frames=0, cand=0, cand_eq=0, cand_frames_eq=0, fired=0, fired_eq=0, fired_wc_eq=0, hits=0, win_n=0, win_eq=0, bad=[],
               cand_w=set(), held_other=0)
    recs = []                                                # per frame: (his shot's weapon, its damage by the game's counts, close)
    took = {}
    seen = set()

    def check_windows(lo, hi):
        """11. the windows worked out apart from recs, for the held candidates of frames lo .. hi - 1 whose window finished"""
        R = env.cf.ck.take(max(lo, 0), hi)
        base = max(lo, 0)
        for j in range(len(R["t"])):
            f, s = int(R["t"][j]) + base, int(R["seat"][j])
            if R["fired"][j] or not R["ok"][j] or (f, s) not in took or (f, s) in seen:
                continue
            seen.add((f, s))
            i0 = took[(f, s)]
            w = int(R["weapon"][j])
            hold, k = 0.0, -1
            for d in range(1, int(CK.WINDOW[w]) + 1):
                if i0 + d >= len(recs):
                    break
                sw, sd, cl = recs[i0 + d]
                if sw[s] == w:
                    hold, k = float(sd[s]), d
                    break
                if cl[s]:
                    break
            res["win_n"] += 1
            good = (hold == float(R["hold"][j]) and k == int(R["k"][j]))
            res["win_eq"] += int(good)
            if not good and len(res["bad"]) < 5:
                res["bad"].append(("window", f, s, w, hold, k, float(R["hold"][j]), int(R["k"][j])))
    for t in range(frames):
        if wonly is not None:
            env.has[:] = False
            env.has[:, [wonly, E.G]] = True
            env.ammo[:, wonly] = E.AMMO_MAX[wonly]
            env.weapon[:] = np.where(env.weapon == E.G, E.G, wonly)
        Sb = SimpleNamespace(weapon=np.array(env.weapon[:n], copy=True), cool=np.array(env.cool[:n], copy=True),
                             fire_cd=np.array(env.fire_cd[:n], copy=True), ammo=np.array(env.ammo[:n], copy=True),
                             has=np.array(env.has[:n], copy=True), rsp_wait=np.array(env.rsp_wait[:n], copy=True))
        wc0 = np.array(env.seat_wc, copy=True)
        G.step()
        cf = env.cf
        f = cf.t
        r = f % CC.SHOT_RING
        en_ = env._others_arr()[:n, 0]
        held = np.asarray(cf.held1[r], np.int64)
        ready = fire_ready(Sb, held)
        clear = env._cf_clear_now
        want = (cf.on[r] & cf.alive0[r] & cf.en_alive0[r] & ~cf.me_died[r] & ~cf.en_died[r] & ~cf.done[r] & clear & ready
                & np.isin(held, (E.RG, E.SG)))
        got = cf.ck.cand[f % 512]
        res["frames"] += 1
        res["cand_frames_eq"] += int(np.array_equal(want, got))
        res["cand"] += int(got.sum())
        res["cand_eq"] += int((want & got).sum())
        res["held_other"] += int((~np.isin(held, (E.RG, E.SG)) & cf.alive0[r] & cf.en_alive0[r] & clear).sum())
        for s in np.nonzero(got)[0]:
            res["cand_w"].add(int(cf.ck.w[f % 512, s]))
        dwc = np.asarray(env.seat_wc) - wc0                  # (the game's counts of his shots and hits this frame, by weapon)
        sh_w = np.full(n, -1)
        sh_d = np.zeros(n)
        for s in range(n):
            for w, per in ((E.RG, 80.0), (E.SG, 5.0)):
                if dwc[s, w, 0] > 0:
                    sh_w[s], sh_d[s] = w, per * dwc[s, w, 1]
        recs.append((sh_w, sh_d, (cf.me_died[r] | cf.done[r] | ~cf.alive0[r]).copy()))
        for s in np.nonzero(got & cf.ck.fired[f % 512])[0]:  # 9. the fired frames: the label's shot against the game's
            res["fired"] += 1
            fv, rv = float(cf.ck.fire[f % 512, s]), float(cf.ck.real[f % 512, s])
            res["fired_eq"] += int(fv == rv)
            res["fired_wc_eq"] += int(fv == sh_d[s] and sh_w[s] == cf.ck.w[f % 512, s])
            res["hits"] += int(rv > 0)
            if fv != rv and len(res["bad"]) < 5:
                res["bad"].append(("fired", f, int(s), fv, rv, float(sh_d[s])))
        for s in np.nonzero(got & ~cf.ck.fired[f % 512])[0]:
            took[(f, int(s))] = len(recs) - 1
        if f % 400 == 399:                                   # (11: frames 100 to 500 back, their windows of at most 60 frames closed)
            check_windows(f + 1 - 500, f + 1 - 100)
    check_windows(env.cf.t + 1 - 500, env.cf.t + 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--only", default=None, help="(one pass a process: rg, sg or plain)")
    ap.add_argument("--scripted-only", action="store_true")
    a = ap.parse_args()
    C.setup()
    if a.only is None:
        import torch  # noqa: F401
        scripted()
        if not a.scripted_only:
            import subprocess
            bad = 0
            for only in ("rg", "sg", "plain"):
                cmd = [sys.executable, "-m", "tests.g30.test_click_label", "--map", a.map, "--frames",
                       str(a.frames if only != "plain" else max(a.frames // 2, 500)), "--seed", str(a.seed), "--only", only]
                bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
            if bad:
                C.BAD.append("{} real-frame pass(es) failed".format(bad))
        C.finish()
    only = "" if a.only == "plain" else a.only
    res = real(a.map, a.frames, a.seed, only)
    name = only or "the plain game"
    print("== {} {}: {}".format(a.map, name, {k: v for k, v in res.items() if k != "bad"}))
    if res["bad"]:
        print("   bad", res["bad"])
    C.check(res["cand_frames_eq"] == res["frames"], "10. {}: the candidates are those of the definition worked out apart on {} of {} frames "
            "({} candidates)".format(name, res["cand_frames_eq"], res["frames"], res["cand"]))
    C.check(res["cand_w"] <= {1, 4}, "12. {}: every candidate's weapon is the rail or the shotgun ({}); frames of another weapon in hand, "
            "both alive, the line clear: {}".format(name, sorted(res["cand_w"]), res["held_other"]))
    if only:
        C.check(res["fired"] > 0 and res["fired_eq"] == res["fired"] and res["fired_wc_eq"] == res["fired"],
                "9. {}: on {} of {} frames he fired ({} hit), v_fire is the damage the game booked for his shot, and on {} the game's own "
                "count of his hits x the damage".format(name, res["fired_eq"], res["fired"], res["hits"], res["fired_wc_eq"]))
        C.check(res["win_n"] > 0 and res["win_eq"] == res["win_n"], "11. {}: v_hold and k equal the window worked out apart from the "
                "game's records on {} of {} finished held frames".format(name, res["win_eq"], res["win_n"]))
    else:
        C.check(res["held_other"] > 0, "12. the plain game: {} frames of another weapon in hand with the enemy in clear line, none a "
                "candidate".format(res["held_other"]))
    C.finish()


if __name__ == "__main__":
    main()
