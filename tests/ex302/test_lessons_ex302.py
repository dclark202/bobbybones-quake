"""(ex_3.0_2; docs/exploiters/ex_3.0_2.md, the lessons; CLAUDE.md rule 8) The aim label's ex_3.0_2 lessons do what their names say: the
lightning gun out of it, the rail's flick (judged from half a second before the rail can fire and while it is raised, scored at the shot's
frame), the pre-aim (the rail and the rocket launcher out of sight, scored at the sighting against where the enemy came out), the smooth
curve of their misses, and the every-frame part's "a shot now would hit" lesson only on shots that leave now. Feeds the decision: may
ex_3.0_2 train with these lessons?

    python -m tests.ex302.test_lessons_ex302 [--map campgrounds] [--frames 3000] [--seed 5]

The scores (numpy, game/cf_aim.py cf_aim_scores, and torch, teacher/train/cf_loss30f.py aim_scores):
  1. a usual row with no hit keeps today's rule (- CLOSER x min(error / CLOSER_DEG, 1));
  2. a flick row with a hit: the hit bins score their hit chance, the others 0;
  3. a flick or pre-aim row with no hit: each cell - CLOSER x log(1 + error / 5 degrees), a bin its cells under the other axis's odds; the
     least-error bin scores highest, and the score keeps falling past CLOSER_DEG (30 degrees below 20);
  4. torch's scores equal numpy's on 64 rows of the three kinds with random odds and errors;
  5. the push: on a pre-aim row the expected score's gradient raises the least-error turn and pitch bins most (the learner's ev_grad).
The every-frame part's lesson (cf_loss30f.efp_lesson):
  6. its gradient reaches only rows whose shot leaves at t + 2 (usual rows and flick rows at lag 2), never a pre-aim row or a later flick.
Real frames (3.0d's end playing itself, tests/f30/cf_drive.py; every seat owns only the rail, the rocket launcher and the gauntlet, the
rail and the rockets in hand by turns of 400 frames), worked out apart from the game's rings at the moment each row is written:
  7. every flick row is the rail, its shot frame lag = max(2, the frames until the rail can fire, counted here), the eye it is scored
     from the view of frame t + lag; flick rows with lag 2 and later both come;
  8. every pre-aim row is the rail or the rocket launcher, written on the frame after a sighting u (the enemy noticed at u, not at u - 1,
     both alive, farther than 500); its frame t0 within the 40 frames before u, the line to the enemy not clear at t0 and the enemy
     noticed on none of t0 .. u - 1; its target the enemy's middle at u (the rail) or the floor under him then (the rockets: his place's
     x and y, below him);
  9. a pass with every seat holding only the lightning gun: no row of it, and no frame of it judged."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def entry_of(CA, k, kind, hits=None, et=None, ep=None, rng=None):
    import numpy as np
    NT, NP = CA.NT, CA.NP
    h = np.zeros((k, NT, NP), bool) if hits is None else hits
    et = rng.uniform(-40, 40, (k, NT)) if et is None else et
    ep = rng.uniform(-20, 20, (k, NP)) if ep is None else ep
    return dict(seats=np.arange(k), weapon=np.full(k, CA.RG), hits=np.packbits(h.reshape(k, -1), axis=1),
                err_turn=et.astype(np.float16), err_pitch=ep.astype(np.float16), kind=np.full(k, kind, np.uint8))


def scores_part():
    import numpy as np
    import torch
    import cf_common  # noqa: F401  (cf_common first: it brings in its parts)
    import cf_aim as CA
    from teacher.train import cf_loss30f as CF
    rng = np.random.default_rng(3)
    NT, NP = CA.NT, CA.NP
    # 1. a usual row, no hit: today's rule
    e = entry_of(CA, 1, CA.KIND_USUAL, rng=rng)
    st, sp = CA.cf_aim_scores(e)
    et, ep = np.abs(e["err_turn"].astype(np.float64)), np.abs(e["err_pitch"].astype(np.float64))
    want_t = -CA.CLOSER * np.minimum(np.hypot(et, ep.min(1, keepdims=True)) / CA.CLOSER_DEG, 1.0)
    C.check(np.allclose(st, want_t), "1. a usual row with no hit: today's rule (largest difference {:.1e})".format(float(np.abs(st - want_t).max())))
    # 2. a flick row with hits: the hit bins their chances, the others 0
    h = np.zeros((1, NT, NP), bool)
    h[0, 30, 17] = h[0, 31, 17] = True
    e = entry_of(CA, 1, CA.KIND_FLICK, hits=h, rng=rng)
    st, sp = CA.cf_aim_scores(e)
    miss_t = np.delete(st[0], [30, 31])
    C.check(st[0, 30] > 0 and st[0, 31] > 0 and float(np.abs(miss_t).max()) == 0.0 and sp[0, 17] > 0 and float(np.abs(np.delete(sp[0], 17)).max()) == 0.0,
            "2. a flick row with hits: the hit bins {:.4f}, {:.4f}, every miss bin 0 (largest {:.1e})".format(st[0, 30], st[0, 31], float(np.abs(miss_t).max())))
    # 3. the curve: flick and pre-aim, no hit
    et = np.tile(np.linspace(-45, 45, NT), (1, 1))
    ep = np.tile(np.linspace(-20, 20, NP), (1, 1))
    ok3 = []
    for kind in (CA.KIND_FLICK, CA.KIND_PRE):
        e = entry_of(CA, 1, kind, et=et, ep=ep)
        q_t, q_p = rng.dirichlet(np.ones(NT), 1), rng.dirichlet(np.ones(NP), 1)
        st, sp = CA.cf_aim_scores(e, q_t, q_p)
        et16, ep16 = np.abs(e["err_turn"].astype(np.float64)), np.abs(e["err_pitch"].astype(np.float64))
        cell = -CA.CLOSER * np.log1p(np.hypot(et16[:, :, None], ep16[:, None, :]) / CA.CURVE_DEG)
        want_t = np.einsum("kij,kj->ki", cell, q_p)
        want_p = np.einsum("kij,ki->kj", cell, q_t)
        i20, i30 = int(np.argmin(np.abs(et16[0] - 20))), int(np.argmin(np.abs(et16[0] - 30)))
        ok3.append(np.allclose(st, want_t) and np.allclose(sp, want_p) and int(np.argmax(st[0])) == int(np.argmin(et16[0]))
                   and int(np.argmax(sp[0])) == int(np.argmin(ep16[0])) and st[0, i30] < st[0, i20] and CA.CURVE_DEG == 5.0)
    C.check(all(ok3), "3. flick and pre-aim rows with no hit: each cell - {} x log(1 + error / {} deg), a bin under the other axis's odds; "
            "the least-error bins score highest; 30 degrees below 20 (past CLOSER_DEG {}): {}".format(CA.CLOSER, CA.CURVE_DEG, CA.CLOSER_DEG, ok3))
    # 4. torch against numpy, mixed kinds
    k = 64
    kinds = rng.integers(0, 3, k)
    hh = rng.random((k, NT, NP)) < 0.01
    hh[kinds == CA.KIND_PRE] = False
    hh[::3] = False
    e = entry_of(CA, k, 0, hits=hh, rng=rng)
    e["kind"] = kinds.astype(np.uint8)
    q_t, q_p = rng.dirichlet(np.ones(NT), k), rng.dirichlet(np.ones(NP), k)
    st, sp = CA.cf_aim_scores(e, q_t, q_p)
    tt, tp = CF.aim_scores(torch.from_numpy(hh.astype(np.float64)), torch.from_numpy(e["err_turn"].astype(np.float64)),
                           torch.from_numpy(e["err_pitch"].astype(np.float64)), torch.from_numpy(q_t), torch.from_numpy(q_p),
                           torch.from_numpy(kinds))
    d4 = max(float(np.abs(tt.numpy() - st).max()), float(np.abs(tp.numpy() - sp).max()))
    C.check(d4 < 1e-9, "4. torch's aim_scores equal numpy's on {} rows (kinds {}): largest difference {:.1e}".format(
        k, np.bincount(kinds, minlength=3).tolist(), d4))
    # 5. the push on a pre-aim row
    e = entry_of(CA, 1, CA.KIND_PRE, et=et, ep=ep)
    zt = torch.zeros(1, NT, dtype=torch.float64, requires_grad=True)
    zp = torch.zeros(1, NP, dtype=torch.float64, requires_grad=True)
    Pt, Pp = torch.softmax(zt, -1), torch.softmax(zp, -1)
    st_, sp_ = CF.aim_scores(torch.zeros(1, NT, NP, dtype=torch.float64), torch.from_numpy(e["err_turn"].astype(np.float64)),
                             torch.from_numpy(e["err_pitch"].astype(np.float64)), Pt.detach(), Pp.detach(),
                             torch.tensor([CA.KIND_PRE]))
    gt, _ = CF.ev_grad(Pt, st_)
    gp, _ = CF.ev_grad(Pp, sp_)
    bt, bp = int(np.argmin(np.abs(e["err_turn"][0].astype(np.float64)))), int(np.argmin(np.abs(e["err_pitch"][0].astype(np.float64))))
    C.check(int(torch.argmax(gt[0])) == bt and int(torch.argmax(gp[0])) == bp and float(gt[0, bt]) > 0 and float(gp[0, bp]) > 0,
            "5. the pre-aim row's push raises the least-error bins most (turn bin {}: {:+.2e}; pitch bin {}: {:+.2e})".format(
                bt, float(gt[0, bt]), bp, float(gp[0, bp])))


def efp_part():
    import numpy as np
    import torch
    from types import SimpleNamespace
    import cf_aim as CA
    from teacher.train import cf_loss30f as CF
    T, N = 6, 2
    NT, NP = CA.NT, CA.NP
    efp = torch.zeros(T, N, 9, 1, requires_grad=True)
    rows = dict(t=torch.tensor([0, 1, 2, 3, 4]), i=torch.tensor([0, 0, 1, 1, 0]), hits=torch.ones(5, NT, NP),
                weapon=torch.tensor([CA.MG, CA.RG, CA.RG, CA.RG, CA.RL]),
                kind=torch.tensor([CA.KIND_USUAL, CA.KIND_FLICK, CA.KIND_FLICK, CA.KIND_PRE, CA.KIND_PRE]),
                lag=torch.tensor([2, 2, 9, 2, 2]))
    A = torch.zeros(T, N, 13, dtype=torch.long)
    X = dict(efp=efp, rows=dict(aim=rows), A=A, wgt=torch.ones(T, N))
    loss, _ = CF.efp_lesson(SimpleNamespace(f30_efp_w=1.0), X)
    g = torch.autograd.grad(loss, efp)[0][..., 0]
    got = sorted((t, i, w) for t, i, w in zip(*[x.tolist() for x in torch.nonzero(g != 0, as_tuple=True)]))
    want = [(0, 0, CA.MG), (1, 0, CA.RG)]
    C.check(got == want, "6. the every-frame part's lesson reaches {} (a usual row and a flick at lag 2), not the later flick nor the "
            "pre-aim rows".format(got))


def real_part(mp, frames, seed, only_lg=False):
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "tests", "f30"))
    import cf_drive as D
    G = D.CFGame(D.main_data(), mp, seed)
    import cf_common as CC
    import cf_aim as CA
    env, E = G.env, G.E
    n = env.n
    res = dict(flick=0, flick_bad=[], flick_lag2=0, flick_later=0, pre=0, pre_bad=[], pre_w={}, lg_rows=0, lg_due=0, lg_frames=0)
    w0 = env._cf_write

    def kready(cf, t0, s):
        r0 = t0 % CC.SHOT_RING
        sw = cf.held0[r0][s] != cf.held1[r0][s]
        c = float(max(cf.cool0[r0][s], float(cf.fcd0[r0][s]) + float(E.SWITCH)) if sw else cf.cool0[r0][s])
        c = max(0.0, c - E.DT)
        k = 0
        while c > 1e-4 and k < CC.SHOT_RING // 2:
            k += 1
            c = max(0.0, c - E.DT)
        return k

    def write(t0, seats, weapon, eye, target, cy, cp, hits, hitp, kind, lag):
        cf = env.cf
        for j, s in enumerate(seats):
            if kind[j] == CA.KIND_FLICK:
                res["flick"] += 1
                kr = kready(cf, t0, s)
                good = (weapon[j] == E.RG and int(lag[j]) == max(2, kr) and np.array_equal(eye[j], cf.view[t0 + int(lag[j])]["eye1"][s])
                        and cf.t == t0 + int(lag[j]))
                res["flick_lag2" if lag[j] == 2 else "flick_later"] += 1
                if not good and len(res["flick_bad"]) < 5:
                    res["flick_bad"].append((t0, int(s), int(weapon[j]), int(lag[j]), kr, cf.t))
            elif kind[j] == CA.KIND_PRE:
                res["pre"] += 1
                wn_ = E.WEAPONS[int(weapon[j])]
                res["pre_w"][wn_] = res["pre_w"].get(wn_, 0) + 1
                u = cf.t - 1
                ru, rp = u % CC.SHOT_RING, (u - 1) % CC.SHOT_RING
                Vu = cf.view[u]
                box = np.asarray(Vu["tbox"][s], np.float64)
                far = np.linalg.norm(box + [0, 0, 4.0] - np.asarray(Vu["eye1"][s], np.float64)) > 500.0
                hid = all(not cf.vis0[f % CC.SHOT_RING][s] for f in range(t0, u))
                tg = np.asarray(target[j], np.float64)
                if weapon[j] == E.RG:
                    tgt_ok = np.allclose(tg, box + [0, 0, 4.0], atol=1e-3)
                else:
                    tgt_ok = np.allclose(tg[:2], box[:2], atol=1e-3) and tg[2] < box[2]
                good = (weapon[j] in (E.RG, E.RL) and cf.vis0[ru][s] and not cf.vis0[rp][s] and far and u - 40 <= t0 <= u - 1
                        and not cf.clear[t0 % CC.SHOT_RING][s] and hid and tgt_ok and int(lag[j]) == 2)
                if not good and len(res["pre_bad"]) < 5:
                    res["pre_bad"].append((t0, u, int(s), int(weapon[j]), bool(cf.clear[t0 % CC.SHOT_RING][s]), hid, bool(tgt_ok), bool(far)))
            if weapon[j] == E.LG:
                res["lg_rows"] += 1
        return w0(t0, seats, weapon, eye, target, cy, cp, hits, hitp, kind, lag)
    env._cf_write = write
    for t in range(frames):
        if t % 2 == 0 or only_lg:
            env.has[:] = False
            if only_lg:
                env.has[:, [E.LG, E.G]] = True
                env.ammo[:, E.LG] = E.AMMO_MAX[E.LG]
                env.weapon[:] = np.where(env.weapon == E.G, E.G, E.LG)
            else:
                env.has[:, [E.RG, E.RL, E.G]] = True
                env.ammo[:, E.RG] = E.AMMO_MAX[E.RG]
                env.ammo[:, E.RL] = E.AMMO_MAX[E.RL]
                env.weapon[:] = np.where(np.isin(env.weapon, [E.RG, E.RL]), env.weapon, E.RL if (t // 400) % 2 else E.RG)
        G.step()
        cf = env.cf
        r = cf.t % CC.SHOT_RING
        lg = cf.held1[r] == E.LG
        res["lg_frames"] += int(lg.sum())
        res["lg_due"] += int((lg & cf.cfa_due[cf.t % CC.LABEL_RING]).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="campgrounds")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--one", default="", help="(a real pass of its own process: rr or lg)")
    a = ap.parse_args()
    C.setup()
    if a.one:
        res = real_part(a.map, a.frames if a.one == "rr" else max(a.frames // 3, 600), a.seed, only_lg=a.one == "lg")
        print("==", a.map, a.one, {k: v for k, v in res.items() if not k.endswith("bad")})
        if a.one == "rr":
            C.check(res["flick"] > 0 and not res["flick_bad"] and res["flick_lag2"] > 0 and res["flick_later"] > 0,
                    "7. {} flick rows ({} at lag 2, {} later): every one the rail, its lag max(2, the frames until the rail can fire), scored "
                    "from frame t + lag's eye, written on that frame; bad {}".format(res["flick"], res["flick_lag2"], res["flick_later"],
                                                                                   res["flick_bad"]))
            C.check(res["pre"] > 0 and not res["pre_bad"] and set(res["pre_w"]) == {"rl", "rg"},
                    "8. {} pre-aim rows (by weapon {}): every one written the frame after a sighting farther than 500, its frame within the 40 "
                    "before it, the line not clear then and the enemy not noticed until the sighting; its target his middle (the rail) or the "
                    "floor under him (the rockets); bad {}".format(res["pre"], res["pre_w"], res["pre_bad"]))
        else:
            C.check(res["lg_frames"] > 1000 and res["lg_rows"] == 0 and res["lg_due"] == 0,
                    "9. the lightning gun in hand on {} seat-frames: rows of it {}, frames of it judged {}".format(
                        res["lg_frames"], res["lg_rows"], res["lg_due"]))
        C.finish()
    scores_part()
    efp_part()
    import subprocess
    bad = 0
    for one in ("rr", "lg"):
        cmd = [sys.executable, "-m", "tests.ex302.test_lessons_ex302", "--map", a.map, "--frames", str(a.frames), "--seed", str(a.seed),
               "--one", one]
        bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
    if bad:
        C.BAD.append("{} real-frame pass(es) failed".format(bad))
    C.finish()


if __name__ == "__main__":
    main()
