"""(3.0f S4b; CLAUDE.md rule 8) The truth of the brain's new readouts holds what each name says, on real seeded frames: 3.0d's end playing
itself through the checks' player (tests/f30/brain_drive.py), whole games, every frame recorded (the game's info["aux"] with its new columns,
game/brain_truth_30f.py, and the game's own state beside it). Feeds the decision: may stage S5 teach the brain's and the tracker's new
readouts (teacher/ahead.py labels30f, teacher/tracker.py now30f and near30f) from these columns?

    python -m tests.f30.test_brain_truth [--frames 2400] [--maps bloodrun,campgrounds]

1. The bag: en_has_<w>, en_ammo_<w> against the game's `has` and `ammo` of the enemy's seat, every frame and weapon.
2. The lethal stack: me_lethal kills by the game's own rule (inputs_weapon_choice.would_kill) and one point less does not.
3. "He has me in view and is turned toward me": only where the game's sight test of the enemy's seat (`visible`) holds, and the enemy's view
   within 15 degrees of the line to my middle by the recorded yaw, pitch and places.
4. "He is shooting at me": every frame it holds, within the last 0.5 s an enemy shot (his ammo fell) left while he aimed at me, or his
   damage reached me; and every such shot raises it.
5. The place in half a second (ahead.labels30f): the enemy's recorded place 20 frames on, from my place at the tick, turned to my facing
   then, to the unit.
6. Where he next appears (ahead.labels30f): the first frame after the tick with the line clear (en_los), its direction from my recorded eye
   to the enemy's recorded middle then, turned to my facing at the tick; en_los holds on the frames the game's own `visible` holds; some
   labels lie outside my view's cone (any direction).
7. The tracker's window (tracker.History30f, near30f): the margin at the first death of either within 5 s after a contact is the
   survivor's lethal stack by would_kill (brute force) from the recorded health and armor, signed; damage each way is the recorded sum up
   to that death.
8. The shot count (game/fair_records.py fr_shot): no more shots perceived of a weapon than the enemy fired of it."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def record(mp, seed, frames):
    import numpy as np
    from tests.f30.brain_drive import BrainGame, save_path
    G = BrainGame(save_path(), mp, seed)
    env, E = G.env, G.E
    n = env.n
    R = {k: [] for k in ("aux", "has", "ammo", "hp", "armor", "vis", "pos", "yaw", "pitch", "duck", "done", "shot", "los4")}
    foe = np.arange(n) ^ 1
    for _ in range(frames):
        _, info, _ = G.step()
        R["aux"].append(np.asarray(info["aux"], np.float32).copy())
        R["has"].append(np.asarray(env.has, bool)[:n].copy())
        R["ammo"].append(np.asarray(env.ammo, np.float64)[:n].copy())
        R["hp"].append(np.asarray(env.hp, np.float64)[:n].copy())
        R["armor"].append(np.asarray(env.armor, np.float64)[:n].copy())
        R["vis"].append(np.asarray(env.visible, bool)[:n].copy())
        R["pos"].append(np.asarray(env.state, np.float64)[:n, :3].copy())
        R["yaw"].append(np.asarray(env.yaw, np.float64)[:n].copy())
        R["pitch"].append(np.asarray(env.pitch, np.float64)[:n].copy())
        R["duck"].append(np.asarray(env.duck, bool)[:n].copy())
        R["done"].append(np.asarray(G.prev_done, bool)[:n].copy())
        R["shot"].append(np.asarray(env.fr_shot, np.float32)[:n].copy())
        st_ = np.asarray(env.state, np.float32)                  # (the game's own sight test, _los, aimed at the label's point: the middle)
        R["los4"].append(env._los(env._eye(st_)[:n], st_[foe, :3] + np.array([0, 0, 4.0], np.float32)) & (env.hp[:n] > 0) & (env.hp[foe] > 0))
    out = {k: np.stack(v) for k, v in R.items()}
    out["cols"] = tuple(E.AUX_COLS)
    out["E"] = E
    return out


def lethal_brute(hp, ar, absorb):
    import numpy as np
    from inputs_weapon_choice import would_kill
    if hp <= 0:
        return 0.0
    for d in range(1, int(np.ceil(hp + ar)) + 2):
        if bool(would_kill(np.array([hp]), np.array([ar]), np.array([float(d)]), absorb)[0]):
            return float(d)
    return None


def check_map(mp, seed, frames):
    import numpy as np
    import torch
    from teacher import ahead as ahead_
    from teacher import tracker as tracker_
    R = record(mp, seed, frames)
    E = R["E"]
    A, cols = R["aux"], R["cols"]
    IX = {c: i for i, c in enumerate(cols)}
    T, n = A.shape[0], A.shape[1]
    foe = np.arange(n) ^ 1
    tag = "{} ({} frames)".format(mp, T)
    # 1. the bag
    bad = 0
    for w, wn in enumerate(E.WEAPONS):
        bad += int((A[:, :, IX["en_has_" + wn]] != R["has"][:, foe, w]).sum())
        bad += int((A[:, :, IX["en_ammo_" + wn]] != R["ammo"][:, foe, w].astype(np.float32)).sum())
    kinds = int(R["has"][:, :, :3].any(0).sum())
    C.check(bad == 0, "{} 1. the bag: en_has and en_ammo equal the game's has and ammo of the enemy's seat on every frame and weapon "
            "({} cells differ; seats x rocket/rail/lightning ever owned: {} of {})".format(tag, bad, kinds, 3 * n))
    # 2. the lethal stack
    lb, lc = 0, 0
    for t in range(0, T, 7):
        for s in range(n):
            hp, ar = R["hp"][t, s], R["armor"][t, s]
            if hp > 0:
                lc += 1
                lb += int(lethal_brute(hp, ar, E.ARMOR_ABSORB) != A[t, s, IX["me_lethal"]])
    C.check(lb == 0, "{} 2. me_lethal is the least damage that kills by would_kill on {} of {} frames checked".format(tag, lc - lb, lc))
    # 3. in view and turned toward me
    aims = A[:, :, IX["en_aims_me"]] > 0.5
    vis_foe = R["vis"][:, foe]
    eye_h = np.where(R["duck"], E.VIEW_H_DUCK, E.VIEW_H)
    eye_f = R["pos"][:, foe] + np.stack([np.zeros_like(eye_h[:, foe]), np.zeros_like(eye_h[:, foe]), eye_h[:, foe]], -1)
    to = R["pos"] + np.array([0, 0, 4.0]) - eye_f
    yr, pr = np.radians(R["yaw"][:, foe]), np.radians(R["pitch"][:, foe])
    view = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1)
    ang = np.degrees(np.arccos(np.clip((view * to).sum(-1) / (np.linalg.norm(to, axis=-1) + 1e-9), -1, 1)))
    alive = (R["hp"] > 0) & (R["hp"][:, foe] > 0)
    want = vis_foe & (ang <= 15.0) & alive
    C.check(bool((aims == want).all()) and aims.sum() > 0,
            "{} 3. en_aims_me holds exactly where the enemy's own sight test holds and his view is within 15 degrees of my middle: {} "
            "frames of {} with it, {} differ; of the frames the enemy sees me, {:.1%} turned toward me".format(
                tag, int(aims.sum()), T * n, int((aims != want).sum()), float(want.sum()) / max(1, int((vis_foe & alive).sum()))))
    # 4. shooting at me
    am = R["ammo"]
    fired = np.zeros((T, n), bool)
    fired[1:] = ((am[1:] < am[:-1]).any(-1))                     # (a seat's ammo fell: a shot left; the gauntlet uses none)
    hit = np.zeros((T, n), bool)
    hit = (A[:, :, IX["dmg_taken"]] > 0) & (A[:, foe, IX["dmg_dealt"]] > 0)
    at_me = (fired[:, foe] & aims) | hit
    sm = A[:, :, IX["en_shoot_me"]] > 0.5
    expl = np.zeros_like(sm)
    for t in range(T):
        expl[t] = at_me[max(0, t - 19):t + 1].any(0)
    dies = (A[:, :, IX["died"]] > 0.5) | (A[:, :, IX["en_died"]] > 0.5)
    unexplained = sm & ~expl
    missed = at_me & ~sm & ~dies & alive
    C.check(int(unexplained.sum()) == 0 and int(missed.sum()) == 0 and sm.sum() > 0,
            "{} 4. en_shoot_me on {} frames: {} without a shot at me or his damage in the 0.5 s before; {} shots at me (his ammo fell "
            "while he aimed, or his damage) that did not raise it".format(tag, int(sm.sum()), int(unexplained.sum()), int(missed.sum())))
    # 5 and 6. the readout ahead's new truth
    K = 8
    Tw = ((T - 1) // K) * K
    ac = [IX[c] for c in ahead_.X30F_COLS]
    aux_t = torch.from_numpy(A[:Tw + 1][..., ac])
    done_t = torch.from_numpy(R["done"][:Tw].astype(np.float32))
    f05, f05_m, ndir, ndir_m, nin, nin_m = (x.numpy() for x in ahead_.labels30f(aux_t, done_t, ahead_.X30F_COLS, K))
    tf = np.arange(K - 1, Tw, K)
    yaw = np.radians(R["yaw"][tf])
    c_, s_ = np.cos(yaw), np.sin(yaw)
    dw = R["pos"][np.minimum(tf + 20, T - 1)][:, foe] - R["pos"][tf]
    want05 = np.stack([c_ * dw[..., 0] + s_ * dw[..., 1], -s_ * dw[..., 0] + c_ * dw[..., 1], dw[..., 2]], -1) / 1000.0
    m05 = f05_m > 0.5
    err05 = np.abs(f05 - want05)[m05].max() * 1000.0 if m05.any() else 0.0
    nowd = np.linalg.norm(A[tf][..., [IX["en_fwd"], IX["en_left"]]], axis=-1)[m05]
    moved = np.linalg.norm(want05[..., :2] * 1000.0 - A[tf][..., [IX["en_fwd"], IX["en_left"]]], axis=-1)[m05]
    C.check(m05.sum() > 0 and err05 < 0.5,
            "{} 5. the place in half a second: on {} ticks asked, the label is the enemy's recorded place 20 frames on, turned to my "
            "facing at the tick, within {:.3f} units (the enemy moved {:.0f} units on average in that half second; his distance then "
            "{:.0f})".format(tag, int(m05.sum()), err05, float(moved.mean()) if len(moved) else 0.0, float(nowd.mean()) if len(nowd) else 0))
    los = A[:, :, IX["en_los"]] > 0.5
    vis = R["vis"] & alive
    C.check(bool((los == R["los4"]).all()) and los.sum() > 0,
            "{} 6a. en_los equals the game's own sight function (_los) from his eye to the enemy's middle on every frame ({} frames with a "
            "clear line, {} differ); it holds on {:.2%} of the {} frames the game's sight test holds (its cone, a line to 8 units up: the "
            "rest are partial sightings whose middle is hidden) and on {} frames outside his view".format(
                tag, int(los.sum()), int((los != R["los4"]).sum()), float((los & vis).sum()) / max(1, vis.sum()), int(vis.sum()),
                int((los & ~vis).sum())))
    md = ndir_m > 0.5
    derr, behind, asked = [], 0, int((nin_m > 0.5).sum())
    for k, s in zip(*np.nonzero(md)):
        t0 = tf[k]
        ts = t0 + 1 + int(np.argmax(los[t0 + 1:, s]))
        eye = R["pos"][ts, s] + np.array([0, 0, eye_h[ts, s]])
        mid = R["pos"][ts, foe[s]] + np.array([0, 0, 4.0])
        d = mid - eye
        cc, ss = np.cos(np.radians(R["yaw"][t0, s])), np.sin(np.radians(R["yaw"][t0, s]))
        v = np.array([cc * d[0] + ss * d[1], -ss * d[0] + cc * d[1], d[2]])
        v /= np.linalg.norm(v)
        derr.append(float(np.degrees(np.arccos(np.clip((v * ndir[k, s]).sum(), -1, 1)))))
        behind += int(v[0] < np.cos(np.radians(55.0)))
        assert ts - t0 <= ahead_.NEXT_FR
    C.check(len(derr) > 0 and max(derr) < 0.05,
            "{} 6b. where he next appears: {} ticks asked, {} with a clear line within 2 s; the label's direction is the recorded eye to "
            "the enemy's middle at the first clear frame, turned to the tick's facing, within {:.4f} degrees; {} of them outside his view's "
            "cone".format(tag, asked, len(derr), max(derr) if derr else -1, behind))
    # 7. the tracker's window: the margin and the damage each way
    H = tracker_.History30f(n, T + 8)
    for t in range(T):
        H.put(t, A[t], IX, R["done"][t])
    mb, mc, db = 0, 0, 0
    for q in range(0, T - tracker_.FIGHT_W - 1, 5):
        Y, M = H and tracker_.near30f(H, q)
        Y, M = Y.numpy(), M.numpy()
        for s in range(n):
            if not M[s, tracker_.X_DEALT]:
                continue
            w = slice(q + 1, q + tracker_.FIGHT_W + 1)
            dd = (A[w, s, IX["died"]] > 0.5) | (A[w, s, IX["en_died"]] > 0.5)
            en = R["done"][w, s] & ~(A[w, s, IX["died"]] > 0.5)
            last = (int(np.argmax(dd)) if dd.any() else tracker_.FIGHT_W)
            stop = min(last, int(np.argmax(en)) if en.any() else tracker_.FIGHT_W)
            want_d = A[w, s, IX["dmg_dealt"]][:stop + 1].sum() / 100.0
            db += int(abs(Y[s, tracker_.X_DEALT] - want_d) > 0.02)
            if not M[s, tracker_.X_MARGIN] or not dd.any():
                continue
            t_ = q + 1 + last
            me_d, en_d = A[t_, s, IX["died"]] > 0.5, A[t_, s, IX["en_died"]] > 0.5
            if me_d and en_d:
                want = 0.0
            elif en_d:
                want = lethal_brute(R["hp"][t_, s], R["armor"][t_, s], E.ARMOR_ABSORB)
            else:
                want = -lethal_brute(R["hp"][t_, foe[s]], R["armor"][t_, foe[s]], E.ARMOR_ABSORB)
            mc += 1
            mb += int(abs(Y[s, tracker_.X_MARGIN] * 100.0 - want) > 0.6)
    C.check(mc > 0 and mb == 0 and db == 0,
            "{} 7. the tracker's window: the margin at the first death within 5 s of a contact is the survivor's lethal stack by would_kill "
            "(signed) on {} of {} rows with a death; damage dealt in 5 s the recorded sum to the death on all but {} rows".format(
                tag, mc - mb, mc, db))
    # 8. the shot count: perceived shots by weapon no more than fired
    fired_w = np.zeros((n, len(E.WEAPONS)))
    for t in range(1, T):
        dw_ = R["ammo"][t - 1] - R["ammo"][t]
        fired_w += (dw_ > 0) * (R["hp"][t] > 0)[:, None]
    seen_w = R["shot"].sum(0)
    over = (seen_w > fired_w[foe] + 0.5)
    C.check(not over.any() and seen_w.sum() > 0,
            "{} 8. the shot count: {} shots perceived (by weapon {}), never more of a weapon than the enemy fired ({})".format(
                tag, int(seen_w.sum()), seen_w.sum(0).astype(int).tolist(), fired_w.sum(0).astype(int).tolist()))
    return dict(f05_asked=int(m05.sum()), next_asked=asked, next_found=len(derr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--maps", default="bloodrun,campgrounds")
    ap.add_argument("--seed", type=int, default=77)
    o = ap.parse_args()
    C.setup()
    maps = o.maps.split(",")
    if len(maps) > 1:                                        # (a map a process: the settings load once in a process)
        import subprocess
        bad = 0
        for i, mp in enumerate(maps):
            bad += subprocess.call([sys.executable, "-m", "tests.f30.test_brain_truth", "--frames", str(o.frames), "--maps", mp,
                                    "--seed", str(o.seed + i)], cwd=ROOT, creationflags=C.child_flags()) != 0
        print("{} map(s) failed".format(bad), flush=True)
        sys.exit(1 if bad else 0)
    import torch
    torch.set_num_threads(4)
    check_map(maps[0], o.seed, o.frames)
    C.finish()


if __name__ == "__main__":
    main()
