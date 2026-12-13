"""(3.0f S2; CLAUDE.md rule 8) The name tests of the counterfactual labels, on real seeded frames of check games (3.0d's end playing itself,
tests/f30/cf_drive.py), nothing forced: each label against what really happened on the frames where the course he really played is the
course the label assumes. Feeds the decision: do the labels say what their names say, so S5 may teach from them?

    python -m tests.f30.test_cf_labels [--maps bloodrun,toxicity] [--frames 2400] [--seed 5]

  2a  cfw: a window where he held the weapon throughout and really fired exactly on the frames the label's own rule fires (his seen
      crosshair crossing, the weapon ready), with no shell of his in flight at its start and none bursting after its end: cfw of that
      weapon equals cfw_real (what he really dealt in the window, by the same stack rule); the machine guns excepted (a mean over the
      cone against one real draw): their cone's mean against a thousand draws of the game's own spread rule, from a stream of the test's.
  2a  shells: every real rocket and plasma ball he fired with that weapon in his hand: the shell that deals nothing of the same frame and
      weapon (its view his real one) bursts where the real one burst, with the same damage to the enemy and to himself.
  2b  cff: a click weapon's judged frame on which he really fired: "fire now" equals the value of his real shot; a beam's judged frame
      on which he really held fire over the four frames: "fire" equals his real damage less the price of his real misses.
  2c  cfa: the hand's copy run with his real commands, pad keys and hand noise on the three frames reproduces his real shot view of the
      third frame to the bit; the played step's cell, where his two later commands were the middle bins, against whether a shot along
      his real view of the third frame meets the enemy's box placed where the label places it.
Each check prints its counts."""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def run(mp, frames, seed, save):
    import numpy as np
    sys.path.insert(0, HERE)
    import cf_drive as D
    G = D.CFGame(os.path.join(C.main_checkout(), save) if save else D.main_data(), mp, seed)
    env = G.env
    E = G.E
    import cf_common as CC
    from cf_aim import NT, NP, T0, P0
    cf = None
    real_bursts = []                                         # (frame, owner, weapon, ep, direct, dmg to his enemy, his own)
    orig_e = env._explode

    def rec_burst(fn, i, wpn, ep, direct_on, hit_dir, s, st, back=None):
        n = env.n
        en = int(env._others_arr()[i, 0])
        be, bs = float(st["dmg_enemy"][en]), float(st["dmg_self"][i])
        out = fn(i, wpn, ep, direct_on, hit_dir, s, st, back)
        real_bursts.append((env.cf.t if env.cf is not None else -1, int(i), int(wpn), np.array(ep, np.float32), direct_on,
                            float(st["dmg_enemy"][en]) - be, float(st["dmg_self"][i]) - bs))
        del n
        return out
    env._explode = lambda i, wpn, ep, d, h, s, st, back=None: rec_burst(orig_e, i, wpn, ep, d, h, s, st, back)
    res = dict(shot_n=0, shot_eq=0, shot_bad=[], a_match=0, a_equal=0, a_bad=[], a_trivial=0, cone=[], sh_real=0, sh_match=0, sh_eq=0, sh_bad=[], cone_cmp=[], d_n=0, d_eq=0, d_behind=0, d_bad=[], f_n=0, f_eq=0, g_n=0, g_eq=0, b_click=0, b_click_eq=0,
               b_beam=0, b_beam_eq=0, b_bad=[], c_copy=0, c_copy_eq=0, c_played=0, c_played_eq=0, c_bad=[])
    fired_shells = []
    truth = {}
    dmg_t = {}
    my_price = np.zeros((env.n, 3))
    settle_orig = env._cf_aim_settle

    def settle(t0):
        Cs = env.cf
        H = Cs.hand.get(t0)
        if H is not None and all((t0 + k) in Cs.view for k in range(3)):
            seats = H["seats"]
            gone = env._cf_aim_gone(t0, seats)
            seats = seats[~gone]
            y, p, _ = env.cf_aim_settle_views(t0, seats, None, None, real=True)
            V2 = Cs.view[t0 + 2]
            ok = (y == V2["yaw1"][seats]) & (p == V2["pitch_end"][seats])
            res["c_copy"] += len(seats)
            res["c_copy_eq"] += int(ok.sum())
            for j in np.nonzero(~ok)[0][:3]:
                res["c_bad"].append(("copy", t0, int(seats[j]), float(y[j] - V2["yaw1"][seats[j]]), float(p[j] - V2["pitch_end"][seats[j]])))
            later_mid = np.array([all(Cs.view[t0 + k]["act"][s, 3] == T0 and Cs.view[t0 + k]["act"][s, 4] == P0 for k in (1, 2))
                                  for s in seats], bool)
            res["_c_pending"] = [(t0, s, int(Cs.view[t0]["act"][s, 3]), int(Cs.view[t0]["act"][s, 4])) for s in seats[later_mid]]
        return settle_orig(t0)
    env._cf_aim_settle = settle
    for t in range(frames):
        G.step()
        cf = env.cf
        if cf.log is None:
            cf.log = []
            cf.test_held = True
        tt = cf.t
        # ---- 2a: the windows finished this frame (instant weapons close at once)
        t0 = tt - (CC.WINDOW - 1)
        if t0 >= 0:
            li = t0 % CC.LABEL_RING
            frs = (t0 + np.arange(CC.WINDOW)) % CC.SHOT_RING
            ok_seats = np.nonzero(cf.cfw_ok[li])[0]
            if len(ok_seats):
                fired = env._cf_chain(t0, ok_seats)
                for j, s in enumerate(ok_seats):
                    w = int(cf.held0[t0 % CC.SHOT_RING][s])
                    if w not in (E.RG, E.LG, E.SG, E.G) or cf.real_ra0[t0 % CC.SHOT_RING][s]:
                        continue
                    if not ((cf.held0[frs, s] == w).all() and (cf.held1[frs, s] == w).all()):
                        continue
                    real = cf.real_fire[frs, s] & (cf.real_w[frs, s] == w)
                    # (his real course is the label's: every shot the label fires he really fired, and his other real shots dealt nothing;
                    # no damage from any other weapon of his)
                    if (fired[j, w] & ~real).any() or (cf.real_fire[frs, s] & (cf.real_w[frs, s] != w)).any():
                        continue
                    if ((real & ~fired[j, w]) & (cf.real_e[frs, s] > 0)).any():
                        continue
                    if not fired[j, w].any():
                        res["a_trivial"] += 1
                        continue
                    res["a_match"] += 1
                    a, b = float(cf.cfw[li, s, w]), float(cf.cfw_real[li, s])
                    if abs(a - b) < 1e-4:
                        res["a_equal"] += 1
                    elif len(res["a_bad"]) < 5:
                        res["a_bad"].append((t0, int(s), w, a, b))
        # ---- 2a: every real instant shot of the weapon in his hand against the label's shot of that frame (test_held: made every frame)
        r = tt % CC.SHOT_RING
        for s in np.nonzero(cf.real_fire[r])[0]:
            w = int(cf.real_w[r, s])
            if w in (E.RG, E.LG, E.SG, E.G) and cf.held1[r, s] == w and cf.shot_done[r, s, w]:
                res["shot_n"] += 1
                res["shot_eq"] += int(abs(float(cf.shot_e[r, s, w]) - float(cf.real_e[r, s])) < 1e-4)
                if abs(float(cf.shot_e[r, s, w]) - float(cf.real_e[r, s])) >= 1e-4 and len(res["shot_bad"]) < 5:
                    res["shot_bad"].append((tt, int(s), w, float(cf.shot_e[r, s, w]), float(cf.real_e[r, s])))
            if w in (E.MG, E.HMG) and cf.held1[r, s] == w and cf.shot_done[r, s, w] and len(res["cone"]) < 400:
                res["cone"].append((tt, int(s), w, float(cf.shot_p[r, s, w])))
        G_act_fire[tt % 8] = G.act[:, 5] == 1
        en_ = env._others_arr()[:env.n, 0]                  # (2d: the truth of every frame, worked out here apart from the label)
        eye_ = env._eye(env.state)[:env.n].astype(np.float32)
        mid_ = (env.state[en_, :3] + np.array([0, 0, 4.0], np.float32)).astype(np.float32)
        truth[tt] = (eye_, mid_, env.w.lines(eye_, mid_, mask=env.sight) >= 0.999, env.yaw[:env.n].copy())
        dmg_t[tt] = (cf.real_e[r].copy(), cf.me_died[r].copy(), cf.done[r].copy())
        # 2f: the price's fading average worked out here from the finished labels (the frame 59 back, the enemy in view at its start)
        if hasattr(cf, "price"):
            t0 = tt - 59
            x = np.zeros((env.n, 3))
            if t0 >= 0 and cf.lab_t[t0 % CC.LABEL_RING] == t0:
                r0, l0 = t0 % CC.SHOT_RING, t0 % CC.LABEL_RING
                loaded = cf.has0[r0] & ((cf.ammo0[r0] >= 1.0) | (np.arange(9) == E.G)[None, :])
                for s in range(env.n):
                    if not (cf.cfw_ok[l0, s] and cf.vis0[r0, s]):
                        continue
                    best = max(float(cf.cfw[l0, s, w]) for w in range(9) if loaded[s, w])
                    for j, w in enumerate((E.RL, E.RG, E.LG)):
                        if not loaded[s, w]:
                            x[s, j] = max(0.0, float(cf.cfw[l0, s, w]) - best)
            rho = math.exp(-0.025 / 60.0)
            my_price = np.where(cf.alive0[r][:, None], rho * my_price + (1 - rho) * x, my_price) * cf.on_map[None, :]
            if (np.asarray(env.g_tick) == 0).any():
                my_price[:] = 0.0
            res["f_n"] += 1
            res["f_eq"] += int(np.allclose(my_price, cf.cfp_price[tt % CC.LABEL_RING], atol=1e-5))
        # ---- 2b: judged frames closing now
        for w in (E.RG, E.SG):
            R = int(round(float(E.W_REFIRE[w]) / E.DT))
            tb = tt - R
            if tb < 0:
                continue
            rb, lb = tb % CC.SHOT_RING, tb % CC.LABEL_RING
            for s in np.nonzero(cf.cff_ok[lb] & cf.click_ok[rb] & (cf.held1[rb] == w))[0]:
                if not (cf.real_fire[rb, s] and cf.real_w[rb, s] == w):
                    continue
                res["b_click"] += 1
                v = CC.window_value(np.array([[cf.real_e[rb, s]]]), np.array([[cf.real_s[rb, s]]]), np.array([[tb]]),
                                    np.array([[True]]), np.array([tb]), cf.en_hp0[rb][s:s + 1], cf.en_ar0[rb][s:s + 1],
                                    np.array([1 << 60]))[0][0]
                if abs(v - float(cf.cff[lb, s, 1])) < 1e-4:
                    res["b_click_eq"] += 1
                elif len(res["b_bad"]) < 5:
                    res["b_bad"].append(("click", tb, int(s), w, float(cf.cff[lb, s, 1]), v))
        tb = tt - 3
        if tb >= 0:
            rb, lb = tb % CC.SHOT_RING, tb % CC.LABEL_RING
            frs = (tb + np.arange(4)) % CC.SHOT_RING
            for s in np.nonzero(cf.cff_ok[lb] & cf.beam_ok[rb] & (cf.held1[rb] == E.LG))[0]:
                if not ((cf.held1[frs, s] == E.LG).all() and (cf.held0[frs, s] == E.LG).all()):
                    continue
                if not all(G_act_fire[f % 8, s] for f in range(tb, tb + 4)):
                    continue
                real = cf.real_fire[frs, s]
                if (cf.en_died[frs, s] | cf.me_died[frs, s] | cf.done[frs, s]).any():
                    continue
                res["b_beam"] += 1
                miss = float((real & (cf.real_e[frs, s] == 0)).sum())
                ammo = float(cf.ammo0[rb, s, E.LG])
                price = CC.MISS_SHARE * float(E.W_DMG[E.LG]) * (2.0 if ammo <= CC.MISS_LOW_AMMO * float(E.AMMO_MAX[E.LG]) else 1.0)
                v = CC.window_value(cf.real_e[frs, s][None], cf.real_s[frs, s][None], (tb + np.arange(4))[None], real[None],
                                    np.array([tb]), cf.en_hp0[rb][s:s + 1], cf.en_ar0[rb][s:s + 1], np.array([1 << 60]))[0][0] - price * miss
                if abs(v - float(cf.cff[lb, s, 1])) < 1e-3:
                    res["b_beam_eq"] += 1
                elif len(res["b_bad"]) < 10:
                    res["b_bad"].append(("beam", tb, int(s), float(cf.cff[lb, s, 1]), v))
        for s in np.nonzero(cf.real_fire[r])[0]:
            if int(cf.real_w[r, s]) in (E.RL, E.PG, E.GL) and cf.held1[r, s] == cf.real_w[r, s]:
                fired_shells.append((tt, int(s), int(cf.real_w[r, s])))
        # ---- 2c: the played step, where his two later commands were the middle bins
        for (t0c, s, ti, pi) in res.pop("_c_pending", []):
            ent = cf.cfa.get(t0c)
            if ent is None or int(s) not in set(ent["seats"].tolist()):
                continue
            k = int(np.nonzero(ent["seats"] == s)[0][0])
            hit = np.unpackbits(ent["hits"][k])[:NT * NP].reshape(NT, NP)[ti, pi]
            V2 = cf.view[t0c + 2]
            yaw, pit = math.radians(float(V2["yaw1"][s])), math.radians(float(V2["pitch_end"][s]))
            d = np.array([[math.cos(pit) * math.cos(yaw), math.cos(pit) * math.sin(yaw), -math.sin(pit)]], np.float32)
            w = int(ent["weapon"][k])
            if w not in (E.RG, E.LG, E.MG, E.HMG, E.SG):
                continue
            eye = V2["eye1"][s:s + 1]
            end = env._shot_line(eye, d, float(E.W_RANGE[w]))[1]
            real_hit = bool(env._seg_box(eye, end, V2["en1"][s:s + 1], np.where(V2["en_duck"][s:s + 1], E.TOP_DUCK, E.TOP))[0])
            res["c_played"] += 1
            res["c_played_eq"] += int(bool(hit) == real_hit)
    # ---- 2a shells: ghosts of his real rocket and plasma shots against the real ones
    # the real shells by their fire frame: each real shot of a shell weapon in his hand, in order, bursts in order (per seat and weapon)
    shots = {}
    for (tt, s, w) in fired_shells:
        shots.setdefault((s, w), []).append(tt)
    bursts = {}
    for (tb_, i, w, ep, d, de, ds) in real_bursts:
        if w in (E.RL, E.PG, E.GL):
            bursts.setdefault((i, w), []).append((ep, d, de, ds, tb_))
    ghost = {(f, s, v): (ep, d, de, ds) for (tb_, s, w, ep, d, de, ds, f, v) in cf.log}
    for key, ts in shots.items():                            # (a later shell may burst first: each ghost is looked for among his real bursts)
        left = list(bursts.get(key, []))
        for f in ts:
            g = ghost.get((f, key[0], key[1]))
            if g is None:
                continue
            res["sh_match"] += 1
            hit = [j for j, b in enumerate(left) if np.array_equal(g[0], b[0]) and g[1] == b[1] and abs(g[2] - b[2]) < 1e-4
                   and abs(g[3] - b[3]) < 1e-4]
            if hit:
                res["sh_eq"] += 1
                b = left.pop(hit[0])
                lb, rb = f % CC.LABEL_RING, f % CC.SHOT_RING
                if key[1] in (E.RL, E.GL) and cf.lab_t[lb] == f and cf.cff_ok[lb, key[0]] and cf.click_ok[rb, key[0]]:
                    # 2b: his real rocket's (grenade's) value, landing where and when it really burst, against "fire now"
                    s_ = key[0]
                    v = CC.window_value(np.array([[b[2]]]), np.array([[b[3]]]), np.array([[b[4]]]), np.array([[True]]), np.array([f]),
                                        cf.en_hp0[rb][s_:s_ + 1], cf.en_ar0[rb][s_:s_ + 1], np.array([1 << 60]))[0][0]
                    res["b_click"] += 1
                    res["b_click_eq"] += int(abs(v - float(cf.cff[lb, s_, 1])) < 1e-4)
            elif len(res["sh_bad"]) < 5:
                res["sh_bad"].append((f, key, g[0].tolist(), g[1], g[2], g[3]))
    # 2d: every freelook label against the truth recorded apart: no clear line at its frame, a clear line at t*, none between, the target
    # the true direction from his eye to the enemy's middle at t*, the weight exp(-(t* - t) / 0.5 s)
    for t0, ent in getattr(cf, "cfl", {}).items():
        for j, s in enumerate(ent["seats"]):
            ts_ = int(ent["tstar"][j])
            if t0 not in truth or ts_ not in truth:
                continue
            res["d_n"] += 1
            eye_, mid_, clr_, _ = truth[ts_]
            to = mid_[s].astype(np.float64) - eye_[s].astype(np.float64)
            ty = math.degrees(math.atan2(to[1], to[0]))
            tp = math.degrees(-math.atan2(to[2], math.hypot(to[0], to[1])))
            yaw0 = float(cf.view[t0]["yaw_start"][s]) if t0 in cf.view else None
            ok = (not truth[t0][2][s]) and clr_[s] and all(not truth[f][2][s] for f in range(t0, ts_) if f in truth)
            if yaw0 is not None:
                ok = ok and abs(((ty - yaw0 + 180.0) % 360.0 - 180.0) - float(ent["target"][j, 0])) < 1e-3
            ok = ok and abs(float(ent["w"][j]) - math.exp(-(ts_ - t0) * 0.025 / 0.5)) < 2e-3
            res["d_eq"] += int(ok)
            res["d_behind"] += int(abs(float(ent["target"][j, 0])) > 55.0)
            if not ok and len(res["d_bad"]) < 5:
                res["d_bad"].append((t0, int(s), ts_))
    # 2g: every fight of the ledger opens on a frame with damage either way and a clear line, closes on a death, the round's end or 120
    # frames with no damage, with no damage-free stretch of 120 frames inside it
    for row in cf.ledger:
        s, a_, b_ = row["seat"], row["t_open"], row["t_close"]
        if a_ not in truth or b_ not in dmg_t:
            continue
        e_ = 1 - s
        dm = lambda f: dmg_t[f][0][s] > 0 or dmg_t[f][0][e_] > 0          # noqa: E731
        ok = dm(a_) and bool(truth[a_][2][s])
        quiet, okq = 0, True
        for f in range(a_ + 1, b_ + 1):
            quiet = 0 if dm(f) else quiet + 1
            if quiet >= 120 and f < b_:
                okq = False
        ends = dmg_t[b_][1][s] or dmg_t[b_][1][e_] or dmg_t[b_][2][s] or quiet >= 120
        res["g_n"] += 1
        res["g_eq"] += int(ok and okq and ends)
    # the machine guns: the cone's mean against a thousand draws of the game's own spread rule (game_weapons._shot_instant), a stream
    # of the test's own
    rng = np.random.default_rng(12345)
    for (tt, s, w, p) in res["cone"][:60]:
        V = cf.view.get(tt)
        if V is None:
            continue
        eye = V["eye1"][s]
        yaw, pit = math.radians(float(V["yaw1"][s])), math.radians(float(V["pitch_end"][s]))
        d0 = np.array([math.cos(pit) * math.cos(yaw), math.cos(pit) * math.sin(yaw), -math.sin(pit)], np.float32)
        side = np.cross(d0, np.array([0.0, 0.0, 1.0], np.float32))
        side = side / (np.linalg.norm(side) + 1e-6)
        up = np.cross(d0, side)
        hits = 0
        for _ in range(1000):
            a_ = rng.random() * 2 * math.pi
            sd = d0 + (side * (math.cos(a_) * (2.0 * rng.random() - 1.0)) + up * (math.sin(a_) * (2.0 * rng.random() - 1.0))) * math.tan(math.radians(E.MG_SPREAD))
            sd = (sd / np.linalg.norm(sd)).astype(np.float32)
            end = env._shot_line(eye[None], sd[None], float(E.W_RANGE[w]))[1]
            hits += int(env._seg_box(eye[None], end, V["tbox"][s:s + 1], np.where(V["tduck"][s:s + 1], E.TOP_DUCK, E.TOP))[0])
        res["cone_cmp"].append((p, hits / 1000.0))
    return res, cf, real_bursts


G_act_fire = None


def main():
    global G_act_fire
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--save", default="", help="a save (relative to the main checkout); default 3.0d's end as 3.0e's list")
    ap.add_argument("--one", action="store_true", help="(a map's own process)")
    a = ap.parse_args()
    C.setup()
    if not a.one:                                            # (one map a process: the settings are loaded once a process)
        import subprocess
        bad = 0
        for mp in a.maps.split(","):
            cmd = [sys.executable, "-m", "tests.f30.test_cf_labels", "--maps", mp, "--frames", str(a.frames), "--seed", str(a.seed),
                   "--one"] + (["--save", a.save] if a.save else [])
            bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
        sys.exit(1 if bad else 0)
    import numpy as np
    mp = a.maps
    G_act_fire = np.zeros((8, 2), bool)
    res, cf, bursts = run(mp, a.frames, a.seed, a.save)
    print("==", mp, {k: v for k, v in res.items() if not k.endswith("bad") and not k.startswith("cone")})
    for k in ("a_bad", "b_bad", "c_bad", "sh_bad", "shot_bad", "d_bad"):
        if res.get(k):
            print("  ", k, res[k])
    C.check(res["a_match"] > 0 and res["a_equal"] == res["a_match"], "2a {}: cfw equals the real damage on {} of {} matched windows ({} "
            "with no shot)".format(mp, res["a_equal"], res["a_match"], res["a_trivial"]))
    C.check(res["shot_n"] > 0 and res["shot_eq"] == res["shot_n"], "2a {}: the label's shot equals his real instant shot on {} of {} "
            "frames".format(mp, res["shot_eq"], res["shot_n"]))
    C.check(res["sh_eq"] == res["sh_match"], "2a {}: the shell that deals nothing bursts where his real shell burst, same damage, on {} "
            "of {}".format(mp, res["sh_eq"], res["sh_match"]))
    if res["cone_cmp"]:
        dev = max(abs(a_ - b_) for a_, b_ in res["cone_cmp"])
        C.check(dev < 0.06, "2a {}: the machine gun's cone mean against 1,000 draws of its spread: largest difference {:.3f} on {} "
                "shots".format(mp, dev, len(res["cone_cmp"])))
    C.check(res["b_click_eq"] == res["b_click"], "2b click {}: fire now equals his real shot on {} of {}".format(mp, res["b_click_eq"],
                                                                                                             res["b_click"]))
    C.check(res["b_beam_eq"] == res["b_beam"], "2b beam {}: fire equals his real four frames on {} of {}".format(
        mp, res["b_beam_eq"], res["b_beam"]))
    C.check(res["c_copy"] > 0 and res["c_copy_eq"] == res["c_copy"], "2c {}: the hand's copy reproduces his real view on {} of {}".format(
        mp, res["c_copy_eq"], res["c_copy"]))
    C.check(res["d_n"] > 0 and res["d_eq"] == res["d_n"], "2d {}: the freelook label's target is the true direction at the next clear "
            "line (none at its frame or between), its weight exp(-dt / 0.5 s), on {} of {} ({} behind his view's cone)".format(
                mp, res["d_eq"], res["d_n"], res["d_behind"]))
    C.check(res["f_n"] > 0 and res["f_eq"] == res["f_n"], "2f {}: the price's fading average equals the one worked out here from the "
            "finished labels on {} of {} frames".format(mp, res["f_eq"], res["f_n"]))
    C.check(res["g_n"] > 0 and res["g_eq"] == res["g_n"], "2g {}: every fight of the ledger opens and closes by its definition: {} of {}"
            .format(mp, res["g_eq"], res["g_n"]))
    print("info  2c {}: frames whose two later commands were the middle bins (the played cell against his real shot): {}, agreeing {}"
          .format(mp, res["c_played"], res["c_played_eq"]))
    C.finish()


if __name__ == "__main__":
    main()
