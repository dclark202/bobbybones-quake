"""(3.0f S1; CLAUDE.md rules 8 and 12) The side tables against what their names say, on real frames and on scripted ones. Feeds the
decision: may the teacher's side part (S4) and the counterfactual labels (S2) read the side tables (game/weapon_rows.py wrows_add,
wrows_known, waim_floor; game/enemy_rows.py erows; game/situation.py sit; game/fair_records.py): does each column hold what its name says,
from his own senses only?

    python -m tests.f30.test_side_tables [--frames 1200]

1. Real frames (Bloodrun, Campgrounds, Lost World; 4 matches each, random actions with the weapon keys drawn often), SIDE_TABLES on, every
   seat every frame:
   a. "a hit of it would kill me" against the game's own damage rule applied for real (game_weapons._damage on his health and armor,
      put back after), every weapon (the shotgun at its expected pellets);
   b. the enemy's reload against the game's true reload (the enemy's fire_cd as old as his sight delay) on the frames he saw the shot;
   c. "seen or heard in his possession" only for weapons the enemy truly held since the enemy's last death he knows of;
   d. "in his hand as last known" equals the weapon seen on every frame the enemy is noticed in view with a picture newer than the
      enemy's last death he knows of; and (S6) on the frames he still sees the dying enemy after knowing of the death (the picture as old
      as his sight delay, the death known at once), that picture is not taken: the record holds only evidence newer than the death
      (nothing, or a newer shot, hum or pickup), never the dead life's weapon;
   e. the rocket's floor point off hand equals the group's in hand on the same frame (the one computation called seat by seat), and the
      lead of a rocket launcher he does not own equals the group's lead for that seat;
   f. "in half a second": the predicted distance against the true distance 20 frames later, beside the distance now;
   g. "seconds since the enemy was seen" is reset by sight only (counted: the frames hearing reset the old clock and not this one);
   h. the situation block's own facts against their sources (seen now, his health and armor, the cover flags, the enemy rows' fixed table
      and distance against his own rows').
2. Scripted (Campgrounds, one match): the enemy seen holding the rocket launcher, then held out of sight and earshot and switched to the
   lightning gun: the record keeps the rocket launcher on every frame while the game's every-frame record (_enemy_as_seen) holds the
   lightning gun (F-07); seen again: the record takes the lightning gun after his sight delay and no switch is flagged (G-05); a switch in
   view: flagged on the new weapon's row with 0.425 s less his sight delay, counting down to 0; a rail he sees fired: the reload column
   against the enemy's true reload.
3. Fairness: three games identical but for a hidden switch and a hidden weapon given to the enemy out of his senses: every side-table
   value of the watching seat equal to the bit on every frame.
4. (3.0g G0; the review's f.1 and f.2, docs/runs/3.0f/GEMINI_CODE_REVIEW.md) His senses' delay on the records (Campgrounds, one match):
   a. the enemy in view takes the railgun (the game's own note_take): "seen or heard in his possession" of the railgun turns on on the
      first frame whose pick, his sight delay back, is the take's frame, and not before;
   b. the enemy, out of sight with the rocket launcher as last known, dies (the game's own note_death): the record is cleared on the
      first frame whose pick, his sight delay back, is the death's frame, and not before.
   (1c, 1d and 1g read the enemy's last known death as old as his sight delay, as the records do.)"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def rand_actions(E, n, rng):
    import numpy as np
    a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
    return a


def null(E, n):
    import numpy as np
    a = np.zeros((n, len(E.ACTION_DIMS)), np.int64)
    a[:, 0], a[:, 1], a[:, 2] = 1, 1, 0
    a[:, 3], a[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
    return a


def part1_real(E, maps, frames):
    import numpy as np
    import enemy_rows as ER
    import situation as SI
    import weapon_rows as WR
    tot = dict(kill=0, kill_bad=0, reload=0, reload_diffs=[], poss=0, poss_bad=0, seen=0, seen_bad=0, stale=0, stale_bad=0, floor=0, floor_bad=0, lead=0,
               lead_bad=0, half=[], heard_reset=0, sight_bad=0, facts_bad=0, frames=0)
    for mi, mp in enumerate(maps):
        env = E.new_game(mp, 4, 300 + mi)
        n = env.n
        assert np.asarray(env.seat("SIDE_TABLES"), bool).all()
        rng = np.random.default_rng(400 + mi)
        cap = {}
        real_side = env._side_tables

        def spy(F, out):
            real_side(F, out)
            cap["F"], cap["out"] = F, out
            # e. the floor point and the lead, seat by seat, against what the rows and the group made this frame
            wr = env.__dict__.get("_wr") or {}
            fl = wr.get("rl floor")
            if fl is not None:
                made = np.nonzero(np.asarray(fl[1], bool))[0]
                for s in made:
                    deg, mk, pt = np.zeros((n, 2)), np.zeros(n, bool), np.zeros((n, 3))
                    want = np.zeros(n, bool)
                    want[s] = True
                    env._rl_floor_off_hand(F, want, np.asarray(F.visible, bool) & (env.hp > 0), np.asarray(F.eye, np.float32), deg, mk, pt)
                    tot["floor"] += 1
                    if not (mk[s] and deg[s, 0] == fl[0][s, 0] and deg[s, 1] == fl[0][s, 1] and np.array_equal(pt[s], wr["rl floor point"][s])):
                        tot["floor_bad"] += 1
            seen = np.asarray(env.wr_seen, bool)
            for s in np.nonzero(seen & ~np.asarray(env.has[:, E.RL], bool))[0]:
                L = env._lead(F, np.full(n, E.LEAD_SPEED[E.RL], np.float32), np.array([s]))
                cols = env._lead_cols(L)[0]
                row = env.wrows[s, E.RL, WR.IX["aim error left-right, coarse"]:WR.IX["aim error up-down, fine"] + 1]
                tot["lead"] += 1
                if not np.array_equal(row, cols[:4].astype(np.float32)):
                    tot["lead_bad"] += 1
        env._side_tables = spy
        env.observe()
        fire_hist, pos_hist = [], []
        union = np.zeros((n, E.NW), bool)
        elife_prev = np.full(n, 99.0)
        el_hist = []                                         # (3.0g G0) the enemy's e_life by frame: the records read it as old as his sight delay
        for t in range(frames):
            a = rand_actions(E, n, rng)
            a[:, 6] = np.where(rng.random(n) < 0.1, a[:, 6], 0)
            env.step(a)
            F, out = cap["F"], cap["out"]
            tot["frames"] += 1
            fire_hist.append(np.asarray(env.fire_cd, np.float64).copy())
            pos_hist.append(np.asarray(env.state[:, :3], np.float64).copy())
            enemy = np.asarray(F.enemy, np.int64)
            slot = env._slot(enemy)
            rows = np.arange(n)
            # c. the truth since the last death of the enemy he knows of (3.0g G0, the review's f.2: he knows of it his sight delay late)
            el_hist.append(np.asarray(env.e_life[rows, slot], np.float64).copy())
            dk = np.asarray(env.sight_delay_frames, np.int64)[:n]
            el = np.array([el_hist[max(0, len(el_hist) - 1 - int(dk[s]))][s] for s in range(n)])
            union[el < elife_prev] = False
            elife_prev = el.copy()
            union |= np.asarray(env.has, bool)[enemy]
            poss = np.asarray(env.fr_poss, bool)
            tot["poss"] += int(poss.sum())
            tot["poss_bad"] += int((poss & ~union).sum())
            # a. would kill me, by the game's own _damage
            for s in rows:
                if env.hp[s] <= 0:
                    continue
                for w in range(E.NW):
                    if env.erows_known[s, w, ER.IX["a hit of it would kill me"]] < 0.5:
                        continue
                    dmg = float(E.W_DMG[w])
                    if w == E.SG:
                        import game_weapons as GW
                        d = float(np.asarray(env._wr["tables"]["dist"])[s])
                        dmg = float(E.W_DMG[E.SG]) * GW.sg_pellets_landing(d + 1e-6, 20.0 if env.duck[s] else 28.0, 0.0, 0.0)
                    if dmg <= 0:
                        continue
                    keep = (float(env.hp[s]), float(env.armor[s]), float(env.soak[s]))
                    env._damage(s, dmg)
                    dead = env.hp[s] <= 0
                    env.hp[s], env.armor[s], env.soak[s] = keep
                    tot["kill"] += 1
                    tot["kill_bad"] += int(dead != (env.erows[s, w, ER.IX["a hit of it would kill me"]] > 0.5))
            # b. the reload, on frames he saw the shot (the group's own 'seen' column)
            shots = np.asarray(out["enemy shots"], np.float32)
            for s in np.nonzero((shots[:, 13] > 0.5))[0]:
                w = int(shots[s, 3:3 + E.NW].argmax())
                v = env.erows[s, w, ER.IX["his reload left after the shot I perceived"]]
                k = int(env.sight_delay_frames[s])
                if len(fire_hist) <= k + 1:
                    continue
                true_cd = float(np.clip(fire_hist[-1 - k][enemy[s]], 0.0, 1.5))
                if 0.0 < v < 1.0:
                    tot["reload"] += 1
                    tot["reload_diffs"].append(float(v) * 1.5 - true_cd)
            # d. last known = seen weapon while noticed in view
            vis = np.asarray(F.visible, bool)
            fresh = el > 0.0                                 # (the picture is newer than the death he knows of: el as old as the picture)
            for s in np.nonzero(vis & fresh)[0]:
                tot["seen"] += 1
                tot["seen_bad"] += int(env.fr_w[s] != int(env._enemy_as_seen["weapon"][s]))
            for s in np.nonzero(vis & ~fresh)[0]:            # (the dying enemy still in view: nothing older than the death is held)
                tot["stale"] += 1
                tot["stale_bad"] += int(not (env.fr_w[s] == -1 or env.fr_age[s] < el[s]))
            # f. half a second
            T = env._wr["tables"]
            if t >= 0:
                cap.setdefault("half", []).append((t, np.asarray(T["dist_half"]).copy(), np.asarray(T["dist"]).copy(), vis.copy(),
                                                   np.asarray(env._eye(env.state), np.float64).copy(), enemy.copy()))
            # g. sight only
            heard_reset = (np.asarray(F.since_seen) < 1e-6) & ~vis
            tot["heard_reset"] += int((heard_reset & (env.fr_seen_t > 0)).sum())
            tot["sight_bad"] += int(((env.fr_seen_t == 0) != (vis & (el > 0.0))).sum())
            # h. facts against their sources
            S_, K_ = env.sit, env.sit_known
            ok = np.array_equal(S_[:, SI.IX["the enemy seen now"]], vis.astype(np.float32))
            ok &= np.allclose(S_[:, SI.IX["my health"]], np.maximum(env.hp, 0) / 200.0)
            ok &= np.allclose(S_[:, SI.IX["my armor"]], env.armor / 200.0)
            cov = np.asarray(out["sight rays, close walls and cover"])[:, 46:50] > 0.5
            ok &= np.array_equal(S_[:, SI.IX["cover: in cover"]:SI.IX["cover: step back"] + 1] > 0.5, cov)
            ok &= np.array_equal(env.erows[:, :, :WR.N_FIXED], np.broadcast_to(WR.FIXED_VALUES, (n, E.NW, WR.N_FIXED)))
            ok &= np.array_equal(env.erows[:, :, ER.IX["my distance against its reach"]], env.wrows[:, :, WR.IX["the enemy's distance against the reach"]])
            tot["facts_bad"] += int(not ok)
        # f. the half second against the truth 20 frames on (seen frames, the enemy alive both times)
        H = cap["half"]
        for i in range(len(H) - 20):
            t, dh, d0, vis, eye, en = H[i]
            eye2 = H[i + 20][4]
            later = pos_hist[i + 20]
            for s in np.nonzero(vis)[0]:
                if env.hp[en[s]] <= 0:
                    continue
                true_d = float(np.linalg.norm(later[en[s]] - eye2[s]))
                tot["half"].append((abs(dh[s] - true_d), abs(d0[s] - true_d)))
    C.check(tot["kill"] > 1000 and tot["kill_bad"] == 0, "1a. a hit of it would kill me against the game's _damage applied: {} of {} "
            "(seat, weapon) cells differ".format(tot["kill_bad"], tot["kill"]))
    rd = np.asarray(tot["reload_diffs"])
    C.check(len(rd) > 0 and np.abs(rd).max() <= E.DT + 1e-4, "1b. the enemy's reload x 1.5 against his true reload (fire_cd as old as the "
            "sight delay) on {} frames he saw the shot: largest difference {:.4f} s, mean {:.4f}".format(
                len(rd), float(np.abs(rd).max()) if len(rd) else -1, float(rd.mean()) if len(rd) else -1))
    C.check(tot["poss"] > 0 and tot["poss_bad"] == 0, "1c. seen or heard in his possession: {} marks, {} for a weapon the enemy did not hold "
            "since his last known death".format(tot["poss"], tot["poss_bad"]))
    C.check(tot["seen"] > 100 and tot["seen_bad"] == 0, "1d. in his hand as last known = the weapon seen, on {} frames in view with a "
            "picture newer than the enemy's last known death: {} differ".format(tot["seen"], tot["seen_bad"]))
    C.check(tot["stale_bad"] == 0, "1d. the dying enemy still in view after his death is known ({} seat-frames): the record holds nothing "
            "older than the death on {} of them".format(tot["stale"], tot["stale"] - tot["stale_bad"]))
    C.check(tot["floor"] > 0 and tot["floor_bad"] == 0, "1e. the rocket's floor point made off hand, seat by seat, equals the group's in "
            "hand: {} of {} differ".format(tot["floor_bad"], tot["floor"]))
    C.check(tot["lead"] > 0 and tot["lead_bad"] == 0, "1e. the rocket's lead for a seat without the launcher equals the group's lead for that "
            "seat: {} of {} differ".format(tot["lead_bad"], tot["lead"]))
    h = np.asarray(tot["half"])
    if len(h):
        C.check(np.median(h[:, 0]) < np.median(h[:, 1]), "1f. in half a second, on {} seen frames: the predicted distance's error median {:.1f} "
                "units (90th {:.1f}) against the distance now's {:.1f} (90th {:.1f})".format(
                    len(h), np.median(h[:, 0]), np.percentile(h[:, 0], 90), np.median(h[:, 1]), np.percentile(h[:, 1], 90)))
    else:
        C.check(False, "1f. no seen frame to measure the half second on")
    C.check(tot["sight_bad"] == 0, "1g. seconds since seen is 0 exactly on the frames the enemy is noticed in view: {} differ; hearing reset "
            "the old clock (F.since_seen) and not this one on {} seat-frames".format(tot["sight_bad"], tot["heard_reset"]))
    C.check(tot["facts_bad"] == 0, "1h. seen now, his health and armor, the cover flags, the enemy rows' fixed table and distance against "
            "their sources: {} of {} frames differ".format(tot["facts_bad"], tot["frames"]))


def _line(E, g, mind):
    import numpy as np
    sp = np.asarray(g.spawns, np.float32)[:, :3]
    for A in sp:
        eye = A + np.array([0, 0, 26.0], np.float32)
        for k in range(72):
            th = 2 * np.pi * k / 72
            d = np.array([np.cos(th), np.sin(th), 0.0], np.float32)
            if g.w.trace(eye, eye + d * np.float32(mind + 100.0), mask=g.sight)["fraction"] < 1.0:
                continue
            B = A + d * np.float32(mind)
            if g.w.trace(B, B - np.array([0, 0, 64.0], np.float32), mask=g.sight)["fraction"] * 64.0 <= 40.0:
                return A, B
    return None


def _hidden(E, g, A, far=1400.0):
    """a spawn out of A's sight (no clear line eye to eye) farther than far (beyond every hearing reach) and outside A's PVS"""
    import numpy as np
    eyeA = A + np.array([0, 0, 26.0], np.float32)
    for B in np.asarray(g.spawns, np.float32)[:, :3]:
        if np.linalg.norm(B - A) < far:
            continue
        if g.w.trace(eyeA, B + np.array([0, 0, 26.0], np.float32), mask=g.sight)["fraction"] < 0.99:
            return B
    return None


def _aim(g, s, at):
    import numpy as np
    d = np.asarray(at, np.float64) - np.asarray(g._eye(g.state)[s], np.float64)
    return float(np.degrees(np.arctan2(d[1], d[0]))), float(-np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))))


def _hold(E, g, A, B, frames, a=None, face=True, each=None):
    import numpy as np
    out = []
    for _ in range(frames):
        g.w.reset(0, A, (0, 0, 0), 0.0)
        g.w.reset(1, B, (0, 0, 0), 0.0)
        g.state = g.w.state()
        if face:
            g.yaw[0], g.pitch[0] = _aim(g, 0, B + np.array([0, 0, 4.0], np.float32))
            g.yaw[1], g.pitch[1] = _aim(g, 1, A + np.array([0, 0, 4.0], np.float32))
        g.duck[:] = False
        g.step(null(E, g.n) if a is None else a)
        out.append(each(g) if each else None)
    return out


def part2_scripted(E):
    import numpy as np
    import enemy_rows as ER
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    L = _line(E, g, 500.0)
    if L is None:
        C.check(False, "2. no open line on Campgrounds")
        return
    A, B_see = L
    B_hid = _hidden(E, g, A)
    if B_hid is None:
        C.check(False, "2. no hidden spawn on Campgrounds")
        return
    g.has[:] = True
    g.ammo[:] = E.AMMO_MAX
    g.hp[:] = 200.0
    g.weapon[1] = E.RL
    rec = lambda g_: (int(g_.fr_w[0]), int(g_._enemy_as_seen["weapon"][0]), bool(g_.visible[0]), int(g_.fr_sw_w[0]),  # noqa: E731
                      float(g_.erows[0, E.RL, ER.IX["in his hand as last known"]]))
    r1 = _hold(E, g, A, B_see, 40, each=rec)
    C.check(r1[-1][0] == E.RL and r1[-1][2], "2a. the enemy seen holding the rocket launcher: the record {} (in view {})".format(r1[-1][0], r1[-1][2]))
    _hold(E, g, A, B_hid, 10, face=False)
    g.weapon[1] = E.LG                                    # (the switch out of his senses)
    r2 = _hold(E, g, A, B_hid, 80, face=False, each=rec)
    kept = all(x[0] == E.RL and x[4] == 1.0 for x in r2)
    leak = sum(x[1] == E.LG for x in r2)
    C.check(kept and not any(x[2] for x in r2), "2b. out of sight and earshot, switched to the lightning gun: the record keeps the rocket "
            "launcher on {} of {} frames (its row 1); the game's every-frame record _enemy_as_seen holds the lightning gun on {} of them "
            "(F-07: the leak the record avoids)".format(sum(x[0] == E.RL for x in r2), len(r2), leak))
    r3 = _hold(E, g, A, B_see, 30, each=rec)
    first = next((i for i, x in enumerate(r3) if x[0] == E.LG), None)
    C.check(first is not None and not any(x[3] >= 0 for x in r3), "2c. seen again holding the lightning gun: the record takes it {} frames "
            "after he comes into view (the noticing and sight delays); a switch flagged on {} frames (G-05: none)".format(
                first, sum(x[3] >= 0 for x in r3)))
    # 2d. a switch in view: the lightning gun to the railgun by the weapon key
    a = null(E, g.n)
    a[1, 6] = 1 + E.RG                                     # (the weapon key: the weapon + 1)
    recsw = lambda g_: (int(g_.fr_sw_w[0]), float(g_.erows[0, E.RG, ER.IX["seconds until that switch is done"]]),  # noqa: E731
                        float(g_.sight_delay_frames[0]) * E.DT)
    rs = []
    for k in range(40):
        rs += _hold(E, g, A, B_see, 1, a=(a if k == 0 else None), each=recsw)
    flagged = [x for x in rs if x[0] == E.RG]
    ok = bool(flagged) and abs(flagged[0][1] * float(E.SWITCH) - (float(E.SWITCH) - flagged[0][2])) < 1e-6 and \
        all(flagged[i + 1][1] < flagged[i][1] for i in range(len(flagged) - 1))
    C.check(ok and int(g.weapon[1]) == E.RG, "2d. a switch seen in view: flagged on the railgun's row on {} frames, first with {:.3f} s left "
            "(0.425 less his sight delay {:.3f}), counting down".format(len(flagged), flagged[0][1] * float(E.SWITCH) if flagged else -1,
                                                                        flagged[0][2] if flagged else -1))
    # 2e. a rail he sees fired: the reload against the enemy's true reload
    hist = []
    f = null(E, g.n)
    f[1, 5] = 1
    g.cool[1] = g.fire_cd[1] = 0.0
    g.mouse_hold[1, 0] = 99
    vals = []
    for k in range(50):
        each = (lambda g_: (float(g_.erows[0, E.RG, ER.IX["his reload left after the shot I perceived"]]), float(g_.fire_cd[1]),
                            int(g_.sight_delay_frames[0])))
        r = _hold(E, g, A, B_see, 1, a=(f if k == 0 else None), each=each)[0]
        hist.append(r[1])
        vals.append(r)
    diffs = []
    for i, (v, _, dk) in enumerate(vals):
        if 0.0 < v < 1.0 and i - dk >= 0:
            diffs.append(v * 1.5 - min(max(hist[i - dk], 0.0), 1.5))
    C.check(bool(diffs) and max(abs(x) for x in diffs) <= E.DT + 1e-4, "2e. a rail he saw fired: the reload x 1.5 against the enemy's true "
            "reload as old as his sight delay on {} frames: largest difference {:.4f} s".format(len(diffs), max(abs(x) for x in diffs) if diffs else -1))


def part3_fairness(E):
    import numpy as np
    games = {}
    for case in ("base", "switch", "pickup"):
        g = E.new_game("campgrounds", 1, 91)
        g.step(null(E, g.n))
        L = _line(E, g, 500.0)
        A, B_see = L
        B_hid = _hidden(E, g, A)
        g.has[:] = True
        g.has[1, E.RG] = False
        g.ammo[:] = E.AMMO_MAX
        g.hp[:] = 200.0
        g.weapon[1] = E.RL
        _hold(E, g, A, B_see, 30)
        _hold(E, g, A, B_hid, 10, face=False)
        if case == "switch":
            g.weapon[1] = E.LG
        if case == "pickup":
            g.has[1, E.RG] = True
            g.ammo[1, E.RG] = 10.0
        snap = lambda g_: [np.array(x, copy=True) for x in (g_.erows[0], g_.erows_known[0], g_.sit[0], g_.sit_known[0], g_.wrows[0],  # noqa: E731
                                                              g_.wrows_add[0], g_.wrows_known[0], g_.waim_floor[0])]
        games[case] = _hold(E, g, A, B_hid, 120, face=False, each=snap)
    for case in ("switch", "pickup"):
        bad = sum(any(not np.array_equal(x, y) for x, y in zip(fa, fb)) for fa, fb in zip(games["base"], games[case]))
        C.check(bad == 0, "3. fairness, a hidden {}: the watching seat's side tables (erows, sit, his rows, their known flags) equal to the "
                "bit on {} of {} frames".format(case, len(games["base"]) - bad, len(games["base"])))


def part4_delays(E):
    """4 (see the module's note): the frame each piece of news arrives against his sight delay, frame by frame"""
    import numpy as np
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    A, B_see = _line(E, g, 500.0)
    B_hid = _hidden(E, g, A)
    g.has[:] = True
    g.has[1, E.RG] = False
    g.ammo[:] = E.AMMO_MAX
    g.hp[:] = 200.0
    g.weapon[1] = E.RL
    _hold(E, g, A, B_see, 40)
    it = next((k for k, d in enumerate(g.item_def) if d[0] == "wp" and int(d[1]) == E.RG), None)
    if it is None:
        C.check(False, "4a. Campgrounds has a railgun pad")
        return
    pre = bool(g.fr_poss[0, E.RG])
    g.has[1, E.RG] = True
    g.note_take(1, it)                                       # (the take, noted on the frame the next step plays)
    rec = _hold(E, g, A, B_see, 12, each=lambda g_: (bool(g_.fr_poss[0, E.RG]), int(g_.sight_delay_frames[0])))
    first = next((i for i, x in enumerate(rec) if x[0]), None)
    want = next((i for i, x in enumerate(rec) if i - x[1] >= 0), None)
    C.check(not pre and first is not None and first == want and rec[first][1] > 0, "4a. the railgun the enemy took in view: in his "
            "possession from step {} after the take, his sight delay then {} frames (the first step whose pick reaches the take: {})".format(
                first, rec[first][1] if first is not None else None, want))
    _hold(E, g, A, B_hid, 10, face=False)
    pre = int(g.fr_w[0])
    g.note_death(1, 0)                                       # (the enemy dies out of his sight: the game's death message)
    rec = _hold(E, g, A, B_hid, 12, face=False, each=lambda g_: (int(g_.fr_w[0]), int(g_.sight_delay_frames[0])))
    first = next((i for i, x in enumerate(rec) if x[0] == -1), None)
    want = next((i for i, x in enumerate(rec) if i - x[1] >= 0), None)
    C.check(pre == E.RL and first is not None and first == want and all(x[0] == E.RL for x in rec[:first]), "4b. the enemy's death out "
            "of sight: the record (the rocket launcher as last known) cleared from step {} after the death, his sight delay then {} frames "
            "(the first step whose pick reaches the death: {})".format(first, rec[first][1] if first is not None else None, want))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--maps", default="bloodrun,campgrounds,lostworld")
    ap.add_argument("--parts", default="1,2,3,4")
    o = ap.parse_args()
    C.setup()
    import duel_env_ffa as E
    parts = o.parts.split(",")
    if "1" in parts:
        part1_real(E, o.maps.split(","), o.frames)
    if "2" in parts:
        part2_scripted(E)
    if "3" in parts:
        part3_fairness(E)
    if "4" in parts:
        part4_delays(E)
    C.finish()


if __name__ == "__main__":
    main()
