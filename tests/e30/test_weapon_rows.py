"""(3.0e, card 18; CLAUDE.md rule 8) The weapon rows (game/weapon_rows.py) and the weapon that will be in his hand
(game/keys_will_play.py, weapon=True), each against what its name says. Feeds the decision: may the movement-and-aim part's version 2
read the row of the weapon the keys will put in his hand (does the row hold, for every weapon, what its columns' names say, from his
own senses and inventory, and is the weapon the one the game puts in his hand)?

    python -m tests.e30.test_weapon_rows [--frames 1500]

1. The weapon that will be in his hand, against the game: a game of 8 matches on Campgrounds, random actions with the weapon keys
   drawn often (every weapon owned at random, a respawn's wait now and then), every seat every frame: keys_will_play(env, actions,
   weapon=True) before the step equals the weapon in his hand right after the step's weapon key (_step_keys_mouse_and_weapon); the
   frames counted where the key switched, where the key's own hold played it as "none", where a key of a weapon he did not own was
   drawn, where he waited to respawn.
2. Every fixed column equals the game's table it names (W_DMG, W_REFIRE, W_KIND, P_SPEED, W_RANGE and the projectiles' reach,
   SG_SIGMA / MG_SPREAD, SG_PELLETS, P_RADIUS, the grenade's gravity, W_KNOCK), on every seat and frame.
3. On the same random frames, every live column the game already has as an input or a state equals it: owned, in hand and ammo (the
   gauntlet 1) against has, weapon, ammo; the rocket launcher's, the railgun's and the lightning gun's seconds until they could fire, the
   lightning gun's "inside the reach", "a rail / a direct rocket would kill him" against the group "weapon choice"; every weapon's seconds
   against max(cool, fire_cd + SWITCH) off hand and cool in hand (the gauntlet always loaded); an instant weapon's four error columns
   against its raw error (waim; W-128: to where the enemy would be now, parts 5 and 6); the rocket's (in hand, seen) against the group "lead"; the grenade's (in hand) against the group
   "grenade arc"; the rocket's floor point (seen) against the group "rocket aim"'s floor point; the aim point known exactly where the
   enemy is noticed in view and he is alive (instant weapons).
4. Scripted frames (the two seats held still on a long open line of Campgrounds, his view on the enemy's middle): with the enemy behind
   him for a second, every weapon's "aim point known", errors, flight and "on the point" are 0; with the enemy at about 900 units in
   view, the railgun's "on the point" 1 and the lightning gun's 0 (outside its 768) and the gauntlet's 0; at about 450, the lightning
   gun's 1; the shotgun's expected damage at about 150, 450 and 900 falls with the distance and equals the blast's own rule
   (sg_pellets_landing) at his eye's distance to the seen place, and a real blast from there lands within 2 pellets of it; his own
   splash: facing a wall, the rocket's, grenade's and plasma's risk = 1 - the trace's distance along his view / the radius; off-hand
   seconds with the reload and a cool set: max(cool, fire_cd + 0.425) / 2.
5. (W-128, A) The instant weapons' aim point is where the enemy would be now: the enemy strafing steadily sideways at about 320 u/s
   (his keys), his view truly on the enemy's middle at the frame's end: the row's "crosshair on the point" (railgun) 1 and its error
   under 1 degree on most frames, while the main inputs' "crosshair on him" (the seen place, 100 ms old) is 0; the enemy's velocity set
   reversed (the engine's reset): about a reaction delay later the predicted point is on the old side by about 2 x speed x delay;
   an enemy falling in the air: the row's up-down error to his true middle smaller than the main inputs'.
6. (W-128, B) The trigger's facts after the turn: on 1,500 random frames of a game with the hand's noise set to 0 (MOTOR_NOISE,
   MOTOR_BASE), game_hand.shot_view_change before the step equals, to the bit, the view's move the step makes by the shot's leaving
   (its first substep's yaw: the frame's yaw turn x the substep's share; its end pitch), and with the noise on the difference is the
   noise's (its size reported); on scripted frames (the enemy still, the noise off, his view set at random near the enemy, a rail fired
   every frame) "crosshair on the point after the turn" agrees with the shot's own line (its first substep's yaw, its end pitch, from
   his eye) against the enemy's box at the predicted place, and the rail's own hit on the true enemy is reported; the readout "fires
   with the crosshair off the point" (game/weapon_readouts.py) counts exactly the shots whose "on the point after the turn" is 0 (the review's final
   point 2: the shot's own view, not the frame's start).
7. (the review's final point 1) after_turn wraps the left-right error: an aim point at -178 degrees after a turn of +8 reads +174."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def null(E, n):
    import numpy as np
    a = np.zeros((n, len(E.ACTION_DIMS)), np.int64)
    a[:, 0], a[:, 1], a[:, 2] = 1, 1, 0
    a[:, 3], a[:, 4] = len(E.TURN) // 2, len(E.PITCH) // 2
    return a


def part1_weapon(E, frames):
    import numpy as np
    import keys_will_play as K
    env = E.new_game("campgrounds", 8, 51)
    env.observe()
    rng = np.random.default_rng(52)
    n = env.n
    after = {}
    real = env._step_keys_mouse_and_weapon

    def spy(rec):
        real(rec)
        after["w"] = env.weapon.copy()
    env._step_keys_mouse_and_weapon = spy
    cnt = dict(frames=0, seats=0, bad=0, switched=0, held=0, unowned=0, waiting=0)
    for t in range(frames):
        env.has[:] = env.has | (rng.random((n, E.NW)) < 0.01)
        env.has[:] = env.has & ~(rng.random((n, E.NW)) < 0.005)
        env.has[:, E.G] = True
        a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
        a[:, 6] = np.where(rng.random(n) < 0.3, rng.integers(1, 10, n), 0)
        if t % 37 == 5:                                      # (a respawn's wait, now and then: the game's own counter set on a seat)
            env.rsp_wait[int(rng.integers(0, n))] = 3
        w0 = env.weapon.copy()
        hold0 = np.array(getattr(env, "wkey_hold", None) if getattr(env, "wkey_hold", None) is not None else np.full(n, 4), copy=True)
        wait0 = np.asarray(env.rsp_wait) > 0
        who = np.asarray(env.script) == 0
        _, wp = K.keys_will_play(env, a, who=who, weapon=True)
        env.step(a)
        got = after["w"]
        bad = who & (wp != got)
        cnt["frames"] += 1
        cnt["seats"] += int(who.sum())
        cnt["bad"] += int(bad.sum())
        key = a[:, 6]
        wants = who & (key > 0) & (key - 1 != w0)
        cnt["switched"] += int((who & (got != w0)).sum())
        cnt["held"] += int((wants & (hold0 + 1 < 4) & ~wait0).sum())
        cnt["unowned"] += int((wants & ~env.has[np.arange(n), np.maximum(key - 1, 0)]).sum())
        cnt["waiting"] += int((who & wait0 & (key > 0)).sum())
    C.check(cnt["bad"] == 0 and min(cnt["switched"], cnt["held"], cnt["unowned"], cnt["waiting"]) > 0,
            "1. the weapon that will be in his hand: keys_will_play's equals the game's after its weapon key on every seat-frame ({} "
            "seat-frames, {} differ); among them switches {}, a key held by its own 100 ms (none) {}, a key of a weapon not owned {}, a "
            "key while waiting to respawn {}".format(cnt["seats"], cnt["bad"], cnt["switched"], cnt["held"], cnt["unowned"], cnt["waiting"]))


def part23_random(E, frames):
    import numpy as np
    import weapon_rows as WR
    import inputs_weapon_choice as WC
    env = E.new_game("campgrounds", 8, 61)
    g = env.observe()
    rng = np.random.default_rng(62)
    n = env.n
    seats = np.arange(n)
    IX = WR.IX
    bad = {k: 0 for k in ("fixed", "owned", "hand", "ammo", "ready_wc", "ready_rule", "lg_reach", "kill", "instant", "lead", "grenade",
                          "floor", "known")}
    seen = dict(instant=0, lead=0, grenade=0, floor=0, frames=0)
    fixed = WR.FIXED_VALUES
    reach = np.asarray(E.W_RANGE, np.float64).copy()
    reach[[E.RL, E.PG]] = float(E.W_RANGE[E.RG])
    reach[E.GL] = float(E.P_SPEED[E.GL]) ** 2 / 800.0
    want = dict(zip([f[0] for f in WR.FIXED], [
        np.asarray(E.W_DMG, np.float64) / 100.0, np.asarray(E.W_REFIRE, np.float64) / 1.5,
        np.array([k != "proj" for k in E.W_KIND], np.float64),
        np.array([1000.0 / float(E.P_SPEED[w]) if w in E.P_SPEED else 0.0 for w in range(E.NW)]),
        np.minimum(reach / 1000.0, 2.0),
        np.array([E.SG_SIGMA if w == E.SG else E.MG_SPREAD if w in (E.MG, E.HMG) else 0.0 for w in range(E.NW)]) / 3.0,
        np.array([E.SG_PELLETS if w == E.SG else 1 for w in range(E.NW)], np.float64) / 20.0,
        np.array([float(E.P_RADIUS.get(w, 0.0)) for w in range(E.NW)]) / 150.0,
        np.array([1.0 if w == E.GL else 0.0 for w in range(E.NW)]),
        np.asarray(E.W_KNOCK, np.float64)]))
    C.check(all(np.allclose(fixed[:, j], np.asarray(want[nm], np.float32), rtol=0, atol=1e-7) for j, nm in enumerate(want))
            and len(want) == WR.N_FIXED,
            "2. the fixed columns are the game's tables: {}".format({nm: np.round(want[nm], 4).tolist() for nm in want}))
    for t in range(frames):
        env.has[:] = env.has | (rng.random((n, E.NW)) < 0.02)
        env.ammo[:] = np.where(env.has & (rng.random((n, E.NW)) < 0.02), E.AMMO_MAX, env.ammo)
        a = np.stack([rng.integers(0, d, n) for d in E.ACTION_DIMS], 1)
        a[:, 6] = np.where(rng.random(n) < 0.05, rng.integers(1, 10, n), 0)
        g, *_ = env.step(a)
        R = env.wrows
        seen["frames"] += 1
        bad["fixed"] += int((R[:, :, :WR.N_FIXED] != fixed[None]).sum())
        bad["owned"] += int((R[:, :, IX["owned"]] != env.has[:n]).sum())
        bad["hand"] += int((R[:, :, IX["in hand"]] != (env.weapon[:n, None] == np.arange(E.NW)[None])).sum())
        am = np.where(np.arange(E.NW)[None] == E.G, 1.0, env.ammo[:n] / E.AMMO_MAX[None])
        bad["ammo"] += int((np.abs(R[:, :, IX["ammo"]] - am) > 1e-6).sum())
        wc = g["weapon choice"]
        rd = R[:, :, IX["seconds until it could fire"]]
        bad["ready_wc"] += int((np.abs(rd[:, [E.RL, E.RG, E.LG]] - wc[:, 3:6]) > 0).sum())
        cool, fcd = np.asarray(env.cool[:n], np.float64), np.asarray(env.fire_cd[:n], np.float64)
        rule = np.where(env.weapon[:n, None] == np.arange(E.NW)[None], cool[:, None], np.maximum(cool, fcd + float(E.SWITCH))[:, None])
        usable = env.has[:n] & ((env.ammo[:n] >= 1.0) | (np.arange(E.NW)[None] == E.G))
        rule = np.where(usable, np.minimum(rule / 2.0, 1.0), 1.0)
        bad["ready_rule"] += int((np.abs(rd - rule) > 1e-6).sum())
        bad["lg_reach"] += int((R[:, E.LG, IX["inside the reach"]] != wc[:, 0]).sum())
        bad["kill"] += int((R[:, E.RG, IX["a hit would kill"]] != wc[:, 6]).sum() + (R[:, E.RL, IX["a hit would kill"]] != wc[:, 7]).sum())
        vis = (g["enemy"][:, 0] > 0.5) & (env.hp[:n] > 0)
        for w in WR.INSTANT_W:
            bad["known"] += int((R[:, w, IX["the aim point is known"]] != vis).sum())
        # (W-128) the instant weapons' error is to where the enemy would be now: the enemy group's own numbers, which read his seen place
        # (AIM5_LEAD 0), differ from it by the enemy's movement over the delay; the rows' raw error (waim) gives back the row's columns
        raw = env.waim
        for w in WR.INSTANT_W:
            want_cols = np.stack([np.clip(raw[:, w, 0] / 30.0, -1, 1), np.clip(raw[:, w, 0] / 2.0, -1, 1), np.clip(raw[:, w, 1] / 15.0, -1, 1),
                                  np.clip(raw[:, w, 1] / 2.0, -1, 1)], 1) * vis[:, None]
            bad["instant"] += int((np.abs(R[:, w, IX["aim error left-right, coarse"]:IX["aim error up-down, fine"] + 1] - want_cols) > 1e-5).sum())
        seen["instant"] += int(vis.sum())
        rl_h = (env.weapon[:n] == E.RL) & vis
        lead = g["lead"]
        cols = R[:, E.RL, IX["aim error left-right, coarse"]:IX["aim error up-down, fine"] + 1]
        bad["lead"] += int((np.abs(cols[rl_h] - lead[rl_h, :4]) > 0).sum() + (np.abs(R[rl_h, E.RL, IX["flight time to him now"]] - lead[rl_h, 4]) > 0).sum()
                           + (np.abs(R[rl_h, E.RL, IX["the floor under the meeting point"]] - lead[rl_h, 5]) > 0).sum())
        seen["lead"] += int(rl_h.sum())
        gl_h = (env.weapon[:n] == E.GL) & (g["grenade arc"][:, 5] > 0.5)
        gcols = R[:, E.GL, IX["aim error left-right, coarse"]:IX["aim error up-down, fine"] + 1]
        bad["grenade"] += int((np.abs(gcols[gl_h] - g["grenade arc"][gl_h, :4]) > 0).sum())
        seen["grenade"] += int(gl_h.sum())
        ra = g["rocket aim"]
        fl = vis & (ra[:, 5] > 0.5) & env.has[:n, E.RL]
        fcols = R[:, E.RL, IX["floor point error left-right, coarse"]:IX["floor point error up-down, fine"] + 1]
        bad["floor"] += int((np.abs(fcols[fl] - ra[fl, 6:10]) > 0).sum() + (R[fl, E.RL, IX["the floor point is known"]] != 1).sum())
        seen["floor"] += int(fl.sum())
    C.check(not any(bad.values()) and min(seen["instant"], seen["lead"], seen["grenade"], seen["floor"]) > 0,
            "3. the live columns equal the game's own values on {} frames of {} seats (seat-frames compared while seen: instant {}, the "
            "rocket in hand {}, the grenade in hand {}, the rocket's floor point {}); differences by column: {}".format(
                seen["frames"], n, seen["instant"], seen["lead"], seen["grenade"], seen["floor"], bad))


def _aim(g, s, at):
    import numpy as np
    d = np.asarray(at, np.float64) - np.asarray(g._eye(g.state)[s], np.float64)
    return float(np.degrees(np.arctan2(d[1], d[0]))), float(-np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))))


def _line(E, g, mind):
    """a spawn A and a direction along which the eye-height line runs clear at least mind units with a floor under the far end"""
    import numpy as np
    sp = np.asarray(g.spawns, np.float32)[:, :3]
    best = None
    for A in sp:
        eye = A + np.array([0, 0, 26.0], np.float32)
        for k in range(72):
            th = 2 * np.pi * k / 72
            d = np.array([np.cos(th), np.sin(th), 0.0], np.float32)
            fr = g.w.trace(eye, eye + d * np.float32(mind + 200.0), mask=g.sight)["fraction"]
            if fr < 1.0:
                continue
            ok = True
            for dist in (150.0, 450.0, mind):
                B = A + d * np.float32(dist)
                fl = g.w.trace(B, B - np.array([0, 0, 64.0], np.float32), mask=g.sight)["fraction"] * 64.0
                if fl > 40.0:
                    ok = False
            if ok:
                return A, d
    return best


def _settle(E, g, A, B, yaw0, frames=24, face=True):
    """hold seat 0 at A and seat 1 at B, still, for some frames; seat 0's view on B's middle (or yaw0 off it)"""
    import numpy as np
    a = null(E, g.n)
    for _ in range(frames):
        g.w.reset(0, A, (0, 0, 0), 0.0)
        g.w.reset(1, B, (0, 0, 0), 0.0)
        g.state = g.w.state()
        y, p = _aim(g, 0, B + np.array([0, 0, 4.0], np.float32))
        g.yaw[0], g.pitch[0] = (y + yaw0, p) if face else (y + yaw0, 0.0)
        g.duck[:] = False
        g.step(a)
    return g.wrows


def part4_scripted(E):
    import numpy as np
    import weapon_rows as WR
    import game_weapons as GW
    IX = WR.IX
    g = E.new_game("campgrounds", 1, 71)
    g.step(null(E, g.n))
    line = _line(E, g, 900.0)
    if line is None:
        C.check(False, "4. no open line of 900 units on Campgrounds from a spawn")
        return
    A, d = line
    g.has[0] = True
    g.ammo[0] = E.AMMO_MAX
    g.weapon[0] = E.LG
    g.hp[:] = 200.0
    # the enemy behind him
    R = _settle(E, g, A, A + d * np.float32(450.0), 180.0, frames=50)
    z = np.concatenate([R[0, :, IX["aim error left-right, coarse"]:IX["aim error up-down, fine"] + 1].ravel(),
                        R[0, :, [IX["the aim point is known"], IX["flight time to him now"], IX["crosshair on the point"]]].ravel()])
    C.check(not np.asarray(g.visible)[0] and not z.any(),
            "4a. the enemy behind him (not noticed in view): every weapon's aim point known, errors, flight and on the point are 0 ({} "
            "numbers; the enemy's place known by belief: {})".format(len(z), R[0, 0, IX["the enemy's place known"]]))
    out = {}
    for dist in (150.0, 450.0, 900.0):
        R = _settle(E, g, A, A + d * np.float32(dist), 0.0, frames=30)
        out[dist] = R[0].copy()
        sp = g.__dict__["_wr"]["place"]
        eye = g._eye(g.state)[0].astype(np.float64)
        duck = bool(g._enemy_as_seen["duck"][0])
        dz, hh = (-4.0, 20.0) if duck else (4.0, 28.0)
        dd = float(np.linalg.norm(np.asarray(sp["place"][0], np.float64) + np.array([0, 0, dz]) - eye)) + 1e-6
        out[dist, "rule"] = E.W_DMG[E.SG] * GW.sg_pellets_landing(dd, hh, 0.0, 0.0) / 100.0
        st0 = float(g.stats.get("sg_hits", 0.0))
        g.weapon[0] = E.SG
        g.cool[0] = 0.0
        g.fire_cd[0] = 0.0
        a = null(E, g.n)
        a[0, 5] = 1
        g.w.reset(0, A, (0, 0, 0), 0.0)
        g.w.reset(1, A + d * np.float32(dist), (0, 0, 0), 0.0)
        g.state = g.w.state()
        g.yaw[0], g.pitch[0] = _aim(g, 0, A + d * np.float32(dist) + np.array([0, 0, 4.0], np.float32))
        g.mouse_hold[0, 0] = 99
        g.step(a)
        g.step(null(E, g.n))
        out[dist, "blast"] = (float(g.stats.get("sg_hits", 0.0)) - st0) * E.W_DMG[E.SG] / 100.0
        g.weapon[0] = E.LG
    on = {k: (out[k][E.RG, IX["crosshair on the point"]], out[k][E.LG, IX["crosshair on the point"]], out[k][E.G, IX["crosshair on the point"]])
          for k in (450.0, 900.0)}
    C.check(on[900.0] == (1.0, 0.0, 0.0) and on[450.0][:2] == (1.0, 1.0) and out[900.0][E.LG, IX["inside the reach"]] == 0.0,
            "4b. crosshair on the point only inside the reach: at 900 units (rail, lightning, gauntlet) {}, at 450 {}".format(on[900.0], on[450.0]))
    sg = [float(out[k][E.SG, IX["expected damage of a hit"]]) for k in (150.0, 450.0, 900.0)]
    rule = [float(out[k, "rule"]) for k in (150.0, 450.0, 900.0)]
    blast = [out[k, "blast"] for k in (150.0, 450.0, 900.0)]
    C.check(sg[0] > sg[1] > sg[2] and np.allclose(sg, rule) and all(abs(x - y) <= 0.10 + 1e-9 for x, y in zip(sg, blast)),
            "4c. the shotgun's expected damage / 100 at 150, 450, 900 units: {} (the blast's rule at the seen place {}; a real blast {})".format(
                [round(x, 3) for x in sg], [round(x, 3) for x in rule], [round(x, 3) for x in blast]))
    # off-hand seconds
    g.weapon[0] = E.LG
    g.cool[0], g.fire_cd[0] = 0.3, 0.2
    g.observe()
    R = g.wrows[0]
    want_off, want_in = min(max(0.3, 0.2 + float(E.SWITCH)) / 2.0, 1.0), 0.3 / 2.0
    rd = R[:, IX["seconds until it could fire"]]
    C.check(abs(rd[E.RG] - want_off) < 1e-6 and abs(rd[E.LG] - want_in) < 1e-6 and abs(rd[E.G] - want_off) < 1e-6
            and R[E.G, IX["ammo"]] == 1.0,
            "4d. off hand max(cool, fire_cd + 0.425) / 2 = {:.4f} (rail {:.4f}, gauntlet {:.4f}: always loaded, its ammo {}); in hand cool / 2 "
            "= {:.4f} ({:.4f})".format(want_off, rd[E.RG], rd[E.G], R[E.G, IX["ammo"]], want_in, rd[E.LG]))
    # his own splash, facing a wall
    eye = (A + np.array([0, 0, 26.0], np.float32)).astype(np.float32)
    best = None
    for k in range(72):
        th = 2 * np.pi * k / 72
        dv = np.array([np.cos(th), np.sin(th), 0.0], np.float32)
        fr = g.w.trace(eye, eye + dv * np.float32(4096.0), mask=g.sight)["fraction"] * 4096.0
        if best is None or fr < best[0]:
            best = (fr, th)
    g.w.reset(0, A, (0, 0, 0), 0.0)
    g.state = g.w.state()
    g.yaw[0], g.pitch[0] = float(np.degrees(best[1])), 0.0
    g.observe()
    R = g.wrows[0]
    dv = np.array([np.cos(best[1]), np.sin(best[1]), 0.0], np.float32)
    dw = g.w.trace(eye, eye + dv * np.float32(4096.0), mask=g.sight)["fraction"] * 4096.0
    want = {w: float(np.clip(1.0 - dw / float(E.P_RADIUS[w]), 0.0, 1.0)) for w in (E.RL, E.GL, E.PG)}
    got = {w: float(R[w, IX["own splash risk"]]) for w in (E.RL, E.GL, E.PG)}
    C.check(all(abs(got[w] - want[w]) < 1e-4 for w in want) and got[E.RL] > 0 and R[E.RG, IX["own splash risk"]] == 0.0,
            "4e. his own splash, the nearest wall along his view {:.1f} units by the game's trace: rocket, grenade, plasma {} (wanted {}); "
            "the railgun 0".format(dw, [round(got[w], 4) for w in (E.RL, E.GL, E.PG)], [round(want[w], 4) for w in (E.RL, E.GL, E.PG)]))


def _strafe_spot(E, g):
    """a spawn A, a direction d and a distance: the line A -> B clear, B with a floor, and from B a clear run both ways across the line"""
    import numpy as np
    sp = np.asarray(g.spawns, np.float32)[:, :3]
    up = np.array([0, 0, 26.0], np.float32)
    for A in sp:
        for k in range(72):
            th = 2 * np.pi * k / 72
            d = np.array([np.cos(th), np.sin(th), 0.0], np.float32)
            for dist in (300.0, 400.0, 500.0):
                B = A + d * np.float32(dist)
                if g.w.trace(A + up, B + up, mask=g.sight)["fraction"] < 1.0:
                    continue
                side = np.array([-d[1], d[0], 0.0], np.float32)
                ok = all(g.w.trace(B + up, B + up + side * np.float32(s_ * 350.0), mask=g.sight)["fraction"] >= 1.0 for s_ in (-1, 1))
                ok = ok and all(g.w.trace(B + side * np.float32(x), B + side * np.float32(x) - np.array([0, 0, 64.0], np.float32),
                                          mask=g.sight)["fraction"] * 64.0 < 60.0 for x in (-250.0, 0.0, 250.0))
                if ok:
                    return A, d, dist, side
    return None


def part5_now(E):
    import numpy as np
    import weapon_rows as WR
    IX = WR.IX
    g = E.new_game("campgrounds", 1, 81)
    g.step(null(E, g.n))
    spot = _strafe_spot(E, g)
    if spot is None:
        C.check(False, "5. no place on Campgrounds for an enemy to strafe across his view")
        return
    A, d, dist, side = spot
    B = A + d * np.float32(dist)
    g.has[0] = True
    g.ammo[0] = E.AMMO_MAX
    g.weapon[0] = E.RG
    delay = float(g.react_frames) * E.DT
    # 5a. steady strafe: the enemy's own keys (strafe), his view set before each step on where the enemy will be at its end
    g.w.reset(1, B + side * np.float32(250.0), (0, 0, 0), float(np.degrees(np.arctan2(-d[1], -d[0]))))
    g.w.reset(0, A, (0, 0, 0), 0.0)
    g.state = g.w.state()
    a = null(E, g.n)
    a[1, 1] = 0                                              # (strafe left as he faces him: along -side)
    row_on = main_on = n_ok = 0
    errs = []
    speeds = []
    face1 = float(np.degrees(np.arctan2(-d[1], -d[0])))
    for t in range(45):
        g.w.reset(0, A, (0, 0, 0), float(g.yaw[0]))
        g.yaw[1], g.pitch[1] = face1, 0.0
        g.hp[:] = 200.0
        g.state = g.w.state()
        vel1 = g.state[1, 3:6].astype(np.float64)
        nxt = g.state[1, :3].astype(np.float64) + vel1 * E.DT + np.array([0, 0, 4.0])
        y, p = _aim(g, 0, nxt)
        g.yaw[0], g.pitch[0] = y, p
        out = g.step(a)[0]
        sp_ = float(np.hypot(*g.state[1, 3:5]))
        speeds.append(sp_)
        if t >= 20 and sp_ > 300.0 and g.waim[0, E.RG, 4] > 0.5:
            n_ok += 1
            row_on += int(g.wrows[0, E.RG, IX["crosshair on the point"]] == 1.0)
            main_on += int(out["enemy"][0, 16] == 1.0)
            errs.append(float(np.hypot(g.waim[0, E.RG, 0], g.waim[0, E.RG, 1])))
    half_w = float(np.degrees(np.arctan2(15.0, dist)))
    C.check(n_ok >= 10 and row_on >= 0.8 * n_ok and main_on <= 0.2 * n_ok and np.median(errs) < half_w,
            "5a. the enemy strafing at {:.0f} u/s, his view truly on him: of {} frames the row's 'crosshair on the point' 1 on {}, the main "
            "inputs' 'crosshair on him' (the seen place) on {}; the row's error, median {:.2f} degrees (his box's half width {:.2f}: his "
            "sight error and the error in the speed he reads are in it)".format(
                float(np.median(speeds[20:])), n_ok, row_on, main_on, float(np.median(errs)) if errs else -1, half_w))
    # 5b. a reversal: the engine's velocity set reversed; the predicted point, about a delay later, on the old side by 2 x speed x delay
    v = 320.0
    x = B - side * np.float32(120.0)
    offs, seen_k = [], []
    R0 = 15                                                  # (the frame the velocity is reversed: at B, his view's clearest)
    for t in range(R0 + 8):
        vel = side * np.float32(v if t < R0 else -v)
        x = x + vel * np.float32(E.DT)
        g.w.reset(1, x, tuple(float(c) for c in vel), face1)
        g.w.reset(0, A, (0, 0, 0), float(g.yaw[0]))
        g.hp[:] = 200.0
        g.state = g.w.state()
        y, p = _aim(g, 0, np.asarray(x, np.float64) + vel * E.DT + np.array([0, 0, 4.0]))
        g.yaw[0], g.pitch[0] = y, p
        g.step(null(E, g.n))
        seen_k.append(bool(g.waim[0, E.RG, 4] > 0.5))
        true_mid = g.state[1, :3].astype(np.float64) + np.array([0, 0, 4.0])
        eye = g._eye(g.state)[0].astype(np.float64)
        # the predicted point against the true middle, units along +side (the old way)
        offs.append(float(np.dot(np.asarray(g.wr_now[0], np.float64) + np.array([0, 0, 4.0]) - true_mid, side)))
    dl = int(g.sight_delay_frames[0])
    k = R0 + dl - 1
    want = 2.0 * v * dl * E.DT
    C.check(seen_k[k] and seen_k[R0 - 2] and 0.6 * want < offs[k] < 1.4 * want and abs(offs[R0 - 2]) < 0.4 * want,
            "5b. reversed {} frames ago (his seen place {} frames old): the predicted point {:.1f} units on the old side (2 x speed x delay = "
            "{:.1f}); before the reversal {:.1f} (seen: {}, {})".format(k - R0 + 1, dl, offs[k], want, offs[R0 - 2], seen_k[R0 - 2], seen_k[k]))
    # 5c. an enemy falling: the row's up-down error to his true middle against the main inputs'
    row_e, main_e = [], []
    for t in range(40):                                      # (still on the floor at B, then thrown up at 380 u/s: an arc)
        g.w.reset(0, A, (0, 0, 0), float(g.yaw[0]))
        if t < 12:
            g.w.reset(1, B, (0, 0, 380.0 if t == 11 else 0.0), face1)
        g.hp[:] = 200.0
        g.state = g.w.state()
        mid = g.state[1, :3].astype(np.float64) + g.state[1, 3:6].astype(np.float64) * E.DT + np.array([0, 0, 4.0])
        y, p = _aim(g, 0, mid)
        g.yaw[0], g.pitch[0] = y, p
        out = g.step(null(E, g.n))[0]
        if t >= 11 + 8 and abs(float(g.state[1, 5])) > 1.0 and g.waim[0, E.RG, 4] > 0.5:
            row_e.append(abs(float(g.waim[0, E.RG, 1])))
            main_e.append(abs(float(out["enemy"][0, 15]) * 2.0))
    C.check(len(row_e) > 0 and np.mean(row_e) < np.mean(main_e),
            "5c. an enemy thrown up and falling ({} frames in the air, seen, from 200 ms after the throw): the row's up-down error to his true middle {:.2f} degrees on average, the "
            "main inputs' (the seen place) {:.2f}".format(len(row_e), float(np.mean(row_e)) if row_e else -1, float(np.mean(main_e)) if main_e else -1))


def part6_after(E, frames):
    import numpy as np
    import game_hand as GH
    import weapon_readouts as LP
    import weapon_rows as WR
    IX = WR.IX
    for noisy in (False, True):
        env = E.new_game("campgrounds", 8, 91)
        env.observe()
        if not noisy:
            env.seat_settings["MOTOR_NOISE"] = np.zeros_like(env.seat_settings["MOTOR_NOISE"])
            env.seat_settings["MOTOR_BASE"] = np.zeros_like(env.seat_settings["MOTOR_BASE"])
        rng = np.random.default_rng(92)
        n = env.n
        dmax, dsum, cnt = 0.0, 0.0, 0
        mag = 0.0
        share = float(env.substeps[0]) / 25.0
        for t in range(frames):
            a = np.stack([rng.integers(0, dd, n) for dd in E.ACTION_DIMS], 1)
            a[:, E.LEGS_HEAD] = 0                            # (his seats never ride the movement network in 3.0e: the trainer's own rule)
            S = GH.HandState(env)
            dyaw, dpitch = GH.shot_view_change(S, a[:, 3], a[:, 4], a[:, 9] == 1)
            p0 = env.pitch.astype(np.float64).copy()
            env.step(a)
            ay = np.asarray(env.view_turn[:, 0], np.float64) * share
            ap = env.pitch.astype(np.float64) - p0
            live = (env.hp > 0) & (np.asarray(env.script) == 0) & ~np.asarray(env.legs_on, bool) & (t > 0)
            e_ = np.maximum(np.abs(dyaw - ay), np.abs(dpitch - ap))[live]
            dmax = max(dmax, float(e_.max()) if len(e_) else 0.0)
            dsum += float(e_.sum())
            cnt += int(live.sum())
            mag += float(np.abs(ay[live]).sum())
        if not noisy:
            C.check(dmax < 1e-5, "6a. the hand's noise off: the predicted view's move by the shot (first substep's yaw, end pitch) equals the "
                    "game's on every live seat-frame ({}), largest difference {}".format(cnt, dmax))
        else:
            print("6a. the hand's noise on: the predicted move against the game's: mean difference {:.4f} degrees, the largest {:.3f}, the "
                  "yaw move itself {:.3f} on average ({} seat-frames): the difference is the noise's".format(dsum / cnt, dmax, mag / cnt, cnt), flush=True)
    # 6b. scripted: rail every frame, the enemy still, the view near him at random, the noise off
    g = E.new_game("campgrounds", 1, 93)
    g.seat_settings["MOTOR_NOISE"] = np.zeros_like(g.seat_settings["MOTOR_NOISE"])
    g.seat_settings["MOTOR_BASE"] = np.zeros_like(g.seat_settings["MOTOR_BASE"])
    g.step(null(E, g.n))
    A, d = _line(E, g, 900.0)
    B = A + d * np.float32(450.0)
    g.has[0] = True
    g.ammo[0] = E.AMMO_MAX
    g.weapon[0] = E.RG
    rng = np.random.default_rng(94)
    agree = tot = pos = rail_agree = rd_n = rd_ok = rd_flick = 0
    for t in range(400):
        g.w.reset(0, A, (0, 0, 0), float(g.yaw[0]))
        g.w.reset(1, B, (0, 0, 0), 0.0)
        g.hp[:] = 10000.0
        g.ammo[0], g.weapon[0] = E.AMMO_MAX, E.RG
        g.state = g.w.state()
        y, p = _aim(g, 0, B + np.array([0, 0, 4.0], np.float32))
        g.yaw[0], g.pitch[0] = y + rng.normal(0, 3.0), p + rng.normal(0, 3.0)
        g.observe()
        a = null(E, g.n)
        a[0, 3], a[0, 4] = rng.integers(0, len(E.TURN)), rng.integers(0, len(E.PITCH))
        a[0, 5] = 1
        g.cool[0] = 0.0
        g.fire_last[0] = True
        g.mouse_hold[0, 0] = 99
        S = GH.HandState(g)
        dyaw, dpitch = GH.shot_view_change(S, a[:, 3], a[:, 4], a[:, 9] == 1)
        aft = WR.after_turn(g.waim[np.arange(g.n), np.full(g.n, E.RG)], dyaw, dpitch)
        now, known = g.wr_now[0].copy(), bool(g.waim[0, E.RG, 4] > 0.5)
        top = E.TOP_DUCK if bool(g._enemy_as_seen["duck"][0]) else E.TOP
        eye0, yaw0 = g._eye(g.state)[0].astype(np.float32), float(g.yaw[0])
        h0 = float(g.seat_wc[0, E.RG, 1])
        s0 = float(g.seat_wc[0, E.RG, 0])
        trig0 = g.wsplit[0, LP.WS_TRIG + E.RG].sum()
        off0 = g.wsplit[0, LP.WS_TRIG_OFF + E.RG].sum()
        before_on = bool(g.wrows[0, E.RG, IX["crosshair on the point"]] > 0.5)
        g.step(a)
        if g.wsplit[0, LP.WS_TRIG + E.RG].sum() == trig0 + 1:
            rd_n += 1
            rd_ok += int((g.wsplit[0, LP.WS_TRIG_OFF + E.RG].sum() - off0 == 1) == (aft[0, 4] < 0.5))
            rd_flick += int(before_on != bool(aft[0, 4] > 0.5))
        if float(g.seat_wc[0, E.RG, 0]) == s0 + 1 and known and t > 20:
            ys, ps = np.radians(yaw0 + float(g.view_turn[0, 0]) * float(g.substeps[0]) / 25.0), np.radians(float(g.pitch[0]))
            dirv = np.array([np.cos(ps) * np.cos(ys), np.cos(ps) * np.sin(ys), -np.sin(ps)], np.float32)
            line = bool(g._seg_box(eye0[None], (eye0 + dirv * 8192.0)[None], now[None], np.array([top]))[0])
            hit = float(g.seat_wc[0, E.RG, 1]) > h0
            tot += 1
            pos += int(line)
            agree += int(line == bool(aft[0, 4] > 0.5))
            rail_agree += int(hit == bool(aft[0, 4] > 0.5))
    C.check(tot >= 100 and agree >= 0.95 * tot and pos > 0,
            "6b. rails fired with the view near the still enemy, the noise off: 'crosshair on the point after the turn' agrees with the "
            "shot's own line (its first substep's yaw, its end pitch) against the box at the predicted place on {} of {} shots ({} on the "
            "box); with the rail's own hit on the true enemy (his sight error in it) on {}".format(agree, tot, pos, rail_agree))
    C.check(rd_n >= 100 and rd_ok == rd_n and rd_flick > 0,
            "6c. the readout 'fires with the crosshair off the point' (game/weapon_readouts.py) judges each shot at the view it leaves with: on {} of {} "
            "trigger frames in view it counts off exactly where 'on the point after the turn' (the game's hand, the noise off) is 0; on {} "
            "of them the frame's start (before the turn) would have said otherwise".format(rd_ok, rd_n, rd_flick))
    # 7. (the review's final point 1) an aim point behind him stays behind him after the turn: the error wrapped to (-180, 180]
    raw = np.array([[-178.0, 0.0, 2.0, 3.0, 1.0], [178.0, 0.0, 2.0, 3.0, 1.0], [10.0, 0.0, 2.0, 3.0, 1.0]])
    aft = WR.after_turn(raw, np.array([8.0, -8.0, 4.0]), np.zeros(3))
    C.check(aft[0, 0] == 1.0 and aft[1, 0] == -1.0 and abs(aft[2, 0] - 0.2) < 1e-6 and not aft[:, 4].any(),
            "7. after the turn the left-right error is wrapped: -178 less a turn of +8 reads {:.3f} (coarse, +174 degrees), 178 less -8 "
            "reads {:.3f} (-174), 10 less 4 reads {:.3f} (6)".format(aft[0, 0], aft[1, 0], aft[2, 0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1500)
    o = ap.parse_args()
    C.setup()
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    part1_weapon(E, o.frames)
    part23_random(E, o.frames)
    part4_scripted(E)
    part5_now(E)
    part6_after(E, o.frames)
    C.finish()


if __name__ == "__main__":
    main()
