"""(3.0f S2; 3.0g G0; CLAUDE.md rule 8) The name tests of the aim label of the instant weapons and of the fight's close, on real seeded
frames of check games (3.0d's end playing itself, tests/f30/cf_drive.py), nothing forced. Feeds the decision: do the aim label and the
fight's close say what their names say, so the learner may teach from the one and the seat runner read the other?

    python -m tests.f30.test_cf_labels [--maps bloodrun,toxicity] [--frames 8000] [--seed 5] [--sg-frames 3000]

  2c  cfa: the hand's copy run with his real commands, pad keys and hand noise on the three frames reproduces his real shot view of the
      third frame to the bit (ex_3.0_2: the rail's flick's copy to its shot frame, t + 2 or later); every judged frame's weapon is in
      cf_aim.AIM_W (never the rocket launcher, the plasma gun or the grenade launcher; ex_3.0_2: nor the lightning gun; the pre-aim's rows
      the rail's and the rocket launcher's, cf_common.LESSON_W, tested by tests/ex302/test_lessons_ex302.py), and every frame
      with the machine guns, the shotgun or the gauntlet in hand, both alive, a clear line and the click weapons' reload rule is judged,
      and (ex_3.0_2) every frame with the rail in hand, both alive, a clear line, from FLICK_FRAMES before it can fire (counted here) or
      while it is being raised; (3.0g G2) the label's scoring of his real shot (his real view of the third frame, the real shot's box: the frame's start
      place and crouch) against what the game's shot did, on every judged frame whose third frame's shot left with the judged weapon:
      rail, gauntlet: the label's hit is the game's (every one; ex_3.0_2: in a pass of its own on the first map where every seat owns
      only the rail and the gauntlet, its flick's copy and frames checked there too); shotgun: the label's share x SG_PELLETS is the pellets the
      game landed (every one; 3.0g G2: in a pass of its own on the first map where every seat owns only the shotgun and the gauntlet,
      as no shotgun is fired in the check games); machine guns: the label's chances summed against the bullets that hit, within 3
      standard errors. (3.0g G2: the default window 8,000 frames: 2,400 held no lost fight on Blood Run on the dice of stage G1a.)
  fight  lost_now: worked out here apart, frame by frame, from what the game recorded (the damage either way, the game's sight test and
      his sight delay as the step holds them when the fight's close runs, the deaths, the round's end): a fight opens on a frame where, his sight delay back, there was damage either way
      with the enemy in his sight; it closes on a death, the round's end or 120 frames with no damage as he perceives it; lost_now
      holds exactly on the frames a fight closes with him dead and the enemy not. Equal to the game's on every frame and seat.
Each check prints its counts."""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402


def run(mp, frames, seed, save, sg_only=False, rg_only=False):
    import numpy as np
    sys.path.insert(0, HERE)
    import cf_drive as D
    G = D.CFGame(os.path.join(C.main_checkout(), save) if save else D.main_data(), mp, seed)
    env = G.env
    E = G.E
    import cf_common as CC
    import cf_common as CC_
    import cf_aim as CA
    from cf_aim import NT, NP, T0, P0
    res = dict(c_copy=0, c_copy_eq=0, c_bad=[], judged=0, judged_bad_w=0, due_n=0, due_eq=0,
               g_frames=0, g_eq=0, g_lost=0, g_bad=[], x_n=0, x_eq=0, sg_n=0, sg_eq=0, mg_n=0, mg_hits=0.0, mg_p=0.0, mg_var=0.0,
               box_bad=[])
    wc_prev = dict(v=np.array(env.seat_wc, copy=True))
    settle_orig = env._cf_aim_settle

    def settle(t0, lag=2):
        Cs = env.cf
        H = Cs.hand.get(t0)
        if H is not None and all((t0 + k) in Cs.view for k in range(lag + 1)):
            seats = H["seats"][np.asarray(H["lag"]) == lag]      # (ex_3.0_2: the seats whose shot frame is t0 + lag)
            gone = env._cf_aim_gone(t0, seats, lag)
            seats = seats[~gone]
            y, p, _ = env.cf_aim_settle_views(t0, seats, None, None, real=True, lag=lag)
            V2 = Cs.view[t0 + lag]
            ok = (y == V2["yaw1"][seats]) & (p == V2["pitch_end"][seats])
            res["c_copy"] += len(seats)
            res["c_copy_eq"] += int(ok.sum())
            for j in np.nonzero(~ok)[0][:3]:
                res["c_bad"].append(("copy", t0, int(seats[j]), float(y[j] - V2["yaw1"][seats[j]]), float(p[j] - V2["pitch_end"][seats[j]])))
            # (3.0g G2) his real shot scored by the label against what the game's shot did (the step of frame t0 + 2: now)
            wc0, wc1 = wc_prev["v"], np.asarray(env.seat_wc)
            for k_, s in enumerate(seats):
                w = int(H["weapon"][np.nonzero(H["seats"] == s)[0][0]])
                if not wc1[s, w, 0] > wc0[s, w, 0]:
                    continue
                ent = dict(seats=np.array([s]), weapon=np.array([w]), eye=V2["eye1"][[s]], gy=np.array([[[y[k_]]]]), gp=np.array([[[p[k_]]]]),
                           cy=np.array([[y[k_]]]), cp=np.array([[p[k_]]]), lifted=np.zeros(1, bool))
                hit, hp = env.cf_aim_hits(ent, np.array([0]), V2["tbox"][[s]], V2["tduck"][[s]], sg_duck=V2["en_duck"][[s]])
                got = float(wc1[s, w, 1] - wc0[s, w, 1])
                if w == E.SG:
                    res["sg_n"] += 1
                    good = abs(float(hp[0, 0, 0]) * E.SG_PELLETS - got) < 1e-6
                    res["sg_eq"] += int(good)
                elif w in (E.MG, E.HMG):
                    pr = float(hp[0, 0, 0])
                    res["mg_n"] += 1
                    res["mg_hits"] += got
                    res["mg_p"] += pr
                    res["mg_var"] += pr * (1.0 - pr)
                    good = True
                else:
                    res["x_n"] += 1
                    good = bool(hit[0, 0, 0]) == (got > 0)
                    res["x_eq"] += int(good)
                if not good and len(res["box_bad"]) < 5:
                    res["box_bad"].append((t0, int(s), w, float(hp[0, 0, 0]), got))
        return settle_orig(t0, lag)
    env._cf_aim_settle = settle
    write_orig = env._cf_write

    def write(t0, seats, weapon, eye, target, cy, cp, hits, hitp, kind, lag, rocket=None):   # (every row written over the run: ex_3.0_2's labels judge
        res["judged"] += len(weapon)                                            # the rail rarely)
        pre_ = np.asarray(kind) == CA.KIND_PRE               # (ex_3.0_2: the pre-aim's rows are the rail's and the rocket launcher's)
        res["judged_bad_w"] += int((~pre_ & ~np.isin(weapon, CA.AIM_W)).sum() + (pre_ & ~np.isin(weapon, CC_.LESSON_W["preaim"])).sum())
        return write_orig(t0, seats, weapon, eye, target, cy, cp, hits, hitp, kind, lag, rocket=rocket)
    env._cf_write = write
    n = env.n
    seen_at = {}                                             # (the game's sight test and his sight delay as the step holds them when the
    ledger_orig = env._cf_ledger_end                         # fight's close is worked out: read here, the logic worked out apart)

    def ledger(rec_):
        seen_at["seen"] = np.asarray(env.visible, bool)[:n].copy()
        seen_at["delay"] = np.broadcast_to(np.asarray(getattr(env, "sight_delay_frames", np.zeros(n)), np.int64), (n,))[:n].copy()
        return ledger_orig(rec_)
    env._cf_ledger_end = ledger
    raise_ = dict(v=np.zeros(n, bool))                      # (ex_3.0_2: the rail being raised, kept apart frame to frame)
    rec = []                                                 # per frame: (dmg either way, sight, delay, me died, enemy died, done, lost_now)
    f_open = np.full(n, -1, np.int64)
    f_quiet = np.zeros(n, np.int64)
    for t in range(frames):
        for on_, w_ in ((sg_only, E.SG), (rg_only, E.RG)):  # (the shotgun's pass, ex_3.0_2 the rail's: every seat owns it and the
            if on_:                                          # gauntlet only, it in hand with its full ammo, between frames)
                env.has[:] = False
                env.has[:, [w_, E.G]] = True
                env.ammo[:, w_] = E.AMMO_MAX[w_]
                env.weapon[:] = np.where(env.weapon == E.G, E.G, w_)
        wc_prev["v"] = np.array(env.seat_wc, copy=True)
        G.step()
        cf = env.cf
        tt = cf.t
        r = tt % CC.SHOT_RING
        en_ = env._others_arr()[:n, 0]
        # ---- the frame's own facts, read apart from the fight's code
        dmg = (cf.real_e[r] > 0) | (cf.real_e[r][en_] > 0)
        seen, dl = seen_at["seen"], seen_at["delay"]
        rec.append((dmg, seen, dl, cf.me_died[r].copy(), cf.en_died[r].copy(), cf.done[r].copy()))
        pd = np.zeros(n, bool)
        ps = np.zeros(n, bool)
        for s in range(n):
            tb = tt - max(int(dl[s]), 0)
            if tb >= 0:
                pd[s], ps[s] = rec[tb][0][s], rec[tb][1][s]
        opens = (f_open < 0) & pd & ps & cf.on[r]
        f_open[opens], f_quiet[opens] = tt, 0
        live = f_open >= 0
        f_quiet = np.where(live & pd, 0, f_quiet + live)
        ends = live & (cf.me_died[r] | cf.en_died[r] | cf.done[r] | (f_quiet >= 120))
        lost = ends & cf.me_died[r] & ~cf.en_died[r]
        f_open[ends] = -1
        res["g_frames"] += 1
        res["g_lost"] += int(lost.sum())
        eq = np.array_equal(lost, np.asarray(cf.lost_now, bool))
        res["g_eq"] += int(eq)
        if not eq and len(res["g_bad"]) < 5:
            res["g_bad"].append((tt, lost.tolist(), np.asarray(cf.lost_now).tolist()))
        # ---- 2c: the frame's judged set against its definition (cf_aim._cf_aim_keep), read apart
        li = tt % CC.LABEL_RING
        held = cf.held1[r]
        eye_end = env._eye(env.state)[:n].astype(np.float32)
        mid = (env.state[en_, :3] + np.array([0, 0, 4.0], np.float32)).astype(np.float32)
        clear = env.w.lines(eye_end, mid, mask=env.sight) >= 0.999
        cool_after = np.maximum(np.float32(0.0), cf.cool0[r] - E.DT)
        click_ok = (cf.held0[r] == held) & (cool_after <= CA.AIM_LEAD_S)
        base_ = cf.on[r] & cf.alive0[r] & cf.en_alive0[r] & ~cf.me_died[r] & ~cf.en_died[r] & ~cf.done[r] & clear
        want = base_ & np.isin(held, (E.MG, E.SG, E.HMG, E.G)) & (~np.isin(held, (E.SG, E.G)) | click_ok)
        # (ex_3.0_2) the rail by its flick: the frames until it can fire, counted here frame by frame from the reload (a switch on the
        # frame: the last shot's lock + the switch), within FLICK_FRAMES, or while it is being raised (switched to since it could fire)
        sw_ = cf.held0[r] != held
        k_ = np.zeros(n, np.int64)
        for s in range(n):
            c_ = float(max(cf.cool0[r][s], float(cf.fcd0[r][s]) + float(E.SWITCH)) if sw_[s] else cf.cool0[r][s])
            c_ = max(0.0, c_ - E.DT)
            while c_ > 1e-4 and k_[s] < CC.SHOT_RING // 2:
                k_[s] += 1
                c_ = max(0.0, c_ - E.DT)
        raise_["v"] = (held == E.RG) & (sw_ | raise_["v"]) & (k_ > 0)
        want = want | (base_ & (held == E.RG) & ((k_ <= CA.FLICK_FRAMES) | raise_["v"]))
        res["due_n"] += 1
        res["due_eq"] += int(np.array_equal(want, cf.cfa_due[li]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=8000)   # (3.0g G2: 2,400 frames held no lost fight on Blood Run on the new dice)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--save", default="", help="a save (relative to the main checkout); default 3.0d's end as 3.0e's list")
    ap.add_argument("--one", action="store_true", help="(a map's own process)")
    ap.add_argument("--sg-only", action="store_true", help="(3.0g G2) the shotgun's pass: every seat owns only the shotgun and gauntlet")
    ap.add_argument("--sg-frames", type=int, default=3000, help="(3.0g G2) the shotgun's pass's frames (its map: the first of --maps)")
    ap.add_argument("--rg-only", action="store_true", help="(ex_3.0_2) the rail's pass: every seat owns only the rail and gauntlet")
    a = ap.parse_args()
    C.setup()
    if not a.one:                                            # (one map a process: the settings are loaded once a process)
        import subprocess
        bad = 0
        for mp in a.maps.split(","):
            cmd = [sys.executable, "-m", "tests.f30.test_cf_labels", "--maps", mp, "--frames", str(a.frames), "--seed", str(a.seed),
                   "--one"] + (["--save", a.save] if a.save else [])
            bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
        cmd = [sys.executable, "-m", "tests.f30.test_cf_labels", "--maps", a.maps.split(",")[0], "--frames", str(a.sg_frames), "--seed",
               str(a.seed), "--one", "--sg-only"] + (["--save", a.save] if a.save else [])
        bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
        cmd = [sys.executable, "-m", "tests.f30.test_cf_labels", "--maps", a.maps.split(",")[0], "--frames", str(a.sg_frames), "--seed",
               str(a.seed), "--one", "--rg-only"] + (["--save", a.save] if a.save else [])
        bad += subprocess.run(cmd, cwd=ROOT, creationflags=C.child_flags()).returncode != 0
        sys.exit(1 if bad else 0)
    mp = a.maps
    res = run(mp, a.frames, a.seed, a.save, sg_only=a.sg_only, rg_only=a.rg_only)
    if a.rg_only:                                            # (ex_3.0_2, the rail's pass: the flick's copy, its frames and its hits)
        print("== {} (the rail only) {}".format(mp, {k: v for k, v in res.items() if not k.endswith("bad")}))
        C.check(res["c_copy"] > 0 and res["c_copy_eq"] == res["c_copy"], "2c {} (the rail only): the hand's copy reproduces his real view "
                "at the flick's shot frame on {} of {} {}".format(mp, res["c_copy_eq"], res["c_copy"], res["c_bad"][:3]))
        C.check(res["judged"] > 0 and res["judged_bad_w"] == 0, "2c {} (the rail only): {} rows judged, every one's weapon in AIM_W "
                "({} not)".format(mp, res["judged"], res["judged_bad_w"]))
        C.check(res["due_eq"] == res["due_n"], "2c {} (the rail only): the frames judged are exactly those of its definition on {} of {} "
                "frames".format(mp, res["due_eq"], res["due_n"]))
        C.check(res["x_n"] > 0 and res["x_eq"] == res["x_n"], "2c {} (the rail only): the label's hit of his real rail shots is the "
                "game's on {} of {} {}".format(mp, res["x_eq"], res["x_n"], res["box_bad"]))
        C.finish()
    if a.sg_only:                                            # (the shotgun's pass: its own mark)
        print("== {} (the shotgun only) sg_n {} sg_eq {} {}".format(mp, res["sg_n"], res["sg_eq"], res["box_bad"]))
        C.check(res["sg_n"] > 0 and res["sg_eq"] == res["sg_n"], "2c {} (the shotgun only): the label's shotgun share is the pellets the "
                "game landed on {} of {} blasts".format(mp, res["sg_eq"], res["sg_n"]))
        C.finish()
    print("==", mp, {k: v for k, v in res.items() if not k.endswith("bad")})
    for k in ("c_bad", "g_bad"):
        if res.get(k):
            print("  ", k, res[k])
    C.check(res["c_copy"] > 0 and res["c_copy_eq"] == res["c_copy"], "2c {}: the hand's copy reproduces his real view on {} of {}".format(
        mp, res["c_copy_eq"], res["c_copy"]))
    C.check(res["judged"] > 0 and res["judged_bad_w"] == 0, "2c {}: every judged frame's weapon is an instant weapon in AIM_W, or a pre-aim row's the rail or the rockets (PRE_W) ({} judged, {} not)"
            .format(mp, res["judged"], res["judged_bad_w"]))
    C.check(res["due_eq"] == res["due_n"], "2c {}: the frames judged are exactly those of its definition on {} of {} frames".format(
        mp, res["due_eq"], res["due_n"]))
    C.check(res["g_eq"] == res["g_frames"] and res["g_lost"] > 0, "fight {}: lost_now equals the fight's close worked out apart from his "
            "delayed senses on {} of {} frames ({} lost fights)".format(mp, res["g_eq"], res["g_frames"], res["g_lost"]))
    if res["box_bad"]:
        print("   box_bad (t0, seat, weapon, label, game)", res["box_bad"])
    C.check(res["x_eq"] == res["x_n"], "2c {}: the label's hit of his real rail and gauntlet shots is the game's on {} of {} (ex_3.0_2: "
            "the lightning gun is out of the label; the rail's own pass requires some)".format(mp, res["x_eq"], res["x_n"]))
    C.check(res["sg_eq"] == res["sg_n"], "2c {}: the label's shotgun share is the pellets the game landed on {} of {} blasts".format(
        mp, res["sg_eq"], res["sg_n"]))
    sd = math.sqrt(max(res["mg_var"], 1e-9))
    C.check(abs(res["mg_hits"] - res["mg_p"]) <= 3.0 * sd + 1e-9, "2c {}: the machine guns' {} bullets: {:.0f} hit, the label's chances sum "
            "to {:.1f} (standard error {:.1f})".format(mp, res["mg_n"], res["mg_hits"], res["mg_p"], sd))
    C.finish()


if __name__ == "__main__":
    main()
