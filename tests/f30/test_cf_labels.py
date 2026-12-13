"""(3.0f S2; 3.0g G0; CLAUDE.md rule 8) The name tests of the aim label of the instant weapons and of the fight's close, on real seeded
frames of check games (3.0d's end playing itself, tests/f30/cf_drive.py), nothing forced. Feeds the decision: do the aim label and the
fight's close say what their names say, so the learner may teach from the one and the seat runner read the other?

    python -m tests.f30.test_cf_labels [--maps bloodrun,toxicity] [--frames 2400] [--seed 5]

  2c  cfa: the hand's copy run with his real commands, pad keys and hand noise on the three frames reproduces his real shot view of the
      third frame to the bit; every judged frame's weapon is an instant weapon (cf_aim.AIM_W: never the rocket launcher, the plasma gun or
      the grenade launcher), and every frame with an instant weapon in hand, both alive, a clear line and the click weapons' reload rule
      is judged; the played step's cell, where his two later commands were the middle bins, against whether a shot along his real view
      of the third frame meets the enemy's box placed where the label places it (a count, printed).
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


def run(mp, frames, seed, save):
    import numpy as np
    sys.path.insert(0, HERE)
    import cf_drive as D
    G = D.CFGame(os.path.join(C.main_checkout(), save) if save else D.main_data(), mp, seed)
    env = G.env
    E = G.E
    import cf_common as CC
    import cf_aim as CA
    from cf_aim import NT, NP, T0, P0
    res = dict(c_copy=0, c_copy_eq=0, c_played=0, c_played_eq=0, c_bad=[], judged=0, judged_bad_w=0, due_n=0, due_eq=0,
               g_frames=0, g_eq=0, g_lost=0, g_bad=[])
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
    n = env.n
    seen_at = {}                                             # (the game's sight test and his sight delay as the step holds them when the
    ledger_orig = env._cf_ledger_end                         # fight's close is worked out: read here, the logic worked out apart)

    def ledger(rec_):
        seen_at["seen"] = np.asarray(env.visible, bool)[:n].copy()
        seen_at["delay"] = np.broadcast_to(np.asarray(getattr(env, "sight_delay_frames", np.zeros(n)), np.int64), (n,))[:n].copy()
        return ledger_orig(rec_)
    env._cf_ledger_end = ledger
    rec = []                                                 # per frame: (dmg either way, sight, delay, me died, enemy died, done, lost_now)
    f_open = np.full(n, -1, np.int64)
    f_quiet = np.zeros(n, np.int64)
    for t in range(frames):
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
        want = (cf.on[r] & cf.alive0[r] & cf.en_alive0[r] & ~cf.me_died[r] & ~cf.en_died[r] & ~cf.done[r] & clear
                & np.isin(held, (E.RG, E.LG, E.MG, E.SG, E.HMG, E.G)) & (~np.isin(held, (E.RG, E.SG, E.G)) | click_ok))
        res["due_n"] += 1
        res["due_eq"] += int(np.array_equal(want, cf.cfa_due[li]))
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
    for t0, ent in env.cf.cfa.items():
        res["judged"] += len(ent["weapon"])
        res["judged_bad_w"] += int((~np.isin(ent["weapon"], CA.AIM_W)).sum())
    return res


def main():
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
    mp = a.maps
    res = run(mp, a.frames, a.seed, a.save)
    print("==", mp, {k: v for k, v in res.items() if not k.endswith("bad")})
    for k in ("c_bad", "g_bad"):
        if res.get(k):
            print("  ", k, res[k])
    C.check(res["c_copy"] > 0 and res["c_copy_eq"] == res["c_copy"], "2c {}: the hand's copy reproduces his real view on {} of {}".format(
        mp, res["c_copy_eq"], res["c_copy"]))
    C.check(res["judged"] > 0 and res["judged_bad_w"] == 0, "2c {}: every judged frame's weapon is an instant weapon ({} judged, {} not)"
            .format(mp, res["judged"], res["judged_bad_w"]))
    C.check(res["due_eq"] == res["due_n"], "2c {}: the frames judged are exactly those of its definition on {} of {} frames".format(
        mp, res["due_eq"], res["due_n"]))
    C.check(res["g_eq"] == res["g_frames"] and res["g_lost"] > 0, "fight {}: lost_now equals the fight's close worked out apart from his "
            "delayed senses on {} of {} frames ({} lost fights)".format(mp, res["g_eq"], res["g_frames"], res["g_lost"]))
    print("info  2c {}: frames whose two later commands were the middle bins (the played cell against his real shot): {}, agreeing {}"
          .format(mp, res["c_played"], res["c_played_eq"]))
    C.finish()


if __name__ == "__main__":
    main()
