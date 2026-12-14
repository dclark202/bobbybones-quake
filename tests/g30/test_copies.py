"""(3.0g G2; CLAUDE.md rule 8; BUILD.md stage G2 item 5) The name tests of the copies (teacher/train/copies30g.py, the given choice in
teacher/train/draw30.py Given), through the trainer's own rollout with its copies on (tests/g30/copies_drive.py), nothing forced. Feeds the
decision: do the copies do what their names say, so the learner (stage G3) may credit their options?

    python -m tests.g30.test_copies <run file> [--rollouts 2]

  weapon   on a weapon copy's first frame the weapon that will be in his hand (the draw's, by the game's rule) is the given one, and after
           the frame's step the game's weapon in his hand is it; where it was a switch and he keeps it, no shot of it leaves before the switch time (SWITCH)
           has run from the given frame (a shot: fire_cd rose; the game's own lock: the given weapon is in his hand after the switch time)
  fire     on a click fire moment's frame, on the copy (the given option) and on the real match (its own): "fire", a shot left (the last
           shot's lock fire_cd, set only by a shot, rose in the step); "does not fire", none did (it only ran down)
  strafe   on a strafe copy's first frame the strafe key that will play is the given one, and the game's strafe key after the step is it
  gift     an unowned weapon arrives as its pad gives it: (G3: it lands with the copy, before the given frame's inputs) on the given frame he
           owns it and holds min(AMMO_MAX, what his source held + the pad's ammo) of it, the game's own count
  gift_in  (G3, DEVIATIONS 23 closed) the gift is in his inputs on the given frame: his weapon row of it, as the network reads it on that
           frame, says he owns it, where his source's (the real match's seat, the same frame) says he does not
  free     he is free from the next frame: a given output (b_gmark GIVEN) only on a copy's first frame (START on that seat), and every
           copy that plays has exactly one
  freed    a slot is freed at the copy's end: after a copy's last frame (CUT) the slot plays one more frame (its end's value, not learnt)
           and is free on the frame after (or holds a new copy that lands then)
  main     only lightning, rail and rockets are ever given, and given as gifts
  alive    a real match holds a moment (no new moment on it) only while one of the moment's copies still runs or values its end
  records  every credited moment: its options distinct, its chances between 0 and 1 summing to at most 1, every option's frames inside
           the rollout
Each check prints its counts."""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--rollouts", type=int, default=2)
    a = ap.parse_args()
    import numpy as np
    from tests.d30 import common as C
    from tests.g30 import copies_drive as D
    C.setup()
    ctx = D.make(a.run)
    from teacher.train import copies30g as CG
    from game_base1_const import DT, SWITCH
    from game_base1_aim import AMMO_MAX
    from teacher.train import game30 as E_
    pads = {}                                                # (the ammo each map's pad of a weapon gives, the game's own: pad_ammo)
    for mp in sorted(set(ctx.w_map)):
        g_ = E_.new_game(mp, 1, 0)
        pads[mp] = [g_.pad_ammo(w_) for w_ in range(9)]
    res = {k: [0, 0] for k in ("weapon_draw", "weapon_game", "weapon_lock", "fire_yes", "fire_no", "strafe_draw", "strafe_game",
                              "gift", "gift_in", "main", "freed", "alive")}
    bad = []
    pend = []                                                # (the given rows of the frame before, checked after its step)
    lock = {}                                                # {slot: (seat, weapon, t0, cool at t0)} weapon copies kept
    states = []
    last = dict(cd=None)
    given_n = [0]

    def ok(k, v, why=None):
        res[k][0] += 1
        res[k][1] += int(bool(v))
        if not v and len(bad) < 12:
            bad.append((k, why))

    def hook(ctx_, rs, t, out):
        F = rs.FING_
        for (k, row, o, cool0, gift) in pend:              # (after the step of the frame before: the game's state of the copy's seat)
            if k == "weapon":
                ok("weapon_game", int(F.weapon[row]) == o, (t, row, o, int(F.weapon[row])))
            elif k == "fire":
                rose = float(F.fire_cd[row]) > max(0.0, cool0 - DT) + 1e-6   # (a shot left: its lock fire_cd rose)
                ok("fire_yes" if o == 1 else "fire_no", rose == (o == 1), (t, row, o, cool0, float(F.cool[row])))
            else:
                ok("strafe_game", int(np.asarray(F.key_last)[row, 1]) == o, (t, row, o))
        pend.clear()
        for j, (row, w, t0, n) in list(lock.items()):        # (a weapon copy that keeps the given weapon: no shot before SWITCH)
            if int(F.weapon[row]) != w or ctx_.G30.state[j] != CG.RUN:
                lock.pop(j)
                continue
            fired = (last["cd"] is not None and t - 1 > t0                      # (a shot: the last shot's lock fire_cd rose; only a
                     and float(F.fire_cd[row]) > max(0.0, float(last["cd"][row]) - DT) + 1e-6)   # shot sets it, game_weapons._step_trigger)
            if fired:
                ok("weapon_lock", (t - t0) * DT >= SWITCH - 1e-9, (t, row, w, t0))   # (the step of frame t - 1: t - t0 frames counted
                #                                                                          from the given frame's own)
                lock.pop(j)
        last["cd"] = np.array(F.fire_cd, copy=True)
        gv = rs.G30_GIVEN
        if gv is not None:
            for i in range(len(gv.rows)):
                o, row = int(gv.option[i]), int(gv.rows[i])
                if o < 0 or not gv.valid[i]:
                    continue
                k = gv.kind[i]
                given_n[0] += 1
                if k == "weapon":
                    ok("main", o in (0, 1, 2), (t, row, o))
                    ok("weapon_draw", int(rs.b_wpn[t, row]) == o, (t, row, o, int(rs.b_wpn[t, row])))
                    if int(F.weapon[row]) != o:                # (a switch: the given weapon not already in his hand)
                        lock[gv.slot_of[row]] = (row, o, t, 0)
                elif k == "strafe":
                    ok("strafe_draw", int(rs.b_kp[t, row, 1]) == o, (t, row, o))
                j_ = gv.slot_of[row]
                m_ = ctx_.G30.moments[int(ctx_.G30.mom[j_])]
                if k == "weapon" and j_ in m_["gift_ammo"]:         # (a gift: landed with the copy, before this frame's inputs)
                    ok("main", o in (0, 1, 2), (t, row, o, "gift"))
                    src = int(gv.src[i])
                    pad = pads[ctx_.w_map[int(ctx_.G30.wk[j_])]][o]
                    want = min(float(AMMO_MAX[o]), float(np.asarray(F.ammo)[src, o]) + float(pad))
                    ok("gift", bool(np.asarray(F.has)[row, o]) and not bool(np.asarray(F.has)[src, o])
                       and abs(float(F.ammo[row, o]) - want) < 1e-4 and abs(m_["gift_ammo"][j_] - want) < 1e-4,
                       (t, row, o, float(F.ammo[row, o]), want, m_["gift_ammo"][j_]))
                    tr = rs.F30_PK[0]
                    ok("gift_in", float(tr[row, o, rs.F30_OWN]) > 0.5 and float(tr[src, o, rs.F30_OWN]) < 0.5,
                       (t, row, o, float(tr[row, o, rs.F30_OWN]), float(tr[src, o, rs.F30_OWN])))
                pend.append((k, row, o, float(F.fire_cd[row]), None))
                if k == "fire" and int(gv.src[i]) not in [p_[1] for p_ in pend]:   # (the real match's own option: played as named too)
                    pend.append((k, int(gv.src[i]), int(gv.real[i]), float(F.fire_cd[int(gv.src[i])]), None))
        states.append(ctx_.G30.state.copy())
        G_ = ctx_.G30                                        # (alive: a real match's moment has a copy still running or valuing its end)
        for gm in np.nonzero(G_.real_mom >= 0)[0]:
            mid = int(G_.real_mom[gm])
            m = G_.moments.get(mid)
            ok("alive", m is not None and G_._left(mid, m) > 0, (t, int(gm), mid))

    free_n = [0, 0]                                          # (GIVEN frames, of them on a START frame)
    rec_n = [0, 0]

    def each(k, R):
        T = ctx.T
        mk, gst = R["b_gmark"].numpy().astype(np.int64), R["b_gst"].numpy()
        gv_ = (mk & CG.GIVEN) > 0
        free_n[0] += int(gv_.sum())
        free_n[1] += int((gv_ & ((mk & CG.START) > 0)).sum())
        st = np.array(states[-T:])
        G = ctx.G30
        for j in np.nonzero(G.slot)[0]:                      # (freed: after CUT one more frame, then free or a new copy's start)
            s0 = 2 * j
            cuts = np.nonzero((mk[:, s0] & CG.CUT) > 0)[0]
            for t1 in cuts:
                if t1 + 2 >= T:
                    continue
                okk = st[t1 + 1, j] == CG.END and gst[t1 + 1, s0] == CG.ST_IDLE and (
                    st[t1 + 2, j] == CG.FREE or st[t1 + 2, j] == CG.SPARE or (st[t1 + 2, j] == CG.RUN and (mk[t1 + 2, s0] & CG.START) > 0))
                ok("freed", okk, (k, j, int(t1), int(st[t1 + 1, j]), int(st[t1 + 2, j])))
        g = R["g30"]
        r = g["rec"]
        if r is not None:
            for i in range(len(r["kind"])):
                n = int(r["n"][i])
                o = r["opt"][i, :n].tolist()
                ch = r["chance"][i, :n].numpy()
                lens = r["length"][i, :n].numpy()
                rec_n[0] += 1
                good = (len(set(o)) == n and (ch >= 0).all() and (ch <= 1 + 1e-6).all() and ch.sum() <= 1 + 1e-5
                        and (int(r["t"][i]) + lens <= T).all())
                rec_n[1] += int(good)
                if not good and len(bad) < 12:
                    bad.append(("records", {kk: v[i].tolist() for kk, v in r.items()}))
        print("rollout {}: counts {} credited {}".format(k, g["counts"], g["credited"]), flush=True)

    try:
        D.rollouts(ctx, a.rollouts, each, frame_hook=hook)
    finally:
        D.close(ctx)
    for b in bad:
        print("  bad", b)
    for k in ("weapon_draw", "weapon_game", "weapon_lock", "fire_yes", "fire_no", "strafe_draw", "strafe_game", "gift", "gift_in", "main",
              "freed", "alive"):
        C.check(res[k][0] > 0 and res[k][1] == res[k][0], "{}: {} of {}".format(k, res[k][1], res[k][0]))
    C.check(free_n[0] > 0 and free_n[0] == free_n[1] == given_n[0], "free: given outputs {}, of them on a copy's first frame {}; copies "
            "that played {}".format(free_n[0], free_n[1], given_n[0]))
    C.check(rec_n[0] > 0 and rec_n[0] == rec_n[1], "records: {} of {} credited moments sound".format(rec_n[1], rec_n[0]))
    C.finish()


if __name__ == "__main__":
    main()
