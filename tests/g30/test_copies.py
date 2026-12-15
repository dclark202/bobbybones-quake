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
(3.0g H2, BUILD.md "The second build"; feeds the decision: is the given weapon kept exactly as long as the card says, and nowhere else?)
  keep_draw   on every frame his given weapon is kept (the trainer's Keep of the frame), the weapon that will be in his hand (the draw's, by
           the game's rule) is the given one
  keep_game   after that frame's step the game's weapon in his hand is it (or the game itself took it: counted apart, "lost")
  kept     each weapon copy's kept frames are exactly the frames from the one after its given frame to its release, worked out here again
           from the game's own record after each frame (the shot of the step, the enemy in his view, the weapon in his hand and its ammo):
           g30_weapon_keep "shot": its first shot left; "up": it is in his hand and a shot would leave on the next frame (fire_ready), or one
           left; the enemy out of his view g30_keep_sight frames in a row, counted only once he was in his view in the copy; the weapon out of
           his hand or its ammo; the copy's end. From the frame after the release none is kept (free), and the copy's record of why agrees
  kept_marks  every frame marked KEPT is a copy's frame (b_gst ST_COPY) of a copy slot's seat, its output concerned the weapon key; no
           real match's seat is ever marked
  moments  every weapon moment's class is the game's own (moments30g.weapon_class worked out again from the game's arrays here is not
           possible after the frame, so: the class is one of the three, and a fire or strafe moment has the enemy in view)
    --keep up    the same with g30_weapon_keep "up"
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
    ap.add_argument("--keep", default=None, help="g30_weapon_keep for this test (default: the settings')")
    a = ap.parse_args()
    import numpy as np
    from tests.d30 import common as C
    from tests.g30 import copies_drive as D
    C.setup()
    ctx = D.make(a.run, over=({"g30_weapon_keep": a.keep} if a.keep else None))
    from teacher.train import copies30g as CG
    import game_weapons as GW
    from teacher.train.moments30g import _fingers_rows
    KMODE, KSIGHT = ctx.G30.keep_mode, ctx.G30.keep_sight
    print("the kept weapon's release: g30_weapon_keep {}, g30_keep_sight {}".format(KMODE, KSIGHT), flush=True)
    from game_base1_const import DT, SWITCH
    from game_base1_aim import AMMO_MAX
    from teacher.train import game30 as E_
    pads = {}                                                # (the ammo each map's pad of a weapon gives, the game's own: pad_ammo)
    for mp in sorted(set(ctx.w_map)):
        g_ = E_.new_game(mp, 1, 0)
        pads[mp] = [g_.pad_ammo(w_) for w_ in range(9)]
    res = {k: [0, 0] for k in ("weapon_draw", "weapon_game", "weapon_lock", "fire_yes", "fire_no", "strafe_draw", "strafe_game",
                              "gift", "gift_in", "main", "freed", "alive", "keep_draw", "keep_game", "kept", "kept_marks", "moments")}
    trk = {}                                                 # (H2) {(moment, slot): dict(row, w, t0, kept [global frames], ev [(frame, shot,
    #                                                          view, hand, ammo, ready)], done)} each weapon copy's kept weapon, followed here
    clock = [0]                                              # (the frames over the rollouts: a copy may carry on into the next rollout)
    whys = {}
    lost_n = [0]
    G0 = ctx.G30
    orig_after = G0.after_frame

    def after_frame(ctx_, rs, t, done, died):               # (the game's own record after each frame's step, before the trainer reads it)
        F = rs.FING_
        view = np.asarray(rs.aux[:, rs.AUXI_["en_in_view"]]) > 0.5
        for key, e in trk.items():
            if e["done"]:
                continue
            j = key[1]
            if int(G0.mom[j]) != key[0] or G0.state[j] != CG.RUN:
                e["done"] = True
                continue
            r, w = e["row"], e["w"]
            rdy = bool(GW.fire_ready(_fingers_rows(F, np.array([r])), np.array([w]))[0])
            e["ev"].append((clock[0], int(rs.SHOT_[r]) == w, bool(view[r]), int(F.weapon[r]), float(np.asarray(F.ammo)[r, w]), rdy))
        orig_after(ctx_, rs, t, done, died)
        for key, e in trk.items():                           # (a copy that ended on this frame: its own record of why)
            if not e["done"] and (G0.state[key[1]] != CG.RUN or int(G0.mom[key[1]]) != key[0]):
                e["done"] = True
                m_ = G0.moments.get(key[0])
                if m_ is not None:
                    e["why"] = m_["keep"].get(key[1], {}).get("why")
        clock[0] += 1
    G0.after_frame = after_frame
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
            elif k == "keep":
                if int(F.weapon[row]) == o:
                    ok("keep_game", True)
                else:                                        # (the game took it: an empty gun switched on a shot)
                    lost_n[0] += 1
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
        kp_ = rs.G30_KEEP                                    # (H2) the weapons kept on this frame
        if kp_ is not None:
            for r, w in zip(kp_.rows.tolist(), kp_.w.tolist()):
                ok("keep_draw", int(rs.b_wpn[t, r]) == w, (t, r, w, int(rs.b_wpn[t, r])))
                pend.append(("keep", r, w, 0.0, None))
                j_ = r // 2
                e = trk.get((int(G0.mom[j_]), j_))
                if e is None or e["row"] != r:
                    ok("kept", False, ("kept on a seat no weapon copy follows", t, r))
                else:
                    e["kept"].append(clock[0])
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
                    j_ = gv.slot_of[row]
                    if int(j_) in G0.moments[int(G0.mom[j_])]["keep"]:   # (a copy that plays: its moment not cancelled)
                        trk[(int(G0.mom[j_]), int(j_))] = dict(row=row, w=o, t0=clock[0], kept=[], ev=[], done=False, why=None)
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
        km = (mk & CG.KEPT) > 0                              # (H2) KEPT only on a copy's frame of a copy slot's seat, the weapon key concerned
        slot_seat = np.repeat(ctx.G30.slot, 2)[None, :]
        ok("kept_marks", bool((~km | ((gst == CG.ST_COPY) & slot_seat & (R["b_gout"].numpy() == 6))).all()) and int(km.sum()) > 0,
           (k, int(km.sum()), int((km & (gst != CG.ST_COPY)).sum()), int((km & ~slot_seat).sum())))
        g = R["g30"]
        cnt = g["counts"]
        ok("moments", sum(cnt["wcls"]) == cnt["sampled"][0], (k, cnt["wcls"], cnt["sampled"]))
        r = g["rec"]
        if r is not None:
            for i in range(len(r["kind"])):
                c_ = int(r["cls"][i])
                ok("moments", (c_ in (0, 1, 2)) if int(r["kind"][i]) == 0 else c_ == -1, (k, i, int(r["kind"][i]), c_))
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
    whys_n = {}                                              # (H2) each followed weapon copy's kept frames against the rule, worked out again
    for key, e in trk.items():
        if not e["done"] or not e["ev"]:
            continue
        w, seen, out, rel, why = e["w"], False, 0, None, "end"
        for (f, shot, view, hand, ammo, rdy) in e["ev"]:
            if KMODE == "shot" and shot:
                rel, why = f, "shot"
            elif KMODE == "up" and (shot or (hand == w and rdy)):
                rel, why = f, "up"
            elif hand != w or ammo <= 0:
                rel, why = f, "lost"
            else:
                if view:
                    seen, out = True, 0
                elif seen:
                    out += 1
                    if out >= KSIGHT:
                        rel, why = f, "sight"
            if rel is not None:
                break
        end = rel if rel is not None else e["ev"][-1][0]
        want = list(range(e["t0"] + 1, end + 1))
        whys_n[why] = whys_n.get(why, 0) + 1
        ok("kept", e["kept"] == want and e["why"] == why, (key, e["t0"], why, e["why"], len(want), len(e["kept"]),
                                                          e["kept"][:3], want[:3], e["kept"][-2:], want[-2:]))
    print("kept weapons followed: {} by why (worked out here); kept frames where the game itself took the weapon {}".format(
        whys_n, lost_n[0]), flush=True)
    for b in bad:
        print("  bad", b)
    for k in ("weapon_draw", "weapon_game", "weapon_lock", "fire_yes", "fire_no", "strafe_draw", "strafe_game", "gift", "gift_in", "main",
              "freed", "alive", "keep_draw", "keep_game", "kept", "kept_marks", "moments"):
        if k.startswith("strafe") and not ctx.G30.on["strafe"]:
            print("skip  {}: strafe copies off in this run file".format(k))
            continue
        C.check(res[k][0] > 0 and res[k][1] == res[k][0], "{}: {} of {}".format(k, res[k][1], res[k][0]))
    C.check(free_n[0] > 0 and free_n[0] == free_n[1] == given_n[0], "free: given outputs {}, of them on a copy's first frame {}; copies "
            "that played {}".format(free_n[0], free_n[1], given_n[0]))
    C.check(rec_n[0] > 0 and rec_n[0] == rec_n[1], "records: {} of {} credited moments sound".format(rec_n[1], rec_n[0]))
    C.finish()


if __name__ == "__main__":
    main()
