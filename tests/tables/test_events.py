"""(3.1, W-101; CLAUDE.md rule 8) The list of what each player perceived (game/events.py, docs/design/TABLES.md section 6): each kind
written when its name says and not otherwise, the list's length and order, a new game, MEET_GAP, the read. Feeds: may the student's
brain read this list as his events (the later job declares it as inputs)?

    python -m tests.tables.test_events                      the scripted situations (one game on Blood Run, one process)
    python -m tests.tables.test_events --rates [--work F]   the rate check: 4 games of 3.0d's end against itself on 2 maps, the list's
                                                            count of each kind against docs/runs/3.1/measure/events_count.py's hooks run
                                                            on the same games (within 15%)
    python -m tests.tables.test_events --identical <tree>   "off = identical" (rule 20): one seeded game of 3.0d's end against itself,
                                                            2,400 frames, played in <tree> (the commit's HEAD, checked out apart) and in
                                                            this tree: every input group, the pay, the done flags and every attribute of
                                                            the game but the list's own (and the item rows') compared to the bit on every
                                                            frame
    python -m tests.tables.test_events --agree [--work F]   (W-108) the list and the item rows hold one perception of every pickup: 4 games of
                                                            3.0d's end against itself on 2 maps, every frame, both ways (an item row
                                                            changed by a pickup he saw or heard has his event row with the same time; an
                                                            enemy-pickup row has that change); the dead gate in both and in an item heard
                                                            coming back; mismatches 0

The scripted situations (a real game, a real map; items held down until the moment, both seats placed and turned):
- the enemy takes an item beyond earshot, unseen: nothing written; within earshot, unseen: a row, heard, with the pickup sound's kind
  (a yellow armor heard is "an armor", the mega is the mega, a weapon is "a weapon" of no known kind) and where the sound put it; seen:
  a row, seen, the item's own kind and place. The game's own rule agrees in each case (his count of the enemy's pickups, v02_pk, and
  the pickup sound's mark, snd_t). (W-108) A heard row's time is his one believed time: the item row's believed taken time to the bit,
  off the true time, known (t_known) his reaction delay after the true time; a seen row's time is exact, the item row's too.
- his own pickups: the mega and a yellow armor written; a weapon he lacks written, one he holds not; 25 health, a shard, an ammo box
  not; an item heard coming back not.
- a meeting: none while neither sees nor hears the other; it opens on the frame he notices the enemy, with its start columns; a
  look away for less than MEET_GAP keeps it; it closes exactly MEET_GAP seconds after the last perception, with its end columns and
  the damage each way as the game booked it.
- a frag and a death: the killer's frag and the victim's death with the kill weapon; the victim's earlier rows kept; dead, he gets
  nothing of the enemy's pickup though the game's hearing marks him.
- a new game clears the list; 260 pickups leave the last 256 in order of t_known; the read's seconds ago and places from him.
- (W-108) 2,000 heard pickups: each event's time equals the item row's believed taken time to the bit; the error (true less believed)
  has mean near 0 (within 4 standard errors) and standard deviation SM_ITEM_SD within 5%."""
import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
SAVE_REL = os.path.join("data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")


# ================================================================================================== the scripted situations
def scripted(map_name="bloodrun", seed=11):
    sys.path.insert(0, ROOT)
    from tests.d30 import common as C
    C.setup()
    import numpy as np
    from tests.names import game as T
    import duel_env_ffa as E
    import events as EV
    check = C.check
    env = E.new_game(map_name, 1, seed)
    for k, v in (("kind_p", (1.0, 0.0, 0.0, 0.0)), ("bot_p", 0.0), ("runner_p", 0.0), ("close_p", 0.0), ("stack_p", 0.0), ("near_item_p", 0.0),
                 ("item_run_p", 0.0), ("jump_run_p", 0.0)):
        setattr(env, k, v)
    env.stag_first[:] = False
    env._game_draw = lambda m_: (env._game_start(int(m_)), True)[1]    # (a whole game from 0:00, as a check's game)
    env.round_t[:] = 1e9
    T.step(env)
    T.alive(env)
    K = EV.keeper(env)
    IR = env.item_rows
    DT = E.DT
    nI = len(env.item_def)

    def hold_down(items=None):
        for it in (range(nI) if items is None else items):
            env.item_up[0, it] = False
            env.item_t[0, it] = 9999.0

    def release(it):
        env.item_t[0, it] = 0.0

    def items_where(f):
        return [it for it in range(nI) if f(env.item_def[it])]

    def new_rows(seat, c0):
        out = []
        for k in range(int(c0), int(K.count[seat])):
            out.append(K.rows[seat, k % EV.ROWS].copy())
        return out

    def rows_now(seat):
        R = K.read([seat])
        return [r for r, e in zip(R["rows"][0], ~np.isnan(R["rows"][0][:, 0])) if e]

    nodes = T.standing_spots(env)

    def died_rows(rows):
        return [x for x in rows if x[0] == EV.ENEMY_DIED]

    def stand_on(i, it):
        """seat i standing on item it's place"""
        p = np.asarray(env.item_pos[it], np.float64)
        d = np.linalg.norm(nodes[:, :2] - p[None, :2], axis=1) + 4.0 * np.abs(nodes[:, 2] - p[2])
        q = nodes[int(d.argmin())]
        q = np.array([p[0], p[1], q[2]])
        T.place(env, i, q)
        return q

    def face_away(i, j):
        d = env.state[j, :3] - env.state[i, :3]
        T.place(env, i, env.state[i, :3], yaw=math.degrees(math.atan2(d[1], d[0])) + 180.0)

    def wait_quiet(frames=130):
        T.step(env, frames)

    def spot(pred, rng=np.random.default_rng(5)):
        idx = rng.permutation(len(nodes))
        for k in idx:
            if pred(nodes[k]):
                return nodes[k]
        return None

    env.weapon[:] = E.MG                                      # (no weapon's hum: the rail's and the lightning gun's are heard all the time)
    hold_down()
    T.step(env, 3)

    # --------------------------------------------------------------- the enemy's pickup: beyond earshot, in earshot, seen
    lab = lambda L: items_where(lambda s: s[4] == L)          # noqa: E731
    ya, mh = lab("YA")[0], lab("MH")[0]
    rl_pad = items_where(lambda s: s[0] == "wp" and int(s[1]) == E.RL)[0]

    def enemy_take(it, where, see=False, hp=100.0):
        """seat 1 takes item it with seat 0 at a spot where(pos) picks; seat 0 facing away unless see. -> (new rows of 0, of 1, the
        game's marks for seat 0: (v02_pk before, after), snd_t[0, 0] after, seat 0's place)"""
        hold_down()
        env.hp[:] = hp
        env.armor[:] = 0.0
        env.has[1, :] = False
        env.has[1, E.MG] = env.has[1, E.G] = True
        env.has[0, E.RL] = True
        q1 = stand_on(1, it)
        q0 = spot(lambda p: where(p, q1))
        if q0 is None:
            return None
        T.place(env, 0, q0)
        if see:
            T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
        else:
            face_away(0, 1)
        wait_quiet(140)
        c0, c1 = int(K.count[0]), int(K.count[1])
        pk0 = env.v02_pk[0, 1].copy()
        release(it)
        T.step(env)
        return (new_rows(0, c0), new_rows(1, c1), (pk0, env.v02_pk[0, 1].copy()), float(env.snd_t[0, 0]), q0, q1, bool(env.acq2[0, 0]),
                float(K.ticked(0)), float(IR.taken_at[0, it]))     # (the true time: the frame's clock; the item row's believed taken time)

    far = lambda p, q: np.linalg.norm(p - q) > 1400.0         # noqa: E731
    r = enemy_take(ya, far)
    check(r is not None and len([x for x in r[0] if x[EV.C["kind"]] == EV.ENEMY_TOOK]) == 0 and len(r[1]) == 1
          and r[1][0][EV.C["kind"]] == EV.TOOK and r[2][0][2] == r[2][1][2] and r[3] > 0,
          "beyond earshot ({:.0f} units), unseen: the enemy's yellow armor writes nothing for him (rows {}); his own row: {}; the game's count "
          "of his pickups {} -> {}, the pickup sound's mark {:.3f} s".format(
              np.linalg.norm(r[4] - r[5]), len(r[0]), [EV.KINDS[int(x[0])] for x in r[1]], r[2][0].tolist(), r[2][1].tolist(), r[3]))

    def near_heard(p, q):
        d = np.linalg.norm(p - q)
        if not (300.0 < d < 900.0):
            return False
        T.place(env, 0, p)
        return bool(env._hear1(0, 1)) and not T.clear(env, p + [0, 0, 26.0], q + [0, 0, 26.0])
    for it, want, name in ((ya, EV.ITEM_ARMOR, "a yellow armor"), (mh, EV.ITEM_MEGA, "the mega"), (rl_pad, EV.ITEM_WEAPON, "the rocket launcher")):
        r = enemy_take(it, near_heard)
        rows = [x for x in r[0] if x[EV.C["kind"]] == EV.ENEMY_TOOK] if r else []
        ok = r is not None and len(rows) == 1 and rows[0][EV.C["seen"]] == 0.0 and rows[0][EV.C["item"]] == want and not r[6]
        if ok:
            x = rows[0]
            err = float(np.linalg.norm(x[EV.C["x"]:EV.C["z"] + 1] - env.snd_pos[0, 0]))
            ok = ok and err < 1e-3 and r[3] == 0.0 and np.isnan(x[EV.C["weapon"]])
            ok = ok and (r[2][1].sum() > r[2][0].sum() if it != rl_pad else True)
            check(ok, "in earshot ({:.0f} units), unseen: {} written heard, kind {!r} (the sound's), weapon {}, at the sound's place ({:.0f} "
                  "units from the taker; the pickup sound's mark {:.3f}); the game's count of his pickups {} -> {}".format(
                      np.linalg.norm(r[4] - r[5]), name, EV.ITEMS[int(x[EV.C["item"]])], x[EV.C["weapon"]],
                      float(np.linalg.norm(x[EV.C["x"]:EV.C["z"] + 1] - env.state[1, :3])), r[3], r[2][0].tolist(), r[2][1].tolist()))
            # (W-108: one believed time, the item row's to the bit; t_known from the true time: his reaction delay)
            true_t, ir_t = r[7], r[8]
            check(float(x[EV.C["t"]]) == ir_t and float(x[EV.C["t"]]) != np.float32(true_t),
                  "  ... its time {!r} is his one believed time: the item row's believed taken time {!r} to the bit; {:+.3f} s off the true "
                  "time {:.3f}".format(float(x[EV.C["t"]]), ir_t, float(x[EV.C["t"]]) - true_t, true_t))
            R = K.read([0])
            j = int(np.nonzero(R["rows"][0, :, EV.C["t"]] == x[EV.C["t"]])[0][-1])
            m0 = bool(R["mask"][0, j])
            T.step(env, 4)
            m4 = bool(K.read([0])["mask"][0, j])
            check(not m0 and m4 and abs(x[EV.C["t_known"]] - true_t - 0.1) < 1e-3,
                  "  ... known {:.3f} s after it truly happened (his reaction delay): in the mask {} on its frame, {} four frames on".format(
                      x[EV.C["t_known"]] - true_t, m0, m4))
        else:
            check(False, "in earshot, unseen: {}: {}".format(name, "no spot found" if r is None else [(EV.KINDS[int(x[0])], x[6], x[7]) for x in r[0]]))

    def sees_it(p, q):
        d = np.linalg.norm(p - q)
        return 500.0 < d < 1100.0 and T.clear(env, p + [0, 0, 26.0], q + [0, 0, 30.0])
    for it, want, name in ((ya, EV.ITEM_YELLOW, "a yellow armor"), (rl_pad, EV.ITEM_WEAPON, "the rocket launcher")):
        r = enemy_take(it, sees_it, see=True)
        rows = [x for x in r[0] if x[EV.C["kind"]] == EV.ENEMY_TOOK] if r else []
        ok = r is not None and r[6] and len(rows) == 1 and rows[0][EV.C["seen"]] == 1.0 and rows[0][EV.C["item"]] == want
        x = rows[0] if rows else None
        if ok:
            ok = float(np.linalg.norm(x[EV.C["x"]:EV.C["z"] + 1] - env.item_pos[it])) < 1e-3
            ok = ok and (x[EV.C["weapon"]] == E.RL if it == rl_pad else np.isnan(x[EV.C["weapon"]]))
            check(x[EV.C["t"]] == np.float32(r[7]) and r[8] == r[7],
                  "  ... seen: the exact time in both: the event {!r}, the item row's believed taken time {!r}, the frame's clock {!r}".format(
                      float(x[EV.C["t"]]), r[8], r[7]))
        check(ok, "seen ({} units, noticed {}): {} written seen, kind {!r}, weapon {}, at the item's place".format(
            "?" if r is None else int(np.linalg.norm(r[4] - r[5])), None if r is None else r[6], name,
            None if x is None else EV.ITEMS[int(x[EV.C["item"]])], None if x is None else x[EV.C["weapon"]]))

    # --------------------------------------------------------------- his own pickups
    def own_take(it, prep):
        hold_down()
        env.hp[:] = 100.0
        env.armor[:] = 0.0
        prep()
        stand_on(0, it)
        q1 = spot(lambda p: np.linalg.norm(p - env.state[0, :3]) > 1500.0)
        T.place(env, 1, q1)
        T.step(env, 2)
        c0 = int(K.count[0])
        release(it)
        T.step(env)
        took = not env.item_up[0, it]
        return took, new_rows(0, c0)

    def kinds(rows):
        return [(EV.KINDS[int(x[0])], None if np.isnan(x[EV.C["item"]]) else EV.ITEMS[int(x[EV.C["item"]])],
                 None if np.isnan(x[EV.C["weapon"]]) else E.WEAPONS[int(x[EV.C["weapon"]])]) for x in rows]
    took, rows = own_take(mh, lambda: None)
    check(took and kinds(rows) == [("took", "mega", None)], "he takes the mega: {} (taken {})".format(kinds(rows), took))
    took, rows = own_take(ya, lambda: None)
    check(took and kinds(rows) == [("took", "yellow armor", None)], "he takes a yellow armor: {} (taken {})".format(kinds(rows), took))

    def lacks_rl():
        env.has[0, E.RL] = False
        T.step(env)                                           # (the frame's end: what he holds as the list knows it)
    took, rows = own_take(rl_pad, lacks_rl)
    check(took and kinds(rows) == [("took weapon", "weapon", "rl")], "he takes a rocket launcher he lacks: {}".format(kinds(rows)))

    def holds_rl():
        env.has[0, E.RL] = True
        env.ammo[0, E.RL] = 1
        T.step(env)
    took, rows = own_take(rl_pad, holds_rl)
    check(took and rows == [], "he takes a rocket launcher he holds (its ammunition): nothing written ({}; taken {})".format(kinds(rows), took))
    for name, f, prep in (("25 health", lambda s: s[0] == "hp" and int(s[1]) == 25, lambda: env.hp.__setitem__(0, 50.0)),
                          ("an armor shard", lambda s: s[0] == "ar" and int(s[1]) == 5, lambda: None),
                          ("5 health", lambda s: s[0] == "hp" and int(s[1]) == 5, lambda: None),
                          ("an ammo box", lambda s: s[0] == "am", lambda: None)):
        its = items_where(f)
        if not its:
            check(True, "{}: the map has none".format(name))
            continue
        it = its[0]

        def prep2(prep=prep, it=it):
            prep()
            if env.item_def[it][0] == "am":
                env.has[0, int(env.item_def[it][1])] = True
                env.ammo[0, int(env.item_def[it][1])] = 0
        took, rows = own_take(it, prep2)
        check(took and rows == [], "he takes {}: nothing written ({}; taken {})".format(name, kinds(rows), took))

    # an item heard coming back: nothing written
    hold_down()
    stand_on(1, mh)
    T.place(env, 0, spot(lambda p: 200.0 < np.linalg.norm(p - env.item_pos[mh]) < 700.0))
    T.place(env, 1, spot(lambda p: np.linalg.norm(p - env.state[0, :3]) > 1500.0))
    T.step(env, 2)
    c0 = int(K.count[0])
    release(mh)
    T.step(env)
    check(abs(env.resp_t[0, 0] - DT) < 1e-6 and int(K.count[0]) == c0, "the mega heard coming back (the game's mark: {:.3f} s ago, this frame): nothing written ({} rows)".format(
        float(env.resp_t[0, 0]), int(K.count[0]) - c0))

    # --------------------------------------------------------------- a meeting
    hold_down()
    env.hp[:] = 100.0
    env.armor[:] = 0.0
    a, b = T.open_pair(env, 450, 700)
    T.place(env, 0, a)
    T.place(env, 1, b)
    face_away(0, 1)
    face_away(1, 0)
    T.step(env, 200)                                          # (any meeting before closes)
    c0 = int(K.count[0])
    T.step(env, 130)
    check(int(K.count[0]) == c0 and K.m_row[0] < 0, "neither sees nor hears the other for {:.2f} s: no meeting ({} rows)".format(
        130 * DT, int(K.count[0]) - c0))
    T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
    f = 0
    while not env.acq2[0, 0] and f < 40:
        T.step(env)
        f += 1
    new = new_rows(0, c0)
    t_notice = float(K.t0[0] + K.fr[0] * DT)
    ok = len(new) == 1 and new[0][0] == EV.MEETING
    x = new[0] if new else None
    if ok:
        ok = (x[EV.C["t"]] == np.float32(t_notice) and x[EV.C["open"]] == 1.0 and x[EV.C["seen"]] == 1.0 and x[EV.C["weapon"]] == env.weapon[1]
              and np.linalg.norm(x[EV.C["x"]:EV.C["z"] + 1] - env.state[1, :3]) < 1e-3 and x[EV.C["own_h"]] == env.hp[0]
              and abs(x[EV.C["en_h"]] - env.es_h[0, 1]) < 0.5 and np.isnan(x[EV.C["lasted"]]))
    check(ok, "he looks at the enemy: a meeting opens on the frame he notices him ({} frames; t {} = the frame's {:.3f}), open, seen, the "
          "enemy's weapon {}, the enemy's place, his health {}, his belief of the enemy's health {}".format(
              f, None if x is None else x[EV.C["t"]], t_notice, None if x is None else x[EV.C["weapon"]],
              None if x is None else x[EV.C["own_h"]], None if x is None else x[EV.C["en_h"]]))
    t_open = t_notice
    # damage during it: the lightning gun on him
    book0 = (float(env.dmg_on[0, 1]), float(env.dmg_on[1, 0]))
    env.has[0, E.LG] = True
    env.ammo[0, E.LG] = 150
    env.weapon[0] = E.LG
    rise = [0.0, 0.0]
    for _ in range(12):
        T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
        a_ = T.null(env)
        a_[0, 5] = 1
        before = (float(env.dmg_on[0, 1]), float(env.dmg_on[1, 0]))
        T.step(env, act=a_)
        rise[0] += max(0.0, float(env.dmg_on[0, 1]) - before[0])
        rise[1] += max(0.0, float(env.dmg_on[1, 0]) - before[1])
    env.hp[1] = max(float(env.hp[1]), 100.0)
    env.weapon[0] = E.MG
    # a look away under MEET_GAP keeps it
    face_away(0, 1)
    T.step(env, 80)
    c_mid = int(K.count[0])
    T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
    f = 0
    while not env.acq2[0, 0] and f < 40:
        T.step(env)
        f += 1
    check(int(K.count[0]) == c_mid and K.m_row[0] == c0, "he looks away for 2.00 s and back: the same meeting (rows added {})".format(int(K.count[0]) - c_mid))
    T.step(env, 3)
    # away: it closes MEET_GAP after the last perception
    last_t = float(K.t0[0] + K.fr[0] * DT)
    face_away(0, 1)
    gap = int(round(E.S.MEET_GAP / DT))
    T.step(env, gap - 1)                                      # (the first frame away is not a perception: gap frames of neither close it)
    row = K.rows[0, c0 % EV.ROWS]
    still_open_at = float(K.t0[0] + K.fr[0] * DT) if row[EV.C["open"]] == 1.0 else None
    opened_now = row[EV.C["open"]]
    T.step(env)
    closed_at = float(K.t0[0] + K.fr[0] * DT)
    row = K.rows[0, c0 % EV.ROWS]
    ok = opened_now == 1.0 and row[EV.C["open"]] == 0.0 and abs(closed_at - last_t - E.S.MEET_GAP) < 1e-6
    check(ok, "he looks away: still open {:.3f} s after the last perception, closed at {:.3f} s (MEET_GAP {} s; frames of {} s)".format(
        (still_open_at or float("nan")) - last_t, closed_at - last_t, E.S.MEET_GAP, DT))
    ok = (row[EV.C["seen_any"]] == 1.0 and abs(row[EV.C["lasted"]] - (last_t - t_open)) < 1e-3
          and np.linalg.norm(row[EV.C["end_x"]:EV.C["end_z"] + 1] - env.state[1, :3]) < 1e-3
          and abs(row[EV.C["dealt"]] - rise[0]) < 1e-3 and abs(row[EV.C["taken"]] - rise[1]) < 1e-3 and rise[0] > 0)
    check(ok, "  ... its end: seen {}, lasted {:.3f} s (the perceptions {:.3f} s apart), the enemy's last place, damage dealt {} / taken {} "
          "(the game's book rose by {} / {})".format(row[EV.C["seen_any"]], row[EV.C["lasted"]], last_t - t_open, row[EV.C["dealt"]],
                                                     row[EV.C["taken"]], rise[0], rise[1]))
    T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
    c1 = int(K.count[0])
    f = 0
    while not env.acq2[0, 0] and f < 40:
        T.step(env)
        f += 1
    check(int(K.count[0]) == c1 + 1 and K.rows[0, c1 % EV.ROWS, 0] == EV.MEETING, "he looks again after it closed: a new meeting")

    # --------------------------------------------------------------- a frag and a death; the dead perceive nothing
    rows1_before = [r_.copy() for r_ in rows_now(1)]
    c0, c1 = int(K.count[0]), int(K.count[1])
    env.hp[1], env.armor[1] = 5.0, 0.0
    env.weapon[0] = E.LG
    env.ammo[0, E.LG] = 150
    f = 0
    while env.hp[1] > 0 and f < 30:
        T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
        a_ = T.null(env)
        a_[0, 5] = 1
        T.step(env, act=a_)
        f += 1
    fr0 = [x for x in new_rows(0, c0) if x[0] == EV.FRAG]
    de1 = [x for x in new_rows(1, c1) if x[0] == EV.DEATH]
    ok = len(fr0) == 1 and len(de1) == 1 and fr0[0][EV.C["weapon"]] == E.LG and de1[0][EV.C["weapon"]] == E.LG
    ok = ok and fr0[0][EV.C["cause"]] == EV.CAUSE_ENEMY and de1[0][EV.C["cause"]] == EV.CAUSE_ENEMY and not died_rows(new_rows(0, c0))
    ok = ok and np.linalg.norm(fr0[0][EV.C["x"]:EV.C["z"] + 1] - env.state[0, :3]) < 1e-3
    kept = rows_now(1)
    start_cols = [EV.C[c_] for c_ in ("kind", "t", "x", "y", "z", "score", "seen", "item", "own_h", "en_h", "t_known")]   # (an open meeting's end may close since)
    same = len(kept) > len(rows1_before) and all(np.array_equal(p_[start_cols], q_[start_cols], equal_nan=True) for p_, q_ in zip(rows1_before, kept))
    check(ok and same, "he frags the enemy with the lightning gun: his frag row ({}), the enemy's death row ({}); the enemy's {} earlier rows "
          "kept {} ({} rows now)".format([E.WEAPONS[int(x[EV.C["weapon"]])] for x in fr0], [E.WEAPONS[int(x[EV.C["weapon"]])] for x in de1],
                                         len(rows1_before), same, len(kept)))
    check(env.hp[1] <= 0 and env.rsp_wait[1] > 0, "  the enemy dead and waiting to respawn ({} frames)".format(int(env.rsp_wait[1])))
    hold_down()
    stand_on(0, mh)

    def corpse_hears(p):
        if not 200.0 < np.linalg.norm(p - env.item_pos[mh]) < 900.0:
            return False
        T.place(env, 1, p)
        return bool(env._hear1(1, 0))
    T.place(env, 1, spot(corpse_hears))
    env.hp[1] = 0.0
    env.hp[0] = 100.0
    c1 = int(K.count[1])
    m1 = int(K.m_row[1])
    release(mh)
    T.step(env)
    check(env.snd_t[1, 0] == 0.0 and int(K.count[1]) == c1 and int(K.m_row[1]) == m1 and not env.item_up[0, mh],
          "dead and waiting, {:.0f} units from the mega: the enemy's pickup marked by the game's hearing ({:.3f}) and nothing written for "
          "him ({} rows; his meeting {} -> {})".format(float(np.linalg.norm(env.state[1, :3] - env.item_pos[mh])), float(env.snd_t[1, 0]),
                                                       int(K.count[1]) - c1, m1, int(K.m_row[1])))
    T.alive(env)

    # --------------------------------------------------------------- a death the enemy did not deal: written for the other, always
    def suicide(i, j_where):
        """seat i kills himself with a rocket at his feet; seat j (the other) placed by j_where(): -> (new rows of i, of j, frags before,
        after)"""
        j = 1 - i
        hold_down()
        env.hp[:] = 100.0
        env.armor[:] = 0.0
        env.weapon[:] = E.MG
        j_where(i)
        env.has[i, E.RL] = True
        env.ammo[i, E.RL] = 10
        env.weapon[i] = E.RL
        env.cool[i] = 0.0
        T.place(env, i, env.state[i, :3], yaw=float(env.yaw[i]), pitch=89.0)
        T.step(env, 12)
        env.hp[i], env.armor[i] = 1.0, 0.0
        ci, cj = int(K.count[i]), int(K.count[j])
        fr0 = env.frags_r.copy()
        f = 0
        while env.hp[i] > 0 and f < 20:
            a_ = T.null(env)
            a_[i, 5] = 1
            T.step(env, act=a_)
            f += 1
        return new_rows(i, ci), new_rows(j, cj), fr0, env.frags_r.copy()

    first_spot = spot(lambda p: True)

    def unseen_far(i):
        T.place(env, i, first_spot)
        T.place(env, 1 - i, spot(lambda p: np.linalg.norm(p - first_spot) > 1500.0))
        face_away(1 - i, i)
    ri, rj, f0, f1 = suicide(1, unseen_far)
    d = died_rows(rj)
    ok = (len(d) == 1 and d[0][EV.C["cause"]] == EV.CAUSE_HIMSELF and np.isnan(d[0][EV.C["x"]:EV.C["z"] + 1]).all()
          and np.isnan(d[0][EV.C["weapon"]]) and f1[1] == f0[1] - 1 and d[0][EV.C["score"]] == f1[0] - f1[1] and d[0][EV.C["t_known"]] == d[0][EV.C["t"]])
    de = [x for x in ri if x[0] == EV.DEATH]
    ok = ok and len(de) == 1 and de[0][EV.C["cause"]] == EV.CAUSE_HIMSELF and not [x for x in rj + ri if x[0] == EV.FRAG]
    check(ok, "the enemy kills himself with a rocket {:.0f} units away, unseen, unheard: his row 'the enemy died by himself' ({}), cause {!r}, "
          "place {}, score {} after the enemy's point off ({} -> {}, game_rounds.py _step_respawns_and_deaths); the enemy's death row cause {!r}; no "
          "frag row".format(float(np.linalg.norm(env.state[0, :3] - env.state[1, :3])), len(d), EV.CAUSES[int(d[0][EV.C["cause"]])] if d else None,
                           d[0][EV.C["x"]:EV.C["z"] + 1].tolist() if d else None, d[0][EV.C["score"]] if d else None, f0.tolist(), f1.tolist(),
                           EV.CAUSES[int(de[0][EV.C["cause"]])] if de else None))
    T.alive(env)

    def in_view(i):
        a_, b_ = T.open_pair(env, 450, 700)
        T.place(env, 0, a_)
        T.place(env, 1, b_)
        T.look_at(env, 0, env.state[1, :3] + np.array([0, 0, 20.0]))
    ri, rj, f0, f1 = suicide(1, in_view)
    d = died_rows(rj)
    ok = len(d) == 1 and np.linalg.norm(d[0][EV.C["x"]:EV.C["z"] + 1] - env.state[1, :3]) < 1e-3 and d[0][EV.C["cause"]] == EV.CAUSE_HIMSELF
    check(ok and not [x for x in rj if x[0] == EV.FRAG], "the enemy kills himself in his view: the row at the enemy's place ({}; the body at {})".format(
        d[0][EV.C["x"]:EV.C["z"] + 1].tolist() if d else None, np.round(env.state[1, :3], 1).tolist()))
    T.alive(env)
    ri, rj, f0, f1 = suicide(0, unseen_far)
    de = [x for x in ri if x[0] == EV.DEATH]
    d = died_rows(rj)
    check(len(de) == 1 and de[0][EV.C["cause"]] == EV.CAUSE_HIMSELF and np.isnan(de[0][EV.C["weapon"]]) and len(d) == 1 and not died_rows(ri)
          and not [x for x in ri + rj if x[0] == EV.FRAG],
          "he kills himself: his death row as before (cause {!r}), the enemy's row 'the enemy died by himself' ({}); no frag row".format(
              EV.CAUSES[int(de[0][EV.C["cause"]])] if de else None, len(d)))
    check(env.hp[0] <= 0 and env.rsp_wait[0] > 0, "  he is dead and waiting ({} frames)".format(int(env.rsp_wait[0])))
    c0 = int(K.count[0])
    lo = env.w.bounds()[0]
    T.place(env, 1, [float(env.state[1, 0]), float(env.state[1, 1]), float(lo[2]) - 300.0])
    T.step(env)
    d = died_rows(new_rows(0, c0))
    check(len(d) == 1 and d[0][EV.C["cause"]] == EV.CAUSE_FELL and np.isnan(d[0][EV.C["x"]:EV.C["z"] + 1]).all() and env.hp[0] <= 0,
          "the enemy falls out of the map while he is dead: his row written ({}), cause {!r}, no place".format(
              len(d), EV.CAUSES[int(d[0][EV.C["cause"]])] if d else None))
    T.alive(env)

    # --------------------------------------------------------------- a new game; the list's length; the read
    old = int(K.count[0])
    env.frags_r[0], env.frags_r[1] = 3, 1
    env.g_tick[0] = E.GAME_FRAMES - 2
    f = 0
    g0 = int(env.stats["games"][15])
    while int(env.stats["games"][15]) == g0 and f < 10:
        T.step(env)
        f += 1
    rs = rows_now(0)
    check(int(env.stats["games"][15]) == g0 + 1 and int(K.count[0]) <= 1 and K.t0[0] == 0.0 and all(r_[EV.C["t"]] >= 0.0 for r_ in rs),
          "a new game: his list starts over ({} rows before, {} after; the clock from {})".format(old, int(K.count[0]), K.t0[0]))
    T.alive(env)
    hold_down()
    stand_on(0, mh)
    T.place(env, 1, spot(lambda p: np.linalg.norm(p - env.state[0, :3]) > 1500.0))
    times = {}
    for _ in range(260):
        env.hp[0] = 100.0
        c = int(K.count[0])
        release(mh)
        T.step(env)
        for k in range(c, int(K.count[0])):
            times[k] = float(K.rows[0, k % EV.ROWS, EV.C["t"]])
    R = K.read([0])
    rr = R["rows"][0]
    cnt = int(K.count[0])
    tk = rr[:, EV.C["t"]]
    ok = cnt >= 260 and not np.isnan(tk).any() and tk[0] == np.float32(times[cnt - EV.ROWS]) and tk[-1] == np.float32(times[cnt - 1])
    ok = ok and (np.diff(rr[:, EV.C["t_known"]]) >= 0).all() and sum(1 for x in rr if x[0] == EV.TOOK) >= 255
    check(ok, "{} rows written: the read holds the last 256, oldest first (its first is row {} at {:.3f} s, the dropped oldest at {:.3f} s), "
              "in order of t_known".format(cnt, cnt - EV.ROWS, float(tk[0]), times.get(0, float("nan"))))
    now = float(K.t0[0] + K.fr[0] * DT)
    j = 100
    x = rr[j]
    want = T.rel(env, 0, x[EV.C["x"]:EV.C["z"] + 1])
    check(abs(R["ago"][0, j] - (now - x[EV.C["t"]])) < 1e-4 and np.abs(R["rel"][0, j] - want).max() < 1e-2 and R["mask"][0].all(),
          "the read: seconds ago {:.3f} (the clock {:.3f} less its time {:.3f}); the place from him {} (turned to his facing: {})".format(
              float(R["ago"][0, j]), now, float(x[EV.C["t"]]), np.round(R["rel"][0, j], 2).tolist(), np.round(want, 2).tolist()))
    check(K.gap == int(round(E.S.MEET_GAP / DT)) and E.S.MEET_GAP == EV.MEET_GAP,
          "MEET_GAP {} s from the settings file: {} frames (the close above came that long after the last perception)".format(E.S.MEET_GAP, K.gap))
    # --------------------------------------------------------------- 2,000 heard pickups: the one error (W-108)
    T.alive(env)
    hold_down()
    env.hp[:] = 100.0
    q1 = stand_on(1, ya)
    q0 = spot(lambda p: near_heard(p, q1))
    T.place(env, 0, q0)
    face_away(0, 1)
    wait_quiet(140)
    errs, same, tries = [], 0, 0
    while len(errs) < 2000 and tries < 3000:
        tries += 1
        env.hp[:] = 100.0
        env.armor[1] = 0.0
        c0 = int(K.count[0])
        release(ya)
        T.step(env)
        rows = [x for x in new_rows(0, c0) if x[EV.C["kind"]] == EV.ENEMY_TOOK and x[EV.C["seen"]] == 0.0]
        if len(rows) != 1:
            continue
        errs.append(float(K.ticked(0)) - float(rows[0][EV.C["t"]]))
        same += int(float(rows[0][EV.C["t"]]) == float(IR.taken_at[0, ya]))
    e_ = np.asarray(errs)
    sd_want = float(E.SM_ITEM_SD)
    check(len(e_) == 2000 and same == len(e_) and abs(e_.mean()) < 4 * sd_want / math.sqrt(len(e_)) and abs(e_.std() / sd_want - 1.0) < 0.05,
          "{} scripted heard pickups ({} frames): the event's time equals the item row's believed taken time to the bit in {}; the error "
          "(true less believed) mean {:+.4f} s (within {:.4f}), standard deviation {:.4f} s (SM_ITEM_SD {} s, within 5%)".format(
              len(e_), tries, same, float(e_.mean()) if len(e_) else float("nan"), 4 * sd_want / math.sqrt(max(1, len(e_))),
              float(e_.std()) if len(e_) else float("nan"), sd_want))

    mem = K.rows.nbytes / env.n
    print("memory: the rows {} bytes a seat ({} rows x {} columns x 4 bytes), the keeper's other state {} bytes a seat".format(
        int(mem), EV.ROWS, EV.NC, int(sum(getattr(K, k).nbytes for k in ("count", "t0", "fr", "m_row", "m_first", "m_last", "m_seen", "m_w",
                                                                           "m_dmg", "m_place", "mark", "mark_place", "had", "dmg_prev")) / env.n)))
    C.finish()


# ================================================================================================== the rate check
MAPS_RATE = ("aerowalk", "bloodrun")


def _measure():
    """docs/runs/3.1/measure/events_count.py as a module (its Count, meetings, item_class)"""
    import importlib.util
    p = os.path.join(ROOT, "docs", "runs", "3.1", "measure", "events_count.py")
    spec = importlib.util.spec_from_file_location("events_count", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rate_child(job_in, out_path):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.dont_write_bytecode = True
    import numpy as np
    from checks.run import lower_priority
    lower_priority()
    M = _measure()
    import checks.d30_readouts as R

    class Both(M.Count):
        """events_count's Count (unchanged: its wrappers and its after()), and beside it: the same perception with the listener alive
        (W-086's finding: a dead listener), and the list's own rows of the frame (read from the keeper after the step)"""

        def __init__(self, E, env, side):
            super().__init__(E, env, side)
            import events as EV
            self.EV = EV
            self.K = EV.keeper(env)
            self.seen_count = self.K.count.copy()
            self.kept = [[] for _ in range(env.n)]
            self.mask_alive = []
            self.enemy_alive = [dict() for _ in range(env.n)]
            self.drop_alive = [dict() for _ in range(env.n)]
            self.enemy_died = [0] * env.n

        def _note_take(self, i, it):
            k0 = len(self.b["enemy"])
            out = super()._note_take(i, it)
            self.b.setdefault("enemy_alive", []).extend([bool(self.env.hp[e[0]] > 0) for e in self.b["enemy"][k0:]])
            return out

        def _hear(self, cat, src, kind=None):
            k0 = len(self.b["h0"])
            out = super()._hear(cat, src, kind)
            self.b.setdefault("h0_alive", []).extend([[int(j) for j in e[2] if self.env.hp[j] > 0] for e in self.b["h0"][k0:]])
            return out

        def after(self, env, events):
            b = self.b
            alive = np.asarray(env.hp[:self.n]) > 0
            for (j, cls, seen, heard, _), al in zip(b["enemy"], b.get("enemy_alive", [])):   # the enemy's map-item pickups, the listener alive
                if self.active[j] and al and (seen or heard) and cls in M.LISTED:
                    self.enemy_alive[j][cls] = self.enemy_alive[j].get(cls, 0) + 1
            took_wp = {}
            for i, cls, new_ in b["took"]:
                if cls == "weapon":
                    took_wp[i] = took_wp.get(i, 0) + 1
            for (s_, k_, lis), lis_al in zip(b["h0"], b.get("h0_alive", [])):     # the dropped weapons (as Count finds them)
                if k_ != 3:
                    continue
                if took_wp.get(s_, 0) > 0:
                    took_wp[s_] -= 1
                    continue
                for j in env._mates(s_):
                    if self.active[j] and env.hp[j] > 0 and (bool(env._sees(j, s_)) or j in lis_al):
                        self.drop_alive[j]["weapon"] = self.drop_alive[j].get("weapon", 0) + 1
            for e in events:                                 # (the game's own deaths: one the other seat did not deal, for the other seat)
                v, k = int(e["victim"]), int(e["killer"])
                if k < 0 or k == v:
                    for j in env._mates(v):
                        if self.active[j]:
                            self.enemy_died[j] += 1
            super().after(env, events)
            self.mask_alive.append((self.mask[-1] * alive).astype(np.uint8))
            K, EV = self.K, self.EV
            for j in range(self.n):
                for k in range(int(self.seen_count[j]), int(K.count[j])):
                    if self.active[j]:
                        r = K.rows[j, k % EV.ROWS]
                        self.kept[j].append([int(r[0]), float(r[EV.C["t"]]), float(r[EV.C["seen"]]), float(r[EV.C["item"]]), float(r[EV.C["weapon"]])])
            self.seen_count = K.count.copy()

        def result(self):
            out = super().result()
            Ma = np.asarray(self.mask_alive)
            for j, s in enumerate(out["seats"]):
                col = Ma[:, j]
                p = ((col & 1) > 0) | ((col & (2 | 8 | 16)) > 0)
                s["meetings_alive_G3"] = M.meetings(p, (col & 1) > 0, 3.0, out["dt"])
                s["kept"] = self.kept[j]
                s["enemy_alive"] = self.enemy_alive[j]
                s["drop_alive"] = self.drop_alive[j]
                s["enemy_died"] = self.enemy_died[j]
            # the list's order and its rows at the end (every seat): in order of t_known (W-108: t, a heard pickup's believed time, may
            # go back a little; counted)
            R = self.K.read()
            tk = R["rows"][:, :, self.EV.C["t_known"]]
            t = R["rows"][:, :, self.EV.C["t"]]
            out["order_ok"] = bool(all((np.diff(tk[j][~np.isnan(tk[j])]) >= 0).all() for j in range(self.n)))
            out["order_back"] = [int((np.diff(tk[j][~np.isnan(tk[j])]) < 0).sum()) for j in range(self.n)]
            out["t_back"] = [int((np.diff(t[j][~np.isnan(t[j])]) < 0).sum()) for j in range(self.n)]
            return out
    R.Watch = Both
    from checks import arena
    with open(job_in) as fh:
        job = json.load(fh)
    t0 = time.time()
    res = arena.play(job)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as fh:
        json.dump(res, fh, default=arena._plain)


def rates(work, procs=4, seed=500):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    from tests.d30 import common as C
    main = C.setup()
    import numpy as np
    M = _measure()
    if M.running_trainer():
        print("a trainer is running: nothing started")
        sys.exit(2)
    from checks.run import build_jobs
    import settings
    save = os.path.join(main, SAVE_REL)
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=",".join(MAPS_RATE), games=2, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    os.makedirs(work, exist_ok=True)
    jobs, _ = build_jobs(ns, work)
    settings.use(gs, player=jobs[0]["player"])
    import duel_env_ffa as E
    for j in jobs:                                           # (B-11: as events_count.py plays them, as training does)
        for side in ("he", "opp"):
            j["seat_settings"][side] = dict(j["seat_settings"][side], contact=float(E.CONTACT_FREE), wown=1.0 if bool(E.WEAPON_OWN) else 0.0)
    pend, live = list(jobs), []
    t0 = time.time()
    while pend or live:
        while pend and len(live) < procs:
            j = pend.pop(0)
            jf = j["_out"][:-5] + "_in.json"
            with open(jf, "w") as fh:
                json.dump({k: v for k, v in j.items() if k != "_out"}, fh)
            env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                        CUDA_VISIBLE_DEVICES="-1")
            lf = open(j["_out"] + ".log", "w")
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--rate-child", jf, j["_out"]], cwd=ROOT,
                                 creationflags=NO_WINDOW | BELOW_NORMAL, stdout=lf, stderr=subprocess.STDOUT, env=env_)
            live.append((j, p, lf))
        time.sleep(2.0)
        for it in list(live):
            if it[1].poll() is not None:
                live.remove(it)
                it[2].close()
                print("game {} swap {}: exit {} ({:.0f} s)".format(it[0]["map"], it[0]["swap"], it[1].returncode, time.time() - t0), flush=True)
    import events as EV
    tot = {}

    def add(k, which, v):
        tot.setdefault(k, [0, 0, 0])[which] += v
    minutes = 0.0
    order_ok, order_back, t_back = True, 0, 0
    for j in jobs:
        r = json.load(open(j["_out"]))["d30"] if os.path.exists(j["_out"]) else None
        if r is None:
            C.check(False, "game {} {}: no result".format(j["map"], j["swap"]))
            continue
        order_ok &= bool(r.get("order_ok", False))
        order_back += sum(r.get("order_back", []))
        t_back += sum(r.get("t_back", []))
        for s in r["seats"]:
            minutes += r["frames"] * r["dt"] / 60.0
            kept = s["kept"]
            for kind in range(len(EV.KINDS)):
                add(EV.KINDS[kind], 0, sum(1 for x in kept if x[0] == kind))
            ev = s["events"]
            add("meeting", 1, len(s["meetings"]["G3"]))
            add("meeting", 2, len(s["meetings_alive_G3"]))
            add("frag", 1, sum(1 for x in ev if x[1] == "frag"))
            add("frag", 2, sum(1 for x in ev if x[1] == "frag"))
            add("death", 1, sum(1 for x in ev if x[1] == "death"))
            add("death", 2, sum(1 for x in ev if x[1] == "death"))
            add("enemy took", 1, sum(1 for x in ev if x[1] in ("enemy_seen", "enemy_heard") and x[2] in M.LISTED))
            add("enemy took", 2, sum(s["enemy_alive"].values()) + sum(s["drop_alive"].values()))
            own = sum(1 for x in ev if x[1] == "took" and x[2] in ("mega", "red", "yellow", "green", "h50"))
            add("took", 1, own)
            add("took", 2, own)
            nw = sum(1 for x in ev if x[1] == "took" and x[2] == "weapon" and x[3] == "new")
            add("took weapon", 1, nw)
            add("took weapon", 2, nw)
            add(EV.KINDS[EV.ENEMY_DIED], 1, s["enemy_died"])        # (events_count has no hook for it: the game's own deaths, info["events"])
            add(EV.KINDS[EV.ENEMY_DIED], 2, s["enemy_died"])
    print("\nThe rate check: {} games ({}), {:.1f} seat-minutes of regulation; a seat a minute: the list / events_count's hooks / events_count's "
          "hooks with the listener alive (W-086's dead listener taken out)".format(len(jobs), ", ".join(MAPS_RATE), minutes))
    print("| kind | the list | events_count | events_count, listener alive | list / alive |")
    print("|---|---|---|---|---|")
    for k in EV.KINDS:
        a, b, c = tot.get(k, [0, 0, 0])
        print("| {} | {} ({:.2f}) | {} ({:.2f}) | {} ({:.2f}) | {:.3f} |".format(k, a, a / minutes, b, b / minutes, c, c / minutes, a / c if c else float("nan")))
    for k in EV.KINDS:
        a, b, c = tot.get(k, [0, 0, 0])
        if k == EV.KINDS[EV.ENEMY_DIED]:
            C.check(a == c, "{}: the list {} against the game's own deaths the other did not deal (its info['events']) {}".format(k, a, c))
            continue
        C.check(c > 0 and abs(a / c - 1.0) <= 0.15, "{}: the list {} against events_count's hooks (listener alive) {}: {:+.1f}%".format(
            k, a, c, 100.0 * (a / c - 1.0) if c else float("nan")))
    C.check(order_ok, "every seat's list in order of t_known at the games' end (steps back of t_known: {}; of t, a heard pickup's "
                      "believed time: {})".format(order_back, t_back))
    C.finish()


# ================================================================================================== the list and the item rows agree (W-108)
def agree_child(job_in, out_path):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.dont_write_bytecode = True
    import numpy as np
    from checks.run import lower_priority
    lower_priority()
    import checks.d30_readouts as R

    class Agree:
        """every frame: the item rows' changes by a pickup (who saw it, who only heard it, at what time) against the list's rows of
        the same frame, both ways; the dead gate in the perception and in an item heard coming back"""

        def __init__(self, E, env, side):
            import events as EV
            self.EV, self.env = EV, env
            self.active = np.ones(env.n, bool)
            self.K = EV.keeper(env)
            ir = self.ir = env.item_rows
            self.seen_count = self.K.count.copy()
            self.log, self.drops = [], []
            self.c = {}
            orig_taken, orig_perc, orig_back, orig_drop = ir._on_taken, ir._perceive, ir.came_back, ir.drop_pickup

            def on_taken(i, it, per):
                orig_taken(i, it, per)
                for j, seen, heard, t in per:
                    if seen or heard:
                        self.log.append((int(j), int(it), bool(seen), float(ir.taken_at[j, it]), float(ir.now[j])))

            def perceive(i):
                per = orig_perc(i)
                for j, seen, heard, t in per:
                    self.add("perceptions", 1)
                    if env.hp[j] <= 0:
                        self.add("dead mates at a pickup", 1)
                        if seen or heard:
                            self.add("MISMATCH: a dead mate perceived a pickup", 1)
                return per

            def came_back(k, who, near):
                n0 = len(ir._heard_back)
                orig_back(k, who, near)
                who_ = np.asarray(who, np.int64).reshape(-1)
                near_ = np.asarray(near, bool).reshape(-1)
                dead_near = int((near_ & (np.asarray(env.hp)[who_] <= 0)).sum())
                self.add("heard coming back, listeners alive", int((near_ & (np.asarray(env.hp)[who_] > 0)).sum()))
                self.add("heard coming back, dead listeners in earshot (gated out)", dead_near)
                for _, lis in ir._heard_back[n0:]:
                    if (np.asarray(env.hp)[lis] <= 0).any():
                        self.add("MISMATCH: a dead listener believes an item back", int((np.asarray(env.hp)[lis] <= 0).sum()))

            def drop_pickup(i, pos):
                per = orig_drop(i, pos)
                for j, seen, heard, t in per:
                    if seen or heard:
                        self.drops.append((int(j), bool(seen), float(t)))
                return per
            ir._on_taken, ir._perceive, ir.came_back, ir.drop_pickup = on_taken, perceive, came_back, drop_pickup

        def add(self, k, v):
            self.c[k] = self.c.get(k, 0) + int(v)

        def frame(self, *a, **k):
            pass

        def after(self, env, events):
            EV, K = self.EV, self.K
            rows = {}
            for j in range(env.n):
                for k in range(int(self.seen_count[j]), int(K.count[j])):
                    r = K.rows[j, k % EV.ROWS]
                    if r[EV.C["kind"]] == EV.ENEMY_TOOK:
                        rows.setdefault(j, []).append((float(r[EV.C["t"]]), float(r[EV.C["seen"]])))
            self.seen_count = K.count.copy()
            used = set()
            for j, it, seen, t_item, now in self.log:                # the item rows' side: every change by a pickup he perceived
                writes = EV.item_of(env.item_def[it]) is not None
                kind = "seen" if seen else "heard"
                if not writes:
                    self.add("item rows: {} by a pickup of an item that writes no event by rule ({})".format(kind, env.item_def[it][0] + str(int(env.item_def[it][1]))), 1)
                    if not seen and t_item == now:
                        self.add("MISMATCH: an item heard taken with no error", 1)
                    continue
                want = np.float32(now) if seen else t_item
                hit = [k for k, (t, s_) in enumerate(rows.get(j, [])) if (j, k) not in used and s_ == float(seen) and t == want]
                if seen and t_item != now:
                    self.add("MISMATCH: a seen pickup not at the exact time in the item row", 1)
                if hit:
                    used.add((j, hit[0]))
                    self.add("item rows {} -> an event row with the same time".format(kind), 1)
                else:
                    self.add("MISMATCH: item rows {} -> no event row with its time".format(kind), 1)
            for j, seen, t in self.drops:                           # dropped weapons: no item row holds a time
                want = np.float32(t) if seen else t
                hit = [k for k, (t_, s_) in enumerate(rows.get(j, [])) if (j, k) not in used and s_ == float(seen) and t_ == want]
                if hit:
                    used.add((j, hit[0]))
                    self.add("events: {} row of a dropped weapon (no item row has a time; the same perception forgets it)".format(
                        "seen" if seen else "heard"), 1)
                else:
                    self.add("MISMATCH: a dropped weapon's pickup perceived -> no event row with its time", 1)
            for j, lst in rows.items():                             # the list's side: every enemy pickup row is one of the above
                for k, (t, s_) in enumerate(lst):
                    if (j, k) not in used:
                        self.add("MISMATCH: event row ({}) -> no item row change with its time".format("seen" if s_ else "heard"), 1)
                    else:
                        self.add("event rows {} matched".format("seen" if s_ else "heard"), 1)
            self.log, self.drops = [], []

        def result(self):
            return dict(counts=self.c)
    R.Watch = Agree
    from checks import arena
    with open(job_in) as fh:
        job = json.load(fh)
    t0 = time.time()
    res = arena.play(job)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as fh:
        json.dump(res, fh, default=arena._plain)


def agree(work, procs=4, seed=500):
    """4 games of 3.0d's end against itself (aerowalk, bloodrun): the list and the item rows hold one perception of every pickup"""
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    from tests.d30 import common as C
    main = C.setup()
    M = _measure()
    if M.running_trainer():
        print("a trainer is running: nothing started")
        sys.exit(2)
    from checks.run import build_jobs
    import settings
    save = os.path.join(main, SAVE_REL)
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=",".join(MAPS_RATE), games=2, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    os.makedirs(work, exist_ok=True)
    jobs, _ = build_jobs(ns, work)
    settings.use(gs, player=jobs[0]["player"])
    import duel_env_ffa as E
    for j in jobs:
        for side in ("he", "opp"):
            j["seat_settings"][side] = dict(j["seat_settings"][side], contact=float(E.CONTACT_FREE), wown=1.0 if bool(E.WEAPON_OWN) else 0.0)
    pend, live = list(jobs), []
    t0 = time.time()
    while pend or live:
        while pend and len(live) < procs:
            j = pend.pop(0)
            jf = j["_out"][:-5] + "_in.json"
            with open(jf, "w") as fh:
                json.dump({k: v for k, v in j.items() if k != "_out"}, fh)
            env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                        CUDA_VISIBLE_DEVICES="-1")
            lf = open(j["_out"] + ".log", "w")
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--agree-child", jf, j["_out"]], cwd=ROOT,
                                 creationflags=NO_WINDOW | BELOW_NORMAL, stdout=lf, stderr=subprocess.STDOUT, env=env_)
            live.append((j, p, lf))
        time.sleep(2.0)
        for it in list(live):
            if it[1].poll() is not None:
                live.remove(it)
                it[2].close()
                print("game {} swap {}: exit {} ({:.0f} s)".format(it[0]["map"], it[0]["swap"], it[1].returncode, time.time() - t0), flush=True)
    tot = {}
    for j in jobs:
        if not os.path.exists(j["_out"]):
            C.check(False, "game {} {}: no result".format(j["map"], j["swap"]))
            continue
        for k, v in json.load(open(j["_out"]))["d30"]["counts"].items():
            tot[k] = tot.get(k, 0) + v
    print("\nThe list and the item rows, {} games ({}):".format(len(jobs), ", ".join(MAPS_RATE)))
    for k, v in sorted(tot.items()):
        print("  {:7d}  {}".format(v, k))
    bad = {k: v for k, v in tot.items() if k.startswith("MISMATCH") and v}
    C.check(not bad and tot.get("item rows heard -> an event row with the same time", 0) > 0,
            "every pickup perceived: one perception and one time in the list and the item rows, both ways (mismatches: {})".format(bad or 0))
    C.finish()


# ================================================================================================== off = identical
def ident_child(tree, job_in, out_path, frames):
    """one game in <tree> (its game, its checks, its settings file): every frame's inputs by group, pay, done flags, info and every
    attribute of the game but the list's own, hashed (tests/replay/common.py's digest, from this tree's copy)"""
    sys.path.insert(0, os.path.join(tree, "game"))
    sys.path.insert(0, tree)
    sys.dont_write_bytecode = True
    import importlib.util
    spec = importlib.util.spec_from_file_location("_digest", os.path.join(ROOT, "tests", "replay", "common.py"))
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    from checks.run import lower_priority
    lower_priority()
    import checks.d30_readouts as R
    out = dict(tree=tree, frames=[], slow=[])
    LEAVE = ("events_kept", "item_rows", "_pvs_key")          # (the list itself; the item rows (3.1, W-102, W-108); a cache key holding id() of an array)
    BY_ID = {                                                 # (game/enemy_way.py's caches, keyed by id() of the route field: the id differs
        "_en_ways_tables": lambda d: list(d.values()),         #  between any two processes, the same tree against itself too)
        "_en_row_cache": lambda d: [(k[1], v) for k, v in d.items()],
        "_en_way": lambda d: dict(slot=d["slot"], place=d["place"], seat=d["seat"], ext=list(d["ext"].values())),
    }

    class Stop(Exception):
        pass

    class Dig:
        def __init__(self, E, env, side):
            self.env = env
            self.slow = set()
            orig = env.step

            def step(a):
                o, r, d, info = orig(a)
                k = len(out["frames"])
                full = k % 500 == 0
                st = D.state_digest(env, slow=self.slow, full=full)
                for x in LEAVE:
                    st.pop(x, None)
                for x, f_ in BY_ID.items():                   # (caches keyed by id() of an object: hashed with the id taken out)
                    if x in st and st[x] != D.SKIPPED and getattr(env, x, None) is not None:
                        st[x] = D.digest(f_(getattr(env, x)))
                out["frames"].append(dict(act=D.digest(a), obs={g: D.digest(v) for g, v in o.items()}, pay=D.digest(r), done=D.digest(d),
                                          info=D.digest(info), state=st))
                if len(out["frames"]) >= frames:
                    raise Stop()
                return o, r, d, info
            env.step = step

        def frame(self, *a, **k):
            pass

        def after(self, env, events):
            pass

        def result(self):
            return {}
    R.Watch = Dig
    from checks import arena
    with open(job_in) as fh:
        job = json.load(fh)
    job["settings"] = os.path.join(tree, "settings", "game.toml")
    try:
        arena.play(job)
    except Stop:
        pass
    with open(out_path, "w") as fh:
        json.dump(out, fh)


def identical(other, work, frames=2400, seed=700, map_name="bloodrun"):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    from tests.d30 import common as C
    main = C.setup()
    M = _measure()
    if M.running_trainer():
        print("a trainer is running: nothing started")
        sys.exit(2)
    from checks.run import build_jobs
    import settings
    save = os.path.join(main, SAVE_REL)
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=map_name, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    os.makedirs(work, exist_ok=True)
    jobs, _ = build_jobs(ns, work)
    job = jobs[0]
    settings.use(gs, player=job["player"])
    import duel_env_ffa as E
    for side in ("he", "opp"):
        job["seat_settings"][side] = dict(job["seat_settings"][side], contact=float(E.CONTACT_FREE), wown=1.0 if bool(E.WEAPON_OWN) else 0.0)
    jf = os.path.join(work, "ident_in.json")
    with open(jf, "w") as fh:
        json.dump({k: v for k, v in job.items() if k != "_out"}, fh)
    trees = [os.path.abspath(other), ROOT]
    outs = [os.path.join(work, "ident_{}.json".format(k)) for k in range(2)]
    env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    t0 = time.time()
    ps = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--ident-child", tr, jf, o, str(frames)], cwd=tr,
                           creationflags=NO_WINDOW | BELOW_NORMAL, stdout=open(o + ".log", "w"), stderr=subprocess.STDOUT, env=env_)
          for tr, o in zip(trees, outs)]
    for p in ps:
        p.wait()
    print("both games played ({:.0f} s): exits {}".format(time.time() - t0, [p.returncode for p in ps]))
    A, B = (json.load(open(o)) for o in outs)
    n = min(len(A["frames"]), len(B["frames"]))
    diffs, counts = [], dict(frames=n, groups=0, attributes=0, pays=0)
    attrs_skipped = set()
    for t in range(n):
        a, b = A["frames"][t], B["frames"][t]
        for key in ("act", "pay", "done", "info"):
            if a[key] != b[key]:
                diffs.append((t, key))
        counts["pays"] += 1
        for g in set(a["obs"]) | set(b["obs"]):
            counts["groups"] += 1
            if a["obs"].get(g) != b["obs"].get(g):
                diffs.append((t, "inputs " + g))
        for k in set(a["state"]) | set(b["state"]):
            if a["state"].get(k) == D_SKIP or b["state"].get(k) == D_SKIP:
                attrs_skipped.add(k)
                continue
            counts["attributes"] += 1
            if a["state"].get(k) != b["state"].get(k):
                diffs.append((t, "attribute " + k))
    groups = sorted(A["frames"][0]["obs"]) if n else []
    C.check(n >= frames and len(A["frames"]) == len(B["frames"]),
            "frames compared: {} ({} in {}, {} in this tree)".format(n, len(A["frames"]), trees[0], len(B["frames"])))
    C.check(not diffs, "off = identical: {} frames, {} input-group hashes ({} groups: {}), {} pays / done / info / actions, {} attribute "
            "hashes compared; differences: {}{}".format(n, counts["groups"], len(groups), ", ".join(groups), counts["pays"], counts["attributes"],
                                                        len(diffs), (" first " + str(diffs[:8])) if diffs else ""))
    print("attributes hashed on every 500th frame only (slower than 5 ms): {}".format(", ".join(sorted(attrs_skipped))))
    C.finish()


D_SKIP = "<skipped>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", action="store_true")
    ap.add_argument("--identical", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--rate-child", nargs=2)
    ap.add_argument("--ident-child", nargs=4)
    ap.add_argument("--agree", action="store_true")
    ap.add_argument("--agree-child", nargs=2)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.rate_child:
        return rate_child(*a.rate_child)
    if a.ident_child:
        return ident_child(a.ident_child[0], a.ident_child[1], a.ident_child[2], int(a.ident_child[3]))
    if a.agree_child:
        return agree_child(*a.agree_child)
    import tempfile
    work = a.work or tempfile.mkdtemp(prefix="test_events_")
    if a.rates:
        return rates(work, a.procs)
    if a.identical:
        return identical(a.identical, work)
    if a.agree:
        return agree(work, a.procs)
    return scripted()


if __name__ == "__main__":
    main()
