"""W-086: how many events of each kind of docs/design/TABLES.md section 6 one seat perceives a game-minute in 3.0d's games against
itself, and how many seconds of a game the most recent 64 events span.

    python docs/runs/3.1/measure/events_count.py [--work <folder>] [--procs 6] [--games 2] [--seed 300]

The games: checks/arena.py play(job), driven from outside and unchanged: the jobs are checks/run.py build_jobs' (each side's seats under
its save's whole [player] block, the save's own delays), 3.0d's end on both sides, whole games of the settings' length, the ten training
maps (settings/train30.toml `map`). B-11: build_jobs reads the free contact and weapon-own from the save's env_vars, which the saves do not
hold; here each side's "contact" and "wown" are replaced in the job by the game's own values under the settings file (CONTACT_FREE from
settings/game.toml, WEAPON_OWN the game's constant, game/game_base1_aim.py 101), as training plays them. checks/run.py is not changed.

What is counted is read through checks/arena.py's one hook for a readout, the driver's `watch` (checks/d30_readouts.py Watch, replaced
in the child process by Count below, which keeps nothing of 3.0d's readouts). Count wraps, on the game's own object and for this process
only, the calls by which the game tells a player something (note_take, _hear, hear, note_shots, note_respawn): each wrapper calls the
game's own method with the same arguments and reads who was told what, from the method's own rule (the same helpers, the same state)
or from the marks the method itself writes (a sentinel put in the mark's cell and taken out again: nothing the game reads is left
changed). Only the regulation's frames are counted (the arena calls the watch's after() only there).

Child mode (one game process): python events_count.py --child <job_in.json> <out.json>"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
HERE = os.path.dirname(os.path.abspath(__file__))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
SAVE = os.path.join(ROOT, "data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")

CLASSES = ("mega", "red", "yellow", "green", "weapon", "h50", "h25", "bubble", "shard", "ammo")
LISTED = ("mega", "red", "yellow", "green", "weapon", "h50")         # the pickups the list writes (TABLES.md 6)
RESP_CATS = ("mega", "red", "weapon", "other")                       # note_respawn's four categories (game_senses_hearing.py 222)
GS = (2.0, 3.0, 5.0)
ROWS = 64


def item_class(spec):
    """an item's class from its definition (game/game_base3_instr.py 298-311: kind, amount, respawn, cap, label)"""
    kind, val, _, _, lab = spec
    if lab == "MH":
        return "mega"
    if lab == "RA":
        return "red"
    if lab == "YA":
        return "yellow"
    if lab == "GA":
        return "green"
    if kind == "wp":
        return "weapon"
    if kind == "hp":
        return {50: "h50", 25: "h25", 5: "bubble"}[int(val)]
    if kind == "ar" and int(val) == 5:
        return "shard"
    if kind == "am":
        return "ammo"
    raise ValueError("an item of no class: {!r}".format(spec))


# ------------------------------------------------------------------------------------------------------------ the child: one game
class Count:
    """the arena's watch: Count(E, env, side); frame() before each step, after(env, events) after each regulation step, result()"""

    def __init__(self, E, env, side):
        self.E, self.env, self.side = E, env, np.asarray(side)
        n = env.n
        self.n = n
        self.active = np.ones(n, bool)
        self.t = 0                                           # regulation frames counted
        self.mask = []                                       # per regulation frame: [n] bits (1 seen, 2 hear() event, 4 hum only,
        #                                                      8 an event sound of _hear, 16 a shot noted by note_shots, 32 a shot noted, not seen)
        self.ev = [[] for _ in range(n)]                     # per seat: (frame, kind, class) of the kinds that are not meetings
        self.cnt = [dict() for _ in range(n)]                # per seat: counters
        self.checks = dict(hear_event_not_marked=0, respawn_not_marked=0, drop_unmatched=0, h0_calls=0, note_take_calls=0,
                           respawn_calls=0, shots_calls=0)
        self._fresh()
        self.orig = {k: getattr(env, k) for k in ("note_take", "_hear", "hear", "note_shots", "note_respawn")}
        env.note_take = self._note_take
        env._hear = self._hear
        env.hear = self._hearf
        env.note_shots = self._note_shots
        env.note_respawn = self._note_respawn
        self.t0 = time.time()

    def _fresh(self):
        n = self.n
        self.b = dict(took=[], h0=[], bits=np.zeros(n, np.int64), resp=[], enemy=[], pad_wp=[])
        self.has_prev = np.asarray(self.env.has[:n], bool).copy()

    def _add(self, seat, key, v=1):
        c = self.cnt[seat]
        c[key] = c.get(key, 0) + v

    # --- the wrappers (each calls the game's own method with the same arguments)
    def _note_take(self, i, it):
        """game/game_senses_hunt.py 417-438: player i took item it. Who else perceives it, by its rule (426-428 and 435-437): he has i in
        view (noticed, _sees: game_senses_hearing.py 171-174) or is within the event reach of i (_evt_reach, 112-116) where the game sends
        i's sounds (_hear1, 152-154)"""
        env = self.env
        i, it = int(i), int(it)
        self.checks["note_take_calls"] += 1
        cls = item_class(env.item_def[it])
        new_ = ""
        if cls == "weapon":                                  # a weapon he did not hold at the frame's start, or one he held (its ammunition)
            w_ = int(env.item_def[it][1])
            self.b["pad_wp"].append((i, w_))
            new_ = "new" if not self.has_prev[i, w_] else "held"
            self._add(i, "took_weapon_" + new_)
        self.b["took"].append((i, cls, new_))
        if int(env.kind[env._match_of(i)]) != self.E.MOVE:
            for j in env._mates(i):
                seen = bool(env._sees(j, i))
                heard = bool(np.linalg.norm(env.state[j, :3] - env.state[i, :3]) < float(np.asarray(env._evt_reach(j)))) and bool(env._hear1(j, i))
                self.b["enemy"].append((j, cls, seen, heard, False))
        return self.orig["note_take"](i, it)

    def _hear(self, cat, src, kind=None):
        """game_senses_hearing.py 277-301: players src made a sound of category cat (0 pickup, 1 weapon fire, 2 jump, 3 teleport); the
        listeners it reaches get snd_t[:, cat] = 0 (295). Read by a sentinel in snd_t[:, cat]"""
        env = self.env
        n = self.n
        old = env.snd_t[:n, cat].copy()
        env.snd_t[:n, cat] = -1.0
        try:
            out = self.orig["_hear"](cat, src, kind)
        finally:
            got = env.snd_t[:n, cat] == 0.0
            env.snd_t[:n, cat] = np.where(got, env.snd_t[:n, cat], old)
        self.b["bits"][got] |= 8
        for j in np.nonzero(got)[0]:
            self._add(int(j), "hear_cat{}".format(int(cat)))
        if int(cat) == 0:
            self.checks["h0_calls"] += 1
            srcs = np.atleast_1d(np.asarray(src))
            kinds = np.broadcast_to(np.asarray(kind if kind is not None else -1), srcs.shape)
            for s_, k_ in zip(srcs, kinds):
                self.b["h0"].append((int(s_), int(k_), [int(j) for j in env._mates(int(s_)) if got[j]]))
        return out

    def _hearf(self, noisy, foot=None):
        """game_senses_hearing.py 8-72 hear(): who hears the nearest enemy this frame (ear_t = 0, 63). The footsteps, jumps, landings and
        shots (an event: 17-27 without the hums) are told apart from the weapon's hum alone (15, 22) by the method's own predicate,
        recomputed here from the same helpers before the call (it draws nothing)"""
        env, E = self.env, self.E
        n = self.n
        state = env.state
        others = env._others_arr()
        noisy_a = np.asarray(noisy, bool)
        dist_all = np.linalg.norm(state[others, :3] - state[:, None, :3], axis=2)
        deaf = env._lgd_lvl(np.arange(n))[:, None]
        foot_only = (np.zeros(others.shape, bool) if foot is None else np.asarray(foot, bool)[others]) & noisy_a[others]
        ev_reach = np.where(deaf == 2, min(E.EAR_RANGE, E.LGD_FIRE_EVT), E.EAR_RANGE)
        st_reach = np.where(deaf == 2, min(E.EAR_RANGE, E.LGD_FIRE_STEP), np.where(deaf == 1, min(E.EAR_RANGE, E.LGD_STEP), E.EAR_RANGE))
        ev = (((noisy_a[others] & ~foot_only & (dist_all < ev_reach)) | (foot_only & (dist_all < st_reach)))
              & (env.hp[others] > 0) & (env.hp > 0)[:, None])
        ev &= env._hear_ok(np.broadcast_to(np.arange(n)[:, None], others.shape), others)
        ev_any = ev.any(1)
        old = env.ear_t[:n].copy()
        env.ear_t[:n] = -1.0
        try:
            out = self.orig["hear"](noisy, foot=foot)
        finally:
            got = env.ear_t[:n] == 0.0
            env.ear_t[:n] = np.where(got, env.ear_t[:n], old)
        self.checks["hear_event_not_marked"] += int((ev_any & ~got).sum())
        self.b["bits"][got & ev_any] |= 2
        self.b["bits"][got & ~ev_any] |= 4
        return out

    def _note_shots(self, src):
        """game_senses_hearing.py 228-275: the shots players src fired this frame, noted by the opponent who has the shooter noticed in
        view or is within earshot (241-247), or sees a rail or lightning line (264-275): shot_t = 0, shot_seen. Read by a sentinel in shot_t"""
        env = self.env
        n = self.n
        self.checks["shots_calls"] += 1
        old = env.shot_t[:n].copy()
        env.shot_t[:n] = -1.0
        try:
            out = self.orig["note_shots"](src)
        finally:
            got = env.shot_t[:n] == 0.0
            env.shot_t[:n] = np.where(got, env.shot_t[:n], old)
        seen = np.asarray(env.shot_seen[:n], bool)
        self.b["bits"][got] |= 16
        self.b["bits"][got & ~seen] |= 32
        return out

    def _note_respawn(self, k, who=None):
        """game_senses_hearing.py 219-226: item k came back; the players (who) within HEAR_EVT of it where the game sends the item's
        sound (_hear_ok with its place) hear it (224-225), in one of four categories (222). The rule recomputed before the call; resp_t
        checked after it"""
        env, E = self.env, self.E
        k = int(k)
        self.checks["respawn_calls"] += 1
        kind, val, resp, cap, lab = env.item_def[k]
        cat = 0 if lab == "MH" else 1 if lab == "RA" else 2 if kind == "wp" else 3
        idx = np.arange(env.n) if who is None else np.asarray(who)
        near = np.linalg.norm(env.state[idx, :3] - env.item_pos[k][None, :], axis=1) < E.HEAR_EVT
        near &= env._hear_ok(idx, pos=env.item_pos[k])
        out = self.orig["note_respawn"](k, who)
        lis = idx[near]
        self.checks["respawn_not_marked"] += int((env.resp_t[lis, cat] != 0.0).sum())
        for j in lis:
            if int(j) < self.n:
                self.b["resp"].append((int(j), RESP_CATS[cat], item_class(env.item_def[k])))
        return out

    # --- the arena's watch calls
    def frame(self, env, drv, out, kf):
        self._fresh()

    def after(self, env, events):
        n = self.n
        f = self.t
        b = self.b
        for j in range(n):                                   # seen: the enemy noticed in view after the step (_sees)
            if self.active[j]:
                m = env._mates(j)[0]
                if env._sees(j, m):
                    b["bits"][j] |= 1
        took_wp = {}
        for i, cls, new_ in b["took"]:
            if not self.active[i]:
                continue
            self.ev[i].append((f, "took", cls, new_))
            if cls == "weapon":
                took_wp[i] = took_wp.get(i, 0) + 1
        for j, cls, seen, heard, drop in b["enemy"]:
            if not self.active[j]:
                continue
            if seen or heard:
                self.ev[j].append((f, "enemy_seen" if seen else "enemy_heard", cls, ""))
            self._add(j, "enemy_{}_{}".format(cls, "seen_and_heard" if seen and heard else "seen_only" if seen else "heard_only" if heard else "neither"))
        for s_, k_, lis in b["h0"]:                          # a weapon sound (kind 3) with no weapon pad taken: a dropped weapon (game_weapons.py 34-60)
            if k_ != 3:
                continue
            if took_wp.get(s_, 0) > 0:
                took_wp[s_] -= 1
                continue
            if self.active[s_]:
                gained = np.asarray(env.has[s_], bool) & ~self.has_prev[s_]
                for i_, w_ in b["pad_wp"]:
                    if i_ == s_:
                        gained[w_] = False
                new_ = "new" if gained.any() else "held"
                self.ev[s_].append((f, "took", "weapon", new_))
                self._add(s_, "took_dropped_weapon")
                self._add(s_, "took_weapon_" + new_)
            for j in env._mates(s_):
                if not self.active[j]:
                    continue
                seen = bool(env._sees(j, s_))
                heard = j in lis
                if seen or heard:
                    self.ev[j].append((f, "enemy_seen" if seen else "enemy_heard", "weapon", ""))
                    self._add(j, "enemy_dropped_weapon")
                self._add(j, "enemy_weapon_drop_{}".format("seen_and_heard" if seen and heard else "seen_only" if seen else "heard_only" if heard else "neither"))
        for j, cat, cls in b["resp"]:
            if self.active[j]:
                self.ev[j].append((f, "resp_" + cat, cls, ""))
        for e in events:
            v, k = int(e["victim"]), int(e["killer"])
            if 0 <= v < n and self.active[v]:
                self.ev[v].append((f, "death", "", ""))
            if 0 <= k < n and k != v and self.active[k]:
                self.ev[k].append((f, "frag", "", ""))
        self.mask.append(np.where(self.active, b["bits"], 0).astype(np.uint8))
        self.t += 1
        self._fresh()
        if self.t % 2400 == 0:
            print("frame {} ({:.0f} s game) after {:.0f} s".format(self.t, self.t * self.E.DT, time.time() - self.t0), flush=True)

    def result(self):
        E = self.E
        dt = float(E.DT)
        M = np.asarray(self.mask) if self.mask else np.zeros((0, self.n), np.uint8)
        out = dict(frames=int(self.t), dt=dt, checks=self.checks, seats=[])
        for j in range(self.n):
            col = M[:, j] if len(M) else np.zeros(0, np.uint8)
            seen = (col & 1) > 0
            snd = (col & (2 | 8 | 16)) > 0                   # an enemy sound: hear()'s event, _hear's, a shot noted
            hum = (col & 4) > 0
            meet = {}
            for G in GS:
                for with_hum in (False, True):
                    p = seen | snd | (hum if with_hum else False)
                    meet["G{:g}{}".format(G, "_hum" if with_hum else "")] = meetings(p, seen, G, dt)
            raw = dict(frames_any_sound=int(snd.sum()), hear_event=int(((col & 2) > 0).sum()), hum_only_frames=int(hum.sum()),
                       hear_cat_events=int(((col & 8) > 0).sum()), shots_noted=int(((col & 16) > 0).sum()),
                       shots_noted_not_seen=int(((col & 32) > 0).sum()), seen_frames=int(seen.sum()))
            out["seats"].append(dict(side=int(self.side[j]), events=[[int(a), k, c, w] for a, k, c, w in self.ev[j]], meetings=meet, raw=raw,
                                     counts={k: int(v) for k, v in self.cnt[j].items()}))
        return out


def meetings(p, seen, G, dt):
    """a meeting: perception frames (p) merged while the gap between them is under G seconds; opens at its first frame, closes after G
    seconds of neither; [first frame, last frame, seen in it]"""
    gf = int(round(G / dt))
    idx = np.nonzero(p)[0]
    out = []
    if not len(idx):
        return out
    start = prev = int(idx[0])
    for f in idx[1:]:
        f = int(f)
        if f - prev - 1 >= gf:
            out.append([start, prev, bool(seen[start:prev + 1].any())])
            start = f
        prev = f
    out.append([start, prev, bool(seen[start:prev + 1].any())])
    return out


def child(job_in, out_path):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.dont_write_bytecode = True
    from checks.run import lower_priority
    lower_priority()
    import checks.d30_readouts as R
    R.Watch = Count                                          # (the arena imports Watch from this module inside play())
    from checks import arena
    with open(job_in) as fh:
        job = json.load(fh)
    t0 = time.time()
    res = arena.play(job)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as fh:
        json.dump(res, fh, default=arena._plain)


# ------------------------------------------------------------------------------------------------------------ the parent
def running_trainer():
    """a trainer (teacher/train/trainer30.py) running anywhere on the machine"""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'trainer30' } | ForEach-Object { $_.ProcessId }"],
                         capture_output=True, text=True, creationflags=NO_WINDOW).stdout.strip()
    return [x for x in out.split() if x.strip() and str(os.getpid()) != x.strip()]


def pct(a, q):
    return float(np.percentile(np.asarray(a, np.float64), q)) if len(a) else None


def analyse(results, log):
    """the per-seat counts, rates, meeting lengths and the spans of the last 64 events"""
    dt = None
    seats = []                                               # (map, game, seat record)
    for mp, gi, r in results:
        d = r["d30"]
        dt = d["dt"]
        if d["frames"] != int(round(600.0 / dt)):
            log("map {} game {}: {} regulation frames counted (600 s expected)".format(mp, gi, d["frames"]))
        for s in d["seats"]:
            seats.append((mp, gi, d["frames"], s))
    minutes_seat = [fr * dt / 60.0 for _, _, fr, _ in seats]
    # the kinds a seat and minute
    keys = []
    for c in CLASSES:
        keys += ["took_" + c, "enemy_seen_" + c, "enemy_heard_" + c]
    keys += ["resp_" + c for c in RESP_CATS] + ["resp_item_" + c for c in CLASSES] + ["frag", "death", "took_dropped_weapon", "enemy_dropped_weapon",
                                                                                           "took_weapon_new", "took_weapon_held"]
    for G in GS:
        for h in ("", "_hum"):
            keys += ["meet_G{:g}{}".format(G, h), "meet_heard_only_G{:g}{}".format(G, h)]
    keys += ["raw_" + k for k in ("frames_any_sound", "hear_event", "hum_only_frames", "hear_cat_events", "shots_noted", "shots_noted_not_seen",
                                  "seen_frames")]
    per = []
    lens = {}
    for (mp, gi, fr, s), mins in zip(seats, minutes_seat):
        c = {k: 0.0 for k in keys}
        for f, kind, cls, _ in s["events"]:
            if kind == "took":
                c["took_" + cls] += 1
            elif kind in ("enemy_seen", "enemy_heard"):
                c[kind + "_" + cls] += 1
            elif kind.startswith("resp_"):
                c[kind] += 1
                c["resp_item_" + cls] += 1
            else:
                c[kind] += 1
        c["took_dropped_weapon"] = s["counts"].get("took_dropped_weapon", 0)
        c["enemy_dropped_weapon"] = s["counts"].get("enemy_dropped_weapon", 0)
        c["took_weapon_new"] = s["counts"].get("took_weapon_new", 0)
        c["took_weapon_held"] = s["counts"].get("took_weapon_held", 0)
        for mk, ms in s["meetings"].items():
            c["meet_" + mk] = len(ms)
            c["meet_heard_only_" + mk] = sum(1 for m in ms if not m[2])
            lens.setdefault(mk, []).extend([(m[1] - m[0] + 1) * dt for m in ms])
        for k, v in s["raw"].items():
            c["raw_" + k] = v
        per.append(dict(map=mp, game=gi, minutes=mins, rate={k: c[k] / mins for k in keys}))
    maps = sorted({p["map"] for p in per})
    rates = {}
    for k in keys:
        allv = [p["rate"][k] for p in per]
        bymap = {mp: float(np.mean([p["rate"][k] for p in per if p["map"] == mp])) for mp in maps}
        lo = min(bymap, key=bymap.get)
        hi = max(bymap, key=bymap.get)
        rates[k] = dict(mean=float(np.mean(allv)), lowest_map=[lo, bymap[lo]], highest_map=[hi, bymap[hi]])
    mlen = {mk: dict(n=len(v), median=pct(v, 50), p10=pct(v, 10), p90=pct(v, 90)) for mk, v in lens.items()}

    # the list's stream and its spans
    def stream(s, G, h25, resp_all, new_only=False):
        ev = []
        for f, kind, cls, wn in s["events"]:
            ok_cls = cls in LISTED or (h25 and cls == "h25")
            if kind == "took" and new_only and cls == "weapon" and wn != "new":
                continue
            if kind == "took" or kind in ("enemy_seen", "enemy_heard"):
                if ok_cls:
                    ev.append(f)
            elif kind.startswith("resp_"):
                if resp_all or ok_cls:
                    ev.append(f)
            else:
                ev.append(f)
        ev += [m[0] for m in s["meetings"]["G{:g}".format(G)]]
        return np.sort(np.asarray(ev, np.int64))

    marks = list(range(3, 11))
    spans = {}
    totals = {}
    variants = [(r, h, G, False) for r in (True, False) for h in (False, True) for G in GS] + [(False, False, G, True) for G in GS]
    for resp_all, h25, G, new_only in variants:
                name = "G{:g}{}{}{}".format(G, "_with_h25" if h25 else "", "" if resp_all else "_respawns_listed_only",
                                            "_own_weapons_new_only" if new_only else "")
                sp, notfull, tot = [], 0, []
                for (mp, gi, fr, s), mins in zip(seats, minutes_seat):
                    ev = stream(s, G, h25, resp_all, new_only)
                    tot.append(len(ev) / mins)
                    for m in marks:
                        mf = int(round(m * 60.0 / dt))
                        k = int(np.searchsorted(ev, mf, side="right"))
                        if k >= ROWS:
                            sp.append((mf - ev[k - ROWS]) * dt)
                        else:
                            sp.append(m * 60.0)
                            notfull += 1
                spans[name] = dict(samples=len(sp), list_not_full=notfull, median_s=pct(sp, 50), p10_s=pct(sp, 10), min_s=float(min(sp)))
                bym = {mp: float(np.mean([t_ for (mp_, _, _, _), t_ in zip(seats, tot) if mp_ == mp])) for mp in maps}
                lo, hi = min(bym, key=bym.get), max(bym, key=bym.get)
                totals[name] = dict(mean_per_min=float(np.mean(tot)), min_seat=float(min(tot)), max_seat=float(max(tot)),
                                    lowest_map=[lo, bym[lo]], highest_map=[hi, bym[hi]])
    return dict(seats=len(seats), games=len(results), game_minutes_per_seat=float(np.mean(minutes_seat)),
                seat_minutes=float(sum(minutes_seat)), maps=maps, rates_per_min=rates, meeting_seconds=mlen, list_total_per_min=totals,
                spans_of_last_64=spans, minute_marks=marks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=2)
    ap.add_argument("--work", required=False)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--maps", default=None)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    if a.child:
        return child(*a.child)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.join(ROOT, "game"))
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from checks.run import lower_priority, build_jobs
    lower_priority()
    work = a.work                                            # (the jobs' files: outside the repository)
    os.makedirs(work, exist_ok=True)
    logf = open(os.path.join(HERE, "events_count.log"), "a", encoding="utf-8")

    def log(*x):
        line = time.strftime("%m-%d %H:%M:%S ") + " ".join(str(v) for v in x)
        logf.write(line + "\n")
        logf.flush()
        print(line, flush=True)

    import settings
    import tomllib
    with open(os.path.join(ROOT, "settings", "train30.toml"), "rb") as fh:
        train_maps = None
        doc = tomllib.load(fh)
        stack = [doc]
        while stack:                                         # (the name `map`, wherever its table puts it)
            d = stack.pop()
            for k, v in d.items():
                if k == "map" and isinstance(v, str):
                    train_maps = v
                elif isinstance(v, dict):
                    stack.append(v)
    maps = a.maps or train_maps
    gs_path = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=SAVE, opp=SAVE, maps=maps, games=a.games, batch=1, minutes=10.0, seed=a.seed, settings=gs_path, player="he")
    if not a.analyse_only:
        tr = running_trainer()
        if tr:
            log("a trainer is running (processes {}): nothing started".format(tr))
            return 1
        jobs, told = build_jobs(ns, work)
        # B-11: the free contact and weapon-own as training plays them (the settings file's CONTACT_FREE, the game's WEAPON_OWN)
        settings.use(gs_path, player=jobs[0]["player"])
        import duel_env_ffa as E
        if abs(float(E.GAME_LEN) - 600.0) > 1e-6:
            raise RuntimeError("the game's length is {} s; the jobs ask 10 minutes".format(E.GAME_LEN))
        for j in jobs:
            for side in ("he", "opp"):
                j["seat_settings"][side] = dict(j["seat_settings"][side], contact=float(E.CONTACT_FREE), wown=1.0 if bool(E.WEAPON_OWN) else 0.0)
        log("W-086 start: {} jobs ({} games a map, one game a process, at most {} at once, below normal, no window, CPU), save {}, maps {}, seed {}"
            .format(len(jobs), a.games, a.procs, SAVE, maps, a.seed))
        log("seat settings played (B-11: contact and wown from the game under the settings file, not the save's env_vars): {}".format(
            json.dumps(jobs[0]["seat_settings"])))
        log("block names not played per seat (as checks/run.py reports them): {}".format(json.dumps(told["block_not_played"])))
        pend, live = list(jobs), []
        t0 = time.time()
        while pend or live:
            while pend and len(live) < a.procs:
                j = pend.pop(0)
                jf = j["_out"][:-5] + "_in.json"
                with open(jf, "w") as fh:
                    json.dump({k: v for k, v in j.items() if k != "_out"}, fh)
                env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                            CUDA_VISIBLE_DEVICES="-1")
                lf = open(j["_out"] + ".log", "w")
                p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", jf, j["_out"]], cwd=ROOT,
                                     creationflags=NO_WINDOW | BELOW_NORMAL, stdout=lf, stderr=subprocess.STDOUT, env=env_)
                live.append((j, p, lf, time.time()))
            time.sleep(2.0)
            for item in list(live):
                j, p, lf, ts = item
                if p.poll() is not None:
                    live.remove(item)
                    lf.close()
                    log("job {} swap {} seed {}: exit {} after {:.0f} s".format(j["map"], j["swap"], j["seed"], p.returncode, time.time() - ts))
        log("all jobs done after {:.0f} s".format(time.time() - t0))
    results = []
    for fn in sorted(os.listdir(work)):
        if fn.startswith("job_") and fn.endswith(".json") and not fn.endswith("_in.json"):
            with open(os.path.join(work, fn)) as fh:
                r = json.load(fh)
            results.append((fn[4:-5].rsplit("_", 1)[0], fn, r))
    A = analyse(results, log)
    A["checks"] = {fn: r["d30"]["checks"] for _, fn, r in results}
    A["scores"] = {fn: r["score"] for _, fn, r in results}
    A["game_seconds_each_process"] = {fn: r.get("seconds") for _, fn, r in results}
    with open(os.path.join(HERE, "events_count.json"), "w") as fh:
        json.dump(A, fh, indent=1)
    log("written events_count.json: {} games, {} seats, {:.1f} seat-minutes".format(A["games"], A["seats"], A["seat_minutes"]))
    logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
