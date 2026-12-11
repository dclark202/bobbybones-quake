"""(3.1, W-102) The item rows (game/item_rows.py, docs/design/TABLES.md 1 and 3): each column holds what its name says, and the belief
kept for every item agrees with the game's old belief where the old one exists. Feeds the decision: may the item rows be declared
as the new network's item table (the input declaration, a later job), column by column (rule 8)?

    python -m tests.tables.test_item_rows [--maps a,b,c] [--jobs 3]            the counts on the ten maps; the scripted tests
    python -m tests.tables.test_item_rows --agree [--work <folder>] [--jobs 4]  the old belief against the new on 4 games
    python -m tests.tables.test_item_rows --cost [--map bloodrun]              a frame's cost for one worker's 168 games

Counts (all ten maps, one game process each): the rows a map by kind, against TABLES.md section 3's count of the map file's items
less the bubbles and shards folded into their groups; the items the game does not place are counted from the map's entities.

Scripted, on three maps (each in a process of its own, below-normal priority, no window; one two-seat match, both seats still, a
round that does not end): the rows' kinds, standing points and places stay fixed; fwd/left/up/dist are the place turned to his
facing; the route's seconds and first step equal the ways' table (game/ways_between.py) at his standing point and the row's, and on
the route goals the route field's own goal rows (its own search; its marks on the step: the pad's plate or teleporter's entrance,
not plain walking, the pros' jump); he takes an item: believed taken, since_taken counts up from 0, until_back counts down to 0 at
its respawn (out of earshot: by his clock alone), since_took counts from 0; the enemy takes one out of earshot and out of sight: his
belief unchanged; within earshot (facing away): believed taken, its time off by the heard pickup's error, the knowledge 0 s old, and
(W-108) the same believed time to the bit in his event row (an item of no event kind: no row; the error in the item row alone); seen
taken: the exact time in the item row and the event row; 2,000 heard pickups: the two times equal to the bit, the error's mean near 0
and its standard deviation SM_ITEM_SD within 5%; he
looks at an empty pad he believed up: taken half its respawn ago, seen gone; at a full pad he believed gone: up, seen up; the
belief's age grows by a frame a frame while he looks away and is under 0.1 s while he sees it; an item heard coming back is believed
up at that frame (before his own clock); "worth" against the game's own pickup (the gain in health, armor at the cap, ammunition, a
weapon owned and lacked); a group: one member taken, members_up one fewer; a dropped weapon: known with its time from a death he saw,
taken: gone; one from a death he did not perceive: unknown until seen, then known with its time unknown.

Agreement (--agree): 4 whole games of 3.0d's end against itself (checks/arena.py, as docs/runs/3.1/measure/events_count.py runs
them), every frame of the regulation and every seat: the new belief's since_taken against the old bel_t (route items) and sm_bel
(small items); the share of seat-frames equal (within 0.01 s, the old's float32 clock) and every difference put into a class by the
events that started it."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

SCRIPTED = ("aerowalk", "campgrounds", "toxicity")
AGREE_MAPS = ("aerowalk", "bloodrun", "campgrounds", "toxicity")
SAVE = os.path.join("runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")      # (in the data folder: data/runs/...)
# TABLES.md section 3: the map file's items (all), and of them the bubbles and shards
TABLES_3 = dict(aerowalk=(35, 4), battleforged=(43, 14), bloodrun=(55, 18), campgrounds=(56, 5), cure=(61, 16), furiousheights=(39, 8),
                hektik=(57, 13), lostworld=(44, 12), sinister=(44, 13), toxicity=(31, 6))
EQ_TOL = 0.01


# ------------------------------------------------------------------------------------------------------------ the counts
def count_map(name, out):
    C.setup()
    import collections
    import numpy as np
    import duel_env_ffa as E
    import item_rows as IR
    g = E.new_game(name, 1, 1)
    c = IR.counts(g)
    ents = collections.Counter(e.get("classname") for e in g.w.entities
                               if str(e.get("classname", "")).startswith(("item_", "weapon_", "ammo_", "holdable_")) and "origin" in e)
    not_placed = {k: v for k, v in ents.items() if k not in E.ITEM_DEFS}
    small = sum(1 for d in g.item_def if d[0] in ("hp", "ar") and int(d[1]) == 5)
    # the map file's own entity text, every item of every game type (what TABLES.md section 3 counted): the test's own reading
    import re
    import settings
    raw = open(settings.repo("data/maps/{}.bsp".format(name)), "rb").read().decode("latin-1")
    raw_items = collections.Counter()
    for e in re.findall(r"\{[^{}]*\}", raw):
        mm = re.search(r'"classname"\s+"([^"]+)"', e)
        if mm and mm.group(1).startswith(("item_", "weapon_", "ammo_")):
            raw_items[mm.group(1)] += 1
    c.update(raw_items=dict(raw_items), raw_total=int(sum(raw_items.values())), raw_small=int(raw_items.get("item_health_small", 0)
                                                                                                 + raw_items.get("item_armor_shard", 0)),
             other_game_types=int(sum(raw_items.values()) - sum(ents.values())))
    c.update(map=name, entities=dict(ents), not_placed=not_placed, small=small,
             folded=int(sum(n - 1 for n in c["groups"])),
             rows_table=int(len(IR.map_rows(g)) + IR.DROP_ROWS))
    ir = g.item_rows
    c["rows_constant"] = bool(np.array_equal(ir.row_point, IR.ItemRows(g).row_point))
    json.dump(c, open(out, "w"))


# ------------------------------------------------------------------------------------------------------------ the scripted tests
class Run:
    """one map's game and its checks"""

    def __init__(self, name):
        C.setup()
        import numpy as np
        from tests.names import game as T
        import duel_env_ffa as E
        import item_rows as IR
        import events as EV
        self.np, self.T, self.E, self.IR, self.EV = np, T, E, IR, EV
        self.name = name
        self.env = env = T.build(name, 1, 1)
        T.alive(env)
        env.kind[:] = E.NORMAL
        env.script[:] = 0
        env.round_len = 1e9
        env.round_t[:] = 0.0
        self.ir = env.item_rows
        self.res = []
        self.pos = np.asarray(env.item_pos, np.float64)
        N = T.standing_spots(env)
        live = ~np.asarray(env.route.dead, bool)
        far = np.linalg.norm(N[:, None, :] - self.pos[None], axis=2).min(1) > 150.0
        self.quiet = N[live & far]
        self.rng = np.random.default_rng(102)

    def chk(self, ok, what, **num):
        self.res.append(dict(ok=bool(ok), what="{}: {}".format(self.name, what), num={k: _plain(v) for k, v in num.items()}))
        return ok

    def tab(self):
        return self.ir.table()

    def row_of(self, it):
        return next(r for r, row in enumerate(self.ir.rows) if it in row["members"])

    def items(self, pred):
        return [it for it in range(self.env.nI) if pred(self.env.item_def[it])]

    def park(self, seat, avoid):
        """seat at a quiet standing spot far from avoid (a point): out of earshot of it (beyond the event's reach, or no PVS), facing away"""
        np, env, T = self.np, self.env, self.T
        order = np.argsort(-np.linalg.norm(self.quiet - avoid, axis=1))
        for q in self.quiet[order[:200]]:
            T.place(env, seat, q)
            if not self._earshot(seat, avoid):
                T.look_at(env, seat, q + (q - avoid) + [0, 0, 26])
                return q
        raise AssertionError("no spot out of earshot of {}".format(avoid))

    def _earshot(self, seat, p):
        env = self.env
        s = self.np.array([seat])
        return bool((self.np.linalg.norm(env.state[seat, :3] - p) < env._evt_reach(s)[0]) and env._hear_ok(s, pos=p)[0])

    def ear(self, seat, p, other):
        """seat within earshot of p (300 to 1,000 units), facing away from p and from the other seat"""
        np, env, T = self.np, self.env, self.T
        d = np.linalg.norm(self.quiet - p, axis=1)
        for q in self.quiet[(d > 300) & (d < 1000)][:400]:
            T.place(env, seat, q)
            if self._earshot(seat, p):
                T.look_at(env, seat, q + (q - p) + [0, 0, 26])
                return q
        raise AssertionError("no spot within earshot of {}".format(p))

    def sees_spot(self, p):
        """a standing spot whose eye sees p by the sight rule (150 to 1,200 units)"""
        np, env, T = self.np, self.env, self.T
        for q in self.quiet:
            e = q + [0, 0, T.eye_h()]
            dd = np.linalg.norm(p - e)
            if 150 < dd < 1200:
                fr = env.w.rays_md(np.asarray([e], np.float32), np.asarray([(p - e) / dd], np.float32), np.array([1500.0], np.float32),
                                   mask=env.sight)
                if fr[0] * 1500 >= dd - 24:
                    return q
        raise AssertionError("no spot sees {}".format(p))

    def take(self, seat, it):
        """seat steps onto item it (truly up) and the frame is played; True if the game took it"""
        env = self.env
        if not env.item_up[0, it]:                            # (back the game's own way first: its clock runs out, note_respawn)
            env.item_t[:, it] = 1e-3
            self.T.step(env, 1)
        self.T.place(env, seat, self.pos[it] + [0, 0, 24])
        self.T.step(env, 1)
        return not env.item_up[0, it]

    # ---- the tests
    def fixed_rows(self):
        np = self.np
        t = self.tab()
        self.k0, self.p0 = t["kind"].copy(), t["point"].copy()
        self.place0 = self.ir.row_place.copy()
        want = np.array([self.IR.KIND[r["kind"]] for r in self.ir.rows])
        self.chk((t["kind"][:, :self.ir.R] == want[None]).all() and (t["mask"][:, :self.ir.R] == 1).all(),
                 "every item row has its kind and mask 1 for both seats", rows=self.ir.R)

    def where_and_route(self):
        np, env, T, ir = self.np, self.env, self.T, self.ir
        W, F = ir.ways, ir.field
        worst_where, worst_way, wrong_step, wrong_pt, wrong_field, wrong_kind, n_pairs, n_goal = 0.0, 0.0, 0, 0, 0, 0, 0, 0
        kinds = np.zeros(5, np.int64)
        for q in self.quiet[self.rng.choice(len(self.quiet), 30, replace=False)]:
            T.place(env, 0, q, yaw=float(self.rng.uniform(-180, 180)))
            t = self.tab()
            a = int(W.nearest_point(np.asarray([env.state[0, :3]], np.float32))[0])
            for r, row in enumerate(ir.rows):
                rel = T.rel(env, 0, row["place"])
                got = np.array([t[c][0, r] for c in ("fwd", "left", "up")])
                worst_where = max(worst_where, float(np.abs(got - rel).max()), abs(t["dist"][0, r] - np.linalg.norm(rel)))
                b = int(W.nearest_point(np.asarray([row["place"]], np.float32))[0])
                wrong_pt += int(t["point"][0, r] != b)
                want = float(W.seconds(a, b))
                worst_way = max(worst_way, abs(t["way_s"][0, r] - want))
                wrong_step += int(t["way_ok"][0, r] != (want < 1e8))
                n_pairs += 1
                kinds[int(t["step_kind"][0, r])] += 1
            for gi, it in enumerate(env.route_item):            # the route field's own goal rows (its own search and marks)
                if gi >= len(F.goals):
                    continue
                r = self.row_of(it)
                node = int(F.locate(np.asarray([env.state[0, :3]], np.float32))[0])
                n_goal += 1
                fT = float(F.T[gi, node])
                wrong_field += int(abs(fT - t["way_s"][0, r]) > 1e-3 * max(1.0, fT) and fT < 1e8) + int((fT >= 1e8) != (t["way_s"][0, r] >= 1e8))
                nx = int(F.next[gi, node])
                if nx < 0:
                    want_k = 0
                elif getattr(F, "jlink", None) is not None and F.jlink[gi, node] >= 0:
                    want_k = 3
                elif not np.isnan(F.via[gi, node, 0]):
                    want_k = 1 if (np.linalg.norm(np.asarray(env.pads).reshape(-1, 3) - F.via[gi, node], axis=1) < 1.0).any() else 2
                else:
                    want_k = 4 if F.move[gi, node] else 0
                wrong_kind += int(int(t["step_kind"][0, r]) != want_k)
        self.chk(worst_where < 1e-3, "fwd, left, up, dist: the row's place turned to his facing (30 places x every row)", worst=worst_where)
        self.chk(wrong_pt == 0, "point: the ways' nearest standing point of the row's place", wrong=wrong_pt, pairs=n_pairs)
        self.chk(worst_way < 1e-6 and wrong_step == 0, "way_s, way_ok: Ways.seconds from his standing point to the row's",
                 worst=worst_way, pairs=n_pairs)
        self.chk(wrong_field == 0 and wrong_kind == 0, "way_s and step_kind on the route goals: the route field's own goal rows",
                 seconds_wrong=wrong_field, kind_wrong=wrong_kind, checked=n_goal, kinds_seen=kinds.tolist())

    def taken_by_him(self):
        """he takes a 25 health: believed taken, since counts up, until_back down to 0 at its respawn (out of earshot); since_took"""
        np, env, T, ir = self.np, self.env, self.T, self.ir
        it = self.items(lambda d: d[0] == "hp" and int(d[1]) == 25)[0]
        r, resp = self.row_of(it), float(env.item_def[it][2])
        self.park(1, self.pos[it])
        env.hp[0] = 50.0
        took = self.take(0, it)
        t = self.tab()
        self.chk(took and t["believed_taken"][0, r] == 1 and t["since_taken"][0, r] == 0.0 and t["since_took"][0, r] == 0.0
                 and abs(t["until_back"][0, r] - resp) < 1e-9 and t["age"][0, r] == 0.0,
                 "he takes a 25 health: believed taken, since_taken 0, since_took 0, until_back its respawn, age 0",
                 since=t["since_taken"][0, r], until=t["until_back"][0, r])
        self.park(0, self.pos[it])
        worst, k, zero_at, up_at = 0.0, 0, None, None
        while k < int(resp / self.E.DT) + 40:
            T.step(env, 1)
            k += 1
            t = self.tab()
            want = max(resp - (k * self.E.DT), 0.0)
            worst = max(worst, abs(t["until_back"][0, r] - want), abs(t["since_taken"][0, r] - min(k * self.E.DT, 99.0)),
                        abs(t["since_took"][0, r] - k * self.E.DT))
            if zero_at is None and t["until_back"][0, r] == 0.0:
                zero_at = k
            if up_at is None and env.item_up[0, it]:
                up_at = k
        self.chk(worst < 1e-6 and zero_at is not None and up_at is not None and abs(zero_at - up_at) <= 1,
                 "until_back counts down to 0 at its respawn by his clock alone (out of earshot); since_taken and since_took count up",
                 worst=worst, zero_frame=zero_at, truth_back_frame=up_at, respawn_s=resp)

    def enemy_far(self):
        np, env, T = self.np, self.env, self.T
        it = self.items(lambda d: d[0] == "ar" and int(d[1]) in (25, 50, 100))[0]
        r = self.row_of(it)
        self.park(0, self.pos[it])
        T.step(env, 8)
        env.armor[1] = 0.0
        if not env.item_up[0, it]:                            # (back the game's own way first)
            env.item_t[:, it] = 1e-3
            T.step(env, 1)
        before = (self.ir.taken_at[0, it], self.ir.know_at[0, it], float(self.tab()["believed_taken"][0, r]))
        took = self.take(1, it)
        t = self.tab()
        same = (self.ir.taken_at[0, it], self.ir.know_at[0, it], float(t["believed_taken"][0, r])) == before
        self.chk(took and same, "the enemy takes an armor out of earshot and out of sight: his belief unchanged (when he believes it "
                 "taken, when he last knew of it)", believed_taken=t["believed_taken"][0, r], earshot=self._earshot(0, self.pos[it]))

    def _ev_rows(self, seat, c0):
        """the event list's rows of seat written since its count c0"""
        K = self.EV.keeper(self.env)
        return [K.rows[seat, k % self.EV.ROWS].copy() for k in range(int(c0), int(K.count[seat]))]

    def enemy_heard(self):
        np, env, T, EV = self.np, self.env, self.T, self.EV
        K = EV.keeper(env)
        errs = []
        cands = self.items(lambda d: d[0] in ("ar", "hp") and int(d[1]) >= 25)
        for it in cands[:4]:
            r = self.row_of(it)
            self.park(1, self.pos[it])
            self.ear(0, self.pos[it], 1)
            T.step(env, 12)
            env.armor[1], env.hp[1] = 0.0, 50.0
            seen_taker = bool(env.acquired[0])
            c0 = int(K.count[0])
            took = self.take(1, it)
            t = self.tab()
            true_t = float(self.ir.now[0])
            ok = took and t["believed_taken"][0, r] == 1 and t["age"][0, r] == 0.0 and not seen_taker
            errs.append(float(t["since_taken"][0, r]))
            self.chk(ok and t["since_taken"][0, r] != 0.0 and abs(t["since_taken"][0, r]) < 5 * float(self.E.SM_ITEM_SD),
                     "the enemy takes {} within earshot, unseen: believed taken now, off by the heard error (SD {} s), age 0".format(
                         self.ir.rows[r]["kind"], float(self.E.SM_ITEM_SD)), since_taken=t["since_taken"][0, r], acquired=seen_taker, took=took)
            heard = [x for x in self._ev_rows(0, c0) if x[EV.C["kind"]] == EV.ENEMY_TOOK and x[EV.C["seen"]] == 0.0]
            bel = float(self.ir.taken_at[0, it])
            if EV.item_of(env.item_def[it]) is not None:
                self.chk(len(heard) == 1 and float(heard[0][EV.C["t"]]) == bel and bel != true_t,
                         "  ... (W-108) his event row of it holds the same believed time to the bit, off the true time",
                         event_t=float(heard[0][EV.C["t"]]) if heard else None, item_t=bel, true_t=true_t)
            else:
                self.chk(len(heard) == 0 and bel != true_t, "  ... (W-108) {} writes no event row (by rule); the item row carries the one "
                         "error alone".format(self.ir.rows[r]["kind"]), rows=len(heard), item_t=bel, true_t=true_t)
        return errs

    def seen_taken(self):
        """(W-108) he sees the enemy take an armor: the exact time in the item row and in the event row"""
        np, env, T, EV = self.np, self.env, self.T, self.EV
        K = EV.keeper(env)
        it = self.items(lambda d: d[0] == "ar" and int(d[1]) in (25, 50, 100))[0]
        p = self.pos[it]
        q = self.sees_spot(p)
        T.place(env, 1, p + [0, 0, 24])
        if env.item_up[0, it]:
            env.item_up[:, it], env.item_t[:, it] = False, 1e6
        T.place(env, 0, q)
        T.look_at(env, 0, p + [0, 0, 30])
        k = 0
        while not env.acq2[0, 0] and k < 40:
            T.look_at(env, 0, env.state[1, :3] + [0, 0, 20])
            T.step(env, 1)
            k += 1
        env.armor[1] = 0.0
        c0 = int(K.count[0])
        env.item_t[:, it] = 1e-3
        T.step(env, 1)
        rows = [x for x in self._ev_rows(0, c0) if x[EV.C["kind"]] == EV.ENEMY_TOOK]
        bel, now = float(self.ir.taken_at[0, it]), float(self.ir.now[0])
        self.chk(not env.item_up[0, it] and len(rows) == 1 and rows[0][EV.C["seen"]] == 1.0 and bel == now and rows[0][EV.C["t"]] == np.float32(now),
                 "(W-108) he sees the enemy take {}: the exact time in both, the item row's believed taken time the frame's clock, the event's "
                 "the same in float32".format(self.ir.rows[self.row_of(it)]["kind"]), noticed=bool(env.acq2[0, 0]), rows=len(rows),
                 item_t=bel, clock=now, event_t=float(rows[0][EV.C["t"]]) if rows else None)

    def draws(self):
        """(W-108) 2,000 heard pickups of an armor: the event's time and the item row's believed taken time equal to the bit, and
        the one error's mean and spread"""
        np, env, T, EV = self.np, self.env, self.T, self.EV
        K = EV.keeper(env)
        it = self.items(lambda d: d[0] == "ar" and int(d[1]) in (25, 50, 100))[0]
        T.place(env, 1, self.pos[it] + [0, 0, 24])
        self.ear(0, self.pos[it], 1)
        T.step(env, 140)
        errs, same, tries = [], 0, 0
        while len(errs) < 2000 and tries < 3000:
            tries += 1
            env.hp[:] = 100.0
            env.armor[1] = 0.0
            env.item_t[:, it] = 1e-3
            c0 = int(K.count[0])
            T.step(env, 1)
            rows = [x for x in self._ev_rows(0, c0) if x[EV.C["kind"]] == EV.ENEMY_TOOK and x[EV.C["seen"]] == 0.0]
            if len(rows) != 1 or env.item_up[0, it]:
                continue
            errs.append(float(self.ir.now[0]) - float(self.ir.taken_at[0, it]))
            same += int(float(rows[0][EV.C["t"]]) == float(self.ir.taken_at[0, it]))
        e = np.asarray(errs)
        sd = float(self.E.SM_ITEM_SD)
        self.chk(len(e) == 2000 and same == len(e) and abs(e.mean()) < 4 * sd / np.sqrt(len(e)) and abs(e.std() / sd - 1.0) < 0.05,
                 "(W-108) 2,000 heard pickups of {}: the event's time equals the item row's believed taken time to the bit; the error "
                 "(true less believed) has mean near 0 and standard deviation SM_ITEM_SD".format(self.ir.rows[self.row_of(it)]["kind"]),
                 n=len(e), frames=tries, bit_equal=same, mean=float(e.mean()) if len(e) else None, sd=float(e.std()) if len(e) else None,
                 sd_want=sd, mean_within=4 * sd / np.sqrt(max(1, len(e))))

    def looks(self):
        """an empty pad believed up: taken half its respawn ago, seen gone; then up again silently, he looks: up, seen up; the age"""
        np, env, T = self.np, self.env, self.T
        it = self.items(lambda d: d[0] == "wp")[0]
        r, resp = self.row_of(it), float(env.item_def[it][2])
        self.park(1, self.pos[it])
        p = self.pos[it]
        self.park(0, p)
        env.item_up[:, it] = True
        T.step(env, 4)
        env.item_up[:, it] = False                            # taken by nobody he could perceive
        env.item_t[:, it] = 1e6
        T.step(env, 2)
        t = self.tab()
        b0 = t["believed_taken"][0, r]
        q = self.sees_spot(p)
        T.place(env, 0, q)
        T.look_at(env, 0, p)
        ages, k_look = [], None
        for k in range(8):
            T.step(env, 1)
            t = self.tab()
            ages.append(float(t["age"][0, r]))
            if k_look is None and t["believed_taken"][0, r] == 1:
                k_look = k
        since_want = resp / 2.0 + (7 - k_look) * self.E.DT if k_look is not None else None
        self.chk(b0 == 0 and k_look is not None and k_look <= 3 and abs(t["since_taken"][0, r] - since_want) < 1e-6 and t["seen_gone"][0, r] == 1
                 and t["seen_up"][0, r] == 0, "he looks at an empty pad he believed up: taken half its respawn ago; seen_gone 1",
                 since=t["since_taken"][0, r], want=since_want, look_frame=k_look)
        self.chk(max(ages[k_look:]) <= 3 * self.E.DT + 1e-9, "the belief's age while he sees its place: under 0.1 s (0 at each look)",
                 ages=ages)
        T.look_at(env, 0, q + (q - p) + [0, 0, 26])
        T.step(env, 1)
        a0 = float(self.tab()["age"][0, r])
        grow = []
        for k in range(40):
            T.step(env, 1)
            grow.append(float(self.tab()["age"][0, r]) - a0 - (k + 1) * self.E.DT)
        self.chk(max(abs(x) for x in grow) < 1e-6, "the belief's age grows by a frame a frame while he looks away (40 frames)",
                 worst=max(abs(x) for x in grow))
        env.item_up[:, it] = True                             # back, silently (he is not told)
        env.item_t[:, it] = 0.0
        T.step(env, 2)
        b1 = self.tab()["believed_taken"][0, r]
        T.look_at(env, 0, p)
        for k in range(5):
            T.step(env, 1)
        t = self.tab()
        self.chk(b1 == 1 and t["believed_taken"][0, r] == 0 and t["since_taken"][0, r] == 99.0 and t["until_back"][0, r] == 0
                 and t["seen_up"][0, r] == 1 and t["seen_gone"][0, r] == 0,
                 "he looks at a full pad he believed gone: up (since 99, until_back 0); seen_up 1", before=b1)
        T.look_at(env, 0, q + (q - p) + [0, 0, 26])
        t = self.tab()
        self.chk(t["seen_up"][0, r] == 0 and t["seen_gone"][0, r] == 0, "looking away: seen_up and seen_gone 0")

    def heard_back(self):
        """the pad seen empty (believed taken half its respawn ago); truly back 3 s later with him within earshot, facing away: up at
        that frame, before his clock says so"""
        np, env, T = self.np, self.env, self.T
        it = [i for i in self.items(lambda d: d[0] == "ar") if len(self.ir.rows[self.row_of(i)]["members"]) == 1][-1]
        r, resp = self.row_of(it), float(env.item_def[it][2])
        p = self.pos[it]
        self.park(1, p)
        q = self.sees_spot(p)
        T.place(env, 0, q)
        T.look_at(env, 0, p)
        if not env.item_up[0, it]:                            # (back the game's own way, then seen up: believed up)
            env.item_t[:, it] = 1e-3
        T.step(env, 5)
        self.park(0, p)                                       # (taken by nobody he could perceive: out of earshot)
        env.item_up[:, it] = False
        env.item_t[:, it] = 3.5
        T.step(env, 1)
        T.place(env, 0, q)
        T.look_at(env, 0, p)
        T.step(env, 5)
        b0 = self.tab()["believed_taken"][0, r]
        if not self._earshot(0, p):
            self.ear(0, p, 1)
        else:
            T.look_at(env, 0, q + (q - p) + [0, 0, 26])
        k, up_k, bel_k = 0, None, None
        while k < 200:
            T.step(env, 1)
            k += 1
            t = self.tab()
            if up_k is None and env.item_up[0, it]:
                up_k = k
            if bel_k is None and t["believed_taken"][0, r] == 0:
                bel_k = k
            if up_k is not None and bel_k is not None:
                break
        self.chk(b0 == 1 and up_k is not None and bel_k == up_k and up_k * self.E.DT < resp / 2.0 - 1.0,
                 "an item heard coming back (a single {}): believed up at that frame, before his clock says so".format(self.ir.rows[r]["kind"]),
                 believed_taken_before=b0, back_frame=up_k, believed_up_frame=bel_k, his_clock_said_s=resp / 2.0 - 0.15 - up_k * self.E.DT
                 if up_k else None)

    def worth(self):
        np, env, T = self.np, self.env, self.T
        IR = self.IR
        out = {}
        cases = []
        h25 = self.items(lambda d: d[0] == "hp" and int(d[1]) == 25)
        ar = self.items(lambda d: d[0] == "ar" and int(d[1]) in (25, 50, 100))
        am = self.items(lambda d: d[0] == "am")
        wp = self.items(lambda d: d[0] == "wp")
        cases.append(("health 25 at 90", h25[0], lambda: (setattr_hp(env, 90.0)), lambda: float(env.hp[0])))
        cases.append(("armor at the cap (190)", ar[0], lambda: setattr_ar(env, 190.0), lambda: float(env.armor[0])))
        w_am = int(env.item_def[am[0]][1])
        cases.append(("ammo box 3 under full", am[0], lambda: setattr_ammo(env, w_am, float(self.E.AMMO_MAX[w_am]) - 3.0), lambda: float(env.ammo[0, w_am])))
        w_wp = int(env.item_def[wp[0]][1])
        cases.append(("a weapon lacked", wp[0], lambda: setattr_has(env, w_wp, False, 0.0), lambda: float(env.ammo[0, w_wp])))
        cases.append(("a weapon owned, near full", wp[0], lambda: setattr_has(env, w_wp, True, float(self.E.AMMO_MAX[w_wp]) - 4.0),
                      lambda: float(env.ammo[0, w_wp])))
        for name, it, prep, read in cases:
            r = self.row_of(it)
            self.park(1, self.pos[it])
            T.place(env, 0, self.quiet[0])
            env.item_up[:, it] = True
            env.item_t[:, it] = 0.0
            prep()
            T.place(env, 0, self.pos[it] + [0, 0, 24])
            env.state = env.w.state()
            t = self.tab()
            col, lacks = float(t["worth"][0, r]), float(t["lacks"][0, r])
            had = bool(env.has[0, int(env.item_def[it][1])]) if env.item_def[it][0] == "wp" else None
            before = read()
            T.step(env, 1)
            gain = read() - before
            out[name] = dict(column=col, gain=gain, lacks=lacks, had=had)
            dec = 1.0 if "cap" in name else 0.0                # (armor over 100 ticks down: at most a point within the frame)
            ok = abs(col - gain) <= 1e-4 + dec and (had is None or lacks == float(not had))
            self.chk(ok, "worth against the game's own pickup: {}".format(name), column=col, gain=gain, lacks=lacks)
        return out

    def group(self):
        np, env, T = self.np, self.env, self.T
        grp = [r for r, row in enumerate(self.ir.rows) if len(row["members"]) > 1]
        if not grp:
            return self.chk(True, "no group on this map")
        r = grp[0]
        ids = self.ir.rows[r]["members"]
        kind, val, _, cap, _ = env.item_def[ids[0]]
        self.park(1, self.pos[ids[0]])
        for it in ids:
            env.item_up[:, it] = True
        T.step(env, 2)
        n0 = float(self.tab()["members_up"][0, r])
        env.hp[0], env.armor[0] = 50.0, 0.0
        took = self.take(0, ids[0])
        t = self.tab()
        own = float(env.hp[0] if kind == "hp" else env.armor[0])
        want = min(max(float(cap) - own, 0.0), 5.0 * (len(ids) - 1))
        self.chk(took and n0 == len(ids) and t["members_up"][0, r] == len(ids) - 1 and t["believed_taken"][0, r] == 0
                 and abs(t["worth"][0, r] - want) < 1e-4,
                 "a group of {}: one member taken, members_up one fewer, worth by the members believed up".format(len(ids)),
                 before=n0, after=t["members_up"][0, r], worth=t["worth"][0, r], want=want)

    def drops(self):
        np, env, T, IR = self.np, self.env, self.T, self.IR
        a, b = T.open_pair(env, 300, 600)
        T.place(env, 0, a)
        T.place(env, 1, b)
        T.look_at(env, 0, b + [0, 0, 26])
        env.has[1, self.E.RL] = True
        env.weapon[1] = self.E.RL
        env.ammo[1, self.E.RL] = 10.0
        env.has[0, self.E.RL] = False
        env.ammo[0, self.E.RL] = 0.0
        T.step(env, 12)
        env._drop_weapon(1, 0)                                 # (the game's own drop at a death: his frag, in view)
        T.step(env, 1)
        t = self.tab()
        R = self.ir.R
        j = int(np.nonzero(env.drop_w[0] >= 0)[0][0])
        row = R + int(np.argmax(t["mask"][0, R:] == 1))
        self.chk(t["mask"][0, R:].sum() == 1 and t["kind"][0, row] == IR.KIND["dropped rl"] and t["drop_time_known"][0, row] == 1
                 and abs(t["drop_left"][0, row] - float(env.drop_t[0, j])) < 1e-4 and t["lacks"][0, row] == 1
                 and abs(t["worth"][0, row] - float(self.E.DROP_AMMO[self.E.RL])) < 1e-6,
                 "a dropped rocket launcher from a death he saw: a row, its time left the game's, lacked, worth its ammunition",
                 left=t["drop_left"][0, row], truth=float(env.drop_t[0, j]), worth=t["worth"][0, row], lacks=t["lacks"][0, row])
        col = float(t["worth"][0, row])
        a0 = float(env.ammo[0, self.E.RL])
        T.place(env, 0, np.asarray(env.drop_pos[0, j], np.float64) + [0, 0, 10])
        T.step(env, 2)
        t = self.tab()
        self.chk(env.drop_w[0, j] < 0 and t["mask"][0, R:].sum() == 0 and bool(env.has[0, self.E.RL])
                 and abs(float(env.ammo[0, self.E.RL]) - a0 - col) < 1e-4,
                 "he takes it: the row is gone; the ammunition gained is its worth", rows=t["mask"][0, R:].sum(),
                 gain=float(env.ammo[0, self.E.RL]) - a0, worth=col)
        # a death he did not perceive: unknown until he sees it
        self.park(0, b)
        env.ammo[1, self.E.RL] = 10.0
        env.weapon[1] = self.E.RL
        env._drop_weapon(1, -1)
        T.step(env, 1)
        j = int(np.nonzero(env.drop_w[0] >= 0)[0][0])
        kn = bool(env.drop_kn[0, j])
        t0 = self.tab()
        p = np.asarray(env.drop_pos[0, j], np.float64)
        q = self.sees_spot(p)
        T.place(env, 0, q)
        T.look_at(env, 0, p)
        T.step(env, 5)
        t = self.tab()
        row = R + int(np.argmax(t["mask"][0, R:] == 1))
        self.chk(not kn and t0["mask"][0, R:].sum() == 0 and t["mask"][0, R:].sum() == 1 and t["drop_time_known"][0, row] == 0
                 and float(self.E.DROP_LIFE) - 5 * self.E.DT - 1e-6 <= t["drop_left"][0, row] + 0.0
                 and t["seen_up"][0, row] == 1,
                 "a dropped weapon from a death he did not perceive: no row until he sees it; then its time unknown (the most it can have)",
                 before=t0["mask"][0, R:].sum(), left=t["drop_left"][0, row])

    def rows_still_fixed(self):
        t = self.tab()
        self.chk((t["kind"][:, :self.ir.R] == self.k0[:, :self.ir.R]).all() and (t["point"][:, :self.ir.R] == self.p0[:, :self.ir.R]).all()
                 and (self.ir.row_place == self.place0).all(), "the item rows: the same kind, standing point and place at the end")


def setattr_hp(env, v):
    env.hp[0] = v


def setattr_ar(env, v):
    env.armor[0] = v


def setattr_ammo(env, w, v):
    env.ammo[0, w] = v


def setattr_has(env, w, have, ammo):
    env.has[0, w] = have
    env.ammo[0, w] = ammo


def scripted_map(name, out):
    t0 = time.time()
    R = Run(name)
    errs, worth = [], {}
    for f in ("fixed_rows", "where_and_route", "taken_by_him", "enemy_far", "enemy_heard", "seen_taken", "looks", "heard_back", "worth",
              "group", "drops", "draws", "rows_still_fixed"):
        try:
            v = getattr(R, f)()
            if f == "enemy_heard":
                errs = v
            if f == "worth":
                worth = v
        except Exception as e:                               # (a test that cannot be set up is a failure, with its cause)
            import traceback
            R.chk(False, "{} could not run: {!r}".format(f, e), trace=traceback.format_exc()[-1500:])
    json.dump(dict(map=name, res=R.res, heard_errors=errs, worth=worth, seconds=time.time() - t0, rows=R.ir.R), open(out, "w"), default=_plain)


def _plain(v):
    import numpy as np
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


# ------------------------------------------------------------------------------------------------------------ the agreement
class Agree:
    """the arena's watch (checks/arena.py drv.watch): after every regulation step, the new belief against the old for every seat and
    every item the old belief keeps; differences put in a class by what started them"""

    def __init__(self, E, env, side):
        import numpy as np
        self.np, self.E, self.env = np, E, env
        self.active = np.ones(env.n, bool)
        ir = self.ir = env.item_rows
        self.route = list(env.route_item)
        self.small = list(env.sm_ids)
        self.items = self.route + self.small
        K = len(self.items)
        self.diff_cause = np.full((env.n, K), "", dtype=object)
        self.counts = dict(frames=0, pairs=0, equal=0, exact=0)
        self.by_class = {}
        self.examples = {}
        self.ev = {}                                        # this frame's events of the new belief: (seat, item) -> kind
        self.back_now = set()
        orig_taken, orig_back = ir._on_taken, ir._on_back

        def on_taken(i, it, per):
            members = env._seats(i // env.G)
            back = {s for s in members if self.ev.get((int(s), it)) == "back"}
            before = ir.taken_at[members, it].copy()
            orig_taken(i, it, per)
            for k, s in enumerate(members):
                if ir.taken_at[s, it] != before[k] or ir.know_at[s, it] == ir.now[s]:
                    self.ev[(int(s), it)] = "exact" if ir.taken_at[s, it] == ir.now[s] else "heard"
                else:
                    self.ev.setdefault((int(s), it), "unheard")
            if back:                                         # (heard coming back and taken in one frame)
                for s in members:
                    self.ev[(int(s), it)] = self.ev.get((int(s), it), "") + "+came_back_and_taken"

        def on_back(k, lis):
            orig_back(k, lis)
            for s in lis:
                self.ev[(int(s), int(k))] = "back"
        ir._on_taken, ir._on_back = on_taken, on_back

    def frame(self, env, drv, out, kf):
        pass

    def after(self, env, events):
        np = self.np
        ir = self.ir
        n = env.n
        nr = len(self.route)
        old = np.concatenate([np.asarray(env.bel_t[:n, :nr], np.float64),
                              np.asarray(env.sm_bel[:n], np.float64) if self.small else np.zeros((n, 0))], 1)
        new = np.minimum(ir.now[:n, None] - ir.taken_at[:n][:, self.items], 99.0)
        same = (np.abs(old - new) <= EQ_TOL) | ((old >= 99.0 - 1e-3) & (new >= 99.0 - 1e-3))
        act = self.active[:n]
        self.counts["frames"] += 1
        self.counts["pairs"] += int(act.sum()) * len(self.items)
        self.counts["equal"] += int((same & act[:, None]).sum())
        self.counts["exact"] += int(((old == new) & act[:, None]).sum())
        look_old_small = (env.bel_tick - 1) % 16 == 0         # (the old small items' look ran on this frame: the counter before its rise)
        look_new = ir.tick % 4 == 0
        for s, k in zip(*np.nonzero(~same)):
            it = self.items[k]
            if not self.diff_cause[s, k]:
                e = self.ev.get((int(s), it), "")
                small = k >= nr
                ov = old[s, k]
                if "came_back_and_taken" in e:
                    c = "an item came back and was taken in one frame: the old belief misses the take (its last frame's 'up' is the truth's before the respawn)"
                elif e == "back":
                    c = "heard coming back: believed up (new, TABLES.md 6); the old belief keeps its clock"
                elif e == "heard" and not small:
                    c = "heard taken, unseen: the error drawn from the item rows' own random stream (the game's stream untouched)"
                elif e == "heard" and small and ov == 0.0:
                    c = "a small item heard taken: the old small-item belief has no error (0 exactly); the new carries the heard error"
                elif e == "exact" and abs(ov) > 1e-6 and abs(ov) < 6.0:
                    c = "taken by him or seen taken: exact in the new (the seat the game says took it); the old gave the heard error (its 'taker' is whoever stands within 120 units)"
                elif e == "heard" and ov == 0.0 and not small:
                    c = "heard taken: the old exact (someone within 120 units of the item, not the taker), the new with the heard error"
                elif look_new and abs(ov - float(env.item_def[it][2])) < EQ_TOL and abs(new[s, k] - float(env.item_def[it][2]) / 2.0) < EQ_TOL:
                    c = ("its place seen empty with the old clock a hair under the respawn (float32 sums of 0.025 s): the old keeps 'taken', "
                         "the new, exactly at the respawn, believes it up and so takes it as taken half a respawn ago")
                elif small and look_new and not look_old_small:
                    c = "a small item's place looked at: the new looks 10 times a second (the route items' rule), the old small-item belief 2.5 times"
                elif small and look_old_small and not look_new:
                    c = "a small item's place looked at on the old's frame, not the new's (the looks' frames differ: 16 against 4)"
                else:
                    c = "unexplained"
                self.diff_cause[s, k] = c
                if c not in self.examples:
                    self.examples[c] = dict(seat=int(s), item=int(it), kind=str(env.item_def[it][4] or env.item_def[it][:2]),
                                            old=float(ov), new=float(new[s, k]), event=e, frame=self.counts["frames"])
            if act[s]:
                c = self.diff_cause[s, k]
                self.by_class[c] = self.by_class.get(c, 0) + 1
        self.diff_cause[same] = ""
        self.ev = {}

    def result(self):
        return dict(counts=self.counts, by_class=self.by_class, examples=self.examples, route_items=len(self.route), small_items=len(self.small))


def agree_child(job_in, out_path):
    sys.path.insert(0, C.ROOT)
    sys.path.insert(0, os.path.join(C.ROOT, "game"))
    sys.dont_write_bytecode = True
    from checks.run import lower_priority
    lower_priority()
    import checks.d30_readouts as R
    R.Watch = Agree
    from checks import arena
    with open(job_in) as fh:
        job = json.load(fh)
    t0 = time.time()
    res = arena.play(job)
    res["seconds"] = time.time() - t0
    with open(out_path, "w") as fh:
        json.dump(dict(d30=res["d30"], seconds=res["seconds"], score=res.get("score")), fh, default=arena._plain)


def agree(a):
    C.setup()
    import settings
    from checks.run import build_jobs
    save = os.path.join(os.path.dirname(os.path.abspath(os.environ["QLBOT2_DATA"])), SAVE)    # (data/game -> data)
    work = a.work or tempfile.mkdtemp(prefix="w102_agree_")
    os.makedirs(work, exist_ok=True)
    gs = os.path.join(C.ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=",".join(AGREE_MAPS), games=1, batch=1, minutes=10.0, seed=a.seed, settings=gs, player="he")
    jobs, told = build_jobs(ns, work)
    settings.use(gs, player=jobs[0]["player"])
    import duel_env_ffa as E
    for j in jobs:                                          # (B-11: the free contact and weapon-own as training plays them, as W-086)
        for side in ("he", "opp"):
            j["seat_settings"][side] = dict(j["seat_settings"][side], contact=float(E.CONTACT_FREE), wown=1.0 if bool(E.WEAPON_OWN) else 0.0)
    print("agreement: {} games (3.0d's end against itself), maps {}, seed {}, work {}".format(len(jobs), AGREE_MAPS, a.seed, work), flush=True)
    pend, live = list(jobs), []
    while pend or live:
        while pend and len(live) < a.jobs:
            j = pend.pop(0)
            jf = j["_out"][:-5] + "_in.json"
            json.dump({k: v for k, v in j.items() if k != "_out"}, open(jf, "w"))
            env_ = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
            lf = open(j["_out"] + ".log", "w")
            p = subprocess.Popen([sys.executable, "-m", "tests.tables.test_item_rows", "--agree-child", jf, j["_out"]], cwd=C.ROOT,
                                 creationflags=C.child_flags(), stdout=lf, stderr=subprocess.STDOUT, env=env_)
            live.append((j, p, lf, time.time()))
        time.sleep(2.0)
        for it in list(live):
            j, p, lf, ts = it
            if p.poll() is not None:
                live.remove(it)
                lf.close()
                print("  {} exit {} after {:.0f} s".format(j["map"], p.returncode, time.time() - ts), flush=True)
    tot = dict(frames=0, pairs=0, equal=0, exact=0)
    classes, examples = {}, {}
    for j in jobs:
        if not os.path.exists(j["_out"]):
            C.check(False, "{}: the game ran".format(j["map"]))
            continue
        r = json.load(open(j["_out"]))["d30"]
        for k in tot:
            tot[k] += r["counts"][k]
        for c, v in r["by_class"].items():
            classes[c] = classes.get(c, 0) + v
        for c, v in r["examples"].items():
            examples.setdefault(c, dict(v, map=j["map"]))
        print("  {}: {} frames, {} seat-item-frames, equal {:.4f}, exact {:.4f}; route items {}, small items {}".format(
            j["map"], r["counts"]["frames"], r["counts"]["pairs"], r["counts"]["equal"] / max(1, r["counts"]["pairs"]),
            r["counts"]["exact"] / max(1, r["counts"]["pairs"]), r["route_items"], r["small_items"]))
    print("all: {} seat-item-frames; equal within {} s: {:.5f}; exactly equal: {:.5f}".format(
        tot["pairs"], EQ_TOL, tot["equal"] / max(1, tot["pairs"]), tot["exact"] / max(1, tot["pairs"])))
    for c, v in sorted(classes.items(), key=lambda x: -x[1]):
        print("  {:>9} seat-item-frames ({:.5f}): {}\n            e.g. {}".format(v, v / max(1, tot["pairs"]), c, examples.get(c)))
    C.check("unexplained" not in classes, "every difference between the old belief and the new is in a class (unexplained: {} "
            "seat-item-frames)".format(classes.get("unexplained", 0)))
    json.dump(dict(total=tot, classes=classes, examples=examples), open(os.path.join(work, "agree.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------------------------ the cost
def cost(a):
    C.setup()
    import numpy as np
    import duel_env_ffa as E
    t0 = time.time()
    g = E.new_game(a.map, 168, 7)
    print("built {} with 168 matches ({} seats) in {:.0f} s".format(a.map, g.n, time.time() - t0), flush=True)
    rng = np.random.default_rng(5)
    dims = np.asarray(E.ACTION_DIMS)
    ir = g.item_rows
    t_upd, t_tab, t_step = [], [], []
    orig = ir.update

    looks = []

    def timed():
        s = time.perf_counter()
        orig()
        t_upd.append(time.perf_counter() - s)
        looks.append(ir.tick % 4 == 0)
    ir.update = timed
    for f in range(a.frames):
        act = (rng.random((g.n, len(dims))) * dims).astype(np.int64)
        s = time.perf_counter()
        g.step(act)
        t_step.append(time.perf_counter() - s)
        s = time.perf_counter()
        ir.table()
        t_tab.append(time.perf_counter() - s)
    u, tb, st = (np.asarray(x[20:]) * 1e3 for x in (t_upd, t_tab, t_step))
    lk = np.asarray(looks[20:], bool)
    print("frames {} (the first 20 left out); ms a frame: the game's step (the belief inside it) {:.1f}; the belief {:.2f} (its look "
          "frames {:.2f}, the others {:.2f}); the table for every seat {:.1f}".format(len(st), st.mean(), u.mean(), u[lk].mean(),
                                                                                      u[~lk].mean(), tb.mean()), flush=True)
    # where the table's time goes
    import cProfile
    import pstats
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(10):
        ir.table()
    pr.disable()
    ps = pstats.Stats(pr)
    ps.sort_stats("tottime").print_stats(8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default=",".join(SCRIPTED))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--one", nargs=2)
    ap.add_argument("--count", nargs=2)
    ap.add_argument("--agree", action="store_true")
    ap.add_argument("--agree-child", nargs=2)
    ap.add_argument("--work", default=None)
    ap.add_argument("--seed", type=int, default=102)
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--map", default="bloodrun")
    ap.add_argument("--frames", type=int, default=120)
    a = ap.parse_args()
    if a.one:
        return scripted_map(*a.one)
    if a.count:
        return count_map(*a.count)
    if a.agree_child:
        return agree_child(*a.agree_child)
    if a.agree:
        agree(a)
        return C.finish()
    if a.cost:
        return cost(a)
    C.setup()
    work = a.work or tempfile.mkdtemp(prefix="w102_")
    os.makedirs(work, exist_ok=True)
    todo = [("--count", m) for m in C.MAPS] + [("--one", m) for m in a.maps.split(",")]
    live, outs = [], []
    while todo or live:
        while todo and len(live) < a.jobs:
            flag, m = todo.pop(0)
            out = os.path.join(work, "{}_{}.json".format(flag[2:], m))
            p = subprocess.Popen([sys.executable, "-m", "tests.tables.test_item_rows", flag, m, out], cwd=C.ROOT, creationflags=C.child_flags(),
                                 stdout=subprocess.DEVNULL, stderr=open(out + ".err", "w"))
            live.append((flag, m, out, p))
        time.sleep(1.0)
        for x in list(live):
            if x[3].poll() is not None:
                live.remove(x)
                outs.append(x)
    print("the rows a map (the game's items; TABLES.md 3's count of the map file; the items the game does not place):")
    for flag, m, out, p in sorted(outs):
        if flag != "--count":
            continue
        if not os.path.exists(out):
            C.check(False, "{}: counted ({})".format(m, open(out + ".err").read()[-800:]))
            continue
        c = json.load(open(out))
        all_t, small_t = TABLES_3[m]
        not_placed = sum(c["not_placed"].values())
        other = c["other_game_types"]
        want = all_t - other - not_placed - c["folded"]
        print("  {:15s} rows {:2d} (+{} dropped) = the game's items {:2d} - {} folded into {} groups; by kind {}".format(
            m, c["rows"], 4, c["items"], c["folded"], len(c["groups"]), c["by_kind"]))
        print("  {:15s} TABLES.md: {} items ({} bubbles and shards); the map file's entity text: {} ({} bubbles and shards), of them {} of other "
              "game types (the engine reads the duel's alone), and of the duel's {} the game does not place".format(
                  "", all_t, small_t, c["raw_total"], c["raw_small"], other, c["not_placed"]))
        C.check(c["raw_total"] == all_t and c["raw_small"] == small_t,
                "{}: TABLES.md section 3's count is the map file's every item of every game type ({}, {} bubbles and shards)".format(
                    m, all_t, small_t))
        C.check(c["rows"] == c["items"] - c["folded"] and c["rows"] == want,
                "{}: rows {} = TABLES.md's {} less {} of other game types, less {} ammo packs the game does not place, less {} bubbles "
                "and shards folded into their groups".format(m, c["rows"], all_t, other, not_placed, c["folded"]))
    for flag, m, out, p in sorted(outs):
        if flag != "--one":
            continue
        if not os.path.exists(out):
            C.check(False, "{}: the scripted tests ran ({})".format(m, open(out + ".err").read()[-1500:]))
            continue
        r = json.load(open(out))
        print("{} ({} rows, {:.0f} s):".format(m, r["rows"], r["seconds"]))
        for x in r["res"]:
            C.check(x["ok"], "{}  {}".format(x["what"], json.dumps(x["num"]) if x["num"] else ""))
        print("  heard errors: {}".format(r["heard_errors"]))
    return C.finish()


if __name__ == "__main__":
    sys.exit(main() or 0)
