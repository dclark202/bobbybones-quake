"""(3.1, W-102; docs/design/TABLES.md sections 1 and 3) The map's items as rows: what the new network (the student) reads of them.

One row for each pickup place of the map, fixed in the map's own item order for the whole game: the mega, every armor, every weapon
pad, every 25 and 50 health, every ammo box, and each group of bubbles or of shards as the game groups them today (`sm_places`:
the same kind linked within SM_GROUP, game/game_setup_arena.py 236-258), a group in the place of its first member. After them up to
DROP_ROWS rows for the weapons dead players left that he knows of. Nothing here is an input yet: the input declaration (its scaling,
who reads which column) is a later job; nothing here is read by observe() or by the teacher.

THE BELIEF (one rule for every item of the map: the rule the game keeps today for the route items, game/game_senses_hunt.py
_belief_update, generalised; ItemRows.update, called once a frame by observe() right after _belief_update):
- his clock is the game's clock of the event list (game/events.py Events.now, a seat's: seconds of the game, started again by a new
  round), so that a time here and a time in his event list are the same number;
- a pickup is perceived once, at the pickup (note_take calls both pickup's users, the event list and took() here; whichever comes
  first makes the perception, the other reads it: ItemRows.pickup), by THE rule of game/events.py perceives() (note_take's own:
  the taker noticed in view, or within the event's reach where the game sends his sounds; nothing for a dead listener, decided
  W-108): the taker knows it exactly, a mate who saw it knows it exactly, a mate who only heard it has ONE believed time of it, the
  true time less one normal draw of SM_ITEM_SD seconds from the match's dice (game/game_dice.py),
  rounded to float32: the same number, to the bit, is the time of his event row of it (decided W-108: "no need to double count it,
  one error"). Every item of the map is perceived so, also the ones that write no event (25 health, bubbles, shards, ammo boxes);
  an item gone with no pickup the game told (none in the game; a test's hand) is perceived by nobody;
- an item heard coming back (note_respawn's own listeners, alive: a dead listener hears nothing) is believed up from that frame
  (TABLES.md 6: this replaces an event);
- ten times a second (the old look's frames, every 4th call) every living seat looks at every item's place with the sight rule for
  an item (in his view cone, within BELIEF_SEE of his eye, the line clear by the sight's trace to 24 units short of it: the old look's
  and the item slots' rule): seen up, believed up; seen gone while believed up, believed taken half its respawn ago (the old rule);
  seen gone while believed taken, unchanged;
- a new round: nothing taken, the items known up at the round's start; a pro start: what the old belief is told (the seat that
  played the pro who took an item knows when; the others believe it up and have no knowledge of it); a contest round and a jump run:
  what the old belief is told there (game_drills._contest_start, game_jumps).
Kept per seat and item: the clock time he believes it was taken (-inf: up as far as he knows), the clock time of his last knowledge
of it (seen its place, heard it taken or back, took it, told at a round's start), the clock time he last took it himself.

THE DROPPED WEAPONS (game/game_weapons.py: DROP_MAX slots a match, DROP_LIFE seconds): he knows of one from its frame if he perceived
the death that left it (drop_kn, the game's own rule: he is the dead or the killer, has him in view or is within earshot), and then
knows its time left; or from when he first sees it (the same sight rule, at the look's frames), its time left then unknown (the most
it can have: DROP_LIFE less the seconds since he learnt of it). He forgets it when he sees its place empty, perceives it taken (the
one perception of the pickup, drop_pickup, as the event list's; or he took it), or its believed time runs out.

THE TABLE (table(seats)): per seat and row the columns of TABLES.md section 3 in raw units, plus each row's standing point (the spot
facts are looked up from it by the network's side, not copied in). See COLUMNS."""
import contextlib

import numpy as np

import events as EV
import game_base3 as B
import ways_between as WB
from enemy_way import _LinkTable

DROP_ROWS = 4                     # the dropped weapons he knows of, at most (the owner 12-09: "2 or 4 is fine")
LOOK_EVERY = 4                    # the look at the items' places: every 4th frame (the old belief's ten times a second)
CAP_S = 99.0                      # every "seconds since" column reads at most 99 s: the game's own "long ago or never" (bel_t, sm_bel, v02_took)
SAW_TAKER_R = 150.0               # the taker noticed in view within this of the item: he saw it taken (the old rule, game_senses_hunt.py 145)
EPS_S = 1e-6                      # (a clock difference this close to a respawn is at it: float sums of 0.025 s land a hair either side)

KINDS = ("mega", "red armor", "yellow armor", "green armor", "50 health", "25 health", "bubbles", "shards") + tuple(
    "weapon " + w for w in B.WEAPONS) + tuple("ammo " + w for w in B.WEAPONS) + tuple("dropped " + w for w in B.WEAPONS)
KIND = {k: i for i, k in enumerate(KINDS)}

STEP_KINDS = ("walk", "jump pad", "teleporter", "open jump", "other link")   # the first step's kind (a code of the column step_kind)

COLUMNS = (
    ("kind", "which kind the row is, a number of KINDS; -1 on a dropped-weapon row with nothing in it"),
    ("point", "the row's standing point: the route field's point nearest its place (Ways.nearest_point); -1 none"),
    ("mask", "1: the row exists (an item row always; a dropped-weapon row while he knows of one in it)"),
    ("worth", "what taking it would add to him now, capped as the game caps it: health or armor points (a group: by the members he "
              "believes up), rounds of ammunition (a weapon pad, an ammo box, a dropped weapon); 0 on the lightning gun's pad and a dropped "
              "one for a seat under NO_LG (3.0d-rr: taking it gives him nothing)"),
    ("lacks", "1: a weapon (pad or dropped) he does not have"),
    ("fwd", "its place from his feet along his facing, units"),
    ("left", "the same, to his left, units"),
    ("up", "the same, up, units"),
    ("dist", "straight distance from his feet to its place, units"),
    ("way_s", "seconds of way from his standing point to the row's (Ways.seconds); 1e9: no way (Ways' own)"),
    ("way_ok", "1: a way exists"),
    ("step_fwd", "the first step's direction along his facing (unit length in the level plane): toward the next standing point, or the "
                 "pad's plate or teleporter's entrance when the step takes one; toward the place itself where he stands on its point"),
    ("step_left", "the same, to his left"),
    ("step_kind", "the first step's kind, a number of STEP_KINDS"),
    ("seen_up", "1: in his view now (the sight rule for an item) and there (a group: a member seen there)"),
    ("seen_gone", "1: in his view now and not there (a group: members seen, none there)"),
    ("believed_taken", "1: he believes it taken (a group: every member)"),
    ("since_taken", "seconds since he believes it was taken, at most 99 (99: up as far as he knows); a group: the latest member's"),
    ("until_back", "seconds until he believes it is back (its respawn less since_taken); 0 when believed up (a group: when a member is)"),
    ("age", "seconds since he last had knowledge of it (saw its place, heard it taken or back, took it, told at a round's start), "
            "at most 99; a group: its freshest member's"),
    ("since_took", "seconds since he took it himself, at most 99 (99: not since the round began); a group: any member"),
    ("members_up", "how many of its members he believes up (a single item: 1 or 0)"),
    ("drop_left", "a dropped weapon: the seconds he believes it has left (known from its death, else the most it can have)"),
    ("drop_time_known", "a dropped weapon: 1 when he knows its time left (he perceived the death that left it)"),
)
COL = {name: k for k, (name, _) in enumerate(COLUMNS)}


def _kind_of(spec):
    """an item's kind (KINDS) from its definition (kind, value, respawn, cap or amount, label)"""
    kind, val, _, _, lab = spec
    if lab == "MH":
        return "mega"
    if lab == "RA":
        return "red armor"
    if lab == "YA":
        return "yellow armor"
    if lab == "GA":
        return "green armor"
    if kind == "hp":
        return {50: "50 health", 25: "25 health", 5: "bubbles"}[int(val)]
    if kind == "ar" and int(val) == 5:
        return "shards"
    if kind == "wp":
        return "weapon " + B.WEAPONS[int(val)]
    if kind == "am":
        return "ammo " + B.WEAPONS[int(val)]
    raise ValueError("an item of no kind: {!r}".format(spec))


def map_rows(game):
    """the item rows of a map, from the game's own tables: [dict(kind, members (item numbers), place [3], respawn, give)], in map
    order (a group at its first member's place in the order). A group's place: its member nearest the members' middle (as the small
    items' inputs place it, game_senses_hunt.py 59-63)"""
    group_of = {}
    for members in game.sm_places:
        ids = [game.sm_ids[m] for m in members]
        if len(ids) > 1 or game.item_def[ids[0]][1] == 5:
            for it in ids:
                group_of[it] = sorted(ids)
    rows, done = [], set()
    for it in range(game.nI):
        if it in done:
            continue
        ids = group_of.get(it, [it])
        done.update(ids)
        pos = np.asarray(game.item_pos, np.float64)[ids]
        place = pos[np.linalg.norm(pos - pos.mean(0), axis=1).argmin()]
        spec = game.item_def[it]
        rows.append(dict(kind=_kind_of(spec), members=list(ids), place=place.astype(np.float32), respawn=float(spec[2]),
                         give=float(spec[3])))
    return rows


class ItemRows:
    """the item rows of one game: the map's rows, each seat's belief of every item and of the dropped weapons, and the table"""

    def __init__(self, game):
        self.g = game
        n, nI = game.n, game.nI
        self.rows = map_rows(game)
        self.R = len(self.rows)
        self.now = np.zeros(n)                               # his clock a seat, at the frame last updated: the event list's (Events.ticked)
        self.tick = 0
        self.started = False                                 # (the first update: every item known up from then)
        self.taken_at = np.full((n, nI), -np.inf)            # when he believes it was taken (-inf: up)
        self.know_at = np.zeros((n, nI))                     # when he last had knowledge of it (set at the first update)
        self.took_at = np.full((n, nI), -np.inf)             # when he last took it himself
        self._pk = {}                                        # this frame's pickups: (taker, "item", item) or (taker, "drop", match, slot) -> perception
        self._heard_back = []                                # this frame's heard returns (item, living listeners)
        self.respawn = np.array([float(d[2]) for d in game.item_def], np.float64)
        D = B.DROP_MAX
        self.dk = np.zeros((n, D), bool)                     # he knows of a dropped weapon in the match's slot
        self.dk_time = np.zeros((n, D), bool)                # ... and its time left (he perceived the death)
        self.dk_t0 = np.zeros((n, D))                        # ... the clock time it was dropped (time known) or he learnt of it
        self.dk_pos = np.zeros((n, D, 3), np.float32)        # ... where he knows it
        self.dk_w = np.full((n, D), -1, np.int64)            # ... which weapon
        self.prev_dw = None
        self.prev_dt = None
        # the map's standing points and ways (the field a network's seat takes its ways from: ways_between.game_field)
        self.field = WB.game_field(game)
        self.ways = self.links = None
        self.row_point = np.full(self.R, -1, np.int64)
        if self.field is not None:
            import os
            name = os.path.splitext(os.path.basename(game.bsp_path))[0].lower()
            self.ways = WB.Ways(self.field, name)
            self.links = _LinkTable(self.field)
            self.row_point = np.asarray(self.ways.nearest_point(np.stack([r["place"] for r in self.rows])), np.int64).reshape(-1) \
                if self.R else np.zeros(0, np.int64)
        self.pads = np.asarray(game.pads, np.float32).reshape(-1, 3)
        self.row_kind = np.array([KIND[r["kind"]] for r in self.rows], np.int64)
        self.row_place = np.stack([r["place"] for r in self.rows]).astype(np.float32) if self.R else np.zeros((0, 3), np.float32)

    # ---------------------------------------------------------------- the clock
    def _clock(self, seats):
        """the game's clock of seats on the frame in play (the event list's, Events.now): the time of what the game tells this frame"""
        return np.asarray(EV.keeper(self.g).now(np.asarray(seats, np.int64)), np.float64)

    # ---------------------------------------------------------------- the one perception of a pickup (W-108)
    def pickup(self, i, it):
        """seat i took map item it this frame: the one perception of it, made at its first call (the event list's took() or this
        module's took(), whichever note_take calls first) and read by the other -> [(mate, seen, heard, t)]: t the time he has of it
        (seen: the frame's clock; heard only: the one believed time; NaN: not perceived)"""
        key = (int(i), "item", int(it))
        if key not in self._pk:
            self._pk[key] = self._perceive(int(i))
        return self._pk[key]

    def drop_pickup(self, i, pos):
        """seat i took the dropped weapon lying at pos this frame (the event list's took_drop): its one perception, as pickup(); the
        slot is the match's whose place is pos"""
        g = self.g
        m = int(i) // g.G
        same = np.nonzero((np.asarray(g.drop_pos[m], np.float32) == np.asarray(pos, np.float32)[None, :]).all(1))[0]
        key = (int(i), "drop", m, int(same[0]) if len(same) else -1)
        if key not in self._pk:
            self._pk[key] = self._perceive(int(i))
        return self._pk[key]

    @contextlib.contextmanager
    def _game_caches_kept(self):
        """the game's state as found after the hearing's reads: its PVS cache (game_senses_hearing._hear_ok: _pvs_key, _eye_clusters,
        _body_clusters) and the PVS's memo of leaves (pvs.Vis._memo, _tree: a cache of a pure function) put back"""
        g = self.g
        names = ("_pvs_key", "_eye_clusters", "_body_clusters")
        cache = {k: getattr(g, k) for k in names if hasattr(g, k)}
        pv = getattr(g, "pvs", None)
        memo, had_tree = getattr(pv, "_memo", None), hasattr(pv, "_tree")
        if pv is not None and memo is not None:
            pv._memo = dict(memo)
        try:
            yield
        finally:
            for k in names:
                if k in cache:
                    setattr(g, k, cache[k])
                elif hasattr(g, k):
                    delattr(g, k)
            if pv is not None:
                if memo is not None:
                    pv._memo = memo
                elif hasattr(pv, "_memo"):
                    del pv._memo
                if not had_tree and hasattr(pv, "_tree"):
                    del pv._tree

    def _perceive(self, i):
        """the mates of taker i: who saw or heard his pickup now (events.perceives, the one rule), and the time each has of it; one
        normal draw of SM_ITEM_SD seconds a mate who only heard it, from the match's dice, the believed time rounded to float32
        (the event list's rows are float32: the two hold the same number)"""
        g = self.g
        mates = [int(j) for j in g._mates(i)]
        with self._game_caches_kept():
            sh = [EV.perceives(g, j, i) for j in mates]
        clock = self._clock(mates)
        only = [k for k, (s, h) in enumerate(sh) if h and not s]
        err = float(B.SM_ITEM_SD) * g.dice_n("item rows heard time", [mates[k] for k in only]) if only else ()
        t = [float(clock[k]) if sh[k][0] else np.nan for k in range(len(mates))]
        for k, e in zip(only, err):
            t[k] = float(np.float32(clock[k] - e))
        return [(j, bool(s), bool(h), tk) for j, (s, h), tk in zip(mates, sh, t)]

    # ---------------------------------------------------------------- what the game tells it (one-line hooks in the game)
    def took(self, i, it):
        """note_take: seat i took item it (his pickup; its perception by his mates, pickup())"""
        self.pickup(i, it)

    def came_back(self, k, who, near):
        """note_respawn: item k came back in the match of seats `who`; `near` of them heard it (a dead one hears nothing)"""
        who = np.asarray(who, np.int64).reshape(-1)
        lis = who[np.asarray(near, bool).reshape(-1) & (np.asarray(self.g.hp)[who] > 0)]
        self._heard_back.append((int(k), lis))

    def new_round(self, done):
        """seats `done` begin a round (game_rounds_end._step_round_ends, where the old belief is cleared, after the event list's clock
        began again): every item up and known up, nothing taken by him, no dropped weapon known; what this frame told of the round
        that ended (pickups, returns heard) is dropped"""
        done = np.asarray(done, bool)
        if not done.any():
            return
        d = np.nonzero(done)[0]
        self.taken_at[d] = -np.inf
        self.know_at[d] = self._clock(d)[:, None]
        self.took_at[d] = -np.inf
        self.dk[d] = False
        self._pk = {k: v for k, v in self._pk.items() if not done[k[0]]}
        self._heard_back = [(k, lis[~done[lis]]) for k, lis in self._heard_back]

    def pro_start(self, m, seats):
        """match m begins from a recorded moment (game_rounds_end._pro_start): the seat that plays the pro who took an item knows when
        (v02_took, set there: the seconds since); the others know nothing of the items (believed up, as the old belief, with no
        knowledge)"""
        g = self.g
        seats = np.asarray(seats, np.int64)
        down = ~np.asarray(g.item_up[m], bool)
        clock = self._clock(seats)
        for s, c in zip(seats, clock):
            took = down & (np.asarray(g.v02_took[s]) < CAP_S)
            self.taken_at[s] = np.where(took, c - np.asarray(g.v02_took[s], np.float64), -np.inf)
            self.took_at[s] = np.where(took, self.taken_at[s], -np.inf)
            self.know_at[s] = np.where(took, self.taken_at[s], -np.inf)

    def told_taken(self, seats, it, since):
        """(a contest round's start, game_drills._contest_start) seats are told item it was taken `since` seconds ago"""
        seats = np.asarray(seats, np.int64)
        clock = self._clock(seats)
        self.taken_at[seats, int(it)] = clock - float(since)
        self.know_at[seats, int(it)] = clock

    def told_up(self, i, it):
        """(a jump run's start, game_jumps) seat i is told item it is there"""
        self.taken_at[int(i), int(it)] = -np.inf
        self.know_at[int(i), int(it)] = float(self._clock([int(i)])[0])

    # ---------------------------------------------------------------- the belief, a frame
    def update(self):
        """one frame of the belief (observe() calls it after the old belief's frame)"""
        g = self.g
        self.tick += 1
        self.now = np.asarray(EV.keeper(g).ticked(np.arange(g.n)), np.float64)     # (the frame just played: the event list's clock)
        if not self.started:
            self.know_at[:] = self.now[:, None]
            self.started = True
        for k, lis in self._heard_back:                       # heard coming back: up (before this frame's pickups: a respawn comes first)
            self._on_back(k, lis)
        for key, per in self._pk.items():
            if key[1] == "item":
                self._on_taken(key[0], key[2], per)
        self._drops_frame()
        self._pk, self._heard_back = {}, []
        if self.tick % LOOK_EVERY == 0:
            self._look()

    def _on_back(self, k, lis):
        """listeners lis heard item k come back"""
        self.taken_at[lis, k] = -np.inf
        self.know_at[lis, k] = self.now[lis]

    def _on_taken(self, i, it, per):
        """seat i took item it this frame; per: its perception by his mates (pickup()). He knows it exactly; a mate who saw it, exactly;
        a mate who only heard it, at his one believed time"""
        self.taken_at[i, it] = self.took_at[i, it] = self.know_at[i, it] = self.now[i]
        for j, seen, heard, t in per:
            if seen:
                self.taken_at[j, it] = self.now[j]
            elif heard:
                self.taken_at[j, it] = t
            else:
                continue
            self.know_at[j, it] = self.now[j]

    def sight(self, pos):
        """the sight rule for an item (the item slots' and the old belief's look): pos [k, 3] (the same places for every seat) or
        [n, k, 3] (a place a seat) -> [n, k] in his view cone, within BELIEF_SEE of his eye, and seen by the seat's own trace
        (SENSE_POINT, game/game_sense_trace.py _sense_sees): a thin line, the enemy sight's line test to the place (the student's); off,
        the 2-unit box ray clear to 24 units short of it"""
        g = self.g
        n = g.n
        pos = np.asarray(pos, np.float32)
        eye = g._eye(g.state).astype(np.float32)
        yaw, pitch = np.radians(g.yaw[:n]), np.radians(g.pitch[:n])
        view = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)], 1)
        to = (pos[None, :, :] if pos.ndim == 2 else pos) - eye[:, None, :]
        dist = np.linalg.norm(to, axis=2) + 1e-6
        d = (to / dist[..., None]).astype(np.float32)
        cone = (d * view[:, None, :]).sum(2) > g.fov()[2][:n, None]
        cand = cone & (dist < B.BELIEF_SEE)
        sees = np.zeros(cand.shape, bool)
        s, k = np.nonzero(cand)
        if len(s):
            target = pos[k] if pos.ndim == 2 else pos[s, k]
            sees[s, k] = g._sense_sees(s, eye[s], target, d[s, k], dist[s, k], B.BELIEF_SEE, box_call="md")
        return sees

    def _look(self):
        """the look at every item's place and every dropped weapon's (living seats)"""
        g = self.g
        n = g.n
        alive = np.asarray(g.hp[:n]) > 0
        if g.nI:
            seen = self.sight(g.item_pos) & alive[:, None]
            s, it = np.nonzero(seen)
            if len(s):
                up = np.asarray(g.item_up, bool)[s // g.G, it]
                since = self.now[s] - self.taken_at[s, it]
                resp = self.respawn[it]
                self.taken_at[s, it] = np.where(up, -np.inf, np.where(since >= resp - EPS_S, self.now[s] - resp / 2.0, self.taken_at[s, it]))
                self.know_at[s, it] = self.now[s]
        # the dropped weapons: the ones there (the truth) and the ones he knows of
        m = np.arange(n) // g.G
        dw = np.asarray(g.drop_w)[m]
        there = dw >= 0
        look = there | self.dk
        if look.any():
            pos = np.where(there[..., None], np.asarray(g.drop_pos, np.float32)[m], self.dk_pos)
            seen = self.sight(pos) & look & alive[:, None]
            gone = seen & ~there
            self.dk[gone] = False
            new = seen & there & ~self.dk
            self.dk[new], self.dk_time[new], self.dk_t0[new] = True, False, np.broadcast_to(self.now[:, None], new.shape)[new]
            fresh = seen & there
            self.dk_pos[fresh] = pos[fresh]
            self.dk_w[fresh] = dw[fresh]

    def _drops_frame(self):
        """the dropped weapons this frame: one taken forgotten by the taker and by those who perceived it taken (drop_pickup, the one
        perception the event list writes from); a new one known to those who perceived the death that left it; one whose believed time
        has run out forgotten"""
        g = self.g
        dw, dt = np.asarray(g.drop_w), np.asarray(g.drop_t, np.float64)
        if self.prev_dw is None:
            self.prev_dw, self.prev_dt = dw.copy(), dt.copy()
        new = (dw >= 0) & ((self.prev_dw < 0) | (dt > self.prev_dt + 1e-4) | (dw != self.prev_dw))
        for key, per in self._pk.items():
            if key[1] == "drop" and key[3] >= 0:
                knew = [key[0]] + [j for j, seen, heard, _ in per if seen or heard]
                self.dk[knew, key[3]] = False
        for m, j in zip(*np.nonzero(new)):
            members = g._seats(int(m))
            kn = np.asarray(g.drop_kn, bool)[members, j]
            self.dk[members, j] = kn
            self.dk_time[members, j] = kn
            self.dk_t0[members, j] = self.now[members] - (B.DROP_LIFE - dt[m, j])
            self.dk_pos[members, j] = g.drop_pos[m, j]
            self.dk_w[members, j] = dw[m, j]
        self.dk &= self._drop_left() > 0
        self.prev_dw, self.prev_dt = dw.copy(), dt.copy()

    def _drop_left(self):
        """[n, DROP_MAX] the seconds he believes each known dropped weapon has left"""
        return B.DROP_LIFE - (self.now[:, None] - self.dk_t0)

    # ---------------------------------------------------------------- the table
    def table(self, seats=None):
        """the item table of seats (default every seat) -> dict: "values" [seats, rows, columns] float64 (COLUMNS' order), "names"
        (the columns), and the same columns by name (arrays [seats, rows]). Rows: the map's item rows (self.R) then DROP_ROWS rows of
        the dropped weapons he knows of (the latest he learnt of, oldest first)"""
        g = self.g
        seats = np.arange(g.n) if seats is None else np.asarray(seats, np.int64).reshape(-1)
        S, R = len(seats), self.R + DROP_ROWS
        out = np.zeros((S, R, len(COLUMNS)), np.float64)
        pos = np.asarray(g.state[seats, :3], np.float64)
        yaw = np.radians(np.asarray(g.yaw, np.float64)[seats])
        cy, sy = np.cos(yaw), np.sin(yaw)
        m = seats // g.G
        now = self.now[seats]
        hp, ar = np.asarray(g.hp, np.float64)[seats], np.asarray(g.armor, np.float64)[seats]
        ammo, has = np.asarray(g.ammo, np.float64)[seats], np.asarray(g.has, bool)[seats]
        amax = np.asarray(B.AMMO_MAX, np.float64)
        no_lg = np.asarray(g.seat("NO_LG"), bool)[seats]    # (3.0d-rr) the lightning gun is never his: its pad and a dropped one are worth 0
        # ---- the item rows
        since = np.minimum(now[:, None] - self.taken_at[seats], CAP_S)              # [S, nI]
        b_up = since >= self.respawn[None, :] - EPS_S
        age = np.minimum(now[:, None] - self.know_at[seats], CAP_S)
        took = np.minimum(now[:, None] - self.took_at[seats], CAP_S)
        seen = self.sight(g.item_pos)[seats] if g.nI else np.zeros((S, 0), bool)
        truth = np.asarray(g.item_up, bool)[m]
        for r, row in enumerate(self.rows):
            ids = row["members"]
            o = out[:, r]
            o[:, COL["kind"]] = self.row_kind[r]
            o[:, COL["point"]] = self.row_point[r]
            o[:, COL["mask"]] = 1.0
            n_up = b_up[:, ids].sum(1)
            o[:, COL["members_up"]] = n_up
            o[:, COL["believed_taken"]] = n_up == 0
            o[:, COL["since_taken"]] = since[:, ids].min(1)
            o[:, COL["until_back"]] = np.where(n_up > 0, 0.0, (self.respawn[ids][None, :] - since[:, ids]).min(1))
            o[:, COL["age"]] = age[:, ids].min(1)
            o[:, COL["since_took"]] = took[:, ids].min(1)
            sn = seen[:, ids]
            o[:, COL["seen_up"]] = (sn & truth[:, ids]).any(1)
            o[:, COL["seen_gone"]] = sn.any(1) & ~(sn & truth[:, ids]).any(1)
            kind, val, _, give, _ = g.item_def[ids[0]]
            if kind in ("hp", "ar"):
                own = hp if kind == "hp" else ar
                amount = float(val) * (n_up if len(ids) > 1 else 1.0)
                o[:, COL["worth"]] = np.clip(float(give) - own, 0.0, amount)
            elif kind in ("wp", "am"):
                w = int(val)
                o[:, COL["worth"]] = np.clip(amax[w] - ammo[:, w], 0.0, float(give))
                if kind == "wp" and w == B.LG:
                    o[no_lg, COL["worth"]] = 0.0
                if kind == "wp":
                    o[:, COL["lacks"]] = ~has[:, w]
        if self.R:
            self._where(out[:, :self.R], pos, cy, sy, np.broadcast_to(self.row_place[None], (S, self.R, 3)))
            self._route(out[:, :self.R], seats, pos, cy, sy, np.broadcast_to(self.row_point[None], (S, self.R)),
                        np.broadcast_to(self.row_place[None], (S, self.R, 3)))
        # ---- the dropped weapons he knows of
        left = self._drop_left()[seats]
        known = self.dk[seats]
        order = np.argsort(np.where(known, self.dk_t0[seats], np.inf), axis=1, kind="stable")      # learnt earliest first
        count = known.sum(1)
        dpos = np.zeros((S, DROP_ROWS, 3), np.float32)
        dpt = np.full((S, DROP_ROWS), -1, np.int64)
        dmask = np.zeros((S, DROP_ROWS), bool)
        truth_w = np.asarray(g.drop_w)[m]
        dseen = self.sight(self._full_dpos())[seats] if known.any() else np.zeros(known.shape, bool)
        for k in range(DROP_ROWS):
            a = np.arange(S)
            # the k-th row: the (count - DROP_ROWS + k)-th known in learning order when he knows more than DROP_ROWS (the latest kept)
            idx = k + np.maximum(count - DROP_ROWS, 0)
            ok = idx < count
            j = order[a, np.minimum(idx, B.DROP_MAX - 1)]
            dmask[:, k] = ok
            o = out[:, self.R + k]
            w = self.dk_w[seats][a, j]
            ws = np.maximum(w, 0)
            o[:, COL["kind"]] = np.where(ok, KIND["dropped " + B.WEAPONS[0]] + ws, 0)
            o[:, COL["mask"]] = ok
            o[:, COL["worth"]] = np.where(ok & ~(no_lg & (ws == B.LG)),
                                          np.clip(amax[ws] - ammo[a, ws], 0.0, np.asarray(B.DROP_AMMO, np.float64)[ws]), 0.0)
            o[:, COL["lacks"]] = ok & ~has[a, ws]
            o[:, COL["drop_left"]] = np.where(ok, left[a, j], 0.0)
            o[:, COL["drop_time_known"]] = ok & self.dk_time[seats][a, j]
            o[:, COL["members_up"]] = ok
            there = ok & (truth_w[a, j] >= 0) & (truth_w[a, j] == w)
            o[:, COL["seen_up"]] = ok & dseen[a, j] & there
            o[:, COL["seen_gone"]] = ok & dseen[a, j] & ~there
            o[:, COL["since_taken"]] = np.where(ok, CAP_S, 0.0)
            o[:, COL["age"]] = np.where(ok, np.minimum(now - self.dk_t0[seats][a, j], CAP_S), 0.0)
            o[:, COL["since_took"]] = np.where(ok, CAP_S, 0.0)
            dpos[:, k] = self.dk_pos[seats][a, j]
        if dmask.any():
            if self.ways is not None:
                dpt = np.where(dmask, np.asarray(self.ways.nearest_point(dpos.reshape(-1, 3)), np.int64).reshape(S, DROP_ROWS), -1)
            sub = out[:, self.R:]
            self._where(sub, pos, cy, sy, dpos)
            self._route(sub, seats, pos, cy, sy, dpt, dpos)
            sub[:, :, COL["point"]] = dpt
        out[:, self.R:][~dmask] = np.where(np.isin(np.arange(len(COLUMNS)), (COL["point"], COL["kind"])), -1.0, 0.0)   # (no row: kind and point -1)
        res = dict(values=out, names=tuple(c for c, _ in COLUMNS), rows=self.R, drop_rows=DROP_ROWS)
        for c, k in COL.items():
            res[c] = out[:, :, k]
        return res

    def _full_dpos(self):
        g = self.g
        m = np.arange(g.n) // g.G
        tw = np.asarray(g.drop_w)[m]
        return np.where((tw >= 0)[..., None], np.asarray(g.drop_pos, np.float32)[m], self.dk_pos)

    @staticmethod
    def _where(o, pos, cy, sy, place):
        """columns fwd, left, up, dist of rows o [S, k, C] at places [S, k, 3] from his feet pos [S, 3] along his facing"""
        d = np.asarray(place, np.float64) - pos[:, None, :]
        o[:, :, COL["fwd"]] = cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]
        o[:, :, COL["left"]] = -sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]
        o[:, :, COL["up"]] = d[..., 2]
        o[:, :, COL["dist"]] = np.linalg.norm(d, axis=2)

    def _route(self, o, seats, pos, cy, sy, point, place):
        """columns way_s, way_ok, step_fwd, step_left, step_kind of rows o [S, k, C] whose standing points are point [S, k] (-1 none)"""
        S, k = point.shape
        if self.ways is None:
            o[:, :, COL["way_s"]] = WB.NO_WAY
            return
        a = np.asarray(self.ways.nearest_point(pos.astype(np.float32)), np.int64).reshape(-1)        # his standing point
        aa = np.broadcast_to(a[:, None], (S, k))
        b = np.maximum(point, 0)
        secs = np.where(point >= 0, self.ways.T[b, aa], WB.NO_WAY).astype(np.float64)
        nxt = np.where(point >= 0, self.ways.step[b, aa].astype(np.int64), -1)
        o[:, :, COL["way_s"]] = secs
        o[:, :, COL["way_ok"]] = secs < WB.NO_WAY / 10
        via, move, jlink, _ = self.links.look(aa.reshape(-1), nxt.reshape(-1))
        via, move, jlink = via.reshape(S, k, 3), move.reshape(S, k), jlink.reshape(S, k)
        has_via = ~np.isnan(via[..., 0])
        is_pad = np.zeros((S, k), bool)
        if has_via.any() and len(self.pads):
            is_pad[has_via] = (np.linalg.norm(via[has_via][:, None, :] - self.pads[None], axis=2) < 1.0).any(1)
        code = np.where(jlink >= 0, 3, np.where(has_via & is_pad, 1, np.where(has_via, 2, np.where(move, 4, 0))))
        o[:, :, COL["step_kind"]] = np.where(nxt >= 0, code, 0)
        nodes = np.asarray(self.field.nodes, np.float64)
        target = np.where((nxt >= 0)[..., None], nodes[np.maximum(nxt, 0)], np.asarray(place, np.float64))
        target = np.where(has_via[..., None], via.astype(np.float64), target)
        d = target - pos[:, None, :]
        f = cy[:, None] * d[..., 0] + sy[:, None] * d[..., 1]
        lft = -sy[:, None] * d[..., 0] + cy[:, None] * d[..., 1]
        norm = np.hypot(f, lft) + 1e-6
        o[:, :, COL["step_fwd"]] = f / norm
        o[:, :, COL["step_left"]] = lft / norm


def counts(game):
    """the rows a map by kind: {kind: count}, the item rows' total and the map's items"""
    rows = map_rows(game)
    by = {}
    for r in rows:
        by[r["kind"]] = by.get(r["kind"], 0) + 1
    return dict(rows=len(rows), items=int(game.nI), by_kind=by, groups=[len(r["members"]) for r in rows if len(r["members"]) > 1])


__all__ = ["ItemRows", "map_rows", "counts", "KINDS", "KIND", "COLUMNS", "COL", "STEP_KINDS", "DROP_ROWS", "LOOK_EVERY", "CAP_S"]
