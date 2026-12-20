"""The list of what each player perceived this game (docs/design/TABLES.md section 6, decided 12-09: WORKLOG.csv W-085, W-091, W-092):
per seat, the last 256 events in the order they happened, kept for the whole game (a death does not clear it; a new game does), each
written once, when he perceives it, with what his senses give him of it today. This module keeps the list; the game tells it what
happened through one-line calls at the places where the game already knows the thing (W-101):

    game/game_senses_hunt.py   note_take          a pickup of a map item (his own; the enemy's, by the pickup's sense rule)
                               _v02_round         a new round (a new game): the seats' lists cleared
    game/game_weapons.py       _drops_step        a dropped weapon picked up
    game/game_rounds.py        _step_respawns_and_deaths   a death and the frag (the step's own kill weapon); a fall out of the map
    game/game_senses_hearing.py  hear, _hear, note_shots    the enemy heard (or his shot or its line seen) this frame
    game/game_senses.py        _step_sight_and_hearing      the frame's end: meetings opened and closed, from his sight and hearing

The game's server plays the same game methods (server/seat.py calls note_take, _hear, hear, note_shots, _v02_round and
_step_sight_and_hearing); its deaths and dropped weapons are its own code's (see the report of W-101).

What a row holds (one float32 row of COLUMNS; NaN: nothing known or not this kind's column):

    kind         MEETING, FRAG (he fragged the enemy), DEATH (he died, by any cause), ENEMY_TOOK (the enemy took an item he saw or
                 heard), TOOK (he took the mega, an armor or a 50 health), TOOK_WEAPON (he took a weapon he did not hold), ENEMY_DIED
                 (the enemy died by himself: his own weapon, lava, slime, a fall, out of the map; the game announces every death to both
                 players, so it is written always, also while he is dead; a death the enemy got from him is his FRAG)
    t            the game's clock when it happened as he perceived it (seconds of the game; never changes): exact for all but the
                 enemy's pickup only heard, whose t is his one believed time of it (the true time less one normal draw of SM_ITEM_SD
                 seconds, drawn once by the item rows, game/item_rows.py ItemRows.pickup, and held to the bit as that item's believed
                 taken time there too: decided W-108, "no need to double count it, one error"); so t may be a little out of order
    x, y, z      the place on the map: a meeting's, where he perceived the enemy at its start; a pickup's, the item's place when seen
                 or his own, where the pickup sound put it when heard (NaN when no sound places it); a frag's and a death's, his own;
                 the enemy's death by himself, the enemy's place when he perceived the death by the game's rule for it (_death_seen,
                 game_senses_hearing.py: he has him in view, or is within earshot where the game sends the enemy's sounds; alive), else
                 NaN
    score        his frags less the enemy's, then (after the game's own rule for the death: a death by his own hand or the world
                 takes a point off the dead in a game, game_rounds.py _step_respawns_and_deaths)
    seen         1 seen, 0 only heard (an enemy's pickup; a meeting: at its start)
    item         a pickup's kind as far as he could tell: ITEM_MEGA, ITEM_RED, ITEM_YELLOW, ITEM_GREEN, ITEM_ARMOR (an armor heard: the
                 sound does not tell yellow from green), ITEM_H50, ITEM_WEAPON
    weapon       the weapon (index of WEAPONS): a weapon taken (NaN for an enemy's weapon only heard), a frag's or death's weapon (the
                 step's kill weapon; NaN for a death the enemy did not deal: the game books no weapon for its own hand or the world),
                 a meeting's enemy weapon at his first sight of him in it (NaN if never seen)
    cause        a death's (DEATH, FRAG, ENEMY_DIED), from the game's own values for it: CAUSE_ENEMY (the killer the other seat),
                 CAUSE_HIMSELF (the game's killer the dead himself: his own rocket, grenade, plasma), CAUSE_WORLD (no killer: lava,
                 slime, a fall's damage; the game does not tell these apart), CAUSE_FELL (out of the map: the game's own path for it)
    open         a meeting: 1 while it is open, 0 once closed
    end_x, end_y, end_z   a meeting: where he last perceived the enemy in it (NaN while open or never placed)
    seen_any     a meeting: he saw the enemy at some time in it (written at its close)
    lasted       a meeting: seconds from its first to its last perception of the enemy (written at its close)
    dealt, taken a meeting: the damage he dealt the enemy and the enemy dealt him from its first frame to its close (dmg_on, the game's
                 own book of damage by attacker and victim)
    own_h, own_a a meeting: his own health and armor at its start
    en_h, en_a, en_sd_h, en_sd_a   a meeting: his belief of the enemy's health and armor at its start, and their spreads (es_h, es_a,
                 es_vh, es_va: the game's own belief, game/game_senses_hunt.py _es_*)
    t_known      the game's clock from which he knows it: the true time for his own pickups, frags and deaths; the true time plus his
                 reaction delay as the game's own inputs have it (game/game_hand.py _evd) for what his senses told him of the enemy
                 (meetings, the enemy's pickups; a heard pickup's too: its true time, not its believed t)

**The one later write.** A meeting's row is written when it opens; its end columns (open, end place, seen_any, lasted, dealt, taken,
and the weapon when he first saw the enemy only after it opened) are written once, when it closes. No other row is ever written again.

**A dead player perceives nothing** (W-086's finding; decided W-108, for this list and the item rows alike): a seat whose health is 0
or less (dead, waiting to respawn) gets no meeting mark and no enemy pickup; his own frag (a rocket landing after his death) and his
death are written.

**One perception of a pickup** (W-108): who saw or heard the enemy's pickup is decided once, by perceives() below, and kept by the item
rows (ItemRows.pickup, drop_pickup) with the one believed time of a heard one; this list writes from it and the item rows' belief
takes it, whichever of the two is called first.

Built for duels (two seats a group); the keeper refuses a larger group. Read a seat's list with read(): rows oldest first, a mask of
the rows he knows by now, and the seconds ago and the place from him now computed at that moment."""
import numpy as np

from game_base3 import DT, S, MOVE, WEAPONS  # noqa: F401

MEET_GAP = S.MEET_GAP                  # seconds of neither sight nor sound of the enemy that close a meeting, and that must pass before one opens
ROWS = 256                             # the list's length (decided W-092): the oldest row falls off past it

MEETING, FRAG, DEATH, ENEMY_TOOK, TOOK, TOOK_WEAPON, ENEMY_DIED = range(7)
KINDS = ("meeting", "frag", "death", "enemy took", "took", "took weapon", "the enemy died by himself")
CAUSE_ENEMY, CAUSE_HIMSELF, CAUSE_WORLD, CAUSE_FELL = range(4)
CAUSES = ("the enemy", "his own hand", "the world", "out of the map")
ITEM_MEGA, ITEM_RED, ITEM_YELLOW, ITEM_GREEN, ITEM_ARMOR, ITEM_H50, ITEM_WEAPON = range(7)
ITEMS = ("mega", "red armor", "yellow armor", "green armor", "an armor (yellow or green)", "50 health", "weapon")
COLUMNS = ("kind", "t", "x", "y", "z", "score", "seen", "item", "weapon", "open", "end_x", "end_y", "end_z", "seen_any", "lasted",
           "dealt", "taken", "own_h", "own_a", "en_h", "en_a", "en_sd_h", "en_sd_a", "t_known", "cause")
C = {name: k for k, name in enumerate(COLUMNS)}
NC = len(COLUMNS)
_SOUND_ITEM = {0: ITEM_MEGA, 1: ITEM_RED, 2: ITEM_ARMOR, 3: ITEM_WEAPON}     # the pickup sound's kinds (_hear(0, .., kind))


class Unkept:
    """(W-243) the lists and the item rows where nothing reads them (the game's training_books False: the server): every call does
    nothing and answers None; nothing of the game's play reads either (they are the student's rows, game/item_rows.py)"""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _nothing


def _nothing(*a, **k):
    return None


UNKEPT = Unkept()


def keeper(env):
    """the game's list keeper, made at its first use; none (UNKEPT) where the game keeps no training books (W-243)"""
    if not env.__dict__.get("training_books", True):
        return UNKEPT
    k = env.__dict__.get("events_kept")
    if k is None:
        k = env.__dict__["events_kept"] = Events(env)
    return k


def item_of(spec):
    """a map item's kind in the list, or None for the items the list does not write (small health, shards, bubbles, ammo, packs)"""
    kind, val, _, _, lab = spec
    if lab == "MH":
        return ITEM_MEGA
    if lab == "RA":
        return ITEM_RED
    if lab == "YA":
        return ITEM_YELLOW
    if lab == "GA":
        return ITEM_GREEN
    if kind == "wp":
        return ITEM_WEAPON
    if kind == "hp" and int(val) == 50:
        return ITEM_H50
    return None


def perceives(env, j, i):
    """(seen, heard) of seat j of seat i's pickup this frame: THE rule, the one used by the event list and the item rows alike (the game's
    own for a pickup, note_take's, game_senses_hunt.py: he has i noticed in view, _sees; or i is within his event reach where the game
    sends i's sounds, _evt_reach and _hear1). Nothing while j is dead, waiting to respawn (decided W-108: a dead player hears and sees
    nothing), nothing in a round alone on the map (MOVE)"""
    if env.hp[j] <= 0 or int(env.kind[env._match_of(i)]) == MOVE:
        return False, False
    seen = bool(env._sees(j, i))
    heard = bool(np.linalg.norm(env.state[j, :3] - env.state[i, :3]) < float(np.asarray(env._evt_reach(j)))) and bool(env._hear1(j, i))
    return seen, heard


def _sound_kind(spec):
    """the pickup sound's kind for a map item, as the game makes it (game_step.py _items_pickups, server/seat.py pickup): 0 mega, 1 red
    armor, 2 another armor, 3 a weapon; None: no sound (health, shards, ammo)"""
    kind, _, _, _, lab = spec
    if lab in ("MH", "RA", "YA", "GA") or kind == "wp":
        return 0 if lab == "MH" else 1 if lab == "RA" else 2 if kind == "ar" else 3
    return None


class Events:
    """the lists of every seat of one game (see the module's text)"""

    def __init__(self, env):
        if int(env.G) != 2:
            raise ValueError("the event list is built for duels (two seats a group); this game has {}".format(int(env.G)))
        n = int(env.n)
        self.env = env
        self.n = n
        self.rows = np.full((n, ROWS, NC), np.nan, np.float32)
        self.count = np.zeros(n, np.int64)                # rows written since the list began (the row k lies at k % ROWS)
        self.t0 = np.zeros(n, np.float64)                 # the game's clock at the list's start
        self.fr = np.full(n, -1, np.int64)                # frames ticked since the list's start, less one: the frame in play is fr + 1
        self.gap = max(1, int(round(MEET_GAP / DT)))      # frames of neither that close a meeting
        # the meeting in progress, per seat
        self.m_row = np.full(n, -1, np.int64)             # its row (absolute), -1 none
        self.m_first = np.zeros(n, np.int64)              # the frame of its first perception
        self.m_last = np.full(n, -(10 ** 9), np.int64)    # the frame of the last perception of the enemy
        self.m_seen = np.zeros(n, bool)
        self.m_w = np.full(n, -1, np.int64)               # the enemy's weapon at his first sight in it
        self.m_dmg = np.zeros((n, 2), np.float64)         # dealt, taken
        self.m_place = np.full((n, 3), np.nan, np.float32)  # the last perceived place of the enemy
        # this frame's marks from hearing and the shots (sensed), and the books read once a frame
        self.mark = np.zeros(n, bool)
        self.mark_place = np.full((n, 3), np.nan, np.float32)
        self.had = np.array(env.has[:n], bool, copy=True)  # the weapons each held at the end of the frame before
        self.dmg_prev = self._dmg_now()

    # ------------------------------------------------------------------ the clock and the rows
    def now(self, i):
        """the game's clock of seat(s) i on the frame in play"""
        return self.t0[i] + (self.fr[i] + 1) * DT

    def _enemy(self, i):
        return int(self.env.others[i, 0])

    def _delay_s(self, i):
        """his reaction delay now, as the game's own inputs of what he senses have it (game_hand._evd: _sight_delay_rows into
        _delay_history_frames, set by observe()); before the first observe(), his reaction frames"""
        env = self.env
        H, R = getattr(env, "_delay_history_frames", None), getattr(env, "_sight_delay_rows", None)
        if H is not None and R is not None and len(np.atleast_1d(R)) == self.n:
            return float(H - 1 - int(np.atleast_1d(R)[i])) * DT
        rf = env.react_frames if env.react_seat is None else env.react_seat[i]
        return float(rf) * DT

    def ticked(self, i):
        """the game's clock of seat(s) i on the frame last ticked (after the frame's end: the frame just played; equal to now() of the
        same frame before its end)"""
        return self.t0[i] + self.fr[i] * DT

    def _write(self, i, kind, place=None, sensed=False, t=None, **cols):
        """a new row of seat i: its common columns, cols by name; t: the time he believes it happened (a heard pickup's, drawn once by
        the item rows), else the frame's clock; returns its absolute index"""
        env = self.env
        k = int(self.count[i])
        r = self.rows[i, k % ROWS]
        r[:] = np.nan
        now = float(self.now(i))
        r[C["kind"]] = kind
        r[C["t"]] = now if t is None else t
        if place is not None:
            r[C["x"]:C["z"] + 1] = place
        r[C["score"]] = float(env.frags_r[i]) - float(env.frags_r[self._enemy(i)])
        for name, v in cols.items():
            r[C[name]] = v
        r[C["t_known"]] = now + (self._delay_s(i) if sensed else 0.0)    # (when he came to know it: the true moment plus his delay)
        self.count[i] = k + 1
        return k

    # ------------------------------------------------------------------ the game's calls
    def took(self, i, it):
        """seat i took map item it (note_take). His own row: the mega, an armor (not shards), 50 health, a weapon he did not hold. The
        enemy's row when he saw or heard it (the one perception of the pickup, kept by the item rows: ItemRows.pickup, by perceives()
        below): the kind as far as he could tell (seen: the item; heard: the pickup sound's kind, or for 50 health, which makes no
        sound, the stack belief's rule, which knows the item), the place (seen: the item's; heard: where the sound put it, the pickup
        sound of this frame, snd_pos; 50 health heard: none), the time (seen: exact; heard: his one believed time, the same value the
        item's row holds as its believed taken time)"""
        env = self.env
        i, it = int(i), int(it)
        spec = env.item_def[it]
        item = item_of(spec)
        if item is None:
            return
        pos = np.asarray(env.item_pos[it], np.float32)
        if item == ITEM_WEAPON:
            w = int(spec[1])
            if not self.had[i, w]:
                self._write(i, TOOK_WEAPON, pos, item=ITEM_WEAPON, weapon=w)
                self.had[i, w] = True
        else:
            self._write(i, TOOK, pos, item=item)
        snd = _sound_kind(spec)
        for j, seen, heard, t in env.item_rows.pickup(i, it):
            if seen:
                self._write(j, ENEMY_TOOK, pos, sensed=True, seen=1.0, item=item, weapon=float(spec[1]) if item == ITEM_WEAPON else np.nan)
            elif heard:
                place = env.snd_pos[j, 0] if (snd is not None and env.snd_t[j, 0] <= 0.0) else None
                self._write(j, ENEMY_TOOK, place, sensed=True, t=t, seen=0.0, item=_SOUND_ITEM[snd] if snd is not None else item)

    def took_drop(self, i, w, pos):
        """seat i took a dropped weapon w lying at pos (_drops_step): his row if he did not hold it; the enemy's, seen (which weapon,
        where; exact) or heard (a weapon, where the sound put it; his one believed time), by the one perception of the pickup
        (ItemRows.drop_pickup)"""
        env = self.env
        i, w = int(i), int(w)
        pos = np.asarray(pos, np.float32)
        if not self.had[i, w]:
            self._write(i, TOOK_WEAPON, pos, item=ITEM_WEAPON, weapon=w)
            self.had[i, w] = True
        for j, seen, heard, t in env.item_rows.drop_pickup(i, pos):
            if seen:
                self._write(j, ENEMY_TOOK, pos, sensed=True, seen=1.0, item=ITEM_WEAPON, weapon=w)
            elif heard:
                place = env.snd_pos[j, 0] if env.snd_t[j, 0] <= 0.0 else None
                self._write(j, ENEMY_TOOK, place, sensed=True, t=t, seen=0.0, item=ITEM_WEAPON)

    def death(self, v, killer, weapon, fell=False):
        """seat v died: the step's killer (-1: the world; v: himself) and kill weapon (-1: none); fell: out of the map (the game's own
        path for it). His death row at his own place; the killer's frag row at the killer's place; a death the other did not deal,
        the other's ENEMY_DIED row, always (the game announces it), placed only where he perceived it by the game's rule for a
        death (_death_seen) and is alive. Called after the game's score rule for the death"""
        env = self.env
        v, killer, weapon = int(v), int(killer), int(weapon)
        by_enemy = killer >= 0 and killer != v
        cause = CAUSE_ENEMY if by_enemy else CAUSE_FELL if fell else CAUSE_HIMSELF if killer == v else CAUSE_WORLD
        w = float(weapon) if (by_enemy and weapon >= 0) else np.nan
        self._write(v, DEATH, np.asarray(env.state[v, :3], np.float32), weapon=w, cause=cause)
        if by_enemy:
            self._write(killer, FRAG, np.asarray(env.state[killer, :3], np.float32), weapon=w, cause=cause)
            return
        for j in env._mates(v):
            seen = env.hp[j] > 0 and bool(env._death_seen(int(j), v, killer))
            self._write(int(j), ENEMY_DIED, np.asarray(env.state[v, :3], np.float32) if seen else None, cause=cause)

    def sensed(self, lis, src, place=None):
        """listeners lis heard their enemy src this frame (hear(): an event sound, not a weapon's hum alone; _hear: a pickup, a shot, a
        jump, a teleport) or noted his shot (note_shots: in view or within earshot; a rail or lightning line seen); place: where the
        sound put him (None: no place). A meeting's mark for the frame's end; nothing for a dead listener"""
        lis = np.atleast_1d(np.asarray(lis, np.int64))
        if not len(lis):
            return
        ok = self.env.hp[lis] > 0
        lis = lis[ok]
        self.mark[lis] = True
        if place is not None:
            p = np.asarray(place, np.float32).reshape(-1, 3)[ok]
            self.mark_place[lis] = p

    def clear(self, done):
        """a new round for these seats (_v02_round): their lists start empty, the clock at the round's start (round_t; 0 where unset)"""
        env = self.env
        d = np.nonzero(np.asarray(done, bool)[:self.n])[0]
        if not len(d):
            return
        self.rows[d] = np.nan
        self.count[d] = 0
        rt = np.asarray(env.round_t, np.float64)[d // 2]
        self.t0[d] = np.where(np.isfinite(rt) & (rt < 1e8), rt, 0.0)
        self.fr[d] = -1
        self.m_row[d] = -1
        self.m_last[d] = -(10 ** 9)
        self.m_seen[d] = False
        self.m_w[d] = -1
        self.m_dmg[d] = 0.0
        self.m_place[d] = np.nan

    def _dmg_now(self):
        """the game's book of damage: [n, 2] what each dealt his enemy and what the enemy dealt him (dmg_on, by attacker and victim's
        place in the group)"""
        env = self.env
        ar = np.arange(self.n)
        en = np.asarray(env.others[:self.n, 0], np.int64)
        return np.stack([np.asarray(env.dmg_on[ar, env.slot[en]], np.float64), np.asarray(env.dmg_on[en, env.slot[ar]], np.float64)], 1)

    def tick(self):
        """the frame's end (_step_sight_and_hearing, after sight): he perceives the enemy this frame when he has him noticed in view
        (acq2), heard him by the sight phase's own hearing (seen2 at 0: a footstep or a jump placed), or one of the frame's marks
        (sensed). A meeting opens on such a frame after MEET_GAP seconds of neither, and closes after MEET_GAP seconds of neither"""
        env = self.env
        n = self.n
        ar = np.arange(n)
        en = np.asarray(env.others[:n, 0], np.int64)
        alive = np.asarray(env.hp[:n]) > 0
        seen = np.asarray(env.acq2[:n, 0], bool) & alive
        placed = (np.asarray(env.seen2[:n, 0]) <= 0.0) & alive        # noticed, or heard and placed by the sight phase (HEAR_FIX)
        p = seen | placed | (self.mark & alive)
        place = np.where(placed[:, None], np.asarray(env.known2[:n, 0], np.float32), self.mark_place)
        dnow = self._dmg_now()
        inc = np.maximum(dnow - self.dmg_prev, 0.0)                    # (the book is set back at a life's start: only its rises count)
        self.dmg_prev = dnow
        cur = self.fr + 1
        lost = (self.m_row >= 0) & (self.m_row < self.count - ROWS)    # (an open meeting's row fallen off the list: nothing to close)
        self.m_row[lost] = -1
        was_open = self.m_row >= 0
        self.m_dmg[was_open] += inc[was_open]
        for i in np.nonzero(p & ~was_open)[0]:                         # meetings opening
            e = int(en[i])
            sl = int(env.slot[e])
            w = int(env.weapon[e]) if seen[i] else -1
            k = self._write(int(i), MEETING, place[i], sensed=True, seen=float(seen[i]), weapon=float(w) if w >= 0 else np.nan, open=1.0,
                            own_h=float(env.hp[i]), own_a=float(env.armor[i]), en_h=float(env.es_h[i, sl]), en_a=float(env.es_a[i, sl]),
                            en_sd_h=float(np.sqrt(max(float(env.es_vh[i, sl]), 0.0))), en_sd_a=float(np.sqrt(max(float(env.es_va[i, sl]), 0.0))))
            self.m_row[i], self.m_first[i], self.m_seen[i], self.m_w[i] = k, cur[i], bool(seen[i]), w
            self.m_dmg[i] = inc[i]
            self.m_place[i] = np.nan
        on = p & (self.m_row >= 0)
        self.m_last[on] = cur[on]
        self.m_seen[on] |= seen[on]
        first_w = on & seen & (self.m_w < 0)
        self.m_w[first_w] = np.asarray(env.weapon, np.int64)[en[first_w]]
        has_place = on & np.isfinite(place).all(1)
        self.m_place[has_place] = place[has_place]
        for i in np.nonzero((self.m_row >= 0) & ~p & (cur - self.m_last >= self.gap))[0]:     # meetings closing
            r = self.rows[i, int(self.m_row[i]) % ROWS]
            r[C["open"]] = 0.0
            r[C["end_x"]:C["end_z"] + 1] = self.m_place[i]
            r[C["seen_any"]] = float(self.m_seen[i])
            r[C["lasted"]] = float(self.m_last[i] - self.m_first[i]) * DT
            r[C["dealt"]], r[C["taken"]] = self.m_dmg[i]
            if np.isnan(r[C["weapon"]]) and self.m_w[i] >= 0:
                r[C["weapon"]] = float(self.m_w[i])
            self.m_row[i] = -1
        self.had = np.array(env.has[:n], bool, copy=True)
        self.mark[:] = False
        self.mark_place[:] = np.nan
        self.fr += 1

    # ------------------------------------------------------------------ reading
    def read(self, seats=None):
        """the lists of seats (default all) as arrays, at the frame last ticked: rows [m, ROWS, NC] in the order written, which is the
        order perceived, oldest first, never sorted by t (a heard pickup's t is his believed time and may lie a little before or after
        its neighbours'; NaN past the last), mask [m, ROWS] (a row that exists and that he knows by now: t_known), ago [m, ROWS] (seconds
        since t, at least 0: a believed time may lie a moment ahead of the clock), and the places from him now, turned to his facing
        (forward, left, up; units): rel [m, ROWS, 3] for x, y, z and rel_end for end_x, end_y, end_z (NaN where no place)"""
        env = self.env
        s = np.arange(self.n) if seats is None else np.atleast_1d(np.asarray(seats, np.int64))
        cnt = self.count[s]
        base = np.where(cnt > ROWS, cnt % ROWS, 0)
        idx = (base[:, None] + np.arange(ROWS)[None, :]) % ROWS
        exists = np.arange(ROWS)[None, :] < np.minimum(cnt, ROWS)[:, None]
        rows = self.rows[s[:, None], idx]
        rows = np.where(exists[:, :, None], rows, np.nan).astype(np.float32)
        now = self.ticked(s)                                           # (the frame last ticked)
        mask = exists & (rows[:, :, C["t_known"]] <= now[:, None] + 0.5 * DT)     # (half a frame: the clock is kept in float32)
        ago = np.maximum(now[:, None] - rows[:, :, C["t"]], 0.0).astype(np.float32)
        yaw = np.radians(np.asarray(env.yaw, np.float64)[s])
        cy, sy = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        me = np.asarray(env.state[s, :3], np.float64)

        def turned(a, b, c):
            d = rows[:, :, a:c + 1].astype(np.float64) - me[:, None, :]
            return np.stack([cy * d[:, :, 0] + sy * d[:, :, 1], -sy * d[:, :, 0] + cy * d[:, :, 1], d[:, :, 2]], 2).astype(np.float32)
        return dict(rows=rows, mask=mask, ago=np.where(exists, ago, np.nan).astype(np.float32),
                    rel=turned(C["x"], C["y"], C["z"]), rel_end=turned(C["end_x"], C["end_y"], C["end_z"]))
