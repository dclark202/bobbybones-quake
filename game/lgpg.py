"""(3.0e, card 1) Games without the lightning gun and the plasma gun: for a seat whose per-player LG_PG_IN_GAME is off, or in a round
drawn to be played without them (NO_LG_PG_P, both seats), the lightning gun, the plasma gun, their pads and their ammo boxes do not
exist. Methods of the game (DuelEnv).

What "do not exist" means is what a map without them gives (Lost World has no railgun pad; the game makes a map's items from its
entities, game_setup_arena._setup_items): no item of theirs is in the map's lists, so
- he cannot take them: their pads and boxes are not touched by him (game_step._step_pickups) and a dropped lightning or plasma gun is
  not his to take (game_weapons._drops_step); he never owns them: a spawn, a pro start and a seat given a save whose value is off
  have them taken out (lgpg_strip);
- his inputs: the nearest lightning gun's and plasma gun's slots read 0, as a slot of a kind the map has not (_item_blocks); a
  dropped one is not seen (_in_dropped_weapon); their pads' coming back is not heard (note_respawn);
- his targets: "the lightning gun" leads nowhere (no route goal: _trip_goal gives -1), as on a map without it; with it the way's
  inputs, the movement network's way and the fight lever's target rows; the brain's lesson of the landmark nearest the enemy leaves it
  out (game_truth);
- his belief of the items: what the inputs read of it is the above (his belief's clock of a lightning pad is read by nothing once it
  has no route goal; "since he took each item" reads 1 for a kind he cannot take, as for a kind the map has not).
The grenade launcher and the shotgun stay. Nothing is dealt. The round's draw is on its own random stream, made at every round's start
whatever the chance (at 0 nothing else of the game changes)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, S, LG, PG, MG, ...)

LGPG = (LG, PG)                                              # the two weapons
# (3.0e) the weapon readouts a seat, by kind of round (0: the real game, 1: without lightning and plasma): its columns. Diagnostic only,
# never paid. Counted on the frames he is alive and not waiting to respawn, in a match of a normal kind
WS_ALIVE = 0                                                 # frames alive
WS_HAND, WS_SHOTS, WS_HITS, WS_FRAGS = 1, 1 + NW, 1 + 2 * NW, 1 + 3 * NW     # + weapon: frames in hand, shots, hits, frags
WS_OWN_RG = 1 + 4 * NW                                       # frames owning the railgun with a slug or more
WS_FAR = WS_OWN_RG + 1                                       # frames with the enemy noticed in view beyond 768 units while owning a loaded
WS_FAR_LG = WS_FAR + 1                                       # railgun or rocket launcher; and of them, the lightning gun in his hand
WS_TGT_LG, WS_TGT_RG = WS_FAR_LG + 1, WS_FAR_LG + 2         # frames his target is the lightning gun, the railgun
WS_CHOICE, WS_CHOICE_LG, WS_CHOICE_RG = WS_FAR_LG + 3, WS_FAR_LG + 4, WS_FAR_LG + 5   # his target changed to one (any, LG, RG)
# (3.0e, card 18: never paid) per weapon: frames his trigger fires it (held, the weapon in hand and ready: a shot leaves) with the enemy
# noticed in view, and of them those that fire with the crosshair off the point (judged at the view the shot leaves with: _weapon_split_aim);
# its shots, and of them those fired within one frame of the crosshair crossing onto the point (a crossing at the view of the frame before
# the shot, the shot's own, or the frame after)
WS_TRIG = WS_FAR_LG + 6
WS_TRIG_OFF = WS_TRIG + NW
WS_XSHOT = WS_TRIG_OFF + NW
WS_XCROSS = WS_XSHOT + NW
# (3.0e; the review's F-13) his target readings (the frames the game read his target: intent_live), of them the lightning gun and the
# railgun; his target changes (one life, from a target to another or to none: the checks' own rule, checks/view_readouts.py)
WS_LIVE = WS_XCROSS + NW
WS_LIVE_LG, WS_LIVE_RG, WS_TCHG = WS_LIVE + 1, WS_LIVE + 2, WS_LIVE + 3
# (3.0e, change 19) his target readings by target (one column each of INTENTS): what he reads instead where a target is masked
WS_LIVE_T = WS_LIVE + 4
WS_N = WS_LIVE_T + len(INTENTS)
XRING = 4                                                    # the crosshair-on-the-point readings kept a seat: the shot's frame -1 .. +1 and one before
LG_INTENT = INTENTS.index("LG")                              # his target "the lightning gun" (the plasma gun is no target)
RG_INTENT = INTENTS.index("RG")                              # (a readout's) his target "the railgun"


class GameLgPgPart:
    """the lightning gun and the plasma gun, per seat"""

    def _lgpg_setup(self, su):
        """the items of the two (their weapon pads and their ammo boxes), the rounds' flags, the draw's own stream.
        Sets on the game: lgpg_item, lgpg_round, lgpg_rng"""
        self.lgpg_item = np.array([spec[0] in ("wp", "am") and int(spec[1]) in LGPG for spec in self.item_def], bool)
        self.lgpg_round = np.zeros(su.n_matches, bool)       # this round of the match is played without the two
        self.lgpg_rng = np.random.default_rng(su.seed + 30051)
        self.wsplit = np.zeros((self.n, 2, WS_N))            # the weapon readouts by seat and kind of round (see WS_*)
        self.wsplit_wc = np.zeros((self.n, NW, 2))           # the shots and hits counted so far (seat_wc's, at the last frame)
        self._wsplit_his = np.zeros((2, WS_N))
        self._ws_on = np.zeros((XRING, self.n, NW), bool)   # (card 18's readouts) the last readings of the crosshair on each weapon's point
        self._ws_pend = None                                 # ... the frame before's shots, waiting for the next reading
        self._ws_int0, self._ws_alive0 = np.zeros(self.n, np.int64), np.zeros(self.n, bool)   # (target changes) the frame before's

    def lgpg_off(self):
        """[seats] bool: the two do not exist for him (his LG_PG_IN_GAME off, or his round drawn without them)"""
        return ~np.asarray(self.seat("LG_PG_IN_GAME"), bool) | np.repeat(self.lgpg_round, self.G)[:self.n]

    def lgpg_absent(self):
        """[seats, items] bool: the map's items that do not exist for him (the two's pads and boxes, for a seat lgpg_off)"""
        return self.lgpg_off()[:, None] & self.lgpg_item[None, :]

    def _lgpg_round_draw(self, match):
        """a new round of the match: drawn without the two with the chance no_lgpg_p (the settings file's NO_LG_PG_P; the trainer's
        curriculum sets it from the run's schedule)"""
        self.lgpg_round[match] = bool(self.lgpg_rng.random() < float(self.no_lgpg_p))

    def lgpg_strip(self, seats):
        """the seats for whom the two do not exist own neither, nor their ammo; one in his hand becomes the machine gun"""
        seats = np.asarray(seats, np.int64).reshape(-1)
        if not len(seats):
            return
        off = seats[self.lgpg_off()[seats]]
        if not len(off):
            return
        for w in LGPG:
            self.has[off, w] = False
            self.ammo[off, w] = 0.0
        in_hand = off[np.isin(self.weapon[off], LGPG)]
        self.weapon[in_hand] = MG

    def _weapon_split(self, rec):
        """(3.0e) a frame of the weapon readouts by kind of round (wsplit; the trainer's record sums his seats', the checks each side's):
        frames alive, the weapon in hand, shots and hits (the game's own counts, seat_wc), frags by the killing weapon, frames owning a
        loaded railgun, frames with the enemy noticed in view beyond the lightning gun's reach while owning a loaded railgun or rocket
        launcher and of them with the lightning gun in hand. Read only; nothing of the game changes"""
        n = self.n
        seats = np.arange(n)
        kind = np.repeat(self.lgpg_round, self.G)[:n].astype(np.int64)
        alive = (self.hp[:n] > 0) & (self.rsp_wait[:n] <= 0) & (self.kind[seats // self.G] == NORMAL)
        W = self.wsplit
        a = seats[alive]
        k = kind[alive]
        W[a, k, WS_ALIVE] += 1
        W[a, k, WS_HAND + self.weapon[a]] += 1
        wc = np.asarray(self.seat_wc, np.float64)
        d = wc - self.wsplit_wc                              # (this frame's shots and hits)
        self.wsplit_wc = wc.copy()
        W[seats, kind, WS_SHOTS:WS_SHOTS + NW] += d[:, :, 0]
        W[seats, kind, WS_HITS:WS_HITS + NW] += d[:, :, 1]
        for e in rec.events:
            if e["killer"] >= 0 and e["killer"] != e["victim"] and e["weapon"] >= 0:
                q = int(e["killer"])
                W[q, kind[q], WS_FRAGS + int(e["weapon"])] += 1
        own_rg = self.has[:n, RG] & (self.ammo[:n, RG] >= 1.0)
        own_rl = self.has[:n, RL] & (self.ammo[:n, RL] >= 1.0)
        W[a, k, WS_OWN_RG] += own_rg[a]
        enemy = self._others_arr()[:n, 0]
        far = np.linalg.norm(self.state[enemy, :3] - self.state[:n, :3], axis=1) > 768.0
        far = alive & np.asarray(self.visible, bool)[:n] & far & (own_rg | own_rl)
        f = seats[far]
        W[f, kind[f], WS_FAR] += 1
        W[f, kind[f], WS_FAR_LG] += self.weapon[f] == LG
        tgt = np.asarray(self.intent[:n], np.int64)
        W[a, k, WS_TGT_LG] += tgt[a] == LG_INTENT
        W[a, k, WS_TGT_RG] += tgt[a] == RG_INTENT
        ch = np.asarray(getattr(self, "intent_changed", np.zeros(n, bool)), bool)[:n] & (tgt > 0)
        c = seats[ch]
        W[c, kind[c], WS_CHOICE] += 1
        W[c, kind[c], WS_CHOICE_LG] += tgt[c] == LG_INTENT
        W[c, kind[c], WS_CHOICE_RG] += tgt[c] == RG_INTENT
        self._weapon_split_aim(W, seats, alive, kind, a, k)
        live = np.asarray(getattr(self, "intent_live", np.zeros(n, bool)), bool)[:n]
        W[a, k, WS_LIVE] += live[a]
        W[a, k, WS_LIVE_LG] += live[a] & (tgt[a] == LG_INTENT)
        W[a, k, WS_LIVE_RG] += live[a] & (tgt[a] == RG_INTENT)
        lv_ = a[live[a]]                                     # (change 19) the readings by target
        np.add.at(W, (lv_, kind[lv_], WS_LIVE_T + np.clip(tgt[lv_], 0, len(INTENTS) - 1)), 1)
        chg = alive & self._ws_alive0 & (tgt != self._ws_int0) & (self._ws_int0 > 0)
        W[seats[chg], kind[chg], WS_TCHG] += 1
        self._ws_int0, self._ws_alive0 = tgt.copy(), alive.copy()
        his = (self.script[:n] == 0) & self._counted(seats)  # (the trainer's record: the seats the counters count, his)
        if "wsplit" not in self.stats:
            self.stats["wsplit"] = np.zeros((2, WS_N))
        self.stats["wsplit"] += W[his].sum(0) - self._wsplit_his
        self._wsplit_his = W[his].sum(0)

    def _weapon_split_aim(self, W, seats, alive, kind, a, k):
        """(3.0e, card 18's two readouts; never paid) the trigger fired with the crosshair off the point, and the shots within one frame
        of the crosshair crossing onto it, per weapon. "On the point" is judged at the view each shot leaves with (the review's final
        point 2): the frame's aim points (waim, made by the observe() before this step) against the view's move this step made by the
        shot's leaving (its first substep's yaw: the frame's yaw turn x that substep's share; its end pitch: game_hand.shot_view_change's
        own reading of _step_move), by game/weapon_rows.py after_turn. A frame's shots are counted at the next step, when the reading of
        the frame after the shot is known"""
        import weapon_rows as WR_
        aims = getattr(self, "waim", None)
        if aims is None or getattr(self, "trig_shoots", None) is None or getattr(self, "view_turn", None) is None:
            return
        n = self.n
        dyaw = np.asarray(self.view_turn[:n, 0], np.float64) * (float(self.substeps[0]) / 25.0)
        dpitch = np.asarray(self.pitch[:n], np.float64) - np.asarray(self.wr_pitch0[:n], np.float64)
        on_now = WR_.after_turn(aims[:n], dyaw[:, None], dpitch[:, None])[..., 4] > 0.5      # [n, 9]
        self._ws_on = np.concatenate([self._ws_on[1:], on_now[None]], 0)
        R_ = self._ws_on                                     # [-1]: this frame's shots' view; [-2] the frame before's
        if self._ws_pend is not None:                        # the frame before's shots: crossings at its frame - 1, its frame, + 1
            p_seats, p_w, p_kind = self._ws_pend
            cross = np.zeros(len(p_seats), bool)
            for j in (1, 2, 3):
                cross |= R_[XRING - j, p_seats, p_w] & ~R_[XRING - j - 1, p_seats, p_w]
            W[p_seats, p_kind, WS_XSHOT + p_w] += 1
            W[p_seats, p_kind, WS_XCROSS + p_w] += cross
        shoots = np.asarray(self.trig_shoots[:n], bool) & alive
        w_ = np.asarray(self.trig_weapon[:n], np.int64)
        s_ = seats[shoots]
        self._ws_pend = (s_, w_[s_], kind[s_])
        in_view = shoots & np.asarray(getattr(self, "wr_seen", np.zeros(n, bool)), bool)[:n]
        v_ = seats[in_view]
        W[v_, kind[v_], WS_TRIG + w_[v_]] += 1
        W[v_, kind[v_], WS_TRIG_OFF + w_[v_]] += ~on_now[v_, w_[v_]]

def weapon_split_record(W, weapons, dt=DT):
    """(3.0e) the readouts of summed weapon counters W [2, WS_N] (a seat's or many seats' wsplit) -> {"real game": {...}, "without lightning
    and plasma": {...}}: minutes alive; per weapon shots a minute, hit rate (hits / shots, the game's own counts), share of his frags,
    share of his time in hand; rail shots a minute while owning a loaded railgun; the share of the frames with the enemy noticed in view
    beyond 768 units while owning a loaded railgun or rocket launcher that he holds the lightning gun; his target the lightning gun and
    the railgun as shares of his time, of his target choices (rail) and of all his target readings, (change 19) every target's share of
    his target readings (target_of_readings); target changes a minute (one life,
    the checks' rule); (card 18, never paid) per weapon the share of his trigger's frames with it in hand, ready and the enemy noticed
    in view that have the crosshair off the point, and the share of its shots fired within one frame of the crosshair crossing onto the
    point, each with its count"""
    out = {}
    for k, name in enumerate(("real game", "without lightning and plasma")):
        w = W[k]
        mins = w[WS_ALIVE] * dt / 60.0
        frags = w[WS_FRAGS:WS_FRAGS + NW]
        out[name] = dict(
            minutes=round(float(mins), 2),
            shots_a_minute={wn: round(float(w[WS_SHOTS + j] / mins), 2) for j, wn in enumerate(weapons)} if mins > 0 else None,
            hit_rate={wn: round(float(w[WS_HITS + j] / w[WS_SHOTS + j]), 4) for j, wn in enumerate(weapons) if w[WS_SHOTS + j] > 0},
            frag_share={wn: round(float(frags[j] / frags.sum()), 4) for j, wn in enumerate(weapons)} if frags.sum() > 0 else None,
            frags=int(frags.sum()),
            in_hand={wn: round(float(w[WS_HAND + j] / w[WS_ALIVE]), 4) for j, wn in enumerate(weapons)} if w[WS_ALIVE] > 0 else None,
            rail_shots_a_minute_owning_rail=(round(float(w[WS_SHOTS + RG] / (w[WS_OWN_RG] * dt / 60.0)), 3) if w[WS_OWN_RG] > 0 else None),
            lightning_far_owning_rail_or_rockets=(round(float(w[WS_FAR_LG] / w[WS_FAR]), 4) if w[WS_FAR] > 0 else None),
            far_frames=int(w[WS_FAR]),
            target_lightning_time=round(float(w[WS_TGT_LG] / w[WS_ALIVE]), 4) if w[WS_ALIVE] > 0 else None,
            target_lightning_of_readings=round(float(w[WS_LIVE_LG] / w[WS_LIVE]), 4) if w[WS_LIVE] > 0 else None,
            target_rail_of_readings=round(float(w[WS_LIVE_RG] / w[WS_LIVE]), 4) if w[WS_LIVE] > 0 else None,
            target_of_readings=({INTENTS[j]: round(float(w[WS_LIVE_T + j] / w[WS_LIVE]), 4) for j in range(len(INTENTS))}
                                if w[WS_LIVE] > 0 else None),
            target_readings=int(w[WS_LIVE]),
            target_changes_a_minute=round(float(w[WS_TCHG] / mins), 3) if mins > 0 else None,
            trigger_off_the_point={wn: round(float(w[WS_TRIG_OFF + j] / w[WS_TRIG + j]), 4) for j, wn in enumerate(weapons) if w[WS_TRIG + j] > 0},
            trigger_frames_in_view={wn: int(w[WS_TRIG + j]) for j, wn in enumerate(weapons)},
            shots_on_crossing={wn: round(float(w[WS_XCROSS + j] / w[WS_XSHOT + j]), 4) for j, wn in enumerate(weapons) if w[WS_XSHOT + j] > 0},
            shots_counted={wn: int(w[WS_XSHOT + j]) for j, wn in enumerate(weapons)},
            target_rail_time=round(float(w[WS_TGT_RG] / w[WS_ALIVE]), 4) if w[WS_ALIVE] > 0 else None,
            target_rail_of_choices=round(float(w[WS_CHOICE_RG] / w[WS_CHOICE]), 4) if w[WS_CHOICE] > 0 else None,
            owning_loaded_rail=round(float(w[WS_OWN_RG] / w[WS_ALIVE]), 4) if w[WS_ALIVE] > 0 else None,
        )
    return out


def rail_by_map(by_map):
    """(3.0e) per map {map: summed W [2, WS_N]} -> {map: {kind: (his target the railgun: share of his time, of his target choices; share
    of his time owning a loaded railgun)}}"""
    out = {}
    for mp, W in sorted(by_map.items()):
        W = np.asarray(W, np.float64)
        out[mp] = {name: dict(target_rail_time=round(float(W[k, WS_TGT_RG] / W[k, WS_ALIVE]), 4) if W[k, WS_ALIVE] > 0 else None,
                              target_rail_of_choices=round(float(W[k, WS_CHOICE_RG] / W[k, WS_CHOICE]), 4) if W[k, WS_CHOICE] > 0 else None,
                              owning_loaded_rail=round(float(W[k, WS_OWN_RG] / W[k, WS_ALIVE]), 4) if W[k, WS_ALIVE] > 0 else None)
                   for k, name in enumerate(("real game", "without lightning and plasma"))}
    return out
