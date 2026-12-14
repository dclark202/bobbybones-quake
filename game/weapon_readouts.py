"""(3.0e; 3.0f S0: the rounds without lightning and plasma deleted, the readouts kept for the real game) The weapon readouts a seat
(wsplit; the trainer's record sums his seats', the checks each side's): diagnostic only, never paid, nothing of the game changes.
Methods of the game (DuelEnv)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, S, LG, PG, MG, ...)

# (3.0e) the weapon readouts a seat: its columns. Diagnostic only, never paid. Counted on the frames he is alive and not waiting to
# respawn, in a match of a normal kind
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
# (3.0f S6, the card's "What it should show": more varied across the main three, more appropriate) a second set of counters a seat,
# wsplit_f (kept apart so wsplit stays 3.0e's to the bit): frames owning a loaded rocket launcher, a loaded lightning gun, all three loaded
# (rail, rockets, lightning); with the enemy noticed in view, the weapon in his hand by the enemy's distance (DIST_BANDS: close, middle,
# far) and by the weapon he sees in the enemy's hand (the game's as-seen record on those frames: what his eyes give)
WF_OWN_RL, WF_OWN_LG, WF_OWN_ALL3 = 0, 1, 2
WF_DIST = 3                                                  # + band x NW + his weapon
WF_VSW = WF_DIST + 3 * NW                                    # + the enemy's weapon as seen x NW + his weapon
# (3.0g G3, the card's "What the monitoring session reads") frames owning the lightning gun with no cells; with the enemy in view within the
# lightning gun's reach (768) and a loaded lightning gun in his hand: frames and his lightning shots (ticks); "the enemy's lightning on him"
# (the enemy holds the lightning gun, has him in view and fires it on the frame): frames and the damage he took on them
WF_LG_DRY = WF_VSW + NW * NW
WF_REACH_LG, WF_REACH_LG_SHOTS = WF_LG_DRY + 1, WF_LG_DRY + 2
WF_LGON, WF_LGON_DMG = WF_LG_DRY + 3, WF_LG_DRY + 4
WF_N = WF_LG_DRY + 5
DIST_BANDS = (300.0, 768.0)                                  # (a readout's, never the game's) close under 300 units, middle to the lightning
#                                                              gun's reach (768), far beyond
BAND_NAMES = ("close", "middle", "far")
XRING = 4                                                    # the crosshair-on-the-point readings kept a seat: the shot's frame -1 .. +1 and one before
LG_INTENT = INTENTS.index("LG")                              # (a readout's) his target "the lightning gun"
RG_INTENT = INTENTS.index("RG")                              # (a readout's) his target "the railgun"


class GameWeaponReadoutsPart:
    """the weapon readouts, a seat"""

    def _weapon_readouts_setup(self, su):
        """the readouts' counters.
        Sets on the game: wsplit, wsplit_wc, _wsplit_his, _ws_on, _ws_pend, _ws_int0, _ws_alive0"""
        self.wsplit = np.zeros((self.n, WS_N))               # the weapon readouts by seat (see WS_*)
        self.wsplit_f = np.zeros((self.n, WF_N))             # (3.0f S6) and the second set (see WF_*)
        self._wsplit_f_his = np.zeros(WF_N)
        self.wsplit_wc = np.zeros((self.n, NW, 2))           # the shots and hits counted so far (seat_wc's, at the last frame)
        self._wsplit_his = np.zeros(WS_N)
        self._ws_on = np.zeros((XRING, self.n, NW), bool)   # (card 18's readouts) the last readings of the crosshair on each weapon's point
        self._ws_pend = None                                 # ... the frame before's shots, waiting for the next reading
        self._ws_int0, self._ws_alive0 = np.zeros(self.n, np.int64), np.zeros(self.n, bool)   # (target changes) the frame before's

    def _weapon_split(self, rec):
        """(3.0e) a frame of the weapon readouts (wsplit; the trainer's record sums his seats', the checks each side's):
        frames alive, the weapon in hand, shots and hits (the game's own counts, seat_wc), frags by the killing weapon, frames owning a
        loaded railgun, frames with the enemy noticed in view beyond the lightning gun's reach while owning a loaded railgun or rocket
        launcher and of them with the lightning gun in hand. Read only; nothing of the game changes"""
        n = self.n
        seats = np.arange(n)
        alive = (self.hp[:n] > 0) & (self.rsp_wait[:n] <= 0) & (self.kind[seats // self.G] == NORMAL)
        W = self.wsplit
        a = seats[alive]
        W[a, WS_ALIVE] += 1
        W[a, WS_HAND + self.weapon[a]] += 1
        wc = np.asarray(self.seat_wc, np.float64)
        d = wc - self.wsplit_wc                              # (this frame's shots and hits)
        self.wsplit_wc = wc.copy()
        W[seats, WS_SHOTS:WS_SHOTS + NW] += d[:, :, 0]
        W[seats, WS_HITS:WS_HITS + NW] += d[:, :, 1]
        for e in rec.events:
            if e["killer"] >= 0 and e["killer"] != e["victim"] and e["weapon"] >= 0:
                q = int(e["killer"])
                W[q, WS_FRAGS + int(e["weapon"])] += 1
        own_rg = self.has[:n, RG] & (self.ammo[:n, RG] >= 1.0)
        own_rl = self.has[:n, RL] & (self.ammo[:n, RL] >= 1.0)
        W[a, WS_OWN_RG] += own_rg[a]
        enemy = self._others_arr()[:n, 0]
        far = np.linalg.norm(self.state[enemy, :3] - self.state[:n, :3], axis=1) > 768.0
        far = alive & np.asarray(self.visible, bool)[:n] & far & (own_rg | own_rl)
        f = seats[far]
        W[f, WS_FAR] += 1
        W[f, WS_FAR_LG] += self.weapon[f] == LG
        self._weapon_split_f(seats, a, alive, enemy, own_rg, own_rl, d, rec)
        tgt = np.asarray(self.intent[:n], np.int64)
        W[a, WS_TGT_LG] += tgt[a] == LG_INTENT
        W[a, WS_TGT_RG] += tgt[a] == RG_INTENT
        ch = np.asarray(getattr(self, "intent_changed", np.zeros(n, bool)), bool)[:n] & (tgt > 0)
        c = seats[ch]
        W[c, WS_CHOICE] += 1
        W[c, WS_CHOICE_LG] += tgt[c] == LG_INTENT
        W[c, WS_CHOICE_RG] += tgt[c] == RG_INTENT
        self._weapon_split_aim(W, seats, alive)
        live = np.asarray(getattr(self, "intent_live", np.zeros(n, bool)), bool)[:n]
        W[a, WS_LIVE] += live[a]
        W[a, WS_LIVE_LG] += live[a] & (tgt[a] == LG_INTENT)
        W[a, WS_LIVE_RG] += live[a] & (tgt[a] == RG_INTENT)
        lv_ = a[live[a]]                                     # (change 19) the readings by target
        np.add.at(W, (lv_, WS_LIVE_T + np.clip(tgt[lv_], 0, len(INTENTS) - 1)), 1)
        chg = alive & self._ws_alive0 & (tgt != self._ws_int0) & (self._ws_int0 > 0)
        W[seats[chg], WS_TCHG] += 1
        self._ws_int0, self._ws_alive0 = tgt.copy(), alive.copy()
        his = (self.script[:n] == 0) & self._counted(seats)  # (the trainer's record: the seats the counters count, his)
        cs_ = getattr(self, "copy_slot", None)               # (3.0g G3: not a copy slot's seats: a copy's landing jumps their counters)
        if cs_ is not None:
            his = his & ~np.asarray(cs_, bool)[seats // self.G]
        if "wsplit" not in self.stats:
            self.stats["wsplit"] = np.zeros(WS_N)
        self.stats["wsplit"] += W[his].sum(0) - self._wsplit_his
        self._wsplit_his = W[his].sum(0)
        if "wsplit_f" not in self.stats:
            self.stats["wsplit_f"] = np.zeros(WF_N)
        self.stats["wsplit_f"] += self.wsplit_f[his].sum(0) - self._wsplit_f_his
        self._wsplit_f_his = self.wsplit_f[his].sum(0)

    def _weapon_split_f(self, seats, a, alive, enemy, own_rg, own_rl, d=None, rec=None):
        """(3.0f S6) a frame of the second set (wsplit_f, see WF_*): the main three owned and loaded; with the enemy noticed in view his
        weapon in hand by the enemy's distance and by the weapon he sees in the enemy's hand. Read only; nothing of the game changes"""
        n = self.n
        F = self.wsplit_f
        own_lg = self.has[:n, LG] & (self.ammo[:n, LG] >= 1.0)
        F[a, WF_OWN_RL] += own_rl[a]
        F[a, WF_OWN_LG] += own_lg[a]
        F[a, WF_OWN_ALL3] += (own_rg & own_rl & own_lg)[a]
        v_ = seats[alive & np.asarray(self.visible, bool)[:n]]
        dist = np.linalg.norm(self.state[enemy[v_], :3] - self.state[v_, :3], axis=1)
        np.add.at(F, (v_, WF_DIST + np.digitize(dist, DIST_BANDS) * NW + self.weapon[v_]), 1)
        seen_ = getattr(self, "_enemy_as_seen", None)        # (made by observe(); none before the game's first observe)
        if seen_ is not None:
            ew = np.asarray(seen_["weapon"], np.int64)[:n][v_]
            k_ = ew >= 0
            np.add.at(F, (v_[k_], WF_VSW + ew[k_] * NW + self.weapon[v_[k_]]), 1)
        if d is None:
            return
        F[a, WF_LG_DRY] += (self.has[:n, LG] & (self.ammo[:n, LG] < 1.0))[a]   # (3.0g G3, see WF_LG_DRY)
        r_ = v_[(dist <= 768.0) & (self.weapon[v_] == LG) & own_lg[v_]]
        F[r_, WF_REACH_LG] += 1
        F[r_, WF_REACH_LG_SHOTS] += d[r_, LG, 0]
        vis = np.asarray(self.visible, bool)[:n]
        on_ = alive & (self.weapon[enemy] == LG) & vis[enemy] & (d[enemy, LG, 0] > 0)
        o_ = seats[on_]
        F[o_, WF_LGON] += 1
        bk = getattr(rec, "damage_book", None)
        if bk is not None:
            F[o_, WF_LGON_DMG] += np.asarray(bk["dmg_taken"], np.float64)[:n][o_]

    def _weapon_split_aim(self, W, seats, alive):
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
            p_seats, p_w = self._ws_pend
            cross = np.zeros(len(p_seats), bool)
            for j in (1, 2, 3):
                cross |= R_[XRING - j, p_seats, p_w] & ~R_[XRING - j - 1, p_seats, p_w]
            W[p_seats, WS_XSHOT + p_w] += 1
            W[p_seats, WS_XCROSS + p_w] += cross
        shoots = np.asarray(self.trig_shoots[:n], bool) & alive
        w_ = np.asarray(self.trig_weapon[:n], np.int64)
        s_ = seats[shoots]
        self._ws_pend = (s_, w_[s_])
        in_view = shoots & np.asarray(getattr(self, "wr_seen", np.zeros(n, bool)), bool)[:n]
        v_ = seats[in_view]
        W[v_, WS_TRIG + w_[v_]] += 1
        W[v_, WS_TRIG_OFF + w_[v_]] += ~on_now[v_, w_[v_]]


def weapon_split_record(W, weapons, dt=DT):
    """(3.0e) the readouts of summed weapon counters W [WS_N] (a seat's or many seats' wsplit) -> {...}: minutes alive; per weapon shots
    a minute, hit rate (hits / shots, the game's own counts), share of his frags, share of his time in hand; rail shots a minute while
    owning a loaded railgun; the share of the frames with the enemy noticed in view beyond 768 units while owning a loaded railgun or
    rocket launcher that he holds the lightning gun; his target the lightning gun and the railgun as shares of his time, of his target
    choices (rail) and of all his target readings, (change 19) every target's share of his target readings (target_of_readings); target
    changes a minute (one life, the checks' rule); (card 18, never paid) per weapon the share of his trigger's frames with it in hand,
    ready and the enemy noticed in view that have the crosshair off the point, and the share of its shots fired within one frame of the
    crosshair crossing onto the point, each with its count"""
    w = np.asarray(W, np.float64)
    mins = w[WS_ALIVE] * dt / 60.0
    frags = w[WS_FRAGS:WS_FRAGS + NW]
    return dict(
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


def weapon_split_f_record(W, Wf, weapons):
    """(3.0f S6) the second set's readouts of summed counters Wf [WF_N] beside the first set's W [WS_N] (its frames alive) -> {...}: the
    share of his time owning each of the main three loaded and all three; with the enemy in view, his weapon in hand by the enemy's distance
    (close, middle, far) and by the weapon he sees in the enemy's hand, each with its frames"""
    w, f = np.asarray(W, np.float64), np.asarray(Wf, np.float64)
    al = w[WS_ALIVE]
    return dict(
        owning_loaded=({"rl": round(float(f[WF_OWN_RL] / al), 4), "rg": round(float(w[WS_OWN_RG] / al), 4),
                        "lg": round(float(f[WF_OWN_LG] / al), 4), "all_three": round(float(f[WF_OWN_ALL3] / al), 4)} if al > 0 else None),
        in_hand_by_distance={b: _shares(f[WF_DIST + k * NW:WF_DIST + (k + 1) * NW], weapons) for k, b in enumerate(BAND_NAMES)},
        in_hand_by_enemy_weapon={en: _shares(f[WF_VSW + e * NW:WF_VSW + (e + 1) * NW], weapons) for e, en in enumerate(weapons)},
        # (3.0g G3) rocket shots a minute owning loaded rockets; lightning ticks a second with the enemy in view in its reach and it in hand
        # loaded; the share of his time owning the lightning gun with no cells; the damage he takes a second with the enemy's lightning on him
        rocket_shots_a_minute_owning_rockets=(round(float(w[WS_SHOTS + RL] / (f[WF_OWN_RL] * DT / 60.0)), 3) if f[WF_OWN_RL] > 0 else None),
        lightning_ticks_a_second_in_reach=(round(float(f[WF_REACH_LG_SHOTS] / (f[WF_REACH_LG] * DT)), 3) if f[WF_REACH_LG] > 0 else None),
        owning_lightning_dry=(round(float(f[WF_LG_DRY] / al), 4) if al > 0 else None),
        damage_taken_a_second_enemy_lightning=(round(float(f[WF_LGON_DMG] / (f[WF_LGON] * DT)), 2) if f[WF_LGON] > 0 else None),
        enemy_lightning_frames=int(f[WF_LGON]))


def _shares(c, weapons):
    """(3.0f S6) frames by his weapon in hand -> {frames, share per weapon} (no shares where no frame)"""
    c = np.asarray(c, np.float64)
    t = float(c.sum())
    return dict(frames=int(t), **({wn: round(float(c[j] / t), 4) for j, wn in enumerate(weapons)} if t > 0 else {}))


def rail_by_map(by_map):
    """(3.0e) per map {map: summed W [WS_N]} -> {map: (his target the railgun: share of his time, of his target choices; share of his
    time owning a loaded railgun)}"""
    out = {}
    for mp, W in sorted(by_map.items()):
        W = np.asarray(W, np.float64)
        out[mp] = dict(target_rail_time=round(float(W[WS_TGT_RG] / W[WS_ALIVE]), 4) if W[WS_ALIVE] > 0 else None,
                       target_rail_of_choices=round(float(W[WS_CHOICE_RG] / W[WS_CHOICE]), 4) if W[WS_CHOICE] > 0 else None,
                       owning_loaded_rail=round(float(W[WS_OWN_RG] / W[WS_ALIVE]), 4) if W[WS_ALIVE] > 0 else None)
    return out
