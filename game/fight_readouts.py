"""(3.0d-rr, docs/runs/3.0d-rr/CARD.md section 4: "how he loses") The fight readouts a seat (wsplit_rr; the trainer's record sums them by
the seat's side, even and odd: his seat and, in a league match, the opponent's; the checks each side's): diagnostic only, never paid,
nothing of the game changes. Methods of the game (DuelEnv); _fight_split is called at the end of the weapon readouts' frame
(game/weapon_readouts.py _weapon_split), after the frame's damage, pickups and deaths.

The columns a seat (FR_*):
  deaths by the weapon that killed him (killed by the enemy: a death by his own hand or the map is not counted here);
  damage dealt to the enemy and taken from him, by weapon and by the distance between the two on the frame (FR_BANDS: under 500, 500 to
    768, beyond 768 units);
  direct hits on the enemy by weapon (the rockets' direct ones; a rocket's splash hits are its hits less its direct ones);
  the lightning gun taken: its pad as his, its pad under NO_LG (taken, nothing his), a dropped one as his, a dropped one under NO_LG;
  the mega health and the red armor taken;
  contacts (his own: the enemy seen or heard within CONTACT_S, the game's seen_t, as the checks' d30 readouts count them) begun, and of them
    begun ahead and behind on stack (health + armor, his against the enemy's at the contact's first frame, both alive);
  deaths inside a contact, and his stack at that contact's first frame: summed, and counted by STACK_BANDS (under 100, 100 to 149, 150 to
    199, 200 or more);
  fights he began: the first damage between the two after FIGHT_QUIET_S seconds without any (or since either died), dealt by him; summed
    distance and counted by FR_BANDS (both seats count one when both deal first on the same frame);
  frames alive, of them owning the lightning gun and holding it (3.0d-rr: a seat under NO_LG reads 0 on both);
  (ex_3.0_2) the rockets he fired with the enemy out of his sight, and of them those that ended on a frame his rockets damaged the enemy;
    his fresh sightings of the enemy and the damage he dealt the enemy, by weapon, in the SIGHT_S (0.5 s) after each.
The trainer's record (stats): "wsplit_rr" [2, FR_N] and, beside it, the weapon readouts by side "wsplit_side" [2, weapon_readouts.WS_N]
(stats["wsplit"] sums every seat), each summed over the seats a network plays (script 0) of each side: even seats [0], odd seats [1]."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, NW, LG, DT, ...)

FR_BANDS = (500.0, 768.0)                                    # (a readout's, never the game's) under 500, 500 to the lightning gun's reach, beyond
BAND_NAMES = ("under_500", "500_768", "over_768")
STACK_BANDS = (100.0, 150.0, 200.0)
STACK_NAMES = ("under_100", "100_149", "150_199", "200_up")
CONTACT_S = 2.0                                              # a contact: the enemy seen or heard within this (checks/d30_readouts.py CONTACT_S)
SPLASH = ("rl", "gl", "pg")                                  # the weapons whose hits are direct or splash (the others' hits are hits)
FIGHT_QUIET_S = 3.0                                          # a fight begins with the first damage after this long without damage between the two

FR_DEATHS = 0                                                # + weapon
FR_DEALT = FR_DEATHS + NW                                    # + band x NW + weapon
FR_TAKEN = FR_DEALT + 3 * NW                                 # + band x NW + weapon
FR_DIRECT = FR_TAKEN + 3 * NW                                # + weapon
FR_LG_PAD, FR_LG_PAD_BANNED, FR_LG_DROP, FR_LG_DROP_BANNED = FR_DIRECT + NW, FR_DIRECT + NW + 1, FR_DIRECT + NW + 2, FR_DIRECT + NW + 3
FR_MEGA, FR_RED = FR_DIRECT + NW + 4, FR_DIRECT + NW + 5
FR_CONTACTS, FR_C_AHEAD, FR_C_BEHIND = FR_RED + 1, FR_RED + 2, FR_RED + 3
FR_DIED_IN_CONTACT, FR_DEATH_STACK = FR_RED + 4, FR_RED + 5
FR_DEATH_STACK_BAND = FR_RED + 6                             # + stack band (4)
FR_FIRST = FR_DEATH_STACK_BAND + 4                           # fights he began
FR_FIRST_DIST = FR_FIRST + 1                                 # ... the distance summed
FR_FIRST_BAND = FR_FIRST + 2                                 # + band (3)
FR_ALIVE, FR_OWN_LG, FR_HAND_LG = FR_FIRST_BAND + 3, FR_FIRST_BAND + 4, FR_FIRST_BAND + 5   # frames alive (in a normal match, not waiting to
#                                                              respawn: the weapon readouts' own), of them owning the lightning gun, holding it
# (ex_3.0_2, docs/exploiters/ex_3.0_2.md section 6) the rockets he fires with the enemy out of his sight and the fresh sightings
FR_RL_BLIND = FR_FIRST_BAND + 6                              # rockets he fired with the enemy not noticed in his view (his senses: visible)
FR_RL_BLIND_HIT = FR_RL_BLIND + 1                            # ... of them, those that ended on a frame his rockets damaged the enemy
FR_SIGHTS = FR_RL_BLIND + 2                                  # fresh sightings: the enemy noticed in his view, not on the frame before, both alive
FR_SIGHT_DMG = FR_RL_BLIND + 3                               # + weapon: the damage he dealt the enemy in the SIGHT_S after a sighting
FR_N = FR_SIGHT_DMG + NW
SIGHT_S = 0.5                                                # (ex_3.0_2) "the first half second after a sighting"


class GameFightReadoutsPart:
    """the fight readouts, a seat"""

    def _fight_readouts_setup(self, su):
        """the readouts' counters.
        Sets on the game: wsplit_rr, _fr_contact, _fr_c_stack, _fr_quiet, _fr_his, _fr_his_w"""
        self.wsplit_rr = np.zeros((self.n, FR_N))           # the fight readouts by seat (see FR_*)
        self._fr_contact = np.zeros(self.n, bool)            # his contact on the frame before
        self._fr_c_stack = np.zeros(self.n)                  # his stack at his contact's first frame
        self._fr_quiet = np.full(self.M, 10 ** 9, np.int64)  # frames since the last damage between the two of a match (or a death)
        self._fr_his = np.zeros((2, FR_N))                   # (the trainer's record: what stats["wsplit_rr"] holds so far, by side)
        self._fr_his_w = None                                # (... and stats["wsplit_side"])
        self._fr_ra = None                                   # (ex_3.0_2) the projectile slots active on the frame before
        self._fr_blind = None                                # (ex_3.0_2) the rockets in flight fired with the enemy out of his sight
        self._fr_vis = np.zeros(self.n, bool)                # (ex_3.0_2) the enemy noticed in his view on the frame before
        self._fr_since = np.full(self.n, 10 ** 9, np.int64)  # (ex_3.0_2) frames since his last fresh sighting

    def fr_take(self, seat, col):
        """one more of a pickup column (FR_LG_PAD .. FR_RED) for seat (the pickups' own code calls it: game_step, game_weapons)"""
        self.wsplit_rr[int(seat), col] += 1

    def _fight_split(self, rec, seats, alive):
        """(3.0d-rr) a frame of the fight readouts (see FR_*). Read only; nothing of the game changes"""
        n = self.n
        F = self.wsplit_rr
        pos = np.asarray(self.state[:n, :3], np.float64)
        bk = getattr(rec, "damage_book", None) or {}
        m_of = seats // self.G
        hit_m = np.zeros(self.M, bool)
        firsts = []
        for (i, v, w), dmg in (bk.get("by_w") or {}).items():
            if i == v or not (0 <= i < n and 0 <= v < n) or m_of[i] != m_of[v]:
                continue
            b = int(np.digitize(float(np.linalg.norm(pos[i] - pos[v])), FR_BANDS))
            F[i, FR_DEALT + b * NW + w] += dmg
            F[v, FR_TAKEN + b * NW + w] += dmg
            m = int(m_of[i])
            if self._fr_quiet[m] >= int(round(FIGHT_QUIET_S / DT)):
                firsts.append((i, b, float(np.linalg.norm(pos[i] - pos[v]))))
            hit_m[m] = True
        for i, b, d in sorted(set(firsts)):
            F[i, FR_FIRST] += 1
            F[i, FR_FIRST_DIST] += d
            F[i, FR_FIRST_BAND + b] += 1
        for i, w in bk.get("direct") or ():
            F[int(i), FR_DIRECT + int(w)] += 1
        died = np.zeros(n, bool)
        for e in rec.events:
            v = int(e["victim"])
            if 0 <= v < n:
                died[v] = True
                hit_m[m_of[v]] = True
            if e["killer"] >= 0 and e["killer"] != e["victim"] and e["weapon"] >= 0 and 0 <= v < n:
                F[v, FR_DEATHS + int(e["weapon"])] += 1
        self._fr_quiet = np.where(hit_m, 0, self._fr_quiet + 1)
        en = self._others_arr()[:n, 0]
        st = np.asarray(self.hp[:n], np.float64) + np.asarray(self.armor[:n], np.float64)
        contact = alive & (np.asarray(self.seen_t[:n], np.float64) < CONTACT_S)
        both = contact & alive[en]
        new = both & ~self._fr_contact
        F[seats[new], FR_CONTACTS] += 1
        F[seats[new & (st > st[en])], FR_C_AHEAD] += 1
        F[seats[new & (st < st[en])], FR_C_BEHIND] += 1
        self._fr_c_stack = np.where(new, st, self._fr_c_stack)
        dc = died & self._fr_contact                         # (died in the contact he was in on the frame before)
        d_ = seats[dc]
        F[d_, FR_DIED_IN_CONTACT] += 1
        F[d_, FR_DEATH_STACK] += self._fr_c_stack[d_]
        np.add.at(F, (d_, FR_DEATH_STACK_BAND + np.digitize(self._fr_c_stack[d_], STACK_BANDS)), 1)
        self._fr_contact = both & ~died
        self._ex302_split(rec, seats, alive, en, died)
        a = seats[alive]
        F[a, FR_ALIVE] += 1
        F[a, FR_OWN_LG] += self.has[a, LG]
        F[a, FR_HAND_LG] += self.weapon[a] == LG
        his = self.script[:n] == 0                           # (the trainer's record: his seats and the league's, by side)
        par = seats % self.G % 2
        if "wsplit_rr" not in self.stats:
            self.stats["wsplit_rr"] = np.zeros((2, FR_N))
            self.stats["wsplit_side"] = np.zeros((2, self.wsplit.shape[1]))
        now = np.stack([F[his & (par == s)].sum(0) for s in (0, 1)])
        self.stats["wsplit_rr"] += now - self._fr_his
        self._fr_his = now
        now_w = np.stack([self.wsplit[his & (par == s)].sum(0) for s in (0, 1)])
        self.stats["wsplit_side"] += now_w - (self._fr_his_w if self._fr_his_w is not None else 0.0)
        self._fr_his_w = now_w


    def _ex302_split(self, rec, seats, alive, en, died):
        """(ex_3.0_2) the rockets fired out of sight and their hits; the fresh sightings and the damage of the half second after each.
        A rocket is his launch on this frame (a projectile slot active now, not on the frame before, its weapon the rocket launcher) with
        the enemy not noticed in his view (visible, his senses at the frame's start); it is a hit when it ends (its slot no longer
        active) on a frame his rockets damaged the enemy (the damage book by weapon). Read only"""
        n = self.n
        F = self.wsplit_rr
        ra = np.asarray(self.ra[:n], bool)
        if self._fr_ra is None or self._fr_ra.shape != ra.shape:
            self._fr_ra = np.zeros_like(ra)
            self._fr_blind = np.zeros_like(ra)
        vis = np.asarray(self.visible[:n], bool)
        launched = ra & ~self._fr_ra & (np.asarray(self.rw[:n]) == RL)
        blind = launched & ~vis[:, None]
        F[:n, FR_RL_BLIND] += blind.sum(1)
        ended = self._fr_ra & ~ra & self._fr_blind
        bw = (getattr(rec, "damage_book", None) or {}).get("by_w") or {}
        for i in np.nonzero(ended.any(1))[0]:
            if bw.get((int(i), int(en[i]), int(RL)), 0.0) > 0:
                F[i, FR_RL_BLIND_HIT] += int(ended[i].sum())
        self._fr_blind = (self._fr_blind | blind) & ra
        self._fr_ra = ra.copy()
        new = vis & ~self._fr_vis & alive & alive[en]
        F[seats[new], FR_SIGHTS] += 1
        self._fr_since = np.where(new, 0, self._fr_since + 1)
        win = self._fr_since < int(round(SIGHT_S / DT))
        for (i, v, w), dmg in bw.items():
            if 0 <= i < n and i != v and v == en[i] and win[i]:
                F[i, FR_SIGHT_DMG + int(w)] += dmg
        self._fr_vis = vis & ~died


def fight_record(F, Fo, W, weapons, dt=DT):
    """(3.0d-rr) the readouts of one side's summed fight counters F [FR_N] beside the other side's Fo, and the side's weapon readouts W
    [weapon_readouts.WS_N] (frames alive, shots, hits, frames in hand) -> {...}: deaths by the killing weapon (counts and shares);
    damage dealt and taken a minute by weapon and distance band; the share of each weapon's dealt damage inside 768; per weapon its time
    in hand, shots a minute, hit rate and (rockets, grenades, plasma) direct and splash hits; the mega and red armor shares (of the two
    sides' pickups); the lightning gun taken (its pad and dropped ones, as his and under NO_LG); contacts begun ahead for each begun behind;
    deaths in contact and his stack at the contact's start (mean, bands); fights he began (first damage) and their distance (mean,
    bands), and his share of the fights begun"""
    import weapon_readouts as WRD
    f, fo, w = (np.asarray(x, np.float64) for x in (F, Fo, W))
    mins = w[WRD.WS_ALIVE] * dt / 60.0
    deaths = f[FR_DEATHS:FR_DEATHS + NW]

    def by_band(base):
        return {b: {wn: round(float(f[base + k * NW + j] / mins), 2) for j, wn in enumerate(weapons) if f[base + k * NW + j] > 0}
                for k, b in enumerate(BAND_NAMES)} if mins > 0 else None
    dealt_w = np.array([f[FR_DEALT + k * NW:FR_DEALT + (k + 1) * NW] for k in range(3)])
    inside = dealt_w[:2].sum(0)
    tot = dealt_w.sum(0)
    hits = w[WRD.WS_HITS:WRD.WS_HITS + NW]
    shots = w[WRD.WS_SHOTS:WRD.WS_SHOTS + NW]
    hand = w[WRD.WS_HAND:WRD.WS_HAND + NW]
    pick = lambda c: (f[c] + fo[c])                          # noqa: E731
    return dict(
        minutes=round(float(mins), 2),
        deaths_by_weapon={wn: int(deaths[j]) for j, wn in enumerate(weapons) if deaths[j] > 0},
        deaths_by_weapon_share=({wn: round(float(deaths[j] / deaths.sum()), 4) for j, wn in enumerate(weapons) if deaths[j] > 0}
                                if deaths.sum() > 0 else None),
        damage_dealt_a_minute=by_band(FR_DEALT),
        damage_taken_a_minute=by_band(FR_TAKEN),
        dealt_inside_768_share={wn: round(float(inside[j] / tot[j]), 4) for j, wn in enumerate(weapons) if tot[j] > 0},
        weapons={wn: dict(in_hand=round(float(hand[j] / w[WRD.WS_ALIVE]), 4) if w[WRD.WS_ALIVE] > 0 else None,
                          shots_a_minute=round(float(shots[j] / mins), 2) if mins > 0 else None,
                          hit_rate=round(float(hits[j] / shots[j]), 4) if shots[j] > 0 else None,
                          **(dict(direct_hits=int(f[FR_DIRECT + j]), splash_hits=int(max(0.0, hits[j] - f[FR_DIRECT + j])))
                             if wn in SPLASH else dict(hits=int(hits[j]))))
                 for j, wn in enumerate(weapons) if wn in ("rl", "rg", "lg", "pg", "gl")},
        mega_share=round(float(f[FR_MEGA] / pick(FR_MEGA)), 4) if pick(FR_MEGA) > 0 else None,
        red_share=round(float(f[FR_RED] / pick(FR_RED)), 4) if pick(FR_RED) > 0 else None,
        lg_taken=dict(pad=int(f[FR_LG_PAD]), pad_banned=int(f[FR_LG_PAD_BANNED]), dropped=int(f[FR_LG_DROP]),
                      dropped_banned=int(f[FR_LG_DROP_BANNED]),
                      pad_a_minute=round(float((f[FR_LG_PAD] + f[FR_LG_PAD_BANNED]) / mins), 3) if mins > 0 else None),
        contacts=int(f[FR_CONTACTS]), contacts_ahead=int(f[FR_C_AHEAD]), contacts_behind=int(f[FR_C_BEHIND]),
        ahead_per_behind=round(float(f[FR_C_AHEAD] / f[FR_C_BEHIND]), 3) if f[FR_C_BEHIND] > 0 else None,
        deaths_in_contact=int(f[FR_DIED_IN_CONTACT]),
        stack_at_death_contact_start=(round(float(f[FR_DEATH_STACK] / f[FR_DIED_IN_CONTACT]), 1) if f[FR_DIED_IN_CONTACT] > 0 else None),
        stack_at_death_bands={b: int(f[FR_DEATH_STACK_BAND + k]) for k, b in enumerate(STACK_NAMES)},
        fights_begun=int(f[FR_FIRST]),
        fights_begun_share=round(float(f[FR_FIRST] / (f[FR_FIRST] + fo[FR_FIRST])), 4) if (f[FR_FIRST] + fo[FR_FIRST]) > 0 else None,
        first_damage_distance=round(float(f[FR_FIRST_DIST] / f[FR_FIRST]), 1) if f[FR_FIRST] > 0 else None,
        first_damage_bands={b: int(f[FR_FIRST_BAND + k]) for k, b in enumerate(BAND_NAMES)},
        owns_lightning=round(float(f[FR_OWN_LG] / f[FR_ALIVE]), 4) if f[FR_ALIVE] > 0 else None,
        owns_lightning_frames=int(f[FR_OWN_LG]), holds_lightning_frames=int(f[FR_HAND_LG]), alive_frames=int(f[FR_ALIVE]),
        **(dict(rl_blind=dict(shots=int(f[FR_RL_BLIND]), shots_a_minute=round(float(f[FR_RL_BLIND] / mins), 3) if mins > 0 else None,
                              hits=int(f[FR_RL_BLIND_HIT]),
                              hit_share=round(float(f[FR_RL_BLIND_HIT] / f[FR_RL_BLIND]), 4) if f[FR_RL_BLIND] > 0 else None),
                sightings=int(f[FR_SIGHTS]),
                sight_damage=dict(per_sighting=(round(float(f[FR_SIGHT_DMG:FR_SIGHT_DMG + NW].sum() / f[FR_SIGHTS]), 2)
                                                if f[FR_SIGHTS] > 0 else None),
                                  by_weapon={wn: round(float(f[FR_SIGHT_DMG + j] / f[FR_SIGHTS]), 2) for j, wn in enumerate(weapons)
                                             if f[FR_SIGHT_DMG + j] > 0 and f[FR_SIGHTS] > 0}))
           if len(f) >= FR_N else {}),
    )
