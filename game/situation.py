"""(3.0f S1, the card's section 1; first review F-13, second review G-05, G-09) The situation block: one row a seat of the facts every
choosing part reads beside the weapon rows: the enemy as his senses give him, himself, and (named here, filled by S4 from the network's
side) the brain's beliefs. `sit` [seats, len(COLUMNS)] float32 and `sit_known` [seats, len(COLUMNS)] float32 (1: the value is a reading;
0: nothing is known, the value 0). Kept on the game by observe() (_side_tables, which also makes the enemy's rows and brings the fair
records up to the frame); None while no seat's SIDE_TABLES is on; a seat whose SIDE_TABLES is off reads 0 everywhere, known 0.

Not in the flat inputs. The layout is final: the brain's columns are named placeholders (value 0, known 0) until S4 fills them.

Every value is his own sense or state (CLAUDE.md rule 12); where a fact already exists in the game it is read from there, never worked out
again:
  - the enemy's believed health and armor: the group "weapon choice"'s belief (game_senses_hunt's es_h / es_a, as old as his reaction time:
    kept on the frame's scratch, "stack");
  - his believed place and distance: the group "weapon choice"'s place (seen: F.known; unseen: F.belief's, the rule's or the brain's as
    the belief's own inputs read it; kept as "place");
  - the enemy's velocity: F.enemy_vel (as he reads it, older still than his place), only while he sees him;
  - seen now: F.visible (noticed in view, as old as his reaction time); seconds since seen: the fair records' sight-only clock;
  - the enemy firing: the group "enemy shots"'s first column (a shot he saw or heard within the last 0.06 s, as old as his reaction time);
  - the enemy in the air, his facing: _enemy_as_seen (game_senses_sight._sm_note), only while he sees him (that record holds the truth on
    every frame: F-07);
  - the four cover flags: the group "sight rays, close walls and cover"'s columns 46 to 49 (game/inputs_groups_world.py);
  - the nearest enemy shell: the group "projectiles"'s nearest one (F.near_projectiles) and its closest pass (_proj's 'more' columns);
  - his own health, armor, ammo: his own state."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from fair_records import FR_NONE_AGE  # noqa: E402

STACK_SCALE = 200.0
COVER_GROUP, COVER_COLS = "sight rays, close walls and cover", slice(46, 50)
SHOTS_GROUP = "enemy shots"
HIGHER = 48.0           # units of height between their feet that make one "higher" (the game's own count of who is higher, _note_close)
FACING_CONE = 55.0      # degrees: the game's sight cone (fov()'s, unzoomed): the enemy turned toward him when he faces him within it

ENEMY = (
    ("the enemy's believed health", "his belief of the enemy's health / 200 (the group 'weapon choice''s, as old as his reaction time)",
     "health / 200", "memory"),
    ("the enemy's believed armor", "his belief of the enemy's armor / 200 (the same belief)", "armor / 200", "memory"),
    ("the enemy's believed stack", "the two together / 400", "stack / 400", "memory"),
    ("the enemy's distance", "his eye to the enemy's place (seen, else believed: the group 'weapon choice''s) / 1000, clipped at 4",
     "thousands of units", "sight or belief"),
    ("the enemy's speed toward me", "the enemy's velocity as he reads it along the line from the enemy to him (+: coming closer) / 400; "
     "only while he sees him", "units a second / 400", "sight"),
    ("the enemy's speed across my view", "the enemy's level velocity across that line, + toward his left / 400; only while he sees him",
     "units a second / 400", "sight"),
    ("the enemy seen now", "1: he has the enemy noticed in view (as old as his reaction time)", "flag", "sight"),
    ("seconds since the enemy was seen", "since the enemy was last noticed in view, sight only (hearing does not reset it; "
     "game/fair_records.py fr_seen_t) / 5, clipped at 1", "seconds / 5", "sight"),
    ("the enemy firing", "1: a shot of the enemy he saw or heard within the last 0.06 s (the group 'enemy shots''s first column, as old as "
     "his reaction time)", "flag", "sight or hearing"),
    ("the height between us", "the enemy's feet above his own (seen or believed place) / 200, clipped to -3..3", "units / 200",
     "sight or belief"),
    ("the enemy higher", "1: the enemy's feet more than 48 units above his own", "flag", "sight or belief"),
    ("I am higher", "1: his own feet more than 48 units above the enemy's", "flag", "sight or belief"),
    ("the enemy in the air", "1: the enemy off the ground as he sees him; only while he sees him", "flag", "sight"),
    ("the enemy turned toward me", "1: the enemy's facing as he sees it (with its drifting error, as the facing input) within 55 degrees "
     "of the line to him (the game's sight cone); only while he sees him", "flag", "sight"),
    ("the enemy's facing off me", "the angle from the enemy's facing as he sees it to the line from the enemy to him / 180 (+: he is to "
     "the left of where the enemy faces); only while he sees him", "degrees / 180", "sight"),
)
SELF = (
    ("my health", "his health / 200", "health / 200", "own state"),
    ("my armor", "his armor / 200", "armor / 200", "own state"),
    ("my stack", "the two together / 400", "stack / 400", "own state"),
    ("cover: in cover", "the group 'sight rays, close walls and cover''s flag: the line from his eye to the enemy's eye (seen or believed "
     "under 5 s) is blocked", "flag", "sight or belief"),
    ("cover: step left", "the same flag a step (up to 72 units) to his left", "flag", "sight or belief"),
    ("cover: step right", "the same a step to his right", "flag", "sight or belief"),
    ("cover: step back", "the same a step back", "flag", "sight or belief"),
    ("the nearest enemy shell: seconds to its closest pass", "the nearest enemy projectile he sees (the group 'projectiles''s first): the "
     "seconds until it passes closest to him, both keeping their speed (_proj's own computation), / 2, clipped at 1", "seconds / 2",
     "sight"),
    ("the nearest enemy shell: how close it passes", "that closest pass in its splash radii / 3, clipped at 1 (_proj's own)",
     "splash radii / 3", "sight"),
    ("the nearest enemy shell: passes on my left", "where it passes, to his left (+) or right (-) in his view's frame, / 100 units, "
     "clipped to -3..3", "units / 100", "sight"),
    ("my ammo for the weapon in hand", "his ammo for the weapon in his hand / a full load (the gauntlet 1)", "share", "own state"),
    ("the believed enemy: turn to him", "with the enemy not in view: the left-right turn from his view to the believed place (F.belief's) "
     "/ 180 (+: left)", "degrees / 180", "belief"),
    ("the believed enemy: pitch to him", "the same, up-down (Quake's sign: + = down) / 90", "degrees / 90", "belief"),
)
# the brain's (S4): named now so the block's layout is final; value 0 and not known until the network's side fills them
BRAIN = (
    ("the brain: he has me in view while I cannot see him", "(S4) the brain's belief that the enemy has him in view while he cannot see "
     "the enemy"),
    ("the brain: where he next appears, turn", "(S4, G-05) the bearing left-right from his view to where the enemy will next come into "
     "view / 180"),
    ("the brain: where he next appears, pitch", "(S4) the same, up-down / 90"),
    ("the brain: he appears within 2 s", "(S4) the brain's belief that the enemy comes into view within 2 s"),
    ("the brain: his distance in half a second", "(S4, G-05) the brain's place of the unseen enemy in half a second, its distance / 1000"),
    ("the brain: I die first", "(S4) within 5 s of a contact, the brain's belief that he dies first"),
    ("the brain: he dies first", "(S4) the same for the enemy"),
    ("the brain: the fight's margin", "(S4) the stack the winner of that fight is left with (+: him) / 200"),
    ("the brain: damage I deal in 5 s", "(S4) / 200"),
    ("the brain: damage he deals in 5 s", "(S4) / 200"),
    ("the brain: the mega race", "(S4) the brain's belief that he reaches the mega health first"),
    ("the brain: the red armor race", "(S4) the same for the red armor"),
    ("the brain: he is coming for me", "(S4) what the enemy is going for: him"),
    ("the brain: he is going for the mega", "(S4) the mega health"),
    ("the brain: he is going for the red armor", "(S4) the red armor"),
    ("the brain: he is shooting at me", "(S4) the brain's belief that the enemy is shooting at him"),
    ("the brain: he is out of ammo or nearly", "(S4) for the weapon in the enemy's hand"),
) + tuple(("the brain: the worth of the {}".format(nm), "(S4) the every-frame part's answer: what that weapon would deal from here")
          for nm in ("rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
                     "heavy machine gun", "gauntlet")) + tuple(
    ("the brain: a shot now would hit with the {}".format(nm), "(S4) the every-frame part's answer: a shot of it now would hit")
    for nm in ("rocket launcher", "railgun", "lightning gun", "machine gun", "shotgun", "grenade launcher", "plasma gun",
               "heavy machine gun", "gauntlet"))
COLUMNS = tuple(x[0] for x in ENEMY) + tuple(x[0] for x in SELF) + tuple(x[0] for x in BRAIN)
IX = {nm: j for j, nm in enumerate(COLUMNS)}
WIDTH = len(COLUMNS)
PLACEHOLDERS = tuple(x[0] for x in BRAIN)
ARRAYS = (("sit", "[seats, WIDTH] float32: the situation block"), ("sit_known", "[seats, WIDTH] float32: each cell's known flag"))


def describe():
    """[(name, description, unit, source)] every column of the block, in order (for SPEC)"""
    return list(ENEMY) + list(SELF) + [(nm, d, "share", "brain (placeholder, S4)") for nm, d in BRAIN]


class GameSituationPart:
    """the situation block, and the one call that makes the side tables (see the module's note)"""

    def _side_tables(self, F, out):
        """(3.0f S1) observe()'s one call, after the weapon rows: with a seat's SIDE_TABLES on, the fair records brought up to the frame,
        the enemy's rows (erows, erows_known) and the situation block (sit, sit_known); else all four None and nothing is done (no delay
        line, no trace, no random number)"""
        T = (self.__dict__.get("_wr") or {}).get("tables")
        if T is None:
            self.erows = self.erows_known = self.sit = self.sit_known = None
            return
        self._fr_update(F)
        on = np.asarray(T["on"], bool)
        self.erows, self.erows_known = self._enemy_rows(F, out, T)
        self.sit, self.sit_known = self._situation(F, out, T)
        for a in (self.erows, self.erows_known, self.sit, self.sit_known):
            a[~on] = 0.0

    def _belief_quiet(self, key, rows):
        """the believed place as the reader `key` reads it (_bel_src), its reading counters put back as they were (a reader that counts
        no reading: game_inputs._in_fight_options's way)"""
        brain_read = self.stats.get("brain_read")
        brain_read = None if brain_read is None else np.copy(brain_read)
        bel, ok = self._bel_src(key, rows)
        if brain_read is not None:
            self.stats["brain_read"] = brain_read
        else:
            self.stats.pop("brain_read", None)
        return bel, ok

    def _situation(self, F, out, T):
        n = self.n
        S_ = np.zeros((n, WIDTH), np.float32)
        K = np.zeros((n, WIDTH), np.float32)
        c = IX
        rows = np.arange(n)
        alone = np.asarray(T.get("alone", np.zeros(n, bool)), bool)
        vis = np.asarray(F.visible, bool)[:n] & ~alone
        alive = np.asarray(self.hp[:n]) > 0
        wr = self.__dict__.get("_wr") or {}

        def put(name, value, known):
            S_[:, c[name]] = np.asarray(value, np.float64) * np.asarray(known, bool) + 0.0   # (3.0g G1a: never -0 where not known)
            K[:, c[name]] = np.asarray(known, bool)
        # ---- the enemy: his believed stack
        st = wr.get("stack")
        if st is not None:
            h, a = (np.asarray(x, np.float64)[:n] for x in st)
            put("the enemy's believed health", h / STACK_SCALE, ~alone)
            put("the enemy's believed armor", a / STACK_SCALE, ~alone)
            put("the enemy's believed stack", (h + a) / (2 * STACK_SCALE), ~alone)
        # ---- where he is, how he moves
        known = np.asarray(T.get("known", np.zeros(n, bool)), bool)
        if "place" in T:
            place, dist = np.asarray(T["place"], np.float64), np.asarray(T["dist"], np.float64)
            put("the enemy's distance", np.minimum(dist / 1000.0, 4.0), known)
            own = np.asarray(F.pos, np.float64)[:n]
            dz = place[:, 2] - own[:, 2]
            put("the height between us", np.clip(dz / 200.0, -3.0, 3.0), known)
            put("the enemy higher", dz > HIGHER, known)
            put("I am higher", dz < -HIGHER, known)
            to_me = own - place
            flat = np.hypot(to_me[:, 0], to_me[:, 1]) + 1e-6
            line = to_me / (np.linalg.norm(to_me, axis=1) + 1e-6)[:, None]
            ev = np.asarray(F.enemy_vel, np.float64)[:n]
            # across his view: the level velocity across the line, + toward his left (his left: the line from him to the enemy turned
            # a quarter counter-clockwise, seen from above)
            left = np.stack([to_me[:, 1] / flat, -to_me[:, 0] / flat], 1)
            put("the enemy's speed toward me", (ev * line).sum(1) / 400.0, vis)
            put("the enemy's speed across my view", (ev[:, :2] * left).sum(1) / 400.0, vis)
        put("the enemy seen now", vis, ~alone)
        put("seconds since the enemy was seen", np.minimum(self.fr_seen_t[:n] / 5.0, 1.0), (self.fr_seen_t[:n] < FR_NONE_AGE - 1.0) & ~alone)
        shots = out.get(SHOTS_GROUP)
        if shots is not None:
            put("the enemy firing", np.asarray(shots, np.float32)[:n, 0] > 0.5, ~alone)
        put("the enemy in the air", np.asarray(self._enemy_as_seen["air"], bool)[:n], vis)
        # his facing as he sees it (with its drifting error: the group "enemy"'s facing input's own numbers)
        e_yaw = np.radians(np.asarray(self._enemy_as_seen["yaw"], np.float64)[:n])
        e_pos = np.asarray(self._enemy_as_seen["pos"], np.float64)[:n]
        own = np.asarray(F.pos, np.float64)[:n]
        facing = (np.arctan2(own[:, 1] - e_pos[:, 1], own[:, 0] - e_pos[:, 0]) - e_yaw + np.pi) % (2 * np.pi) - np.pi
        put("the enemy turned toward me", np.abs(np.degrees(facing)) <= FACING_CONE, vis)
        put("the enemy's facing off me", np.degrees(facing) / 180.0, vis)
        # ---- himself
        hp, ar = np.asarray(self.hp[:n], np.float64), np.asarray(self.armor[:n], np.float64)
        put("my health", np.maximum(hp, 0.0) / STACK_SCALE, np.ones(n, bool))
        put("my armor", ar / STACK_SCALE, np.ones(n, bool))
        put("my stack", (np.maximum(hp, 0.0) + ar) / (2 * STACK_SCALE), np.ones(n, bool))
        cover = out.get(COVER_GROUP)
        gain = float(SIGHT24_G)
        if cover is not None and gain > 0:
            bel, bel_ok = self._belief_quiet("cover24", np.nonzero(~alone & alive & ~np.asarray(F.visible, bool)[:n])[0])
            bel_ok = np.asarray(bel_ok if bel_ok is not None else np.zeros(n, bool), bool)[:n]
            age_s = np.asarray(getattr(self, "v02_bt_now", np.full(n, 99.0, np.float32)), np.float32)[:n]
            has_ref = ~alone & alive & (np.asarray(F.visible, bool)[:n] | (bel_ok & (age_s < 5.0)))   # (the group's own rule)
            flags = np.asarray(cover, np.float64)[:n, COVER_COLS] / gain
            for j, nm in enumerate(("cover: in cover", "cover: step left", "cover: step right", "cover: step back")):
                put(nm, flags[:, j] > 0.5, has_ref)
        # the nearest enemy shell he sees: the projectiles group's first slot and _proj's closest pass
        near = np.asarray(F.near_projectiles, np.float64)[:n]
        more = getattr(self, "_projectiles_beyond_two", None)
        has_shell = (near[:, 6] + near[:, 7] + near[:, 8]) > 0.5
        if more is not None and has_shell.any():
            more_cols = np.asarray(more, np.float64)[:n, 9 * N_PROJ_MORE:].reshape(n, N_PROJ + N_PROJ_MORE, 3)
            closest_s = more_cols[:, 0, 1] * 2.0
            put("the nearest enemy shell: seconds to its closest pass", np.minimum(closest_s / 2.0, 1.0), has_shell)
            put("the nearest enemy shell: how close it passes", more_cols[:, 0, 2], has_shell)
            rel_pos = near[:, 0:3] * 1000.0                  # (in his view's frame: forward, left, up)
            rel_vel = near[:, 3:6] * 1000.0 - np.asarray(F.rot(np.asarray(F.vel)[:n]), np.float64)
            passing = rel_pos + rel_vel * closest_s[:, None]
            put("the nearest enemy shell: passes on my left", np.clip(passing[:, 1] / 100.0, -3.0, 3.0), has_shell)
        w_in = np.asarray(self.weapon[:n], np.int64)
        am = np.where(w_in == G, 1.0, np.asarray(self.ammo[:n], np.float64)[rows, w_in] / np.asarray(AMMO_MAX, np.float64)[w_in])
        put("my ammo for the weapon in hand", am, np.ones(n, bool))
        # ---- the bearing to the believed enemy, while he is not in view (F.belief: the group "weapon choice"'s believed place)
        bel, bel_ok = F.belief["bel"], np.asarray(F.belief["bel_ok"], bool)[:n]
        unseen = ~np.asarray(F.visible, bool)[:n] & bel_ok & ~alone
        if unseen.any():
            ey, ep = self._aim_at(np.asarray(F.eye, np.float64)[:n], np.asarray(bel, np.float64)[:n] + np.array([0.0, 0.0, 4.0]),
                                  np.asarray(F.yaw, np.float64)[:n], np.asarray(F.pitch, np.float64)[:n])
            put("the believed enemy: turn to him", ey / 180.0, unseen)
            put("the believed enemy: pitch to him", np.clip(ep / 90.0, -1.0, 1.0), unseen)
        # (the brain's columns: S4 fills them from the network's side; 0 and not known here)
        return S_, K
