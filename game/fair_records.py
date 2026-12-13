"""(3.0f S1, the card's section 1; first review F-07) The fair records: what each seat knows of the enemy's weapons, kept only from his own
senses. Methods of the game (DuelEnv), read by the enemy's weapon rows (game/enemy_rows.py) and the situation block (game/situation.py).

Why a record of its own (F-07, checked in the code): game/game_senses_sight.py _sm_note keeps the enemy's weapon in his history every frame
whether he is in view or not (its sm_hist entry 3, `self.weapon`, written each frame), so `_enemy_as_seen["weapon"]` is the enemy's true
weapon as old as the sight delay on every frame; today's inputs are fair only because they multiply it by "in view" (game/inputs_groups.py
_in_enemy's held block). And the clock "since seen" (F.since_seen, game/game_senses.py _step_sight_and_hearing: seen2 is set to 0 on
`noticed | heard`) is reset by hearing too. The records here read the enemy's weapon only on a frame he is noticed in view.

Every piece of evidence is taken as old as his reaction time, as his inputs take it (the pick observe() makes, _sight_delay_rows):
  - sight: on a frame F.visible (the enemy noticed in view, as old as his reaction time), the weapon _enemy_as_seen["weapon"] (the same
    pick), age 0 at the pick;
  - a shot: the shots' record (game_senses_hearing.note_shots: shot_t, shot_w for a shot he saw or heard; a rail's or lightning's line he
    saw) through a delay line of its own ("fr shots"), its age the record's seconds since the shot;
  - the hum: the railgun's or the lightning gun's hum, heard within HUM_RANGE (500 units; game_senses_hearing.hear sets ear_hum to the
    weapon when the nearest sound he heard was the hum, ear_t its seconds), through a delay line of its own ("fr hum");
  - a weapon taken: note_take's own rule for the stack belief (the enemy noticed in view, or the pickup within earshot and sent by the
    game, _evt_reach and _hear1), noted when note_take has it (game_senses_hunt.note_take calls _fr_took) and taken through a delay line
    of its own ("fr took"), as old as his reaction time; a take from before the round's start does not count (3.0g G0: the review's f.1,
    docs/runs/3.0f/GEMINI_CODE_REVIEW.md; before, it was known on the frame it happened);
  - the enemy's death: the seconds since his last death he knows of (e_life, set to 0 by note_death for every player of the match, the
    game's death message) through a delay line of its own ("fr elife"), as old as his reaction time, as his flat inputs read it (3.0g G0:
    the review's f.2; before, the records were cleared on the frame of the death).
A piece of evidence counts only if it is newer than the enemy's last death he knows of: its age at the pick under the delayed e_life. A
death he knows of clears the records; so does a round's start (game_senses_hunt._v02_round calls _fr_round, the one place the simulator
and the server reset a round).

The records (each [seats], kept on the game, made at the first observe() with a seat's SIDE_TABLES on):
  fr_w          the weapon in the enemy's hand as last known (-1: none known)
  fr_age        how old that is, seconds (99: none)
  fr_poss       [seats, 9] seen held or fired, heard fired, the hum heard, seen or heard taken, since his last known death
  fr_seen_t     seconds since the enemy was last noticed in view (sight only; 99: not since the round's start)
  fr_sw_w       the weapon the enemy is seen changing to (-1: none): the weapon seen changed between two consecutive frames both in view,
                with no death he knows of between them
  fr_sw_left    seconds until that switch is done: SWITCH (0.425 s) less his sight delay when seen, counted down
  fr_shot       [seats, 9] float32 (3.0f S4b, BUILD.md ANSWERS 15): 1 on the weapon of an enemy shot he perceives on this frame (the shots'
                record above, as old as his reaction time, newer than the enemy's last known death: its age fell since the frame before, a
                new shot seen or heard), else 0. The brain counts them over its tick (teacher/belief.py, the input "shots"), so rapid
                lightning and machine-gun fire is not lost to the tick's pooling
Draws no random number; changes nothing any other part of the game reads."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)

FR_NONE_AGE = 99.0
ARRAYS = (("fr_w", "[seats] int64: the weapon in the enemy's hand as last known, -1 none"),
          ("fr_age", "[seats] float64: its age, seconds (99 none)"),
          ("fr_poss", "[seats, 9] bool: seen or heard in his possession since his last known death"),
          ("fr_seen_t", "[seats] float64: seconds since the enemy was last noticed in view (sight only; 99 none)"),
          ("fr_sw_w", "[seats] int64: the weapon he is seen changing to, -1 none"),
          ("fr_sw_left", "[seats] float64: seconds until that switch is done"),
          ("fr_shot", "[seats, 9] float32: an enemy shot perceived on this frame, by weapon (3.0f S4b: the brain's shot count)"))


class GameFairRecordsPart:
    """the fair records of the enemy's weapons (see the module's note)"""

    def _fr_make(self):
        n = self.n
        self.fr_w = np.full(n, -1, np.int64)
        self.fr_age = np.full(n, FR_NONE_AGE, np.float64)
        self.fr_poss = np.zeros((n, NW), bool)
        self.fr_seen_t = np.full(n, FR_NONE_AGE, np.float64)
        self.fr_sw_w = np.full(n, -1, np.int64)
        self.fr_sw_left = np.zeros(n, np.float64)
        self.fr_prev_seen_w = np.full(n, -1, np.int64)     # the weapon seen on the frame before (-1: not in view)
        self.fr_prev_elife = np.full(n, FR_NONE_AGE, np.float64)
        self.fr_shot = np.zeros((n, NW), np.float32)         # (3.0f S4b) the shots perceived on this frame, by weapon
        self.fr_prev_shot_age = np.full(n, FR_NONE_AGE, np.float64)
        self.fr_took_now = np.zeros((n, NW), bool)           # (3.0g G0) the weapons he noted taken since the last update, to the delay line
        self.fr_round_f = np.zeros(n, np.int64)              # (3.0g G0) frames since the round's start (a delayed take before it is void)

    def _fr_clear(self, rows):
        self.fr_w[rows] = -1
        self.fr_age[rows] = FR_NONE_AGE
        self.fr_poss[rows] = False
        self.fr_sw_w[rows] = -1
        self.fr_sw_left[rows] = 0.0
        self.fr_prev_seen_w[rows] = -1

    def _fr_round(self, done):
        """a new round for these seats (game_senses_hunt._v02_round): nothing is known of the enemy's weapons, nor seen"""
        if getattr(self, "fr_w", None) is None:
            return
        rows = np.nonzero(np.asarray(done, bool))[0] if np.asarray(done).dtype == bool else np.asarray(done, np.int64)
        self._fr_clear(rows)
        self.fr_seen_t[rows] = FR_NONE_AGE
        self.fr_prev_elife[rows] = FR_NONE_AGE
        self.fr_took_now[rows] = False
        self.fr_round_f[rows] = 0

    def _fr_took(self, i, it):
        """player i took item it (game_senses_hunt.note_take): a weapon taken is in his possession for every other player who sees him
        (noticed) or hears the pickup within his event reach where the game sends it (note_take's own rule for the stack belief)"""
        if getattr(self, "fr_w", None) is None or self.item_def[it][0] != "wp":
            return
        if int(self.kind[self._match_of(i)]) == MOVE:
            return
        w = int(self.item_def[it][1])
        a2_ = getattr(self, "acq2", None)
        for j in self._mates(i):
            sees = bool(self.acquired[j]) if a2_ is None else bool(a2_[j, (self._slot(i) - self._slot(j)) % (a2_.shape[1] + 1) - 1])
            if sees or (_norm(self.state[j, :3] - self.state[i, :3]) < self._evt_reach(j) and self._hear1(j, i)):
                if self.foe[j] == i:
                    self.fr_took_now[j, w] = True            # (3.0g G0) known his reaction time later (_fr_update)

    def _fr_update(self, F):
        """the records brought up to this frame (observe() calls it after its groups, before the tables, when a seat's SIDE_TABLES is on)"""
        n = self.n
        if getattr(self, "fr_w", None) is None or len(self.fr_w) != n:
            self._fr_make()
        rows = np.arange(n)
        enemy = np.asarray(F.enemy, np.int64)[:n]
        slot = self._slot(enemy)
        delay_f = np.asarray(self.sight_delay_frames, np.int64)[:n]
        delay_s = delay_f.astype(np.float64) * DT
        e_life = np.asarray(self._evd("fr elife", np.asarray(self.e_life[rows, slot], np.float64)), np.float64)   # (3.0g G0, f.2: as old
        #                                                    as his reaction time, as his flat inputs read it)
        self.fr_round_f = self.fr_round_f + 1
        # ---- a death he knows of since the frame before: everything known of the enemy's weapons is void
        died = e_life < self.fr_prev_elife
        if died.any():
            self._fr_clear(np.nonzero(died)[0])
        self.fr_prev_elife = e_life.copy()
        # ---- the clocks run on
        self.fr_age = np.minimum(self.fr_age + DT, FR_NONE_AGE)
        self.fr_seen_t = np.minimum(self.fr_seen_t + DT, FR_NONE_AGE)
        self.fr_sw_left = self.fr_sw_left - DT
        ended = (self.fr_sw_w >= 0) & (self.fr_sw_left <= 1e-9)
        self.fr_sw_w[ended], self.fr_sw_left[ended] = -1, 0.0

        def after_death(age):                                # the evidence (its age at the pick) newer than his last known death
            return np.asarray(age, np.float64) < e_life
        # ---- sight: the enemy noticed in view (as old as his reaction time), the weapon at the same pick
        seen = np.asarray(F.visible, bool)[:n] & after_death(np.zeros(n))
        seen_w = np.asarray(self._enemy_as_seen["weapon"], np.int64)[:n]
        self.fr_seen_t[seen] = 0.0
        # ---- a shot he saw or heard, the hum heard: their records as old as his reaction time (delay lines of their own)
        shots = self._evd("fr shots", np.stack([np.asarray(self.shot_t[:n], np.float64), np.asarray(self.shot_w[:n], np.float64)], 1))
        shot_age, shot_w = shots[:, 0], shots[:, 1].astype(np.int64)
        shot_from = np.asarray(getattr(self, "shot_src", enemy)[:n], np.int64)
        shot_ok = (shot_age < FR_NONE_AGE - 1.0) & ((shot_from == enemy) | (self.G == 2)) & after_death(shot_age)
        new_shot = shot_ok & (shot_age < self.fr_prev_shot_age - 1e-6)     # (3.0f S4b) the record's age fell: a new shot perceived
        self.fr_prev_shot_age = shot_age.copy()
        self.fr_shot = np.zeros((n, NW), np.float32)
        self.fr_shot[rows[new_shot], shot_w[new_shot]] = 1.0
        hum = self._evd("fr hum", np.stack([np.asarray(self.ear_hum[:n], np.float64), np.asarray(self.ear_t[:n], np.float64)], 1))
        hum_w, hum_age = hum[:, 0].astype(np.int64), hum[:, 1]
        hum_ok = (hum_w >= 0) & (hum_age < FR_NONE_AGE - 1.0) & after_death(hum_age)
        # ---- (3.0g G0, f.1) a weapon he noted taken, as old as his reaction time, newer than the round's start and his last known death
        took = np.asarray(self._evd("fr took", self.fr_took_now), bool) & (delay_f < self.fr_round_f)[:, None] & after_death(np.zeros(n))[:, None]
        self.fr_took_now = np.zeros((n, NW), bool)
        self.fr_poss |= took
        # ---- in his hand as last known: the newest of the three
        for ok, w_, age_ in ((shot_ok, shot_w, shot_age), (hum_ok, hum_w, hum_age), (seen, seen_w, np.zeros(n))):
            newer = ok & (age_ <= self.fr_age)
            self.fr_w[newer], self.fr_age[newer] = w_[newer], age_[newer]
            self.fr_poss[rows[ok], w_[ok]] = True
        # ---- the enemy changing weapon: seen to change between two consecutive frames in view, no known death between
        changed = seen & (self.fr_prev_seen_w >= 0) & (seen_w != self.fr_prev_seen_w) & ~died
        if changed.any():
            self.fr_sw_w[changed] = seen_w[changed]
            self.fr_sw_left[changed] = np.maximum(float(SWITCH) - delay_s[changed], 0.0)
            done_now = changed & (self.fr_sw_left <= 1e-9)
            self.fr_sw_w[done_now] = -1
        self.fr_prev_seen_w = np.where(seen, seen_w, -1)

    def fr_known(self):
        """[seats] bool: the weapon in the enemy's hand is known (fr_w >= 0)"""
        return self.fr_w >= 0
