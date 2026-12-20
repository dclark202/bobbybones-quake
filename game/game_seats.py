"""(3.0d, W-059 stage 2b; CLAUDE.md rule 10) The per-player settings each seat plays under: a value a seat for every name of
SEAT_OWN, made at the set-up from the settings file (the file's per-player block) and laid over per seat from a network's own saved
block (set_seat_block), so that every network plays under its own saved settings in every seat, the control and the league's
networks included. Methods of the game (DuelEnv).

One code path: the game reads these names only through `seat(name)`, a value per seat, whether every seat has the file's value (the
learner's seats, the replay) or some seats have a save's own. The arrays keep the exact value the file or the block gives (float64 for
a number, int64 for a count of frames, bool for a switch); each reader casts to the type its arithmetic is done in, so a seat at the
file's value computes to the bit what the module's one number computed before (a Python float against a float32 array is taken as
float32: the reader casts the per-seat float64 to float32 at that place).

The eyes' per-seat names (SEAT_AIM's others, read through `_sa`) are kept as they were: one number unless a check sets env.seat_aim.
A name given in env.seat_aim (checks/arena.py's way) wins over the table here."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names: np, S)
from weapon_tables import WEAPON_ORDER, weapon_set, weapon_weights  # noqa: E402  (ex_3.0_2: the per-weapon settings' text)

# name: (the type its value is kept in, the settings file's value, what it is). Every name here is in the settings file's per-player
# block and in DuelEnv.SEAT_AIM (so the checks' per-seat path, checks/run.py, carries it too).
SEAT_OWN = {
    # his hand on the mouse
    "MOTOR_NOISE": (np.float64, S.MOTOR_NOISE, "hand noise: this share of the view's movement a frame"),
    "MOTOR_BASE": (np.float64, S.MOTOR_BASE, "hand noise: plus this a frame [degrees]"),
    "PAD_DEG": (np.float64, S.PAD_DEG, "the mouse pad's width [degrees of turning]"),
    "HB_CODIR": (np.float64, S.HB_CODIR, "the hand's bandwidth widened only while view and command turn the same way (1) or always (0)"),
    # his keys
    "FIRE_HOLD": (np.int64, S.FIRE_HOLD, "the fire finger's hold after it acts [frames]"),
    "KEY_BURST": (np.float64, S.KEY_BURST, "the left hand's budget of key actions"),
    "KEY_EVERY": (np.int64, max(1, int(S.KEY_EVERY)), "the left hand is read every this many frames"),
    "KEY_RATE": (np.float64, S.KEY_RATE, "the budget's refill [key actions a second]"),
    "KEY_SETS": (np.bool_, S.KEY_SETS, "work out the values each key output could have taken and played the same (the trainer's)"),
    # (3.0d) where his targets lead; what he is told
    "ENEMY_WAY": (np.bool_, S.ENEMY_WAY, "'the enemy' leads to the standing point nearest the place he believes the enemy at"),
    "HEAR_TREND": (np.bool_, S.HEAR_TREND, "hearing's 'coming or going' and 'trend known' are live"),
    "NOISE_DELAYED": (np.bool_, S.NOISE_DELAYED, "'made a noise near a believed enemy' tests the enemy's place as old as his reaction time"),
    "ENEMY_ITEM_SEEN": (np.bool_, S.ENEMY_ITEM_SEEN, "'enemy has the mega / red armor' is set when the pickup is seen or heard"),
    # (ex_3.0_3, DEVIATIONS.md 34) where his rockets and plasma are told to aim (game/inputs_groups.py _lead)
    "PREDICTS_ENEMY_RIGHT": (np.bool_, S.PREDICTS_ENEMY_RIGHT, "his inputs that tell where the enemy he sees will be read the enemy's path (game/enemy_ahead.py)"),
    # (ex_3.0_3, DEVIATIONS.md 36) what he senses of the enemy now and remembers of him (game/game_senses*.py, inputs_groups*.py, weapon_rows.py)
    "SEES_ENEMY_RIGHT": (np.bool_, S.SEES_ENEMY_RIGHT, "what he senses of the enemy and remembers of him: the old place forgotten at his death, the crouched enemy's height, the lightning noticed this frame"),
    # (3.0d) the network's own two: the frame's draw and the network read them from the save; the game keeps them a seat (the checks,
    # the draw's per-seat reader)
    "AIM_DICE_MEMORY_MS": (np.float64, S.AIM_DICE_MEMORY_MS, "the aim's dice memory [ms]"),
    "HOLD_TARGETS": (np.bool_, S.HOLD_TARGETS, "the pros' eight holding places among his targets"),
    # (3.0e, change 19) the network's own: the targets that lead nowhere for him this round never drawn (teacher/torch_policy.py
    # target_mask on the game's target_absent); the game keeps it a seat (the checks, the server's settings check)
    "ABSENT_TARGET_MASK": (np.bool_, S.ABSENT_TARGET_MASK, "a target that leads nowhere for him for the whole round is never drawn"),
    # (3.1, W-105) the trace his senses use (game/game_sense_trace.py)
    "SENSE_POINT": (np.bool_, S.SENSE_POINT, "his senses trace a thin line (a point), as the real game's sight; off: a 2-unit box"),
    # (3.0e) the weapon keys he may draw (the network's own: teacher/torch_policy.py wkey_mask)
    "WEAPON_KEY_MASK": (np.bool_, S.WEAPON_KEY_MASK, "a weapon key for a weapon he does not own, or owns with no ammo, is never drawn"),
    # (3.0f S1) the tables beside his inputs (game/weapon_rows.py, enemy_rows.py, situation.py, fair_records.py)
    "SIDE_TABLES": (np.bool_, S.SIDE_TABLES, "the side tables: his rows for unowned weapons too, the enemy's rows, the situation block"),
    # (3.0f S2; 3.0g G0) the aim label and the fight's close (game/cf_common.py): worked out for his seats; off: nothing of them is computed or kept
    "AIM_LABEL": (np.bool_, S.AIM_LABEL, "the aim label of the instant weapons and the fight's close are worked out for this seat (game/cf_common.py)"),
    # (3.0d-rr) the lightning gun banned for this seat: never owned (a life's start, a recorded start, a pad, a dropped one); its pad or a
    # dropped one he touches is taken as for anyone and gives him nothing (game_setup._fresh_weapons, game_rounds_end, game_step, game_weapons)
    "NO_LG": (np.bool_, S.NO_LG, "the lightning gun is never his; its pad or a dropped one he touches is taken and gives him nothing"),
    # (ex_3.0_2) his pay by weapon (game/game_pay.py: the damage he deals; game/game_pay_items.py: the order pay; game/game_pay_win.py: the
    # judge): each a row of the nine weapons a seat ([seats, 9]), written in the file and in a save's block as text (WEAPON_TABLES)
    "DMG_W": (np.float64, S.DMG_W, "the weight of each weapon's damage in his pay (a point dealt with it pays DMG_REWARD x the weight)"),
    "UNOWNED_IN_PAY": (np.bool_, S.UNOWNED_IN_PAY, "the weapons his pay counts as never his (no order pay at their pickup, not counted in the "
                       "order; the win judge counts them never his)"),
    # (ex_3.0_3) the far-rail bonus (game/game_weapons.py _rail): what he gets by his own far rail hits and what he loses by the enemy's
    "RAIL_FAR_PAY": (np.float64, S.RAIL_FAR_PAY, "the far-rail bonus: pay for his rail hit at 800 units or more (0 up to 500), the same "
                     "taken from him when he is hit"),
}


# (ex_3.0_2) the names whose value is a row of the nine weapons, kept [seats, 9]: written as text, read by these
WEAPON_TABLES = {"DMG_W": weapon_weights, "UNOWNED_IN_PAY": weapon_set}   # (game/weapon_tables.py)
assert WEAPON_ORDER == tuple(WEAPONS), "game/weapon_tables.py's weapon order is the game's"


def _seat_value(name, value):
    """a per-seat name's value as the table keeps it: a weapon table's text read into its row of nine; any other as given"""
    if name in WEAPON_TABLES and isinstance(value, str):
        return WEAPON_TABLES[name](value)
    return value

# the value each 3.0d name had in 3.0c's game (what a save made before 3.0d plays, its block lacking the name), and each name added
# after 3.0d at the value it had in 3.0d's game (what a save made before it plays: 3.0d's end, the teacher)
from settings_30c import BEFORE_30D, RETIRED, added_after_30d  # noqa: E402
from weapon_tables import WEAPON_ORDER, weapon_set, weapon_weights  # noqa: E402
assert tuple(WEAPON_ORDER) == tuple(WEAPONS), "game/weapon_tables.py WEAPON_ORDER is not the game's WEAPONS"


def check_values(v):
    """the conditions a seat's values must meet (each name's own and the ones between names) -> [what fails]"""
    bad = []
    pad = np.asarray(v["PAD_DEG"], np.float64)
    if not ((pad >= 60.0) & (pad <= 2000.0)).all():
        bad.append("PAD_DEG must be within 60 .. 2000 (degrees)")
    if not (np.asarray(v["FIRE_HOLD"]) >= 1).all():
        bad.append("FIRE_HOLD must be at least 1 frame")
    if not (np.asarray(v["KEY_EVERY"]) >= 1).all():
        bad.append("KEY_EVERY must be at least 1 frame")
    if (np.asarray(v["KEY_SETS"], bool) & (np.asarray(v["KEY_EVERY"]) != 1)).any():
        bad.append("KEY_SETS needs KEY_EVERY 1 (a reading of the left hand every frame)")
    if "AIM_DICE_MEMORY_MS" in v and not (np.asarray(v["AIM_DICE_MEMORY_MS"], np.float64) >= 0.0).all():
        bad.append("AIM_DICE_MEMORY_MS must be 0 or more")
    if "DMG_W" in v and not (np.isfinite(np.asarray(v["DMG_W"], np.float64)).all() and (np.asarray(v["DMG_W"], np.float64) >= 0.0).all()):
        bad.append("DMG_W: every weight a number of 0 or more")
    if "RAIL_FAR_PAY" in v and not (np.isfinite(np.asarray(v["RAIL_FAR_PAY"], np.float64)).all() and (np.asarray(v["RAIL_FAR_PAY"], np.float64) >= 0.0).all()):
        bad.append("RAIL_FAR_PAY must be a number of 0 or more")
    return bad


def refill_keys(key_burst, key_rate, key_tok):
    """the left hand's budget a frame on: refilled at each seat's KEY_RATE, capped at its KEY_BURST (float32, as the one number
    was: the refill and the cap are rounded to float32 first, as a Python float meeting a float32 array is)"""
    burst = np.asarray(key_burst, np.float64).astype(np.float32)
    refill = (np.asarray(key_rate, np.float64) * DT).astype(np.float32)
    return np.minimum(burst, key_tok + refill).astype(np.float32)


class GameSeatsPart:
    """the per-player settings, a value a seat"""

    def _setup_seat_settings(self, su):
        """Makes every per-seat setting's array from the settings file (each seat at the file's value).
        Reads from the set-up's record: nothing (the seats' count is self.n, set by _setup_seats)
        Sets on the game: seat_settings"""
        self.seat_settings = {k: (np.tile(np.asarray(_seat_value(k, val), dt), (self.n, 1)) if k in WEAPON_TABLES else np.full(self.n, val, dt))
                              for k, (dt, val, _) in SEAT_OWN.items()}
        bad = check_values(self.seat_settings)
        if bad:
            raise ValueError("the settings file's per-player block: " + "; ".join(bad))

    # the fingers' own per-seat limits, as attributes the fingers' state copies (_KeyState.NAMES: the locked-finger sets, the keys
    # that will play, the trainer's copy of every worker's fingers): properties, not state of the game
    @property
    def fire_hold(self):
        return self.seat("FIRE_HOLD")

    @property
    def key_burst(self):
        return self.seat("KEY_BURST")

    @property
    def key_rate(self):
        return self.seat("KEY_RATE")

    @property
    def key_every(self):
        return self.seat("KEY_EVERY")

    def seat(self, name):
        """the per-seat value of a name of SEAT_OWN [seats], in the type the table keeps it in: env.seat_aim's (a check's) if it gives
        the name, else the seat's own (the file's, or a save's laid over it by set_seat_block)"""
        dt = SEAT_OWN[name][0]
        sa = getattr(self, "seat_aim", None)
        if sa is not None and name in sa:
            return np.asarray(sa[name]).astype(dt)[:self.n]
        return self.seat_settings[name]

    def lg_banned(self, seat):
        """(3.0d-rr) seat's NO_LG: the lightning gun is never his (one reader for every place that gives a weapon)"""
        return bool(self.seat("NO_LG")[int(seat)])

    def _lg_strip(self, seats):
        """(3.0d-rr) the seats `seats`, just given NO_LG (a network's block laid over seats whose lives began under the file's value: the
        trainer's learner seats, a check's), lose the lightning gun at once: not owned, no rounds; one in hand is put away for the first
        usable weapon of the empty gun's own order (game_weapons._step_trigger: AUTO_ORDER)"""
        for s in np.asarray(seats, np.int64):
            self.has[s, LG] = False
            self.ammo[s, LG] = 0.0
            if int(self.weapon[s]) == LG:
                usable = self.has[s] & (self.ammo[s] > 0)
                usable[G] = True
                self.weapon[s] = AUTO_ORDER[usable[AUTO_ORDER].argmax()]

    def set_seat_block(self, seats, block):
        """the seats `seats` play under a network's own saved per-player block (CLAUDE.md rule 10): block is the save's [player]
        block, nested by part ({"eyes": {...}, "hand": {...}, "keys": {...}, ...}) or flat ({name: value}), the save's whole block. Every
        name of SEAT_OWN the block gives is laid over those seats; a SEAT_OWN name the block lacks (a save made before 3.0d) takes the
        value it had in 3.0c's game (BEFORE_30D) where it has one; a name added after 3.0d that the block lacks (a save made before it:
        3.0d's end) takes the value it had in 3.0d's game (BEFORE_31, BEFORE_30E: after_30d); else it stays the file's; every eyes' per-seat name (DuelEnv.SEAT_AIM's
        others) goes into env.seat_aim. Their left hand's budget starts full at their own KEY_BURST. -> the block's names the game takes
        for every seat alike (not per seat), with the block's value, for the caller to report"""
        flat = {}
        for k, v in block.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        known = {k for p, names in S.parts.items() if p == "player" or p.startswith("player.") for k in names}
        unknown = sorted(k for k in flat if k not in known and k not in RETIRED)
        if unknown:
            raise ValueError("a network's player block names {}: neither a per-player name of the settings file nor a retired one "
                             "(game/settings_30c.py RETIRED)".format(unknown))
        flat = {k: v for k, v in flat.items() if k not in RETIRED}     # (a save made before their deletion holds them; nothing reads them)
        full = dict({k: v for k, v in dict(BEFORE_30D, **added_after_30d()).items() if k not in flat}, **flat)
        return self.set_seat_values(seats, full)

    def set_seat_values(self, seats, values):
        """the named per-seat values ({name: value}) laid over the seats `seats`, the other names as they are (a test's or a tool's way;
        a network's block goes by set_seat_block) -> the names the game takes for every seat alike (not per seat)"""
        seats = np.asarray(seats, np.int64)
        new = {k: a.copy() for k, a in self.seat_settings.items()}
        for k, (dt, _, _) in SEAT_OWN.items():
            if k in values:
                new[k][seats] = np.asarray(_seat_value(k, values[k])).astype(dt)
        bad = check_values(new)
        if bad:
            raise ValueError("the seats' per-player values: " + "; ".join(bad))
        self.seat_settings = new
        eyes = [k for k in type(self).SEAT_AIM if k not in SEAT_OWN and k in values]
        if eyes:
            sa = dict(getattr(self, "seat_aim", None) or {})
            for k in eyes:
                if k not in sa:
                    sa[k] = np.full(self.n, float(np.asarray(self._sa(k)).ravel()[0]), np.float64)
                sa[k] = np.array(sa[k], np.float64, copy=True)
                sa[k][seats] = float(values[k])
            self.seat_aim = sa
        if "KEY_BURST" in values:
            self.key_tok[seats] = np.asarray(self.seat("KEY_BURST"), np.float32)[seats]
        if "NO_LG" in values and getattr(self, "has", None) is not None:
            self._lg_strip(seats[np.asarray(self.seat("NO_LG"), bool)[seats]])
        return {k: v for k, v in values.items() if k not in SEAT_OWN and k not in type(self).SEAT_AIM}
