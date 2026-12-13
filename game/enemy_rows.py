"""(3.0f S1, the card's section 1; docs/design/TABLES.md sections 4 and 5) The enemy's nine weapon rows: for every seat whose SIDE_TABLES is
on, on every frame, one row for each of the enemy's nine weapons, `erows` [seats, 9, len(COLUMNS)] float32, each cell with a known flag
beside it, `erows_known` [seats, 9, len(COLUMNS)] float32 (1: the value is a reading; 0: nothing is known, the value 0). Kept on the game by
observe() (GameSituationPart._side_tables); None while no seat's SIDE_TABLES is on. Not in the flat inputs: the teacher reads it through
a side part (S4), the meld's network as a table.

One table of the weapons' fixed facts for both sides: the first columns are game/weapon_rows.py's FIXED (the same values, FIXED_VALUES,
never a copy). Then the live facts, every one from his own knowledge (CLAUDE.md rule 12):
  - what he knows of the enemy's weapons: the fair records (game/fair_records.py: sight in view, shots seen or heard, the hum, pickups seen
    or heard, since the enemy's last death he knows of);
  - his own distance against each weapon's reach, now and in half a second: the enemy's place the group "weapon choice" has (seen, or
    believed) and its carry by half a second (game/weapon_rows.py _wr_tables);
  - a hit of it would kill me: the game's armor rule (inputs_weapon_choice.would_kill, the rule of game_weapons._damage) on his own health
    and armor, the weapon's damage a hit, the shotgun's pellets landing at that distance (game_weapons.sg_pellets_landing);
  - his reload: the group "enemy shots"'s own column (game/inputs_groups.py _in_enemy_shots, "reload left": the weapon's reload less the
    seconds since the shot he saw or heard, / 1.5, as old as his reaction time), on the row of that shot's weapon;
  - the enemy changing weapon: the fair records' seen switch (two consecutive frames in view, one life), with the switch's time left.
The brain's two columns (his belief of the enemy's bag and ammo) are S4's: named here, value 0, known 0, until the network fills them."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from weapon_rows import FIXED, FIXED_VALUES, N_FIXED, REACH, RATIO_CAP  # noqa: E402
from inputs_weapon_choice import would_kill  # noqa: E402
from game_weapons import sg_pellets_landing  # noqa: E402

AGE_SCALE = 5.0                                              # seconds: the record's age / 5, clipped at 1
SHOTS_GROUP = "enemy shots"                                  # the group whose "reload left" the rows read (its columns, in order:)
SHOTS_RELOAD = 3 + NW                                        # a shot this frame, its fading, seconds / 3, the weapon (9), the reload left
SHOTS_WEAPON = slice(3, 3 + NW)

LIVE = (
    ("in his hand as last known", "1 on the row of the weapon he last saw in the enemy's hand (noticed in view), saw or heard him fire, or "
     "heard hum (the railgun's, the lightning gun's within 500 units), whichever is newest, since the enemy's last death he knows of "
     "(game/fair_records.py fr_w)", "flag", "fair record"),
    ("how old the last known weapon is", "the seconds since that evidence (as old as his reaction time when it came) / 5, clipped at 1; the "
     "same on every row", "seconds / 5", "fair record"),
    ("seen or heard in his possession", "1: since the enemy's last death he knows of, he saw the enemy hold it (noticed in view), saw or "
     "heard him fire it, heard its hum, or saw or heard him take it (game/fair_records.py fr_poss); 0: no such evidence (not: not owned)",
     "flag", "fair record"),
    ("the brain's belief: in his possession", "(S4) the brain's truth-trained belief that the enemy owns it; 0 and not known until the "
     "network fills it", "share", "brain (placeholder)"),
    ("the brain's belief: his ammo for it", "(S4) the brain's belief of the enemy's ammo for it / a full load; 0 and not known until the "
     "network fills it", "share", "brain (placeholder)"),
    ("my distance against its reach", "his eye's distance to the enemy's place (seen, or believed: the group 'weapon choice''s) / the "
     "weapon's reach (game/weapon_rows.py REACH), clipped at 4", "share of the reach", "sight or belief"),
    ("I am inside its reach", "1: that distance is within the weapon's reach", "flag", "sight or belief"),
    ("my distance against its reach in half a second", "the same in half a second (game/weapon_rows.py ADD's: both carried by the "
     "velocities he knows; an unseen enemy's believed place not carried)", "share of the reach", "sight or belief"),
    ("I am inside its reach in half a second", "1: that distance is within the weapon's reach", "flag", "sight or belief"),
    ("a hit of it would kill me", "1: one hit of it (its damage a hit; the shotgun's: the pellets landing at that distance on his box, "
     "the blast's own rule) would kill him by the game's armor rule on his own health and armor (the armor takes ceil(0.66 x the hit) "
     "while it lasts)", "flag", "own state"),
    ("his reload left after the shot I perceived", "on the row of the weapon of the enemy's last shot he saw or heard (within 5 s): the "
     "group 'enemy shots''s 'reload left' (its reload less the seconds since that shot, / 1.5, clipped 0 to 1, as old as his reaction "
     "time)", "seconds / 1.5", "sight or hearing"),
    ("he is changing to it (seen)", "1 on the row of the weapon the enemy was seen changing to: the weapon he held changed between two "
     "consecutive frames with the enemy noticed in view, no death of his known between them, while the switch is not done "
     "(game/fair_records.py fr_sw_w)", "flag", "sight"),
    ("seconds until that switch is done", "on that row: the switch's 0.425 s less his sight delay when seen, counted down, / 0.425",
     "seconds / 0.425", "sight"),
)
COLUMNS = tuple(f[0] for f in FIXED) + tuple(x[0] for x in LIVE)
IX = {nm: j for j, nm in enumerate(COLUMNS)}
WIDTH = len(COLUMNS)
ARRAYS = (("erows", "[seats, 9, WIDTH] float32: the enemy's nine weapon rows"),
          ("erows_known", "[seats, 9, WIDTH] float32: each cell's known flag"))


def describe():
    """[(name, description, unit, source)] every column of a row, in order (for SPEC)"""
    out = [(f[0], f[1] + " (the same fixed table as his own rows: game/weapon_rows.py FIXED)", "fixed", f[2]) for f in FIXED]
    out += [(nm, d, u, src) for nm, d, u, src in LIVE]
    return out


class GameEnemyRowsPart:
    """the enemy's nine weapon rows (see the module's note)"""

    def _enemy_rows(self, F, out, T):
        """[seats, 9, WIDTH] float32 rows and their known flags, from the weapon rows' kept values T (game/weapon_rows.py _wr_tables),
        the fair records and the group "enemy shots"'s output (out[SHOTS_GROUP]). Reads only"""
        n = self.n
        E = np.zeros((n, NW, WIDTH), np.float32)
        K = np.zeros((n, NW, WIDTH), np.float32)
        E[:, :, :N_FIXED] = FIXED_VALUES[None]
        K[:, :, :N_FIXED] = 1.0
        c = IX
        rows = np.arange(n)
        alone = np.asarray(T.get("alone", np.zeros(n, bool)), bool)
        # ---- the fair records
        kw = self.fr_w >= 0
        E[rows[kw], self.fr_w[kw], c["in his hand as last known"]] = 1.0
        K[:, :, c["in his hand as last known"]] = kw[:, None]
        E[:, :, c["how old the last known weapon is"]] = (np.minimum(self.fr_age / AGE_SCALE, 1.0) * kw)[:, None]
        K[:, :, c["how old the last known weapon is"]] = kw[:, None]
        E[:, :, c["seen or heard in his possession"]] = self.fr_poss
        K[:, :, c["seen or heard in his possession"]] = (~alone)[:, None]
        # (the brain's two: S4 fills them from the network's side; 0 and not known here)
        # ---- his distance against each weapon's reach, now and in half a second
        if "place" in T:
            known = np.asarray(T["known"], bool)
            for col, d in (("my distance against its reach", T["dist"]), ("my distance against its reach in half a second", T["dist_half"])):
                d = np.asarray(d, np.float64)
                E[:, :, c[col]] = np.minimum(d[:, None] / REACH[None, :], RATIO_CAP) * known[:, None]
                K[:, :, c[col]] = known[:, None]
                flag = "I am inside its reach" + (" in half a second" if col.endswith("half a second") else "")
                E[:, :, c[flag]] = known[:, None] & (d[:, None] <= REACH[None, :])
                K[:, :, c[flag]] = known[:, None]
            dist = np.asarray(T["dist"], np.float64)
        else:
            known, dist = np.zeros(n, bool), np.zeros(n)
        # ---- a hit of it would kill me (the game's armor rule on his own stack; the shotgun's pellets at that distance)
        dmg = np.repeat(np.asarray(W_DMG, np.float64)[None, :], n, 0)
        dmg[:, SG] = 0.0
        own_duck = np.asarray(self.duck[:n], bool)
        for s in np.nonzero(known)[0]:
            dmg[s, SG] = W_DMG[SG] * sg_pellets_landing(float(dist[s]) + 1e-6, 20.0 if own_duck[s] else 28.0, 0.0, 0.0)
        hp, armor = np.asarray(self.hp[:n], np.float64), np.asarray(self.armor[:n], np.float64)
        kill = would_kill(hp[:, None], armor[:, None], dmg, float(ARMOR_ABSORB)) & (dmg > 0) & (hp > 0)[:, None]
        E[:, :, c["a hit of it would kill me"]] = kill
        K[:, :, c["a hit of it would kill me"]] = (~alone)[:, None]
        K[:, SG, c["a hit of it would kill me"]] = known & ~alone
        # ---- his reload after the shot he perceived (the group "enemy shots"'s own column, as old as his reaction time)
        shots = out.get(SHOTS_GROUP)
        if shots is not None:
            shots = np.asarray(shots, np.float32)[:n]
            onehot = shots[:, SHOTS_WEAPON]
            recent = onehot.max(1) > 0.5
            sw = onehot.argmax(1)
            r_ = rows[recent]
            E[r_, sw[recent], c["his reload left after the shot I perceived"]] = shots[recent, SHOTS_RELOAD]
            K[r_, sw[recent], c["his reload left after the shot I perceived"]] = 1.0
        # ---- the enemy changing weapon (seen)
        sw_on = self.fr_sw_w >= 0
        E[rows[sw_on], self.fr_sw_w[sw_on], c["he is changing to it (seen)"]] = 1.0
        E[rows[sw_on], self.fr_sw_w[sw_on], c["seconds until that switch is done"]] = np.clip(self.fr_sw_left[sw_on] / float(SWITCH), 0.0, 1.0)
        vis = np.asarray(F.visible, bool)[:n]
        for col in ("he is changing to it (seen)", "seconds until that switch is done"):
            K[:, :, c[col]] = (vis | sw_on)[:, None]
        E[alone, :, N_FIXED:] = 0.0                        # (alone on the map: nothing of an enemy)
        K[alone, :, N_FIXED:] = 0.0
        return E, K
