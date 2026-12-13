# 3.0f stage S1: the side tables, as built

What the simulator hands out beside the frame for the meld-like reading of 3.0f (the card's section 1; `docs/design/TABLES.md`
sections 4 and 5: each cell a value and a known flag). None of it is in the flat inputs (the 918-column list is unchanged). Written
by S1's worker from the code; the full description of every column is in each module's `describe()` (name, description, unit,
source), for SPEC.

## Who makes it, who may read it

- Made by `observe()` (`game/game_inputs.py`): the weapon rows (`game/weapon_rows.py`, `_weapon_rows`), then one call,
  `_side_tables` (`game/situation.py`), which brings the fair records up to the frame (`game/fair_records.py`) and makes the
  enemy's rows (`game/enemy_rows.py`) and the situation block (`game/situation.py`). One code path for the simulator and the
  server (the server's seat calls `observe()`; the round reset is `_v02_round`, which both call).
- Made only for a seat whose per-player `SIDE_TABLES` is true (`settings/game.toml [player.senses]`, true for him; a save made
  before 3.0f plays false: `game/settings_30c.py BEFORE_30F`). With no seat on, every new array is `None` and nothing else changes
  (tested to the bit, below). A seat whose name is off reads 0 everywhere, known 0, in the new arrays.
- Readers: S2's counterfactual labels (`game/cf_*.py`) may read every array; S4's side part in `teacher/` reads the tables (it
  fills the brain's placeholder columns from the network's side); the trainer stores them once beside the frame. Nothing in the
  game's own play reads them.
- Truth: none of it. Every value is his own sense, belief or state (CLAUDE.md rule 12); the fairness test changes the enemy's
  hidden weapon and bag and finds every value equal to the bit.

## The arrays (on the game, every frame)

| Array | Shape, type | What |
|---|---|---|
| `wrows` | [seats, 9, 33] float32 | His nine weapon rows (3.0e's, `weapon_rows.COLUMNS`). With `SIDE_TABLES` on, the aim point, expected damage, "a hit would kill" and own splash risk are made for a weapon he does not own too, and the rocket's floor point without the launcher in hand; an owned weapon's numbers are those of before to the bit |
| `wrows_add` | [seats, 9, 3] float32 | The columns added to each row (`weapon_rows.ADD_COLUMNS`); the full row is `wrows` then `wrows_add` (`weapon_rows.TABLE_COLUMNS`, 36) |
| `wrows_known` | [seats, 9, 36] float32 | The known flag of every column of the full row (`weapon_rows.KNOWN_RULE`) |
| `waim` | [seats, 9, 5] float32 | Each weapon's aim point's raw numbers (`AIM_RAW`: left-right and up-down degrees, the box's half width and half height in degrees, known and inside the reach). The rocket's row is the **body lead point** |
| `waim_floor` | [seats, 5] float32 | The rocket's **floor point** in the same form; its box is the floor point's square (below) |
| `erows` | [seats, 9, 23] float32 | The enemy's nine weapon rows (`enemy_rows.COLUMNS`) |
| `erows_known` | [seats, 9, 23] float32 | Their known flags |
| `sit` | [seats, 63] float32 | The situation block (`situation.COLUMNS`): 15 of the enemy, 13 of himself, 35 of the brain (placeholders) |
| `sit_known` | [seats, 63] float32 | Its known flags |
| `fr_w`, `fr_age` | [seats] int64, float64 | The weapon in the enemy's hand as last known (-1 none), its age in seconds (99 none) |
| `fr_poss` | [seats, 9] bool | Seen or heard in the enemy's possession since his last death he knows of |
| `fr_seen_t` | [seats] float64 | Seconds since the enemy was last noticed in view, sight only (99 none) |
| `fr_sw_w`, `fr_sw_left` | [seats] int64, float64 | The weapon he is seen changing to (-1 none), seconds until that switch is done |

`wrows`, `waim` exist whatever the name (3.0e's); `wrows_add`, `wrows_known`, `waim_floor`, `erows*`, `sit*` are `None` while no
seat's `SIDE_TABLES` is on; the `fr_*` records are made at the first frame a seat's name is on.

**The rocket's two aim points (for S2).** The body lead point is `waim[:, RL]` (the group "lead"'s computation at the rocket's
speed). The floor point is `waim_floor` (the group "rocket aim"'s floor point: under where the enemy will be when the rocket gets
there if seen, under the believed place if believed under 2.5 s ago with a clear line; made by `rocket_floor_seen` /
`rocket_floor_believed`, `game/game_inputs_belief.py`, one computation for the group and the rows). **Its crossing test** is a
60 x 60 unit square on the floor around the floor point (`weapon_rows.FLOOR_SQUARE` = 30, the second review's G-10): a rocket that
lands within 30 units of the floor under a standing player splashes him for at least 84 x (1 - 30 / 120) = 63 (the game's splash
falls to 0 at its radius, 120). In `waim_floor` its half width is atan(30 / the flat distance) and its half height half the
difference of the depression angles to its near and far edges (a square on the floor seen from above it is foreshortened); the row's
"crosshair on the floor point's square" is his view inside both. `weapon_rows.after_turn` reads `waim_floor` as it reads `waim`.

## His nine weapon rows: the full row (36 columns)

| # | Column | Unit | Known when |
|---|---|---|---|
| 0 | damage a hit | / 100 | always |
| 1 | seconds between shots | / 1.5 | always |
| 2 | instant | flag | always |
| 3 | flight seconds per 1,000 units | seconds | always |
| 4 | reach | thousands of units, clipped at 2 | always |
| 5 | spread | degrees / 3 | always |
| 6 | pellets | / 20 | always |
| 7 | splash radius | / 150 | always |
| 8 | arcs | flag | always |
| 9 | knockback | the game's factor | always |
| 10 | owned | flag | always |
| 11 | in hand | flag | always |
| 12 | seconds until it could fire | seconds / 2 | always |
| 13 | ammo | share of a full load (the gauntlet 1) | always |
| 14 | the enemy's place known | flag | always |
| 15 | the enemy's distance against the reach | share of the reach, clipped at 4 | the place known |
| 16 | inside the reach | flag | the place known |
| 17 | flight time to him now | seconds / 1.5 | the aim point known (rocket, plasma, grenade) |
| 18-21 | aim error left-right coarse, fine; up-down coarse, fine | degrees / 30, / 2, / 15, / 2 | the aim point known |
| 22 | the aim point is known | flag | always |
| 23 | the floor under the meeting point | degrees / 15 | the aim point known (rocket, plasma) |
| 24-27 | floor point error left-right coarse, fine; up-down coarse, fine | degrees | the floor point known (rocket) |
| 28 | the floor point is known | flag | always |
| 29 | crosshair on the point | flag | the aim point known |
| 30 | expected damage of a hit | damage / 100 | the shotgun: the place known; the others always |
| 31 | a hit would kill | flag | an enemy on the map |
| 32 | own splash risk | share | alive (rocket, grenade, plasma) |
| 33 | the enemy's distance in half a second against the reach | share of the reach | the place known |
| 34 | inside the reach in half a second | flag | the place known |
| 35 | crosshair on the floor point's square | flag | the floor point known (rocket) |

"His ammo for it" (asked) is column 13, 3.0e's "ammo", already in the row. "In half a second": seen, the enemy's seen place carried by
the velocity he reads over his sight delay and half a second more; unseen, the believed place itself (`F.belief`, the group "weapon
choice"'s, the rule's or the brain's as the belief's inputs read it; no velocity is believed); his own eye carried half a second by
his own velocity. Not known where nothing is believed.

## The enemy's nine weapon rows (23 columns)

| # | Column | Unit | Known when |
|---|---|---|---|
| 0-9 | the fixed facts, `weapon_rows.FIXED` (the same table, the same values) | as above | always |
| 10 | in his hand as last known | flag | a weapon is known |
| 11 | how old the last known weapon is | seconds / 5 | a weapon is known |
| 12 | seen or heard in his possession | flag (0: no evidence) | an enemy on the map |
| 13 | the brain's belief: in his possession | share | never yet (S4's) |
| 14 | the brain's belief: his ammo for it | share | never yet (S4's) |
| 15 | my distance against its reach | share of the reach | the place known |
| 16 | I am inside its reach | flag | the place known |
| 17 | my distance against its reach in half a second | share of the reach | the place known |
| 18 | I am inside its reach in half a second | flag | the place known |
| 19 | a hit of it would kill me | flag | an enemy on the map (the shotgun: the place known) |
| 20 | his reload left after the shot I perceived | seconds / 1.5 | on the row of that shot's weapon, within 5 s |
| 21 | he is changing to it (seen) | flag | the enemy in view or a switch running |
| 22 | seconds until that switch is done | seconds / 0.425 | the same |

## The situation block (63 columns)

| # | Column | Unit | Known when |
|---|---|---|---|
| 0-2 | the enemy's believed health, armor, stack | / 200, / 200, / 400 | an enemy on the map |
| 3 | the enemy's distance | thousands of units, clipped at 4 | the place known |
| 4 | the enemy's speed toward me | units a second / 400 | seen |
| 5 | the enemy's speed across my view | units a second / 400 (+ his left) | seen |
| 6 | the enemy seen now | flag | an enemy on the map |
| 7 | seconds since the enemy was seen (sight only) | seconds / 5 | seen once this round |
| 8 | the enemy firing (seen or heard) | flag | an enemy on the map |
| 9 | the height between us | units / 200 | the place known |
| 10 | the enemy higher (by more than 48) | flag | the place known |
| 11 | I am higher (by more than 48) | flag | the place known |
| 12 | the enemy in the air | flag | seen |
| 13 | the enemy turned toward me | flag | seen |
| 14 | the enemy's facing off me | degrees / 180 | seen |
| 15-17 | my health, armor, stack | / 200, / 200, / 400 | always |
| 18-21 | cover: in cover, step left, step right, step back | flag | the cover group's reference (seen, or believed under 5 s) |
| 22 | the nearest enemy shell: seconds to its closest pass | seconds / 2 | a shell seen |
| 23 | the nearest enemy shell: how close it passes | splash radii / 3 | a shell seen |
| 24 | the nearest enemy shell: passes on my left | units / 100 | a shell seen |
| 25 | my ammo for the weapon in hand | share | always |
| 26 | the believed enemy: turn to him | degrees / 180 | not in view, a place believed |
| 27 | the believed enemy: pitch to him | degrees / 90 | not in view, a place believed |
| 28 | the brain: he has me in view while I cannot see him | share | S4 |
| 29-31 | the brain: where he next appears, turn; pitch; he appears within 2 s | share | S4 |
| 32 | the brain: his distance in half a second | thousands of units | S4 |
| 33-37 | the brain: I die first; he dies first; the fight's margin; damage I deal in 5 s; damage he deals in 5 s | share | S4 |
| 38-39 | the brain: the mega race; the red armor race | share | S4 |
| 40-42 | the brain: he is coming for me; going for the mega; going for the red armor | share | S4 |
| 43-44 | the brain: he is shooting at me; he is out of ammo or nearly | share | S4 |
| 45-53 | the brain: the worth of each weapon (rocket launcher, railgun, lightning gun, machine gun, shotgun, grenade launcher, plasma gun, heavy machine gun, gauntlet) | share | S4 |
| 54-62 | the brain: a shot now would hit with each weapon (the same order) | share | S4 |

The brain's 35 columns are named placeholders, value 0 and known 0, so the layout is final now.
