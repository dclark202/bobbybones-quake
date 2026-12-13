# 3.0f stage S2: the counterfactual labels as built

**Status: built 2026-12-12 (`WORKLOG.csv` W-171).** What the game hands the learner (S5) for each of the card's counterfactuals, read from the code
(`game/cf_common.py`, `cf_weapon.py`, `cf_fire.py`, `cf_aim.py`, `cf_freelook.py`, `cf_price.py`, `ledger.py`). Every label is a learning
signal for one choice and is never added to his pay. The dodge (2e) is **not built**: see the end.

## The switch and the hooks

- **`COUNTERFACTUALS`**, a per-player name (`game/game_seats.py` SEAT_OWN, `settings/game.toml` `[player.weapons]`, true; a save made
  before 3.0f plays it false: `game/settings_30c.py` BEFORE_30F). When no seat has it on, nothing of the labels runs and nothing is kept
  (`cf_live()`); the labels are worked out for all seats when any seat has it, and a seat with it off reads not ok.
- **The hooks** (`game/game_step.py`, the lines marked "(3.0f S2)"): `_cf_begin` at the step's start; `_cf_before_shots` before
  `_step_shots`; `_cf_before_flight` before `_step_projectiles`; `_cf_end` before `_step_sight_and_hearing`. Two marked lines keep the
  dice the game drew, unchanged: the hand noise (`game/game_hand.py` `_step_keys_mouse_and_weapon`, `_cf_keep("hand_noise", ...)`) and
  the reload spread (`game/game_weapons.py` `_step_trigger`, `_cf_keep("reload_spread", ...)`). The part is mixed into the game in
  `game/duel_env_ffa.py` (GameCounterfactualsPart).
- **Nothing changes in the game:** no real projectile slot, damage, knockback or count; no draw from any random stream. A shell that
  deals nothing bursts through the game's own burst code (`game_weapons_proj._explode`, `_explode_ql`) run on a copy that takes no
  damage, pushes nothing and counts nothing (`cf_common._Dry`). Proven by `tests/f30/test_cf_identical.py` (below).

## Frames and readiness

A label belongs to the **step** of the choice it judges: `env.cf.t` counts the steps since the name came on (0 is the first step). It is
finished later; until then its `ok` is false. The labels are kept in rings of `LABEL_RING = 512` frames (the frame facts and shots in
`SHOT_RING = 256`). **S5 reads them with `env.cf_take(t_from, t_to)`** (the steps `t_from .. t_to - 1`): a dict of arrays `[seats,
frames, ...]` and flags; a frame no longer kept reads not ok. A frame's 2a label is finished 59 frames later (1.5 s) when every shot of
its windows has landed; a window whose shells still fly waits for them (at most `GHOST_MAX_S = 4` s of flight).

| Name | Shape, type (from `cf_take`) | Holds | Ready |
|---|---|---|---|
| `cfw` | `[seats, T, 9]` float32 | 2a: each weapon's value over the 1.5 s from the frame (below); the rocket: the better of the body lead point and the floor point | `cfw_ok` `[seats, T]` bool |
| `cfw_real` | `[seats, T]` float32 | what he really dealt over the same 60 frames (every weapon; the same stack rule, kill edge and own splash) | `cfw_ok` |
| `cfw_rlv` | `[seats, T]` int8 | which rocket point scored: 0 the body lead, 1 the floor point | `cfw_ok` |
| `cff` | `[seats, T, 2]` float32 | 2b: (hold, fire) for the weapon in his hand | `cff_due` (judged), `cff_ok` (finished) |
| `cfa` | dict frame -> entry | 2c: the judged seats' grids (below) | `cfa_due`, `cfa_ok` `[seats, T]` |
| `cfl` | dict frame -> entry | 2d: freelook (below) | `cfl_due`, `cfl_ok` `[seats, T]` |
| `cfp_price` | `[seats, T, 3]` float32 | 2e's truth side: the price of the rocket launcher, railgun, lightning gun on that frame | every frame |
| `cfp_ok` | `[seats, T, 3]` bool | the pad up when he would have arrived (route seconds from his place) | `cfp_due`, `cfp_ready` (his arrival frame played) |
| ledger | `env.cf_ledger()` -> (rows, short [seats]) | 2g's rows and 2f's stack he was short by | a fight's row when its labels are finished |

The names follow `docs/runs/3.0f/BUILD.md`'s S2 table where it has one (`cfw`, `cff`, `cfa`, `cfl`, `cfp`); its `cfh` ("a shot now would
hit", per weapon, every frame) and `cfd` (2e) are not built.

## 2a, `cfw` (`cf_weapon.py`)

- **The shot of weapon w on frame f** leaves as a shot fired that frame leaves (the frame's first substep's yaw, the frame's end pitch, the
  eye at the first substep), its view turned by w's aim error less his error to the weapon in his hand (`cf_common._cf_cross`; the errors
  are the weapon rows' `waim` as he read them at the frame's start; the rocket's floor point is S1's `waim_floor`, made only where
  `SIDE_TABLES` is on). One shot a (seat, weapon, frame), shared by every window that reads it (F-15).
- **It fires** on frames his seen crosshair crosses w's point (his carried error inside w's box: the box's apparent half width and half
  height, or the floor point's 30-unit square) while w is ready.
- **Ready as the game makes it:** in his hand, its reload left (`cool`); else `max(cool, the last shot's reload + 0.425 s)`; each frame's
  test the trigger's (`max(0, cool - DT) <= 1e-4`); after a shot the weapon's reload plus, for the slow weapons, the reload spread the
  game drew that frame (the weapon in his hand) or its mean, 0.04546 s x his AIM3_RELOAD (another weapon; ANSWERS 11). Up to his ammo (a
  weapon he lacks: as loaded).
- **Instant weapons** by the game's own trace (`_shot_line`, `_seg_box`, each weapon's reach); the machine guns as the mean over a fixed
  grid of 128 of the cone's draws (8 angles x 4 x 4 shares, `cf_weapon.CONE`); the shotgun by `sg_pellets_landing`.
- **Shells** (rocket, plasma, grenade): launched as `_shot_projectile` / `_fire_launch` launch them (the rocket's first stretch, the
  plasma's and grenade's first flight), flown frame by frame as `_fly_point` flies them (written again vectorised over the shells; the
  bounce and the fuse as the game's), against the same state the real ones fly against, to their end past the window's end.
- **The value** (`cf_common.window_value`): the shots in the order they land, each lowering the enemy's stack (at the window's first
  frame) by the game's armor rule; the damage counted stops at the stack; a kill at t s adds `30 x (1 - t / 1.5)` (second review Q14);
  his own splash up to the kill subtracted at 0.9; nothing after the enemy's real death or the round's end.

## 2b, `cff` (`cf_fire.py`)

Click weapons (rocket, rail, shotgun, grenade) on a frame they can fire by the game's test (no switch, the reload over this frame, ammo,
owned) with the fire finger free (its hold counted on by one frame): fire = the value of the shot leaving now; hold = the value of the first
crossing within the weapon's reload (rail 60 frames, rocket and grenade 32, shotgun 40), 0 if none. Beams (lightning, machine guns,
plasma) on a frame the fire finger is free: fire = the value of the shots its reload lets leave over 4 frames with his real views, less
`0.05 x the weapon's damage a hit` a missed shot (twice that at or under 15% of a full load; second review Q14); hold = 0. The gauntlet
has no label.

## 2c, `cfa` (`cf_aim.py`)

Judged: he and the enemy alive, a clear line from his eye to the enemy's middle at the frame's end, an instant weapon or the rocket or
plasma in his hand (click weapons from 0.25 s before their reload is over). His hand's copy (`HandState`) runs the game's `hand_turn`
three frames: the step on frame t with the noise he drew that frame, nothing on the next two (ANSWERS 6); the shot view of frame t + 2 as
the game aims a shot (the movement world's yaw to a 65,536th of a turn, `engine_yaw`). A hit (0 or 1): the line from the eye at frame
t + 2's first substep meets the enemy's box at his true place then (instant weapons), or at the true meeting point found in hindsight
(rocket, plasma), or for the rocket the floor within 30 units under it; the line clear (the box's middle and eight corners traced, each
meeting cell's own line where one is blocked). A frame whose view was moved by something besides his hand (a teleporter) or where a death
or the round's end comes before the shot is not judged.

Entry `cf.cfa[t]`: `seats` [k], `weapon` [k], `hits` [k, 267] uint8 (`np.packbits` of the 61 x 35 grid, turn bin first; unpack and
reshape `[:2135].reshape(61, 35)`), `err_turn` [k, 61] and `err_pitch` [k, 35] float16 (each turn row's and pitch row's settled error to
the target's middle, degrees; a pair's error is their length). **Why this storage:** the grid is exact (2,135 cells, 267 bytes); S5 needs
the odds he had to reduce it to each output's score, and `cf_aim.cf_aim_scores(entry, q_turn, q_pitch)` does that (a turn bin's score:
its hit chance under his pitch odds, and the reverse; where no cell hits, `-0.1 x min(error / 15 degrees, 1)`).

## 2d, `cfl` (`cf_freelook.py`)

Due: both alive and no clear line from his eye to the enemy's middle at the frame's end. Labelled when within 80 frames (2 s) a frame t*
comes with that line clear in any direction, with no death and no round's end between. Entry `cf.cfl[t]`: `seats`, `err_turn` [k, 61],
`err_pitch` [k, 35] float16 (each bin's settled view, as 2c's, less the direction from his eye at t* to the enemy's middle at t*), `w`
(`exp(-(t* - t) / 0.5 s)`), `turn` (false when on frame t he is in the air faster than 330 units a second: the turn not judged),
`target` (that direction against his view at the frame's start, degrees), `tstar`.

## 2e/2f, `cfp` (`cf_price.py`) and 2g, the ledger (`ledger.py`)

The price: per seat, rocket launcher, railgun, lightning gun, a fading average (a minute of play, faded on alive frames, carried through
deaths, 0 at a game's start) of `max(0, cfw of the weapon he lacks - the best cfw among the weapons he has loaded)` on frames with the enemy
in view, fed by the label of the frame 59 back; 0 on a map without that weapon (and for the lightning gun where it does not exist for him).
The pad's reach: the route field's seconds to the pad from his place, `cfp_ok` the weapon up on the frame he would arrive.
The ledger: a fight opens on the first frame either deals the other damage with a clear line and closes at a death, the round's end or 3 s
without damage; its row (lost or unfinished fights) holds the margin (the winner's lethal stack left by the game's armor rule, signed),
the start gap, the wrong weapon (2a's best less his real, / 60 a frame), the shots (2b's better less the played), the weapon he lacked
(the price's feed, / 60), the stack he was short by, real taken and dealt. The four are parallel and are not claimed to sum to the
margin. Kept on `env.cf`, not in `stats` (stats is the game's: the labels change nothing of it).

## Not built: 2e, the dodge (`cfd`)

The movement world keeps each player's whole state (flags, timers, command time) inside the engine library, with two copies a player only
(`game/engine/sim_api.c` `bak0`, `bak1`, written by the game each frame). Running a body copy forward four frames **with his real views
of those frames** (ANSWERS 8b) can only be done on frame t + 3, from his state at frame t's start, which no call keeps that long; and the
alternatives (up to 27 combinations) each need a state of their own across the four frames. Players do not touch in the movement code
(each `Pmove` traces the world only), but the world has no slots beyond the game's seats (`qsim_create(n)`). **The fix:** two calls in the
library, a player's state saved to and loaded from a buffer the caller holds (`qsim_save_one`, `qsim_load_one`), and a rebuild of
`qsim.dll` (BACKLOG B-17: the engine's library goes live only on the owner's word). **The cost, measured:** `w.step` of 336 players one
substep 0.29 ms; `step_one` 4.6 us a player; `restore_one` 0.4 us. With a snapshot call, one threat seat's 9 playable combinations x 12
substeps cost about 0.5 ms; at a fifth of 336 seats under threat about 33 ms a frame (40% of the game's 81 ms step with random actions).

## Costs (`tests/f30/measure_cf_cost.py`: 168 matches, 336 seats, Bloodrun, 3.0d's end playing every seat, 300 frames after 300)

The game's step without the labels 66.5 ms a frame; **the labels 37.9 ms, 56.9% of it** (one process, this machine, other work on it):

| Part | ms a frame | share of the step |
|---|---|---|
| frame facts and crossings | 0.29 | 0.4% |
| 2a/2b shots (instant traces, the machine guns' cone, launches) | 5.79 | 8.7% |
| 2a/2b shells' flight (635 in flight at the end) | 1.78 | 2.7% |
| 2a windows | 8.23 | 12.4% |
| 2b fire or hold | 4.01 | 6.0% |
| 2c aim grid | 11.21 | 16.9% |
| 2d freelook | 4.01 | 6.0% |
| 2e price and pads | 1.82 | 2.7% |
| 2g ledger | 0.74 | 1.1% |

Two shortcuts keep this down, each exact or named: a burst more than the splash radius + 100 units from both bodies is 0 without
running the burst code (the game's own rule gives 0 there); the machine guns' cone and the aim grid trace each bullet's or cell's line
only where one of the nine lines to the box's middle and corners is blocked (else the box test alone: a thin occluder hiding part of a box
whose nine points are clear is not seen).

## Name tests (`tests/f30/test_cf_labels.py`, `test_cf_units.py`; check games, nothing forced)

Four games of 2,400 frames: Bloodrun and Toxicity with 3.0d's end, Aerowalk and Campgrounds with 3.0e's end, each playing itself.

| Label | What is compared | Bloodrun | Toxicity | Aerowalk | Campgrounds |
|---|---|---|---|---|---|
| 2a | cfw against his real damage, windows whose real course is the label's (every label shot really fired, his other shots dealt nothing) | 81 of 81 | 26 of 26 | 161 of 161 | 185 of 185 |
| 2a | the label's shot against his real instant shot of the same frame | 297 of 297 | 403 of 403 | 263 of 263 | 365 of 365 |
| 2a | the shell that deals nothing against his real rocket or plasma ball: burst point to the bit, same damage both ways | 8 of 8 | 3 of 3 | 13 of 13 | 0 of 0 |
| 2a | the machine gun's cone mean against 1,000 draws of the game's spread rule | | 0.034 largest difference, 8 shots | | 0.000, 1 shot |
| 2b | a beam's "fire" against his real four frames (fire held throughout) | 473 of 473 | 606 of 606 | 374 of 374 | 567 of 567 |
| 2b | a click weapon's "fire now" against his real shot | 0 of 0 | 0 of 0 | 0 of 0 | 0 of 0 |
| 2c | the hand's copy with his real commands and dice against his real shot view, to the bit | 995 of 995 | 980 of 980 | 1039 of 1039 | 810 of 810 |
| 2d | the target against the truth at the next clear line, none at its frame or between, the weight | 214 of 214 | 349 of 349 | 286 of 286 | 397 of 397 |
| 2f | the price against the same average worked out apart from the finished labels | 2400 of 2400 | 2400 of 2400 | 2400 of 2400 | 2400 of 2400 |
| 2g | each fight opens and closes by its definition | 7 of 7 | 8 of 8 | 10 of 10 | 6 of 6 |

Not shown by these games: **2b's click weapons were never compared with a real shot** (no frame of these games had a click weapon's
judged frame with his real shot whose label was still kept), and **2c's played cell against his real shot**: no frame had both later
commands at the middle bins (0 in every game). The arithmetic of the window (the cap by the armor rule, the kill's edge, own splash, the cut
at a death) is tested on hand-made numbers in `test_cf_units.py` (12 of 12).

## "Off = identical" and "on changes nothing" (`tests/f30/test_cf_identical.py`)

3.0d's end playing itself, seeded, 2,000 frames each on Bloodrun and Lost World; the reference a tree at the commit before (b180ce4d, before
S1's side tables), this one that commit plus S2's files alone. Every frame: every input group, the actions, the pay, the done flags and
the info hashed; every attribute of the game hashed every tenth frame and on the last (771 attributes, the game's eleven random streams
among them); the three held by identity (`events_kept`, `item_rows`, `_pvs_key`) left out and the three caches keyed by identity
(`_en_ways_tables`, `_en_row_cache`, `_en_way`) hashed by their values, as 3.0e's test does. Name off against the reference: equal (the
only attributes one tree has: `cf`, `_cf_on_now`). Name on against off: equal but the labels' own attributes.
