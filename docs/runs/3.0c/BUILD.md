# 3.0c: the build record

> **2026-12-08:** the scripts this folder held (`start.ps1`, `stop_30c.ps1`, `train.cmd`, `aim2_env.cmd`, `ramp_30c.py`, `played_30c.py` and the other `.py` files) were removed from this repository: they ran in the first repository (its `docs/runs/3.0/3.0c/` keeps them) and cannot run here. They stay in this repository's git history before the clean-up commit. The written records here are unchanged.

Built 2026-12-06 in the main tree (branch `main`, on 0fea19a: the code 3.0b ran) by an Opus worker from the planning session's brief
(qlbot2 `docs/runs/3.0c/CARD.md`, decisions 1 to 9; qlbot2 `WORKLOG.csv` W-028). **Not started; nothing committed.** The start command:
`powershell -ExecutionPolicy Bypass -File docs\runs\3.0\3.0c\start.ps1` (it stops after the first save at or past 06:00 on 2026-12-07:
`-Until "2026-12-07 06:00"` is the default). Scratch folders: `data/sim_runs/scratch_30c_*` (kept).

## What 3.0c is, as built

3.0b's run again from the same start (2.2e's end, converted by `tools/init_30a.py` exactly as for 3.0b, then widened to list 30c by
`tools/init_30c.py`), 3.0b's command as it ran (`docs/runs/3.0/3.0b/train.cmd` with its ramp) with the changes below. The checks, the league
and the controls as 3.0b's.

### 1. The hand and eyes: aim_1.0

The hand is 2.2e's own chain (the network trained on it) with 2.4i's end values: aim6 and aim7 are out of the command (`HAND6_ON`, `HAND6`,
`HAND6_FC`, `HAND7_AVG`, `HAND6_STAGES` not set: the old chain plays; with HAND6_ON off the simulator plays exactly what HAND6_ON 1 with
HAND6 0 played: `_hand6` returned the old chain's value to the bit at g = 0). Every value, against 2.4i's live file
(`data/sim_runs/duel_gru_2_4i/live.json`; where its command differs, the live file is what played):

| Part | Name | 3.0c at update 0 (2.2e's) | 3.0c from update 25 | 2.4i as it ended (live file, else command) | Same? |
|---|---|---|---|---|---|
| Inertia | `MOUSE_SMOOTH`, `MOUSE_SMOOTH_FINE` (constants) | 0.75, 0.2 | 0.75, 0.2 | 0.75, 0.2 (the same code) | yes |
| ... its factor | `AIM2_SMOOTH_K` | 1 (unset) | 1 | 1.0 (live; its command 0) | yes |
| Flick cap | `TURN_CAP` (constant) | 30 deg/frame | 30 | 30 | yes |
| The 4 Hz stage | `HAND_BAND`, `HB_FC`, `HB_BETA` | 1, 4.0, 0.5 | 1, 4.0, 0.5 | 1, 4.0 (live; its command 10), 0.5 | yes |
| ... widening only while view and command go the same way | `HB_CODIR` | 0 | 1 (ramp) | 1.0 (live; its command 0) | yes |
| aim6, aim7 | `HAND6_ON` / `HAND6`, `HAND7_AVG` | off | off | not in 2.4i's code | yes |
| Hand noise | `MOTOR_NOISE`, `MOTOR_BASE` | **0.05, 0.015 from update 0** | 0.05, 0.015 | 0.05, 0.015 (aim2_env.cmd) | yes |
| Mouse pad | `PAD_DEG` | 240 | 600 (ramp) | 600.0 (command) | yes |
| Hitscan lead | `AIM5_LEAD` | 0 (unset) | 0 | 0.0 (live; its command 1) | yes |
| Projectile lead | `AIM3_LEAD` | 1 | 1 | 1.0 | yes |
| Reaction (place, events) | `--react-ms`, `EVT_DELAY` | 100 ms, on | 100 ms, on | **75 ms; EVT_DELAY not in 2.4i (events undelayed)** | no: 3.0b's eyes (decision 1) |
| Notice | `--acquire-ms` | 175 ms | 175 ms | **125 ms** | no: decision 1 |
| Speed read | `VEL_DELAY_MS` | 100 ms | 100 ms | **125 ms** | no: 3.0b's |
| A projectile noticed / read | `PROJ_NOTICE_MS`, `PROJ_READ_MS` | 100, 100 ms | 100, 100 | **75, 75 ms** | no: 3.0b's |
| Sight error | `PERCEPT_SIGMA` x (`AIM3_SIZE_A` + `AIM3_SIZE_B` x half width) | 0.64 x (0 + 0.49 x hw) = 0.3136 hw | **0.64 x 0.390625 = 0.25 x hw** (ramp) | 0.38 x (0 + 1.0 x hw) = 0.38 hw | no: decision 8 |
| ... its drift | `PERCEPT_TAU` | 0.15 s | 0.15 s | 0.15 s | yes |
| Slip, off-centre, focus | `AIM2_C_SLIP`, `AIM2_CAP_SLIP`, `AIM2_C_ECC`, `AIM2_CAP_ECC`, `AIM2_FOCUS_SIG` | 0.007, 1.1, 0.01, 2.8, 0.7 | 0, 0, 0, 0, 1 (ramp) | 0, 0, 0, 0, 1.0 | yes at 25 |
| Speed and range errors | `VEL_WEBER`, `VEL_MIN`, `RANGE_WEBER` | 0.15, 30, 0.17 | 0, 0, 0 (ramp) | 0, 0, 0 | yes at 25 |
| Flinch | `FLINCH_PER_DMG`, `FLINCH_MAX`, `FLINCH_TAU` | 0, 0, 0.3 | **0.008, 0.25, 0.25** (ramp) | 0.008, **0.5**, 0.25 | no: the cap, decision 8 |
| ... the kick | `AIM2_FLINCH` | 1 (no kick, the sustained error only) | 1 | 1 | yes |
| Pursuit and fixation | `AIM3_PURSUIT_TAU`, `_GAIN`, `AIM3_FIX_TAU` | 0.10, 1.0, 0.05 | the same | 0.1, 1.0, 0.05 | yes |
| Reload jitter | `AIM3_RELOAD` | 0 | 0 | 0.0 | yes |
| Fast-target and surprise | `PERCEPT_SPEED`, `SURPRISE_MS` | 0, 0 | 0, 0 | 0, 0 | yes |
| Mouse steps | `MOUSE_DENSE`, `TURN_MID_G` | 61 / 35, new steps closed (g 0) | open (g 1, ramp) | 61 / 35; **MID_BIAS_LEVEL 1** (the bias lift) | the steps yes; the opening 3.0a's way (brief) |
| Zoom | `ZOOM_OFF` | out | out | **zoom in 2.4i's game** | no: kept out (brief) |

Not hand or eyes but in 2.4i's end and not taken: 2.4i's movement network adds (`LEGS_YAW` 0.9, `LEGS_LOOK_FADE` 1, `UNMAP_FADE` 1,
`LEGS_POS_YAW` 1) and its key budget (KEY_RATE 48, KEY_BURST 20): 3.0c keeps 3.0b's (64 / 64; the movement network's add as 2.2e's).

**How it opens:** the live numbers go from 2.2e's to aim_1.0's over updates 0 to 25 on the ramp (`ramp_30c.py`, each its own dial):
HB_CODIR, PAD_DEG, AIM3_SIZE_B, the three flinch numbers, the slip / off-centre / focus / speed / range terms. **Not blendable, from update 0:**
the hand noise (`MOTOR_NOISE`, `MOTOR_BASE` are not live numbers in the simulator), the fire hold (whole frames), and aim6/aim7 out (no
change at update 0: 2.2e played the old chain, 3.0b's HAND6 was 0 at update 0).

**The sight error's size, proved** (`names_test_30c.py sight`): the simulator at the ramp's end values, no shots (no flinch), toxicity,
3,000 frames, 16 seats: the error's RMS over the enemy's apparent half width (atan(15 / distance)), on frames the enemy is in view: yaw
**0.2506**, pitch **0.2502** (11,277 seat-frames; asked 0.25). The settings that give it: PERCEPT_SIGMA 0.64 (unchanged: not a live
number) x AIM3_SIZE_B 0.390625 (live: 0.49 -> 0.390625 on the ramp), AIM3_SIZE_A 0. (The card's decision 8 says "x the enemy's apparent size";
the brief says half width, the quantity 3.0b had at 0.31: built as the brief.)

### 2. The keys

**FIRE_HOLD 4** (100 ms; was 7, 175 ms), in the command from update 0. Test (`fire_hold`): a fire button asked to change every frame changes
every 4 frames exactly (4,784 changes, the shortest and the longest gap 4 frames).

**What he was already given of his own fingers** (the "own hands" group, list 30a columns 255-266, 298-299): the forward/back key held (-1, 0,
1), the strafe key held (-1, 0, 1; both down reads 0), jump or crouch held (1, -1), the left hand's stamina (key_tok / KEY_BURST), for each of
the five left fingers and the fire and zoom fingers whether it is free (0 or 1), zoomed in, the hand on the mouse pad, the mouse in the air.
Missing: the time until each finger is free (only free / not free), the walk key held (the little finger's second key), the fire button held,
and anything of the weapon keys' own hold (WKEY_FREE: 3.0b gave them a hold of their own; the "index finger free" column is strafe right's).
**Added** (`FINGER_IN`, group "b30c fingers", 9 columns at the end of the simulator's list; list 30c puts them before the 4-column tail, at
894-902): the time until free of the ring, middle, index finger, the thumb, the little finger, the fire finger and the weapon keys (the
frames to wait before his next reading can change that key, x 25 ms, in units of 100 ms: 0 = it can act at the next reading); the walk key
held; the fire button held. The weapon keys have no "down": a weapon key is one press. The zoom finger is out (zoom is out).
Their mean and spread measured on the start's own play (`finger_stats.py`: the widened start against itself, 3.0c's command at clock 0,
bloodrun and hektik, 289,630 seat-frames): see `finger_stats_30c.json`; two columns never moved in the sample (the little finger's time and
the walk key: 2.2e neither crouches nor walks) and take the floor spread 0.1. Zero weight in the hands' encoder (enc.0, 894 -> 903 columns)
and the attention token "self" (74 -> 83 columns); the optimizer's moments of those columns zero.
Test (`fingers`, 1,500 frames, 16 seats, random keys): a finger never acted while its column read above 0 (0 of 4,298 / 5,325 / 4,259 /
4,090 / 5,264 / 4,783 / 3,547 actions for ring, middle, index, thumb, little, fire, weapon keys); every change asked while it read 0 was made
(4,298 of 4,298 ... 3,547 of 3,547; the budget never short: at least 60.6 tokens); every column read 0.75 on the frame its finger acted and
counted down 0.25 a frame (0 errors); "walk key held" and "fire button held" equal the keys his fingers hold (0 errors). Frames of a new life
(`_fresh` lets everything go) left out.

**A locked finger records no choice** (`KEY_SETS` in the simulator, `--key-sets 1` in the trainer). Read first: **before, every key output was
credited with the network's draw**, the value sampled before the fingers' limits (`act`, stored in `b_act`, its log-probability `lps`), on
every frame its output counted (the left hand's outputs 0, 1, 2, 6 on the frames the hand read them, every frame with KEY_EVERY 1; fire and
walk every frame); `limit_keys` turned a refused draw into the key as it was, but the learner never saw that: a refused draw got the
advantage of what the old key did, and the width bonus. (`JumpCat` existed only for JUMP_EVERY's frames between the hand's readings.)
**Built:** every frame `limit_keys` also works out, for each key output (forward/back, strafe, jump/crouch, fire, the weapon key, walk), which
of its values would have played the same on it, his other outputs' draws as they were (`_key_sets`: every value tried through
`walk_no_jump`, ZOOM_OFF and the fingers' own code `_fingers`, which `limit_keys` itself now calls: one code path), as a bit mask
(`env.key_set`). The trainer stores a key choice as `64 + mask` where the mask holds more than his draw (`KeyCat` / `JumpCat`: its
log-probability is the log of the set's summed probability; a mask of every value scores exactly 0, no gradient) and gives such a frame no
width bonus (`head_masks`, ent). A finger that could not act: every value plays the same, no choice recorded. A free finger: his draw alone,
as before. A value that plays the same for another reason inside the hand (the middle finger's let-go on a reversal: "back" while "forward"
is held plays "none"; the weapon key: drawing the weapon in hand presses nothing, as "none") is scored with what it played. A seat his
legs moved (none with --no-switch) gets the whole mask.
Tests: `keysets` (1,500 frames, 24,000 seat-frames): his own draw in its set always (0 missing); the fire finger locked -> the whole set
14,481 of 14,481, free -> his draw alone 9,519 of 9,519; the weapon keys locked -> the whole set 10,503 of 10,503; the middle finger locked ->
the whole set 16,010 of 16,010, free from no key -> his draw alone 4,035 of 4,035. `keycat` (the trainer's own `ks_lp`, `KeyCat`, `JumpCat`,
`ks_has`, taken from `sim/train_duel_rnn.py`'s text): a value scores its log-probability, a set the log of its summed probability (largest
error 0.0), the whole set 0 with a zero gradient, every gradient finite, JumpCat's 3 / 4 codes as before (1.5e-8).

### 3. Two repairs

**OWN_PROJ_VIEW** (a PLAY_VAR): his own two nearest projectiles are given only while he sees them, by the enemy projectiles' test (view cone,
1,500 units, a clear line from his eyes; no notice delay: he fired them). Test (`ownproj`, bloodrun, rockets fired with the view swung about):
on, 274 given, **0** of them out of his sight; off (3.0b), 309 given, **35** out of his sight.

**DODGE_SEEN** (a PLAY_VAR): the dodge's "where the enemy's aim passes him" columns from the enemy's place as his other inputs read it (`known`:
the sighting with the range error) and his facing as his facing input reads it (SENSE_MINOR's yaw with its error); with a beam in view the
line exactly, as before. **What the code did before** (read for this): the enemy's TRUE place at the same delayed sighting his other inputs
are read from, and his yaw at that sighting with a drifting error of the dodge's own: it was already the delayed sighting, not the enemy now;
what was "true" was the place without his range error and a facing error separate from his facing input's. After the ramp (RANGE_WEBER 0,
AIM2_SPLIT_W 1) his perceived place equals the true place at the sighting to the bit, so the switch then changes only the facing error (one
error for both facing inputs). Test (`dodge`, RANGE_WEBER 0.17, no beams): the columns equal the recomputation from the seen enemy on every
one of 2,300 in-view seat-frames (largest difference 0.0), and differ from the recomputation from the true place by 0.117 on average.

Off = identical for both: test 1 (below).

### 4. The rounds: 75% whole games, 25% pro starts by time

`GAME_P` 0.75, `PRO_START_P` 0.25, `FIGHT_START_P` out (0), no plain rounds (1 - 0.75 - 0.25 = 0). **The cause of 3.0b's 51 / 49:** the draw of
a new round weighs each kind by its share over its mean length (`_moment_draw`: 0.65 / 600 s for a whole game against 0.35 / the pros'
moments' mean time left, 308-335 s by map), which gives each kind its share of the TIME once rounds have followed each other a few times. But
every match of a worker starts at once (`round_t[:] = 1e9`), its first round drawn the same way, by count: with 3.0b's numbers about 50 / 50,
and a match plays only 384 frames (9.6 s) an update, about 19 minutes of game in 120 updates. 3.0b's own rows show it: whole games 0.509 at
update 1, 0.51 to update 33, 0.53 at 41, 0.59 at 57, 0.64 at 81, 0.65-0.66 from 89 to 120. So the gap was the start-up, not the counter.
**Built** (`MIX_FIRST`, training only): each match's first round is drawn by the shares of time themselves and starts as a match met at a
random moment of a long run stands: a whole game at a random point of its clock (STAGGER_START, which 3.0b already had), a pro start at the
moment whose time left is nearest that of a pro start in progress (a pro start drawn by its length, a point in it drawn evenly). Every later
round as before. Test (`mix`, the first rounds of 400 matches on five maps): whole games **0.745** (asked 0.75), time left 319.9 s in whole
games (300 expected), 202.7 s in pro starts (the stationary 199-206 s by map); off: 0.62 and 329.6 s (by count). The played shares from the
two-update test: below.

### 5. The learning

`--ent-heads 0,0,0.25,0,0,0,0.5,0,1,1,0.1,0.1,0`: turn and pitch 0 (3.0b: 0.25, 0.25), jump/crouch 0.25 and the weapon key 0.5 as 3.0b's
(2.2e's). **No live dial exists for it: from update 0.** The brain's lesson on the simulator's truth only: `--brain-human` and its own
arguments (`-mix`, `-open`, `-start`, `-lanes`) out of the command, `--brain-human-w 0`.

### 6. The routes

`PRO_WAYS` out of the command (and `RULE_WALK`, which does nothing without it). JUMPS, JUMP_ALL, JUMP_OPEN and the jump-ahead inputs as they
were. **What it changes** (measured, `scratch_30c_build/prow_cols.py`: the same seeded replay with PRO_WAYS on and off, 3.0c's command, the
six maps with a pros' routes file, 400 frames, 16 seats): the plays identical; of the simulator's 1,248 inputs one differs, "v02 believed: way
from the believed place to the red armor" on aerowalk (50% of seat-frames), a column cut from list 30a (no network of 3.0c reads it); the
movement network's inputs (legs_prep) identical. **No input column of list 30c changes its meaning.** Why: for his seats every map has open
jumps (JUMP_OPEN), and his ways and travel times come from the open-jump route (`route_o`), which is rebuilt from the walking map and the
open jumps (`RouteField.linked`) without the pros' added ways: PRO_WAYS reached only the scripted players and that cut column in 3.0b too.
Reach of his ways (`routes` test, the share of the walking map's points with a way to the big items, his route): the same with and without
PRO_WAYS on all ten maps (aerowalk's red armor 1.7% in both: its jump is not an open one).

### 7. Kept from 3.0b, unchanged

Everything else of 3.0b's command: the weapon keys' own hold, 64 key actions a second, the 100 ms finger holds, pressed jumps, the sight and
body rays, cover and splash on the brain's belief, the rail-trail reload timer, the movement network's two reload inputs at 0, crouch
physics, the three retired pays (on the ramp), every pay, the map-cell inputs, the drawn target with its kept numbers and the holding places,
the league (2.2e's 10 anchors and its end), the controls, the checks built from the command (`checks_arena.py`; KEY_SETS and MIX_FIRST added
to its training-only list).

### 8. The checks and their readouts

As 3.0b's (200 games every 20 updates against 2.2e's end, every fourth also against 2.1d's end, both seats' own fields) with, under
`CHECK_30C=1` (start.ps1 sets it), two more lines at every check and `readouts30c` in the check's row:
- the view, LG firing and the enemy in view, both seats (`tools/run/view_readouts.py`, qlbot2 `meas8.py` / `dist_an8.py` definitions): the
  change of view speed per frame on the yaw, median and 90th percentile (a log-binned histogram, 2.3% bins, summed over the maps); the share of
  his view speed the enemy's motion explains (r^2 at the lag of the largest correlation, -8 to 12 frames, from sums over the maps); the share
  of frames whose most likely turn step is a fastest one (|step| 29.99 deg/frame or more) and the median spread of his turn distribution
  (the network's final logits at each draw: `tools/duel_eval.py` calls `ViewRec.add_turn` after each act());
- lightning, machine gun and rocket hit rates; lightning shots a minute; empty weapon in hand; speed, time above 400 u/s, mega and red armor
  shares; key changes asked and refused; target changes a minute (each seat's own, the ten maps' mean);
- the round mix as training played it (`metrics.jsonl`: the last 20 updates' mean and the last), and training's share of key-output frames
  with no choice (`key_sets`).
The 3.0b lines (jitter, above 8 Hz, reversals, aim error) stay.

### 9. Length

`start.ps1 -Until "2026-12-07 06:00"` (the default) works the minutes out just before the launch (and once before, for the checks), writes
them into `--minutes`; the trainer counts them from its own clock's start and stops after the first save at or past them. `--max-updates
1000` does not stop it first.

## What the server plugin needs to play 3.0c's network (listed, not built: the brief's "training side first")

The plugin runs the simulator module itself (`duel_env_ffa`, the save's env_vars applied before the import), so the new code paths run there
as they are; what it needs is the state they read, filled as training fills it:
1. **The image** `qlbot` rebuilt (sim/ changed), and the export (`sim/export_duel.py`) of a 3.0c save: list 30c by name (input_src, names; the
   9 new columns), the attention token "self" 83 wide. netpass takes the columns by name: nothing to change there, to be checked on a real
   game with OBSDUMP (GOTCHAS: "after any input change, record the inputs in a real game").
2. **FINGER_IN** (env_vars): the columns read key_hold, mouse_hold, wkey_hold, walk_last, fire_last. The plugin calls `env.limit_keys` every
   frame he is alive (now `_fingers` inside it: the same code), so they move; but **`fresh_life` does not reset `wkey_hold`** (known: game
   inventory row 33; training's `_fresh` sets it to 4), and while he is dead the plugin does not call `limit_keys` (row 48: the holds stand
   still; training counts them on). Both must be made as training does them, or the finger columns read differently on the server.
3. **FIRE_HOLD 4** (env_vars, MOUSE_HOLD): the plugin's own fire hold copy (`duelbot.py` 1731-1740) only plays when `hand` is false; with
   limit_keys in use it is not reached. Nothing to change; to be seen on the server: 5 clicks a second at most.
4. **OWN_PROJ_VIEW** (env_vars): `_more` reads the plugin's own projectile slots (`env.rp`, `env.ra`, filled from the game's entities,
   `duelbot.py` 1482-1521) and the eye and facing that observe() keeps (`_ov_eye`, `_ov_fdir`) and `self.sight`: the code runs as is; whether
   his own missiles are in his slots on the server could not be told from the read (inventory row 15) and must be checked on a real game.
5. **DODGE_SEEN** (env_vars): reads observe()'s `known` and SENSE_MINOR's `_sm_e`: the same code; it inherits the plugin's known faults on
   the sighting history (row 33: opp_hist and evd_hist cleared at his respawn, the simulator keeps them) and the dodge's beam and hit books
   (`dg_fire`, `dg_fire_lg`, `dg_lghit`: the plugin sets them, rows 22; "could not tell").
6. **The hand of aim_1.0**: HAND6_ON unset in the save's env_vars, so the plugin's `if getattr(E, "HAND6_ON", False)` (1704) skips aim6 and the
   old chain plays (1681-1703, agreeing with step: inventory rows 1-2); HB_CODIR, HB_FC, HB_BETA, MOTOR_NOISE, MOTOR_BASE, PAD_DEG, the flinch,
   AIM3_SIZE_B are PLAY_VARS written into every save at the values in force: nothing to change. The flinch on the server comes through
   `note_hit` (module values: equal to training's, no per-seat aim).
7. **The delays**: react 100 / acquire 175 ms from the save; EVT_DELAY, VEL_DELAY_MS, PROJ_NOTICE_MS from env_vars: as 3.0b.
8. **Not needed on the server**: KEY_SETS, MIX_FIRST, the round mix, --key-sets, the width bonus, the brain's lesson (training only).
9. The plugin's own known differences from training (inventory section 6c: reload jitter on rail and rockets, the network and clocks
   standing still while he is dead, the enemy's held trigger heard as a shot every frame, pain through walls, own splash read as the enemy's
   hit, resp_t twice a frame) are not 3.0c's and stay as they are.

## The tests

### Test 1: off = identical, and the start plays as 2.2e's converted end
- **Replays against 3.0b's tree** (`data/sim_runs/scratch_30c_ident/ident_30c.py`; the old tree = `git archive` of 0fea19a, the code 3.0b ran,
  with qsim.dll; 3.0b's replay loop: 16 seats, 2,000 frames, random actions turned toward the enemy 70% of the time; per frame a hash of every
  input of the old tree's 1,239 columns, the pay, round ends, health, armor, place, velocity, view, frags, weapon; the 9 new columns checked
  0 where FINGER_IN is off), bloodrun and campgrounds, each replay its own hidden process (log `ident_log2.txt`, run on the final simulator):
  - A, 3.0b's command with its ramp's held values, the new switches unset: **IDENTICAL** 2,000 of 2,000 frames on both maps (damage 552 / 552,
    510 / 510).
  - B, 3.0c's command with its ramp's held values (FIRE_HOLD 4, the round mix, PRO_WAYS out, aim_1.0's values), the five new switches
    unset: **IDENTICAL** (415 / 415, 490 / 490): the refactor of `limit_keys` into `_fingers` and every other change plays as before.
  - C, B with KEY_SETS=1 (the counterfactual computed every frame: 2,000 key sets): **IDENTICAL**: it changes nothing that plays.
  - D, B with FINGER_IN=1: **IDENTICAL** on the 1,239 old columns (the new ones move: at most 1).
- **The group module is the two-player one** (`scratch_30c_ident/ffa2_30c.py`, tools/ffa_check.py, testlab, 3,000 frames, 3.0c's command
  at the held values with all five new switches on): duel_env and duel_env_ffa **identical over 3,000 frames**.
- **The start against 2.2e's end** (start.ps1: 3.0a's conv_test_30a.py / conv_table_30a.py, hektik, 1,000 frames, 16 seats, 2.2e's end in its
  own arena against the 30c start with the new steps closed): largest action-probability difference before the first differing draw
  **8.09e-06** (1e-4 the limit; 3.0b's start: 1.30e-05), the first differing draw at frame 447 (2 seat-frames differ after it, of 92,800: the
  same frame and count as 3.0a's and 3.0b's starts, float32 rounding of the widened layers).
- **The widened start against the 30a-converted start, test 1's "0 action differences"** (start.ps1: `widen_test_30c.py`, hektik, 1,000
  frames, 16 seats, the same games and draws): **0 action differences** of 92,800 seat-frames (turn, pitch, every other output), the
  largest logit difference 1.85e-4 (turn) / 1.49e-4 (pitch). A longer play does part: in a 7,265-frame build test the first draw flipped
  by the same rounding at frame 7,265 (logits 5e-6 apart before it; `scratch_30c_build/widen_tmp`).
- **The trainer's --key-sets 0** is the trainer as before by construction (KS_ON False: `dists` returns the classes it returned, JumpCat
  returns before the new code, head_masks and the rollout's new block are skipped); not replayed (a replay needs the graphics card and the
  run's start).

### Test 2: start.ps1's dry run (`start.ps1 -DryRun -DryRunTag build2`, log `start_dryrun.log`, folder `data/sim_runs/scratch_30c_dryrunbuild2`)
Exit 0. In substance:
- `3.0c DRY RUN: until 2026-12-07 06:00 (... minutes from now; worked out again just before the launch)`
- the start converted (list 30a) and widened (inputs 907, enc.0 (256, 903), attn.emb.0 (96, 83), the 9 columns' measured means and spreads),
  the optimizer carried; the controls (2.2e's end, list 30a; 2.1d's end, its own list); the league (anchor_22e and 2.2e's 10 anchors)
  converted and widened the same way.
- the identities above (8.09e-06; 0 action differences).
- the settings check against 3.0b's command: **PASS**, 31 differences, every one allowed and named in start.ps1: `--run`, `--minutes`,
  `--max-updates` (1000), `--env` (duel_env_ffa30c), `--key-sets` (1), `--ent-heads`, `--brain-human`, `-mix`, `-w` (0), `-open`, `-start`,
  `-lanes`; HAND6_ON, HAND6, HAND6_FC, HAND7_AVG, HAND6_STAGES (out); HB_CODIR (0); MOTOR_NOISE 0.05, MOTOR_BASE 0.015; FIRE_HOLD 4; FINGER_IN,
  KEY_SETS, OWN_PROJ_VIEW, DODGE_SEEN, MIX_FIRST (1); GAME_P 0.75, PRO_START_P 0.25, FIGHT_START_P (out); PRO_WAYS, RULE_WALK (out).
- the round mix: `whole games 0.75 late 0.0 moment starts 0.25 (pro 0.25 + fight 0.0) -> plain rounds 0.0000; MIX_FIRST True (STAGGER_START
  True); the trainer's check (ls_check_shares) passed`.
- live.json: the 22 dials at clock 0 over 2.2e's last file (77 names); the checks' live values: the dials at clock 25.
- the checks' settings: 222 names (PANEL_SETS, `checks_arena_30c.cmd`); verify on the stand-in save (153 env_vars, AUTO_HOP 0): `checks' names
  223; training's 323; compared 229`, 133 training-only names, **`checks arena: SAME AS TRAINING on every played name`**.
- `start values: PASS: the command's start values are the live file's, name by name (77 names)`.
- `live accept: ALL ACCEPTED (and every out-of-range value refused)` (the 22 dials and LEGS_RLD_G at both ends; refused as they must be:
  TURN_MID_G 1.5, PAD_DEG 30, VEL_MIN -1, SIGHT24_G 2, DEAD_TOK_FADE 1.5, HB_CODIR 1.5, AIM3_SIZE_B 5.5, FLINCH_PER_DMG -0.1, FLINCH_MAX 21,
  FLINCH_TAU 0).
- `DRY RUN: every check passed ... The start command: powershell -ExecutionPolicy Bypass -File docs\runs\3.0\3.0c\start.ps1 -Until "2026-12-07 06:00"`.
An earlier dry run (`build1`) stopped at the checks' live values: start_live.py compared 2.2e's AIM3_SIZE_B with the ramp at the clock asked
(25) instead of its start; fixed (it compares with clock 0).

### The names' tests (`names_test_30c.py`, every case its own hidden process; logs `scratch_30c_build/names_test_*.log`)
fingers, fire_hold, keysets, keycat, ownproj (and off), dodge, sight, mix (and off), routes (and with PRO_WAYS): ALL PASS; the numbers are
in the sections above.

### Test 3: two updates at full size (`data/sim_runs/scratch_30c_dryrunbuild2`, the dry run's folder; `scratch_30c_trial/trial.cmd` = the run's
command with `--run scratch_30c_dryrunbuild2 --minutes 120 --max-updates 2`, its own log `scratch_30c_dryrunbuild2.log`; the ramp helper running)
Launched 13:50:09 (hidden), the run's full size (30 workers, 168 matches, 384 steps, 360 minibatches, --overlap 1 --learn-nosync 1, the
league's 11 widened files). live.json applied before the first rollout (`live_status.json` "applied", 13:50:22: the trainer's clock starts
about 13 s after the launch). Exit 0 at 14:02:52; no non-finite number, no FLAG line in the ramp's log; the ramp kept `keep/policy_u2.pt`,
`policy_end_30c.pt` + `opt_end_30c.pt` and wrote `PLAYED.md` into the trial folder; the ramp helper (mine) stopped by its command line.

| | update 1 (13:50 -> 13:59:47) | update 2 (-> 14:02:52) |
|---|---|---|
| KL / clip fraction | 0.00313 / 0.0224 | 0.00393 / 0.0346 |
| steps a second | 6,876 | 10,351 |
| rollout / learn seconds | 222.6 / 339.6 | 247.7 / 184.6 |
| GPU memory peak / held (GB) | 10.21 / 13.27 | 6.21 / 9.08 |
| lr | 1.00e-05 | 1.56e-05 |
| `unify.first_err` (the learner's log-probabilities against the played ones, both with the key sets) | 0.0 | 0.0 |
| entropy | 0.81 | 0.796 |
| dials played (tmg, dtf) | 0, 0 | 0, 0 |
| live in force | all 22 dials, at clock 0 (TURN_MID_G 0, HB_CODIR 0, PAD_DEG 240, AIM3_SIZE_B 0.49, FLINCH_* 0 / 0 / 0.3, ...; 173 names in all) | (no `in_force` on the row: nothing new applied; its rollout was launched before the ramp's clock-1 file, --overlap, as in 3.0b's trial) |
| **the round mix, share of playing time** | **whole games 0.753, pro starts 0.245** | **0.759, 0.241** |
| keys asked / made a second, refused share | 11.98 / 11.07, 0.396 | 11.68 / 10.85, 0.388 |
| **key outputs with no choice (a finger locked)** (`key_sets`, his seats' frames: locked / his draw alone / partly) | forward 0.148 / 0.828 / 0.024; strafe 0.101 / 0.732 / 0.167; jump-crouch 0.034 / 0.934 / 0.033; fire 0.051 / 0.949 / 0; weapon key 0.208 / 0.071 / 0.721; walk 0.0003 / 0.9997 / 0 | forward 0.171 / 0.801 / 0.029; strafe 0.117 / 0.749 / 0.134; jump-crouch 0.030 / 0.940 / 0.030; fire 0.054 / 0.946 / 0; weapon key 0.195 / 0.065 / 0.741; walk 0.0001 / 0.9999 / 0 |
| the movement network's add: door / gate / motor | 8.557 / 0.206 / 0.449 | 8.557 / 0.206 / 0.450 |

(The weapon key's "partly" is mostly the frames where drawing "none" and drawing the weapon in hand press nothing alike; 3.87 million of his
seat-frames a rollout.) The ramp wrote clock 1 after update 1 and clock 2 after update 2 (TURN_MID_G 0.08, HB_CODIR 0.08, PAD_DEG 268.8,
AIM3_SIZE_B 0.48205, FLINCH_MAX 0.02, ...). The trial's own save (`keep/policy_u2.pt`, written by the trainer): list 30c (907 inputs),
env_vars of 154 names with FINGER_IN 1, OWN_PROJ_VIEW 1, DODGE_SEEN 1, FIRE_HOLD 4, MOTOR_NOISE 0.05, MOTOR_BASE 0.015, WKEY_FREE 1, AUTO_HOP
0, no HAND6_ON, no PRO_WAYS (KEY_SETS and MIX_FIRST are not PLAY_VARS: not in a save); `checks_arena.py verify` on it: **SAME AS TRAINING on
every played name**.

### The checks' readouts end to end (`scratch_30c_trial/check_e2e.py`: the watcher's own `games()` with the run's PANEL_SETS, CHECK_SEATS30,
CHECK_VIEW and CHECK_30C, two maps x 2 games of 10 minutes, the trial's save against the converted control; a technical check of the code, not
a result; log `check_e2e_log.txt`)
It ran and wrote `readouts30c` into `checks_prev.jsonl`; its lines (he | the opponent): the view with the LG firing and the enemy in view,
change of speed p50 / p90 **1.20 / 4.37 | 1.17 / 4.27** deg/frame; the share of his view speed the enemy's motion explains **0.28 | 0.23**
(at a lag of 3 frames); the most likely turn step the fastest **24% | 22%**; turn spread **4.25 | 4.15** deg/frame; hit rates lightning 30.4% |
34.4%, machine gun 29.6% | 31.6%, rockets 34.2% | 48.9%; lightning shots a minute 141.2 | 153.7; empty weapon 1.25% | 1.46%; speed 308 | 308;
above 400 u/s 17.5% | 16.2%; mega 49.6% | 45.2%; red 45.9% | 41.7%; the round mix as training played it 75.6% / 24.3% (the 2 updates'
mean); key changes asked / refused a second 19.81 / 7.84 | 19.5 / 7.6; target changes a minute 60.77 / 48.62 | 61.94 / 58.27; training's key
outputs with no choice, the last update (forward 0.171, strafe 0.117, jump-crouch 0.030, fire 0.054, weapon 0.195, walk 0.0001). 3.0b's lines
beside them: jitter 2.86 | 2.79, above 8 Hz 11% | 11%, reversals 17.8 | 18.0 a second (2.2e's own chain, untrained in this game, 4 games).

## Decisions taken where the brief was silent
1. **aim6 and aim7 out by leaving `HAND6_ON` unset**, not by `HAND6 0` with HAND6_ON on: nothing switched off is kept; the two play the same to
   the bit (`_hand6` at g = 0 returns the old chain's value; `_mv_in` the inertia's). HAND6, HAND6_FC, HAND7_AVG, HAND6_STAGES leave the
   command and the live file.
2. **The sight error by AIM3_SIZE_B** (0.49 -> 0.390625, live, on the ramp) with PERCEPT_SIGMA kept at 0.64 (not a live number: it could
   not be blended).
3. **The finger inputs**: the time until free in units of 100 ms ("the frames to wait before his next reading can change that key"), for the
   five left fingers, the fire finger and the weapon keys; the walk key and the fire button held; no zoom finger (zoom is out), no "weapon key
   down" (there is none). In the hands' part of the list (before the tail) and the attention token "self" (where "own hands" is), not the
   brain's part (the brain is taught the enemy, not his hands). Their mean and spread measured on the start's own play, the spread floored
   at 0.1 where a column never moved.
4. **A locked finger, made exact**: the learner scores each key output with every value that would have played the same (the set), not
   only "locked: nothing": a finger locked gives the whole set (log 1, no gradient, no width bonus, as asked); a draw refused for another
   reason inside the hand (the middle finger's let-go, the weapon key drawn for the weapon in hand, walk-no-jump) is scored with what it
   played; the width bonus is taken away only where the set is every value. One code path: `limit_keys` calls `_fingers`, and the
   counterfactual calls the same `_fingers` on a copy of the fingers' state. KEY_SETS needs KEY_EVERY 1 (asserted).
5. **His own rockets "in view"** by the enemy projectiles' sight test (cone, 1,500 units, a clear line), with no notice or read delay.
6. **The dodge's "enemy as he sees him"**: the world picture's place (what his other enemy inputs read) and his facing input's facing
   (SENSE_MINOR), not the aim's place with the sight error; the beam's line exact as before.
7. **MIX_FIRST**: the first round drawn by the shares of time, a first pro start at the moment whose time left is that of a pro start in
   progress; overtime is not in either kind's length (as the draw's weights never had it: 3.0b's end of run read 0.65-0.66 for 0.65).
8. **RULE_WALK out with PRO_WAYS** (it does nothing without it); **FIGHT_START_P's line out** (unset = 0) rather than set to 0; the people's
   pack's own arguments out with it (`--brain-human-w 0` kept, as the brief asks).
9. **The league's 11 files widened to list 30c** (the trainer plays them on the learner's inputs); the controls kept on list 30a (the checks
   give each network its own columns by name; the control plays in 3.0c's game, OWN_PROJ_VIEW, DODGE_SEEN and FIRE_HOLD included, as
   3.0b's control played BEL24_BRAIN).
10. **KEY_SETS and MIX_FIRST added to the checks' training-only list** (`tools/run/checks_arena.py`): the checks neither learn nor draw rounds.
11. **The stop**: `-Until` with the minutes worked out at the launch (once more right before it: only `--minutes` changes), `--max-updates
    1000`; the trainer counts from its own clock's start, after its loading.
12. **The readouts' definitions** are meas8.py's and dist_an8.py's (the yaw axis; the LG context: lightning in hand, a cell spent this frame or
    the one before, the enemy in view, both frames usable); the hit rates, shots, empty weapon and the rest the ten maps' mean of each seat's
    own (as 3.0b's watcher pools them); the medians from log-spaced histograms (2.3% bins) summed over the maps.
13. **The new inputs' and the dodge's descriptions** in `docs/INPUTS.csv` (`tools/list_inputs.py`) say what they hold with and without the
    switches; the names are unchanged.

## Not what was asked
- **Test 1's "0 action differences from 2.2e's converted end"**: 0 of 92,800 seat-frames over 1,000 frames (start.ps1's own test), with
  logits up to 1.85e-4 apart (the widened encoder and token sum 9 more zero terms: float32 rounding). A long enough play does part: the first
  draw flipped at frame 7,265 in a build test. This is not what was asked: the widened network answers within float32 rounding, not to the
  bit, because a matrix product with more columns rounds differently; 3.0a's and 3.0b's conversions have the same property (their first
  flip at frame 447 against 2.2e's own network).
- **The hand noise does not open on the ramp**: MOTOR_NOISE and MOTOR_BASE are not live numbers in the simulator; they change at update 0
  (0.08 -> 0.05, 0.038 -> 0.015). As the brief allows ("say so").
- **The width bonus on turn and pitch goes to 0 at update 0**: there is no live dial for it. As the brief allows.
- **Item 6 changes nothing he senses**: the pros' ways were already out of everything his network reads (his ways are the open-jump route,
  rebuilt without them); the switch is gone from the command, and the measurement says so.
- **Item 3, the dodge**: the brief's premise ("the true enemy") was half right: the inputs already read the delayed sighting; the repair
  makes them read his perceived place and his facing input's facing. After the ramp the place is the same to the bit (no range or world-
  picture error left), so the switch then changes the facing's error only.
- **The weapon keys get no "key down" input**: a weapon key is one press, nothing is held.
- **The SHM rollout path of --key-sets** (`--shm-rollout`, `--fast-train`) is written (`d_key_set`) but not tried: 3.0c runs on the pipes,
  as 3.0b did.
- **Nothing is committed** (the brief). start.ps1 runs from the working tree and needs no commit.

## Files
Changed (tracked): `sim/duel_env.py` (KEY_SETS, `_KeyState`, `_fingers` / `_key_sets` in `limit_keys`, FINGER_IN and `_b30c`, OWN_PROJ_VIEW in
`_more`, DODGE_SEEN in `_dodge`, MIX_FIRST in `_moment_draw` / `_pro_pick`, N_30C in OBS_DIM and in every `_obs_dead` count),
`sim/duel_env_ffa.py` (regenerated by `tools/make_ffa_env.py`), `sim/train_duel_rnn.py` (`--key-sets`: KS_ON, `ks_lp`, `KeyCat`, `ks_has`,
`cat_of`, the worker's `key_set`, the rollout's codes, head_masks' width bonus, the `key_sets` record), `tools/make_ffa_env.py` (its anchors
for N_30C and `_b30c`), `tools/list_inputs.py` and `docs/INPUTS.csv` (the 9 new rows at the end; the own projectiles' and the dodge's
descriptions), `tools/duel_eval.py` (`ViewRec.add_turn` after each act()), `tools/run/view_readouts.py` (the change of view speed, the share
explained, the turn distribution), `tools/run/watch.py` (CHECK_30C's lines, `readouts30c`), `tools/run/checks_arena.py` (KEY_SETS, MIX_FIRST
training-only).
New: `sim/input_list_30c.json`, `docs/INPUTS_30c.csv`, `sim/duel_env_ffa30c.py`, `tools/init_30c.py`, and this folder: `make_files.py`,
`train.cmd`, `aim2_env.cmd`, `ramp_30c.py`, `start.ps1`, `start_live.py`, `start_values.py`, `accept_30c.py`, `mix_30c.py`,
`verify_save_30c.py`, `played_30c.py`, `stop_30c.ps1`, `widen_test_30c.py`, `names_test_30c.py`, `finger_stats.py`, `finger_stats_30c.json`,
`MONITOR.md`, `BUILD.md`, `start_dryrun.log` (git-ignored).
Scratch (kept): `data/sim_runs/scratch_30c_build`, `scratch_30c_ident`, `scratch_30c_trial`, `scratch_30c_dryrunbuild1` (the stopped dry
run), `scratch_30c_dryrunbuild2` (the dry run and the trial) with its log `scratch_30c_dryrunbuild2.log`, `scratch_30c_startident_drybuild1`,
`_drybuild2`, `scratch_30c_widenident_drybuild1`, `_drybuild2`.
