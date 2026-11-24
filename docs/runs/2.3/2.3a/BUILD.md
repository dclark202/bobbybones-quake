# 2.3a: the build's record

Written by the build (an Opus 5.5 worker, 2026-11-23) for the planning session. The card is [CARD.md](CARD.md); this file is what was built, how
it was tested, and where the build decided what the card and the brief left open. Built on `main` (no worktree), not pushed. **The run has not
started**: the planning session starts it with `start.ps1` (it returns at once; below).

## Read first

1. **THE REAL GAME AGAINST THE SIMULATOR WAS NOT MEASURED** (the card's first "before the start" item). The rig is not there to be brought up
   in this build's time: the movement lab's recordings (`plugins/physlab.py` output, `data/physlab/`) and the test map (`data/maps/testlab.bsp`)
   are gone since the data loss of 10-28 (searched: the checkout, `T:\BobbyBones_backup`, `T:\bobby_backup_20261028`); `plugins/physlab.py`
   and `plugins/rjlab.py` script only the test map and Blood Run; there is no case for Aerowalk's circle jump, Campgrounds' bridge to rail or a
   plasma climb, and no tool that replays a key and view sequence on those maps in both. The docker images `qlbot:*` exist. Not faked, not
   skipped silently: **the owner decides whether the run starts without it.** What is known: the movement lab of 10-16 (`docs/archive/results/
   2026-10-16.md`) ran its bot WITHOUT `cg_autoHop` (a bot's userinfo has none), so its 134 cases (landings with the jump held through them or
   pressed 1 to 6 frames late, hops, the ramps and stairs, the climb of 40-unit ledges) were the game's behaviour with no auto-hop, and the
   simulator matched every one within 5% after the four fixes of that day (QL_JUMP, QL_LAND, QL_FWD, QL_FLOAT, all on here). AUTO_HOP=0 was
   added later (v0.3.7) as the qsim library's `auto_hop` 0; it was never replayed against those recordings.
2. **The simulator alone** (`physics_sim.py`, `physics_sim.json` numbers below): a jump key held from rest on flat floor jumps once under
   AUTO_HOP=0 (1 take-off in 3 s; 2.2e's AUTO_HOP=1: 2), pressed at each landing 4; **the plasma climb exists in the simulator**: facing Blood
   Run's wall below the red armor's ledge, forward held, jump pressed at each landing, the plasma firing, he rises 238 units at a look-down of
   60 degrees (198 health and armor spent, 40 cells, 4 s), 72 units at 70 and 80 degrees, against 47 (the jump) without firing.
3. **Change 10 measured: both win scales stay 1** (the card's rule). On the start's games under 2.3a's command the fight network's flat pay is
   0.477 of the win part's size (the item picker's 0.204); the card's scale = max(1, 0.477 x 1.15) = 1. **The brief wrote the rule as
   max(1, flat/win) x 1.15 = 1.15**; the build followed the card (the specification). The card's premise "0.96 to 0.99 from update 46 of 2.2e"
   was not found on the start's games (it is a ratio read from 2.2e's training records, not this measurement): a fork for the owner if he
   wants 1.15. The frag pathologies (below) moved: 2 fraggers whose whole pay was at or below 0 and 2 victims at or above 0 (2.2e's start: 0).
4. **The races' share: RACE_P 0.20 gives 19.8% and 19.1% of his learner frames** in the two-update trial (every seat of a race match races,
   both seats of a self-play match are his, so the share of match time is the share of his learner frames).
5. **Proofs**: off = bit-identical (5 replays, all identical, on the final simulator); logging on = logging off (identical); only the hands
   learn from race frames (gradient probe: item picker, lever, brain and forecasts, win value 0; the fight network shows 5 of 6 tensors on a
   process's first update only, the same first-reading row 2.2e's probe found); the pay test, the draws, the farm test, change 8's test: pass.
6. **Two things left in the checkout by mistake, not deleted (rule 1)**: a folder `UsersdaclaDocumentsghBobbyBones\` at the repo's root (a
   smoke run with a mangled QLBOT_ROOT wrote its run folder there) and `data\sim_runs\scratch_23a_smoke_probe\` (empty). Both untracked; the
   owner may remove them.

## What was built, file by file

| File | What |
|---|---|
| `sim/duel_env.py` (+ `sim/duel_env_ffa.py` regenerated; `tools/make_ffa_env.py` taught the race's kind in the senses it rewrites) | `RACE=1`, `RACE_P` (live), `RACE_OWN` (live), `RACE_GHOSTS`, `RACE_LEGS`, `RACE_ALL` (test), `RACE_FIX` (measurement), `RACE_LOG`/`RACE_LOG_DIR`/`RACE_LOG_SAMPLE` (logging): the races as the switch's comment says. A round kind of its own (`RCE` 7), drawn at a round's end before the drill's and the games' draws (own random stream; none at share 0). Every seat of the match races alone (senses as a MOVE round's; another seat's shot, rocket body hit, blast and the obituary never reach him; no item taken). Legs from `sim/race_legs.json`; the destination as a game's target (below). The pay terms `race` and `progress` (with the switch only); `_rc_pay` keeps race, progress, dmg_taken and zeroes every other term, r_long, the win pay and the shadow. Change 8 in the routes' travel times and the chosen way's travel time (games). Games' counters: rocket jumps, falls, hazards, own splash, take-offs, trip time over 400; the games' weapon counters leave races out. The logging (below) |
| `sim/race_legs.json` | `tools/run/race_legs.py` (seed 23): 200 legs a map (100 item, 50 floor, 50 high) + the two readout legs |
| `sim/train_duel_rnn.py` | the worker's per-seat channel `rdr` code 3 = a racing seat; `RCE_ON`; `head_masks` (a race's frames: the target and its way out; the weapon key, fire, view, jump learn); the item picker's plan a number on race frames; every lesson after the hands' PPO terms, the aux tail, and the other learners' rows (`b_rdx`) leave race frames out; `LIVE_RANGE` RACE_P 0..0.6, RACE_OWN 0..1; the record `race` (share of his learner frames, legs, kinds, pay terms, the games' movement); `RDR_PROBE=race`; `update.json` for the race log |
| `tools/run/race_legs.py` | the leg list (one map a process: the simulator's library holds one map's world; a first version made all ten in one process and placed items wrong on all but the first: caught by the identity test, remade) |
| `tools/run/race_ghosts.py`, `tools/run/race_hook.py` | the measurement (duel_eval with the hook, RACE_FIX, both seats the save), the walker table, merge (format 2: `lines` beside `times`), the readout |
| `tools/run/race_paths.py` | the lines he took on a leg (the owner's addition); `--trips` the games' cells |
| `tools/run/watch.py` | `RACE_MEASURE` (the races' measurement every `RACE_EVERY` updates, one at a time, IDLE priority, hidden; merge into the table; readout line and `watch/race.jsonl`; rows into `races/`), `CHECK_RACE_BASE` (the hit-rate alarm) |
| `docs/runs/2.3/2.3a/` | `make_files.py`, `train.cmd`, `aim2_env.cmd`, `start.ps1`, `start_live.py`, `accept_23a.py`, `ramp_23a.py`, `smoke.py`, `ident_23a.py`, `race_test.py`, `physics_sim.py`, `play23a.py`, `win_scale_23a.json`, `hop_23a.json`, `race_base.json`, `race_ghosts_start.json`, `race_p.txt`, `MONITOR.md`, this file; logs `ident_23a.log`, `race_test.log`, `start_dryrun.log` |

## How the hands see a race's destination (the brief's fork: no fork needed)

In a game the hands see their target through: the intention block (the chosen way's seconds, its next step, the item's up and back flags,
which item it is), the jump ahead on that way, the legs' features (the movement network's inputs toward the target: `legs_x`), the holding
places' "my target" flag, and the item picker's plan into their GRU. A race's destination is given as the target itself:
- **an item leg**: his intention is that item and the way is that item's own route row (exactly a game's inputs for that item);
- **a spot leg**: a route row of its own (`RouteField.add_goals`, after the holding places' rows, so `route_o` with the open jumps and the
  legs' network's goals carry it too); shown as a game shows a holding place (the way's seconds, next step, jump ahead, the legs' features; no
  item one-hot, no item flags), but with the "stand there" input and the holding places' "my target" flag off (it is reached as an item is).
  The intention's number is HOLD_INTENT, used only for those two masks;
- the item picker's plan: what it computes on the race's frames, held as a number there (no gradient into it). It cannot name a spot.
No new input, no conversion, no race signal. The way is the shortest (the way head masked, as in an item run).

## Decided in the build (the card or brief silent; from the intent)

| Detail | Decided | Why |
|---|---|---|
| Who races | every seat of a race match, each its own legs | "one seat alone": each never meets the other; both seats of self-play matches learn |
| Stretch | 60 s of legs back to back; a leg cut at the stretch's end gets its last progress pay, no race pay | the drill's form |
| Start speed, view | speed 0..320 along a direction drawn apart from the view; yaw any; pitch 0..89 | the card |
| Weapon in hand | drawn evenly among his guns (machine gun; rockets and plasma when given) | a rocket jump must be possible from a start, a switch too |
| Ammunition | 10 rockets, 50 cells (a pickup's worth) | |
| Reach | his box within 36 units across and PICK_Z in height of the destination (as a pickup) | |
| Race pay | +1 a finish under the ghost, -1 otherwise (slower, death, time) | the size of a frag's pay (1) |
| Progress pay | PHI = k (T0 - T), k = 1 / max(T0, 1 s), F = 0.999 PHI' - PHI | the card; PHI(start) = 0 so loops net at most 0 |
| T in the air | the walking map's point under the floor straight below (to 2,048 units) | the card |
| A point the walker has no way from | 2 x the leg's walker time + 5 s (on a leg the walker can do) | falling into a dead pit must cost, not pay |
| A leg the walker cannot do at all (24 on Aerowalk: its red armor; 8 high legs) | T = straight line / 320 everywhere; the limit 2 x that, 6..25 s | the walker has no way; a rocket jump or the jump is the way |
| Ghost table | per map, per save, per leg: the runs' times (null: not finished); a ghost drawn: a save evenly, then one of its runs; no save: the walker | the card ("evenly from his saves"); the walker stays one save |
| Measurement | every leg twice a save, 16 matches x 1.5 min a map (all 402 runs finish in that), IDLE priority | small, enough for every leg. **It took 40 minutes with the machine idle; in the run it shares the checks' 8 cores behind them, so expect it to take well over the 70 minutes between marks: the watcher measures the newest waiting save and passes over the others (said in watch.log)** |
| Change 8 | the travel time x (1 - d + d f), f = min(1, median of the latest save's runs / the walker's) of the item leg to that item whose start is nearest him within 400 units; routes' seconds in games and races, the chosen way's seconds in games | the card's "smaller of the walker's and his median" at the leg's start, carried to the places near it |
| Readout legs | measurement only, never raced in training; "made" = reached in under half the walker's time (Aerowalk: reached) | rule 12; "made" must mean the jump, not the walk round |
| 2.2e's start windows | `--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0` | 2.3a starts where 2.2e ended; the trainer would count those windows again from this run's first update |
| The league | 2.2e's 10 anchors + 2.2e's end as an anchor + its last 8 snapshots | the card; the control also in the league (CLAUDE.md) |
| RDRILL | `RDRILL=1 RDRILL_P=0` | the trainer's channel; the start file's drill vector loads unchanged and is never added |
| The checks | every 10 updates, every fourth (40, 80, ...) also against 2.1d's end; both seats aim4 and AUTO_HOP=0 (PANEL_SETS) | the card |
| The hit-rate alarm's base | the start playing itself under AUTO_HOP=0: lightning gun 0.403, rockets 0.405 (`race_base.json`; 124 seat-minutes) | "the start's" |
| The self-damage alarm's base | the ramp's first three updates (the start's play under the run) | |

## Every setting of the command (against 2.2e's: `check_settings.py train.cmd --ref ../../2.2/2.2e/train.cmd`, 14 differences, each deliberate)

`--run` duel_gru_2_3a; `--minutes` (to 08:00 at launch); `--h2-choice-warm 0`, `--lev-from 0`, `--h2-wadd 0`, `--fgt-gate 0` (above);
`AUTO_HOP` 0 (change 9); `RACE` 1, `RACE_P` 0.20, `RACE_OWN` 1, `RACE_GHOSTS`, `RACE_LOG` 1, `RACE_LOG_DIR` (changes 1-8, logging);
`RDRILL_P` 0 (change 11). Against the start file (`--ck`): AUTO_HOP and RDRILL_P only. The win scales 1 and 1 (`win_scale_23a.json`).

## Tests and measurements

| Test | Result |
|---|---|
| **Off = bit-identical** (`ident_23a.py`, the tree before the build = `git archive b2f0624` + qsim.dll; 16 seats, random actions, every input by name (1,141), pay, round ends, targets, stacks, places; 2.2e's command, its drill at 0.10 in both trees) | see `ident_23a.log`: (0) RACE unset, Blood Run 800 frames; (1) RACE unset, Campgrounds 1,200; (2) RACE=1 RACE_P=0 RACE_OWN=0 AUTO_HOP=1, Campgrounds; (3) the same, Aerowalk; (4) RACE=1 RACE_P=0 RACE_OWN=1 with a ghost table of the walker's times, Hektik. **ALL IDENTICAL** (every case: 0 inputs differ, the pay sums equal, the round ends equal), run on the final simulator |
| **Logging on = off** (the owner's addition: RACE=1 RACE_P=0.3 RACE_OWN=1 AUTO_HOP=0, races running, RACE_LOG=0 against RACE_LOG=1 with every leg's path kept, Campgrounds 1,600 frames) | **IDENTICAL** (pay -7.143735 both) |
| **The start answers as 2.2e's end** | the start IS 2.2e's end (143 of 143 tensors equal, checked by start.ps1); with RACE_P 0, RACE_OWN 0, AUTO_HOP=1 the simulator is the old one to the bit (above) and the command 2.2e's but for the windows that 2.2e's end already had passed and the race names |
| **Gradient probe** (`RDR_PROBE=race`, every match a race from the first frame, only race frames weighted, `--brain-human-w 0`, CPU smoke, 4 updates + a resumed one) | reached every update: the hands (`enc`, `attn` 31/36, `attn.btok`, `gru`, `pi`, `v`, `v2`, `legs*`). **0 in every update**: `head2.*` (the item picker, all its parts), `belief`, `track`, `trackz`, `ahead` (the brain and its forecasts), `aux`, `WV` (the win value), `control`, `rdr_emb`. `FN` (the fight network) 5 of 6 tensors on each process's first update only (its forecast rows include a new process's first reading, written before any race flag reaches the trainer: 2.2e's caveat, the same), 0 after. With the people's lesson on (`--brain-human-w 0.35`) the brain shows a gradient: that is the people's games, not the races (2.2e's probe ran with it off for that reason) |
| `race_test.py pay` (RACE_P 0.5 with whole games, random keys, Aerowalk and Campgrounds, 2,400 frames x 16 seats) | on 44,362 racing seat-frames every term but race, progress and dmg_taken exactly 0; the frame's pay their sum to 8e-8; on 32,438 game seat-frames race and progress exactly 0. PASS |
| `race_test.py draws` (352 legs) | speed 2.8..318.5, pitch 1.3..88.5, health 51.6..197.9, armor 0.7..147.9; armed share item 0.43, floor 0.55, high 1.00; ammo always 10 / 50; the hand always one of his guns, nothing else owned. PASS |
| `race_test.py farm` (4 maps, legs starting within 96 units of a 64-unit drop, from rest: standing, jumping in place, circling; whole legs) | standing and jumping in place collect at most 0.012 (the settle onto the floor after the start's 9-unit drop, once; it does not grow with time); jumping in place nets about -0.00001; the identity (discounted sum = 0.999^n PHI(end) - PHI(start)) holds to 0.0007; circling, the net at each of 36 returns to within 16 units of the start at most 0.0024. PASS (threshold 0.02 of a race's pay) |
| `race_test.py own` (change 8) | a ghost table of the walker's times: 0 of 100 item legs move the travel time; one at half the walker's: all 100 move, by 0.50. PASS |
| **Change 9's cost at update 0** (`play23a.py hop`: the start playing itself, 4 maps x 60 s x 32 seats, 124 seat-minutes each) | AUTO_HOP=0 / 1: speed on trips 316.6 / 317.8; over 320 0.450 / 0.442; over 400 0.145 / 0.159; take-offs a minute 17.4 / 16.9; frags a seat-minute 0.921 / 0.961; big items (mega, red) a seat-minute 3.27 / 3.34; own deaths 0.065 / 0.040; rockets hit 0.405 / 0.379; lightning gun 0.403 / 0.428 (small samples) |
| **Change 10** (`play23a.py pay`, ten maps x 4,000 frames x 16 matches, 1,193,100 game seat-frames, 529 frags; `win_scale.py`) | flat / win: item picker 0.204, fight network 0.477: both scales 1 (the card's rule). Frags: frag term <= 0: 0; the fragger's whole pay <= 0: 2; the win part <= 0 at a frag: 8 (items judge), 7 (item-blind judge); the victim's whole pay >= 0: 2 (2.2e's start: 0, 0, 1, 0) |
| Live accept (`accept_23a.py`) | the start's live.json, and each live name 2.2c to 2.3a at both ends of its range (RACE_P 0 and 0.6, RACE_OWN 0 and 1 among them): ALL ACCEPTED; RACE_P 0.7 refused |
| `start.ps1 -DryRun` | PASSED (`start_dryrun.log`): settings 14 allowed against 2.2e's, 2 against the start file; start values 58 names; live accept; 143 of 143 tensors; the league 11 anchors + 8 snapshots |
| The races' measurement, first table (the start, every leg twice, 16 matches x 1.5 min a map, all 4,004 runs finished or ended; 2,410 s on the idle machine, ten maps at once at the lowest priority) | his median time over the walker's by map: Blood Run 0.99, Aerowalk 1.02, Lost World 1.06, Sinister 0.99, Furious Heights 1.03, Battleforged 0.96, Campgrounds 1.02, Hektik 1.02, Toxicity 1.04, Cure 1.03; legs finished 0.68 (Campgrounds) to 0.91 (Cure); **Aerowalk lightning gun to red armor made 0 of 2; bridge to rail made 0 of 2**; high legs made 731 of 1,000 (rocket 4, plasma 2, neither 725); 5.8 health and armor spent a finished leg. Merged into `race_ghosts_start.json` as the save `start_u0` beside `walker` (format 2, with each run's line). `race_paths.py` reads its paths (6.5 MB of rows and paths for the measurement) |

### The two-update trial at full size (30 simulators x 168 matches, the graphics card, 2.2e's end with its optimizer, 2.2e's control as the league's anchor)

| | Update 1 | Update 2 |
|---|---|---|
| KL, clip | 0.0278, 0.284 | 0.0270, 0.280 |
| **His learner frames in races** (RACE_P 0.20) | **0.198** | **0.191** |
| Legs begun / finished / won | 5,068 / 2,632 / 1,290 | 3,640 / 2,939 / 1,362 |
| Lost by time / by death / slower than the ghost | 192 / 0 / 1,342 | 443 / 2 / 1,577 |
| His time / the walker's on finished legs | 1.04 | 1.09 |
| High legs finished (rocket / plasma / neither) | 609 (2 / 2 / 605) | 620 (3 / 5 / 612) |
| Rockets / plasma fired in races | 27 / 274 | 14 / 235 |
| Pay on racing frames: race, progress, own damage; every other term | -244, 3,056, -28.4; 0.0 | -660, 2,838, -32.1; 0.0 |
| Games: speed on trips, over 320 / 400, take-offs a minute | 321, 0.512 / 0.153, 18.1 | 317, 0.468 / 0.162, 17.7 |
| Games: rocket jumps a game (self damage each); self damage a minute | 0.57 (28.8); 24.0 | 0.52 (29.1); 22.3 |
| Hit rates in games (rockets, lightning, rail) | 0.43, 0.42, 0.42 | 0.47, 0.42, 0.37 |
| Rollout, learning (s); card memory peak / held (GB) | 215.6, 370.0; 10.2 / 13.3 | 237.5, 216.8; 6.1 / 8.9 |
| Non-finite inputs; MAJOR lines (ramp_23a.py --once) | none; none (FLAG: frags a match-minute under 1.5, 1.03 and 1.38, as 2.2c-2.2e's trials) | none |

**The rollout with the race log and without it** (the same trial with `RACE_LOG=0`): 215.6 / 237.5 s against 210.1 / 228.8 s (2.6% and 3.8%
longer; the share and the counts identical in both). **The log's disk use: 2.7 MB for the two updates (about 1.35 MB an update; 31 files, one
a simulator process)**, so about 0.2 GB to 08:00.

## The owner's addition for 2.3b: the races' rows and paths

`RACE_LOG=1`, `RACE_LOG_DIR=data/sim_runs/duel_gru_2_3a/races` (logging only; on = off to the bit, above). **Kept:**
- **Training (every leg)**: a row in `races/train_<map>_<pid>.jsonl` (written by each simulator's own process every 60 s or 500 rows: the
  rollout never waits on it): map, leg id, the update (`races/update.json`, written by the trainer at each rollout's start), the result (won /
  lost (finished slower than the ghost) / timed out / died), the time, health and armor spent, rockets and plasma fired, take-offs, top and mean
  speed. **The path for one leg in ten** (by the process's count of legs, no draw): the walking map's points under him in order, each with the
  frame of the leg he entered it at (a time per stretch).
- **The ghost measurement (every leg)**: `races/ghost_u<N>_<map>.jsonl`: every run's row, its path, and his 3D place every 5th frame.
- **Games**: for each trip of his to a big item (MH, RA, YA, YA2, RL, RG, LG) the walking-map points it passed, counted by point and item, a
  row per item in the same `train_` files, tagged with the update.
- The rows a process has not yet written when the trainer stops (at most 60 s of them) are lost at the run's end.
- `tools/run/race_paths.py <run> --map M --leg L` lists the distinct lines (the path in 192-unit cells, repeats out) with count, finished and
  median time; `--trips` the games' most used points by item.
- The ghost table's format 2: `times` as 2.3a reads it, and `lines` beside it (each run's line id), so a time per leg and line can be read later.

## Not done, or open

1. **The real game against the simulator** (Read first 1). The owner decides.
2. Change 10's formula (Read first 3).
3. The progress pay's settle (up to 0.016 of a race's pay, once a leg, from the 9-unit drop at a leg's start): left as it is.
4. Scratch folders (nothing deleted): `data/sim_runs/scratch_23a_*` (old tree, ident, build, smokes, dry runs), `data/sim_runs/smoke23a_*.out`,
   and the two of Read first 6.
5. No row in `docs/RUNS.md`; not pushed. No server can play a 2.3a network differently from 2.2e's but for AUTO_HOP (the export writes
   AUTO_HOP=0 from the checkpoint's env_vars; the plugins put the bot's cg_autoHop to it): build and check the image before a server plays one.

## The start

```
powershell -ExecutionPolicy Bypass -File docs\runs\2.3\2.3a\start.ps1
```
(`-StopAt "2026-11-24 08:00"` by default, RACE_P from `race_p.txt` (0.20); it refuses with less than 90 minutes to go or if
`data/sim_runs/duel_gru_2_3a/policy.pt` exists.) It makes every check of the dry run, the backup, the start's files, then launches the trainer,
the watcher, the ramp and the self-play logger hidden and detached, writes the start time and the PIDs into `start.log` and **returns at once**.
The monitoring session then checks `live_status.json` ("applied") and the first update (MONITOR.md).
