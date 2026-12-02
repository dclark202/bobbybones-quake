# 2.3c: the build's record

Written by the build (an Opus 5.5 worker, 2026-11-25/26) for the planning session. The card is [CARD.md](CARD.md); its last section has every
point the build decided from the design's intent. This file is what was built, how it was tested, and what is not as specified. Built on `main`
(no worktree), not pushed. **The run has not started**: the planning session starts it with `start.ps1` (it returns at once; below).

## Read first

0. **With the rows open, 2.2e's end loses every game to itself with them masked. Do not start before the planning session has decided
   this.** Measured (`diag_rows.py`, `near_trace.py`; watch.py's own check, both seats aim4, AUTO_HOP=0, 10 games a map, Blood Run,
   Hektik, Campgrounds, Toxicity, against 2.2e's end):

   | His save | NEAR_ROWS | Record | Frag share | Stuck on the way, s a player-minute |
   |---|---|---|---|---|
   | 2.2e's end, the scorer at zero (the run's state when the ramp ends at update 10, if nothing is learnt) | 1 | **0-40** | 1.6% | 8.1 to 15.3 |
   | the full-size trial after 2 updates at NEAR_ROWS 1 | 1 | **0-40** | 1.6% | 6.2 to 17.3 |
   | the full-size trial after 10 updates at NEAR_ROWS 1 | 1 | **0-40** | 2.7% | 8.9 to 18.1 |
   | the CPU smoke's save (2 small updates at NEAR_ROWS 1) | 1 | **0-200** (the timed check, ten maps) | 1.7% | 12.25 |
   | the same save | 0 | 19-21 | 50.5% | 0.5 to 1.8 |

   The cause, traced frame by frame (`near_trace.py`, 2.2e's end with the scorer at zero, Blood Run, 16 seats, 4,800 frames): at
   NEAR_ROWS 1 he is **bound to a row 90.7% of his alive time** (88.4% in a second trace); bound, **he is stuck 16.5% of the time** (an
   old target: 0.5%; at NEAR_ROWS 0: 2.3%) and his way's seconds fall **0.33 a second** (an old target: 0.73; at NEAR_ROWS 0: 0.81).
   The way inputs are there while bound (travel time never 0; the next step's numbers the size of an old target's).
   - **Why the rows hold him (a fork, not a bug):** a fresh draw gives the rows only 13% to 30% (his 17 target logits' log-sum-exp has a
     median of 3.0 to 4.0, so 8 rows at 0 hold 8 / (8 + e^3) of it). But the held numbers are held by place, and the 8 rows are the 8
     nearest places: as he moves, new places come into the rows, each with its own number, while the 17's numbers stay held until his
     trip ends. Every new place is in effect another draw against the same held 17, so a row wins sooner or later and the rows keep him.
     The card's "the held dice apply to the rows" was built as "a number per place"; that reading makes the rows a repeated draw.
   - **Why a bound trip goes badly:** while bound his intention is "nothing" with its one-hot cleared (no column names a pickup), a state
     2.2e's network never saw; he moves to the place at less than half the speed and is stuck often. The hands learn this only from the
     run's own play.
   - **Learning does not fix it fast:** in the full-size trial (10 updates at NEAR_ROWS 1 from the start) the rows' share of his draws went
     0.52, 0.60, 0.49, 0.57, 0.58, 0.53, 0.50, 0.51, 0.51, 0.48; stuck on the way in training 0.4 to 2.5 s a player-minute (training's
     counters cover every seat, the league's masked anchors among them); its save after those 10 updates still loses 0-40 (table).
     Self-play hides it: both seats carry the rows, so nothing in training's own numbers falls; the first check (update 20) would.

1. **The rows open into a list that favours them** (a real effect, not a bug). The slow plan's pull (PULL_G 2 x log of the plan's odds) is added to
   the 17 old choices and not to the rows (the card: "the slow plan's pull covers only the old rows"); it is at most 0 and lowers every old choice
   but the plan's favourite by several points. So at NEAR_ROWS 1 with the scorer at zero the rows win **52% and 60% of his draws** (the full-size
   trial, updates 1 and 2), and he finishes few of those trips: **2.3% and 3.9% of the rows chosen were taken**, 1.9% and 1.6% gone, the rest
   changed for another choice. The rows open over updates 0 to 10 (at share 0.1 their logits are 10.8 lower), so the run sees this from about
   update 8 on. The scorer learns from update 0 (its own term; its size 0.01 to 0.16 in the trial), but whether it learns fast enough to stop the
   churn is the run's question. If the planning session wants the rows to open on an even footing, the choices are: the pull on the rows too (a
   new plan output, the card's alternative), or a constant offset of the rows equal to the pull's mean. Not built: a fork for the owner.
2. **AUTO_HOP=0 on 2.2e's end makes him stand at ledges** (the stuck diagnosis, below): two of the four stuck places of the phase-1 measurement
   are this, not a map defect. The trial's stuck seconds on the way: 0.42 and 2.17 a player-minute (2.2e's end under AUTO_HOP=0: 0.82).
3. **Fight odds as the card defines it (1 - fo_lose) counts getting away as success**: of the fights the label sees, 41% end with nobody dead
   (readouts/calibration.md). The mind view shows it and, beside it, his chance of winning a fight that ends in a death (p_win / (p_win + p_lose)).
4. **The way pay is as large as the pickup pay**: on the start's games (the win-scale measurement) the way pay's size is 304 + 103 (its claw-back)
   against 1,147 for the whole item group (big items, the new pickups, the decay). It is the hands' only (their items part).

## What was built

| Where | What |
|---|---|
| `sim/duel_env.py` (+ `duel_env_ffa.py` regenerated) | `NEAR23` (the rows: candidates, their belief, route goals in the game's fields, `near_pack()`, the binding in `intend()`, the way and target inputs, done / gone, `_trip_goal`), `PICK23` (`_pick23`: pick_small, pick_weapon, pick_ammo, zero-sum, SMALL_W), `WAY23` (`_way_worth`), live `SMALL_W` (0 .. 5), `RouteField.add_goals` extending a linked field's jump look-ahead (no goal was added to a linked field before), STUCK_LOG's take-off gains (`st_jump`, `st_lj`), the counters on his counted seats only (`count_even`, `ez_who`), `PLAY_VARS` + NEAR23, EASY_LOG, STUCK_LOG |
| `sim/near23.py` (new) | the scorer, the rows' logits, the held numbers by place, the size (rule 13), the update record `record()` and `flags()` |
| `sim/fight22.py` | pick_* in the items group; the "way" column (way + way_claw) |
| `sim/train_duel_rnn.py` | `--near23`, `--near-rows` (live NEAR_ROWS), `--near-lr`, `--near-hid`, `--value-parts`; the scorer `near` and the value parts `vpi`, `vpw`, `h2vw` (their own Adams `nr_opt`, `vp_opt`); the workers' rows (`nrb`, `near`); the rollout's rows at each keep reading, the 25-wide intention list (a thread's own holder), the held draw by place, the lever's events 25 wide; the learner's rows (as numbers in the item picker's term, their own term with the scorer's gradient), the value parts' losses and returns (also under the decoupled pass), their explained variance; the readouts' calibration by tenths; `rec["c23"]`; the test switch `NR_PROBE=1` |
| `sim/test_suite.py`, `tools/duel_eval.py` | the checks' player plays the rows (`act(nr=)`, `near_due`, the share from the save's live NEAR_ROWS); his seats' counters; the check's `easy` and `stuck` |
| `plugins/netpass.py`, `plugins/duelbot.py`, `sim/export_duel.py` | the plugin plays the rows (`step(nr=)`, `near_due`, `norm_cols`); the export carries the scorer, its layout, the share, the hands' value parts |
| `plugins/mindlog.py`, `tools/mind_view.html` | `c23_of`: fight odds, danger, the top 3 choices, ammo, the value parts, stuck, the jump mark; a panel of six lines |
| `tools/run/watch.py`, `tools/run/panel.py` | the check's line with the easy items taken and the stuck seconds; the checks play the save's NEAR23, AUTO_HOP and counters |
| `docs/runs/2.3/2.3c/` | `make_files.py` -> `train.cmd`, `aim2_env.cmd`; `start.ps1`; `start_live.py`; `start_values.py`; `accept_23c.py`; `ramp_23c.py`; `smoke.py`; `check_time.py` (+ `check_time.json`); `diag_rows.py` (+ `diag_rows.log`); `near_trace.py` (+ `near_trace.log`); `near_test.py`, `ident_sim23c.py`, `near_ident.py`, `farm_test.py`, `near_playtest.py`, `mind23_test.py`; `win_scale_23c.json`; `MONITOR.md`; this file; the logs |

## Every setting and flag of the command (2.2e's with these; `make_files.py` writes it)

`--run duel_gru_2_3c --minutes 720 --max-updates 1000`; `--win-scale-items 1 --win-scale-fight 1` (measured, below); 2.2e's start windows over:
`--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0`; `--near23 1 --near-rows 0 --value-parts 1`; `--intent-seek 0.5` (was 1.0; `--item-reward
0` stays: the old path pays nothing); `--aux-heads place,near,fight` (`--aux-trunk 0` as before); `set NEAR23=1 PICK23=1 WAY23=1 SMALL_W=1 EASY_LOG=1
STUCK_LOG=1`; `AUTO_HOP=0`; `RDRILL_P=0`. Everything else as 2.2e's command, as run (aim4, KEY_RATE 8, the lever, the pay split, RAIL_FAR_PAY 0.2,
the judge with the items). `LEARN` = `--overlap 1 --learn-nosync 1` as 2.2e's (the decoupled update). The live file: 2.2e's last with NEAR_ROWS 0,
SMALL_W 1. The ramp: NEAR_ROWS 0 at update 0 to 1 at update 10. Checks: 200 games every 20 updates and the end, every fourth (80, 160, ...) also
against 2.1d's end.

## Tests (all on the CPU unless said; every log in this folder)

| Test | Result |
|---|---|
| **Simulator off = the tree before** (`ident_sim23c.py`, fixed-seed replays against a git archive of 1be56f1; `ident_sim23c.log`) | every 2.3c switch unset: Blood Run, Aerowalk, Toxicity (AUTO_HOP=0 in both): IDENTICAL (every input by name, pay, round ends); NEAR23=1 with no row chosen = unset: Campgrounds, Furious Heights (JUMP_OPEN's field): IDENTICAL |
| **The counters are logging only** (`measure/ident_23c.py`; `ident_counters23c.log`) | off = the tree before (Blood Run, Toxicity); EASY_LOG and STUCK_LOG on = off (Campgrounds, Aerowalk, Hektik with AUTO_HOP=0): ALL IDENTICAL |
| **The rows in the simulator** (`near_test.py`, random actions, a row chosen at readings) | Blood Run and Furious Heights 1,200 frames x 12 seats: 0 problems (rows by the way's seconds, every row there and of use, a place once, features finite, a bound seat's intention 0, the pay terms sum to the pay) |
| **At NEAR_ROWS 0 the start answers as 2.2e's end** (`near_ident.py`; `near_ident.log`) | the list with the rows at -inf: log-probabilities, entropy, probabilities equal to the bit, the held draw's pick equal; a draw under one seed is NOT the same (so the rollout draws from the 17's own distribution at share 0); GAE linear (largest difference 3.3e-7; the parts at zero: the advantages equal to the bit); **duel_eval, 2.2e's end against the same file with a scorer at NEAR_ROWS 0 (NEAR23, PICK23, WAY23 on): every number of the json equal**; at NEAR_ROWS 1: different (the rows drawn). ALL PROVED |
| **Farm tests** (`farm_test.py`; `farm_test.log`) | A standing on a held rocket launcher 60 s: 0.120 (allowed 0.160: the rounds above his best once); B fire then refill: 0.000 (allowed 0); C a weapon he lacks, a new life every 10 s: 0.840 (allowed 1.080: 0.10 a life and the respawn's rounds above his best); D a bubble loop above 100, 120 s: 0.020 (allowed 0.040). PASSED |
| **The gradient probe** (`NR_PROBE=1`, a CPU smoke update) | the scorer: its own term 0.18 / 0.17, the item picker's term 0, the hands' term 0, both values 0; the value parts: the hands' value 0.67 / 0.47, the hands' term 0, the rows' term 0; the hands' output layer: the hands' term 0.61 / 0.69, the rows' term 0. The way pay reaches the hands' items part by construction (the "way" column into the items part's pay, `b_rpi`) |
| **Live accept** (`accept_23c.py`) | the start's live.json and every file ramp_23c.py may write, NEAR_ROWS and SMALL_W at both ends: accepted; NEAR_ROWS 1.5 and SMALL_W 6: refused. ALL ACCEPTED |
| **CPU smoke** (`smoke.py`, 2 updates + a resume, 2 simulators x 8 matches, NEAR_ROWS 1) | PASSED; the record c23 every update |
| **Two updates at full size** (the GPU, 30 simulators x 168 matches, the run's league, NEAR_ROWS 1 from the start) | PASSED. Update 1 / 2: the rows' share of draws 0.523 / 0.599; rows chosen 21,900 / 21,396, taken 2.3% / 3.9%, gone 1.9% / 1.6%; the scorer's size (the item picker's term) mean 0.010 / 0.075, max 0.045 / 0.157 (rule 13: far under 40); its term's clipped share 0.157 / 0.138; pickup pay a minute: small 0.068 / 0.074, weapons lacked 0.356 / 0.230, ammo 0.038 / 0.053; the way pay 0.60 / 0.31 a minute; explained variance, the hands: combat 0.85 / 0.90, items 0.00 / 0.35, win 0.00 / 0.13 (the parts start at zero), the item picker: items 0.50 / 0.61, win 0.00 / 0.00 (its first two rollouts were played before h2vw had learnt: --overlap); easy items (0.5 s, in view) 7.8 / 6.2 a minute, taken 51% / 51%; stuck on the way 0.42 / 2.17 s a minute; take-offs 44 / 38 a minute, 56% / 50% gained speed or height. The minutes between updates 1 and 2: 4.0 (rollout 237 / 261 s, learning 402 / 235 s, overlapped) |
| **The plugin = the checks' player with the rows** (`near_playtest.py`, the smoke's save at NEAR_ROWS 1, Blood Run 800 frames x 8 seats) | the checks' player drove, the plugin replayed, and the reverse: 0 frames with a difference in actions, the keep column, memory, the plan, the lever, the target logits, the feeds; the rows drawn in 5,530 of 6,400 seat-frames. ALL PASSED |
| **The mind view on recorded play** (`mind23_test.py`, the plugin driving, the export of the smoke's save) | a line every 8 frames (100 in 800); fight odds in 45 lines (a fight on), danger in 100, the jump mark in 100; the tracker's readouts against the trainer's own module: difference 0; the value parts against the save's: 0; the page's six fields there. PASSED |
| **The settings check** (start.ps1's) | see the dry run below |
| **The win scales** (rule 14; `win_scale_23c.json`: the start playing itself on the ten maps, 4,000 frames x 16 matches each, 1,206,920 game seat-frames, 527 frags, under 2.3c's command) | items / win 0.221, fight / win 0.458: both scales 1. The item group now: RA 332, YA 218, MH 199, pick_weapon 232, pick_small 73, pick_ammo 46, the decay 44 (sizes); the way pay 304, its claw-back 103. Pathologies: a frag term at or below 0: 0; the fragger's whole pay at or below 0: 2; the win part at or below 0 at a frag: 4 (the items judge), 7 (item-blind); the victim's whole pay at or above 0: 4 (2.2e's start: 0, 0, 1, 0; 2.3a's: 2, 8, 7, 2) |

## The stuck diagnosis (change 8 of the brief; `nav23/`)

**No defect of the walking map, so no NAV23 switch.** Per place (20 games a map, 2.2e's end against itself):
- **Sinister 704 64 64 and Cure 448 832 -64**: a 32 to 56-unit ledge that needs a jump. 2.2e's end was trained with AUTO_HOP=1; under
  AUTO_HOP=0 he holds forward and jump (93% of the samples) and a held key never jumps again. With AUTO_HOP=1 the same games remove 95% and 88%
  of the stuck time there (125 -> 6.7 and 21 -> 1.7 seconds per 100 player-minutes). The physics (`nav23/ledge_physics.py`): from his spot a
  fresh press climbs, a held key does not.
- **Aerowalk's red armor with no way** (56% of Aerowalk's stuck time): the armor needs the pros' jump 1, which the owner closed in games on 10-21
  (`JUMP_OPEN` has no `aerowalk:1`); the games' field (JUMP_OPEN's) has no way to it from 641 of 652 points. **"No way" reads 0 on his inputs,
  the same as standing on the item**; an experiment reading it as 2.0 halved the time he picked the armor with no way. A design question, not a
  map repair: not built.
- **Sinister 832 -576 -64 and 832 -704 -64**: corners beside the teleporter's mouth, his box 0.1 unit outside the trigger: real geometry.
- His legs network never carried him in these games (legs 0.0): every stuck spell is his own keys.

## The readouts (`readouts/`; 48 games of 2.2e's end, 297,504 rows)

- The tracker learnt in 2.2e. **Danger** (idie5, every alive row): base 0.106, Brier 0.066 (skill 0.31), AUC 0.90, calibrated to about 0.01 (a
  little high between 0.3 and 0.8). **Fight odds** (1 - fo_lose, rows with a fight on: damage either way within a second): base 0.70, Brier 0.130
  (skill 0.38), AUC 0.88; 41% of those fights end with nobody dead. p_win / (p_win + p_lose) on fights that end in a death: AUC 0.95, skill 0.64.
- **The labels**: fo_win / fo_lose only on rows with a fight on (damage either way in the frame before to a second after), both alive, no round's
  end within 5 s; idie5 on every alive row (a round's end cuts the window); one row every second brain tick (16 frames).
- **The old fight-outcome aux head has all-zero weights** in 2.2e's end (never taught: every command since v0.6.0 had `--aux-heads place,near`);
  2.3c switches it on (`place,near,fight`); it starts from zero.
- **Neither the checks' player nor the plugin computed the tracker**: the mind view now does (`mindlog.c23_of`), equal to the trainer's module.
- The calibration by tenths is in every update's record (`c23.readouts_cal`; fixed after the trial: it read the tracker's chances through a
  second sigmoid; the trial's Brier of 0.25 was that error). After the fix (the resumed trial, its second update): **fight odds** 35,012 rows,
  base 0.75, Brier 0.118, by tenths predicted / observed 0.06/0.04, 0.15/0.13, 0.25/0.22, 0.35/0.33, 0.45/0.43, 0.55/0.49, 0.65/0.61,
  0.75/0.71, 0.86/0.80, 0.97/0.96 (a little high, by 0.02 to 0.06); **danger** 227,073 rows, base 0.065, Brier 0.043, 0.02/0.02,
  0.14/0.14, 0.25/0.23, 0.35/0.33, 0.45/0.44, 0.55/0.52, 0.65/0.65, 0.75/0.75, 0.85/0.86, 0.94/0.95. The first update after a start or a
  resume records none (the learner's numbers come one update late under --overlap).

## The check beside the trainer (`check_time.py`)

One 200-game check (watch.py's own games(), start.ps1's settings, the checks' cores 0x3C3C, four maps at once, two processes each) of the
CPU smoke's save against 2.2e's end, started 23:51, while the full-size trial trained (its first two updates, then 6 more after a resume):
**46.9 minutes**. The trainer's updates beside it came 3.9 to 6.7 minutes apart (learning 390 to 409 s, the rollout 230 to 260 s,
overlapped; 2.2e's own run: 6.45 minutes an update). 20 updates are 130 minutes: the check ends within about 7 updates. Its record,
0-200, is item 0 of "Read first".

## The dry run

`start.ps1 -DryRun`: the settings check PASS (every difference from 2.2e's command an allowed one; the save's AUTO_HOP 1 against the
command's 0 allowed), the switches line, live accept ALL ACCEPTED (NEAR_ROWS 1.5 and SMALL_W 6 refused), the start is 2.2e's end (143 of
143 tensors), every file made in `data/sim_runs/scratch_23c_dryrun`, nothing started. **It first refused**: 2.2c's `start_values.py` (the
command's start values against the live file, name by name) had no NEAR_ROWS; 2.3c now has its own copy (`start_values.py`, NEAR_ROWS ->
`--near-rows`, default 0) and start.ps1 calls it.

## Not done, or not as specified

- **The check's minutes beside the trainer**: done (above).
- **The plugin**: built and tested offline (the plugin's pass = the checks' player, frame by frame, with the rows; the mind view's numbers =
  the trainer's). No server, no image rebuild (the brief).
- **The rows' top places in the metrics**: the stuck seconds by map are in every update's record; the top places (cells) are in the checks'
  and phase 1's measurements, not in the training record (the cells would cross the workers' pipes every frame).
- **The plain list of the hands' intention one-hot**: a bound place shows no one-hot (none names a pickup); recorded in the card.
