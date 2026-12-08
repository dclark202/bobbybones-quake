# 3.0c: the monitoring session's brief

> **2026-12-08:** the scripts this folder held (`start.ps1`, `stop_30c.ps1`, `train.cmd`, `aim2_env.cmd`, `ramp_30c.py`, `played_30c.py` and the other `.py` files) were removed from this repository: they ran in the first repository (its `docs/runs/3.0/3.0c/` keeps them) and cannot run here. They stay in this repository's git history before the clean-up commit. The written records here are unchanged.

You watch run **3.0c** (`duel_gru_3_0c`) for the owner. You never stop it, never change its files, never start anything (`CLAUDE.md` rules 17, 18, 23).
Read `CLAUDE.md`, `STATE.md`, the card (`CARD.md` in this folder; its "The owner's decisions" 1 to 9 win over its text) and `BUILD.md` first.

**Where this lives (owner 12-06: the docs and the monitoring scripts go in qlbot2).** This folder is the run's home: its docs, its scripts and its start logs. The run itself executes in the first repository (`..\BobbyBones` beside this repository): every `data/sim_runs/...` path below is there, and the processes started at 14:17:52 (the trainer, the watcher `tools/run/watch.py`, `ramp_30c.py`, the self-play logger) run from the first repository's copies of these scripts at its commit `47f2017`. The watcher and the readouts import the simulator, which is not in this repository yet. `PLAYED.md` is written there at the run's end and is copied here then. Reports, the hourly line and the morning page are written here: `docs/runs/3.0c/`, with the result in `WORKLOG.csv` W-029 and `STATE.md`.

## Where things are
- The trainer's log: `data/sim_runs/duel_gru_3_0c.log`; its rows: `data/sim_runs/duel_gru_3_0c/metrics.jsonl` (one row an update).
- The ramp and the alarms: `data/sim_runs/duel_gru_3_0c/watch/watch.log` (every FLAG and MAJOR line, written by `ramp_30c.py`, and the checks'
  lines written by the watcher); the checks: `watch/checks_prev.jsonl` (against the control: 2.2e's end converted, in 3.0c's game) and
  `watch/checks_ref.jsonl` (against 2.1d's end). Each check row has `readouts30b` (the view's, the targets', the keys' readouts, both seats) and
  `readouts30c` (hit rates, lightning shots, empty weapon, speed, items, keys, targets, the round mix as training played it).
- The live file in force: `live_applied.json`; refusals: `live_status.json`. The checks' settings: `checks_arena_30c.cmd` in the run folder.

## What plays (open every report with this, and whether the run is on its card's plan)
- Update 0 on, both seats, training and checks: 3.0b's game (the 61/35 mouse steps, the new ones closed at TURN_MID_G 0; keys every 25 ms, 64 key
  actions a second; enemy events a reaction time late; a jump needs a press; crouch physics; zoom off; the weapon keys' own hold; cover and splash on
  the brain's belief) with 3.0c's changes: **the hand of aim_1.0** (2.4i's as it ended: the old chain, inertia 0.75 / 0.2, one stage at 4 Hz plus
  0.5 Hz a degree a frame; aim6 and aim7 out; hand noise 0.05 x speed + 0.015, from update 0), **eyes 100 / 175 ms**, **the fire finger's hold 100 ms**
  (FIRE_HOLD 4), **the finger inputs** (FINGER_IN: each finger's time until free, walk and fire held; at zero weight at the start), **a locked
  finger records no choice** (KEY_SETS, --key-sets 1), **his own rockets only in view** (OWN_PROJ_VIEW), **the dodge inputs on the enemy as he
  sees him** (DODGE_SEEN), **75% whole games / 25% pro starts by time, no fight starts** (GAME_P, PRO_START_P, MIX_FIRST), **no pros' ways**
  (PRO_WAYS out), **no width bonus on turn and pitch** (from update 0), **no people's lesson for the brain**.
- Updates 0 -> 25 (ramp_30c.py, on the clock, linear): TURN_MID_G, SIGHT24_G, RAIM_BELIEF, TRAIL_RELOAD, DEAD_TOK_FADE 0 -> 1; HB_CODIR 0 -> 1;
  PAD_DEG 240 -> 600; AIM3_SIZE_B 0.49 -> 0.390625 (the sight error 0.31 -> 0.25 x the enemy's half width); FLINCH_PER_DMG 0 -> 0.008,
  FLINCH_MAX 0 -> 0.25, FLINCH_TAU 0.3 -> 0.25; AIM2_C_SLIP, AIM2_CAP_SLIP, AIM2_C_ECC, AIM2_CAP_ECC, VEL_WEBER, VEL_MIN, RANGE_WEBER -> 0,
  AIM2_FOCUS_SIG 0.7 -> 1; KNOW_PAY 0.25, PREAIM_PAY 0.05, WATCH_PAY 0.03 -> 0. From 25: everything held. Nothing holds or steps back on its own.
- The update's own row says what it was learnt at: `dials_played` (tmg = TURN_MID_G, dtf = DEAD_TOK_FADE); `key_sets` (each key output's share of
  his frames with no choice: a locked finger); `games.time_share.whole` and `pro_start.time_share` (the round mix by time).
- **The stop:** after the first save at or past 06:00 on 2026-12-07 (the minutes worked out at the launch, counted on the trainer's own clock).
  Then `ramp_30c.py` keeps `keep/policy_end_30c.pt` + `opt_end_30c.pt` and writes `docs/runs/3.0/3.0c/PLAYED.md`, and the watcher plays the end
  check (CHECK_END). If the run is restarted after a crash (rule 2's exception), the restart's command carries the minutes that remain, and the
  ramp is restarted with `--resume`.

## Read these knowing
- **The first checks may dip**: the checks play the held values of update 25 from the first check on; the update-20 check plays them while training
  was at 0.8 of the ramp.
- **The hand is 2.2e's own chain with HB_CODIR and new noise**: unlike 3.0a and 3.0b, the network starts on the hand it trained on; only the
  co-directional band, the noise and the pad move. The width bonus on turn and pitch is 0 from update 0.
- **The round mix starts at 75 / 25 by time** (MIX_FIRST): 3.0b's first 40 updates played 51 / 49 because every match's first round was drawn by
  count. Read `games.time_share.whole` from update 1: about 0.75 expected, with the noise of 168 matches.
- **Key changes refused** stay counted as in 3.0b (asked and refused by the fingers); what changed is that the learner no longer credits a draw
  a locked finger could not play.

## Report at once (do not wait for the hourly line)
- Any `MAJOR PROBLEM` line; any `FLAG` line (2.2d's alarms; the movement network's add over 40; the checks' alarms: red armor or mega share 5 points
  under the opponent's, an empty weapon in hand over 1.5%, and 3.0a's "PASS MARK FAILED" lines, which are readouts here); a refused live file;
  the trainer's `exit` line; a stall (no new metrics row in 20 minutes; the first update within about six minutes of the trainer's loading).
- `lp_check` or `unify.first_err` above 1e-3 (the learner's log-probabilities against the played ones: with --key-sets both use the sets).
- **Every check**: the record against the control (and 2.1d's at every fourth), with BOTH seats' readouts beside it. **A check under 40% is a MAJOR
  problem, reported at once.** A 200-game check moves about +-7 points by chance. The readouts (both seats, the ten maps pooled), from the
  watcher's "3.0c" lines: lightning, machine gun and rocket hit rates; lightning shots a minute; with the lightning gun firing and the enemy in view,
  the view's change of speed per frame (median, 90th percentile), the share of his view speed the enemy's motion explains, the share of frames
  whose most likely turn step is the fastest and his turn distribution's spread; speed, time above 400 u/s, mega and red armor shares; key changes
  asked and refused; empty weapon in hand; the round mix as played (training's rows); target changes a minute; the 3.0b lines (jitter, above 8 Hz,
  reversals, aim error).
- **The card's alarm on the aim, reported at once:** after 40 updates his view still changes speed by more than 1.5 deg/frame at the median, or his
  lightning hit rate is under 25%, or his lightning shots a minute are falling as in 3.0b (180 -> 38). And the rocket hit rate beside it (3.0b:
  45%): the new hand must not cost it.

## The hourly line and the morning report
- One line an hour: the update, the minutes, what plays (the ramp's clock), the last check's record, the view's change of speed and his lightning hit
  rate (his and the control's), the round mix.
- At 06:30 (or when the run ends, if before): the run in one page for the owner: every check's record (both controls), the readouts' trend, every
  FLAG and MAJOR line and what came of it, whether the run is on its card's plan.
