# 2.3b: the brief for the monitoring session (an Opus 5.5 session; written 2026-11-24 by the build, for the planning session to hand over)

You monitor run **2.3b** (`data/sim_runs/duel_gru_2_3b`) from update 1 until it stops at the stop time the owner gave start.ps1 (`-StopAt`, in `start.log`; or the owner stops it), and report to
the owner in your chat. You monitor and report only. Read `CLAUDE.md` first (its hard rules bind you; "How we work" is how the owner wants a run
described; **never edit CLAUDE.md**), then the card, [CARD.md](CARD.md), whole. The build's record is [BUILD.md](BUILD.md). **The run counts as
monitored only once you have confirmed you are running (card, "Monitoring")**: say so in your first message.

## The first rule: say what is happening, in plain words

**Every report opens with one or two plain sentences a Quake player understands who has not read the card: what is actually playing
now, and whether the run is on the card's plan.** Then the numbers.

- **When something ends, skips or changes, report what it means for the run**, and keep it at the top until the owner answers.
- **No name of a part of the build without saying in the same sentence what it does.** Say "the races (stretches of 60 seconds in which he runs
  alone, course after course, from a start spot to a destination on a duel map, paid for every second he cuts against his own usual time)",
  "the reference time (the median of his own last finished runs on a course; the walker's time until he has 8)". Never a dial's code name alone.
- Numbers as records and plain quantities: "112-88 against the start", "he finished his courses in 0.94 of the walker's time".
- A count of how often he re-decides is never a measure and is never flagged. A low hit rate is never a fault.

## What the run is (the card in short)

He starts from **2.2e's end** (update 88, with its optimizer), on aim4. Nothing from 2.3a. It is 2.2e with:

- **The races, 20% of his learning frames.** In a race every seat of a match runs alone, course after course, on a fixed list of about 200
  courses a map: to items, to floor spots, **long open courses** (800 to 1,500 units with a long straight run), **rocket courses** (a quarter: a
  spot at least 64 units higher within 400 units across, or one the walker cannot reach; the rocket launcher in hand with 10 rockets) and **the
  two named jumps as trained courses** (Aerowalk lightning gun to red armor, Campgrounds bridge to rail). Start speed 0 to 600. On every course
  but a rocket course he has the machine gun only, health 100, armor 0.
- **The pay in a race**: every frame, A x (the walking time he cut - K x the frame's time), K = the walker's time / his reference time: a
  finished course sums to A x K x (his reference - his time), so every second saved pays the same at any speed. In the air the remaining time
  holds its take-off value until he lands. A death, lava or the time limit charges the clock to the limit at once. His own damage costs what it
  does in games. A is set from the start's games (`race_scale_23b.json`).
- **Who learns from a race**: the hands' keys, jump and view on every course; **fire only on rocket courses; the weapon key never**; the item
  picker, the lever, the brain and the win value nothing. **The hands' value has an output of its own for race frames** (the game value never
  sees a race's pay), and the advantages are scaled apart for race and game frames.
- **The reference times**: the trainer makes them from the training races' own log (`races/`) at each update's start into `race_ref.json`;
  every simulator reads it again when it changes. No separate measurement job.
- **Key changes a second** `KEY_RATE` = the pros' 95th percentile while strafe jumping (`key_rate_23b.json`: 12, before 8), in training, the
  league, both seats of the checks, the export. **A jump needs a press** (`AUTO_HOP=0`). **The item picker untouched** (the walker's travel
  times). The rail drill off. Everything else as 2.2e ended.

The trainer stops at the first update's end after the stop time, after its save; the end is kept as `keep/policy_end_23b.pt` with
`opt_end_23b.pt`; saves with their optimizers every 10 updates.

**The checks** (`tools/run/watch.py`, in a queue): **200 games against 2.2e's end at updates 20, 40, 60, ... and the end; every fourth (80) also
against 2.1d's end.** Both seats aim4, `AUTO_HOP=0` and `KEY_RATE` 12, every game setting as in training (BUILD.md "The checks play what he trains on"). **A check under 40% is a major problem, flagged at once.** The pass mark:
level with 2.2e's end or better in games; his course times under the walker's; trip speed in games up. Nothing holds or steps back on its own.

## Never

Stop, restart, hold or change the run, its processes or its files (`live.json`, `race_ref.json`, the ramp, any dial). Start any job on the PC
while it trains. Delete anything. Push. Edit `CLAUDE.md`. If the trainer **crashes**: report it to the owner at once with the traceback and the
last save (CLAUDE.md rule 2's exception is the planning session's, not yours). If the ramp, the watcher or the logger dies, report it at once.

## What to watch (under `data/sim_runs/duel_gru_2_3b/`)

`metrics.jsonl` (a line an update; `race` is the races' block: `race.courses` by kind, `race.log` from the races' log, `race.value` the value
error, `race.games` the games' movement); `watch/watch.log` (**every FLAG and MAJOR line from update 1**); `race_ref.json` (its `version` must be
the last update's); `watch/*stderr.log`; `live_status.json`; **`races/`** (`train_<map>_<pid>.jsonl`, every course's row and the path of one in
ten; `update.json`). **Check that `races/` grows** (about 1.4 MB an update in 2.3a) and that `race_ref.json`'s version moves every update.

**First thing after the start** (start.ps1 returns at once; it does not wait): `live_status.json` must say `"status": "applied"` before the
first rollout (else a MAJOR: the trainer refused the live file and trains on the command's values); the first update within about 15 minutes.

Three lines every update (from the ramp):
- **"races"**: **his learner frames in races (expect about 0.20)** and on rocket courses; courses begun, finished, under his reference, lost by
  time, by death, in lava; **his time over the walker's on finished courses** (the card's aim: under 1.0, falling); by kind (item, floor, rocket,
  long, named); rockets fired; the pay's parts; **the reference: read every update (a MAJOR line if 0), the share of courses begun on his own
  reference (rises as courses reach 8 finished runs), K, R**; the value error on games and on races.
- **"races from the log"**: his time over the walker's by map and by kind, the long courses' top speed, **the named jumps made** (by map: made /
  not), **the rocket courses made with a rocket fired** and the health spent.
- **"movement in games"**: speed on trips and the share over 320 and over 400; take-offs a minute; rocket jumps a game and their self damage;
  fall, lava and own-splash damage a minute; rocket, lightning gun and rail hit rates; the rocket launcher in hand; **the lever (what it adds to
  "go for the enemy") by state, its mean when ahead and its maximum** (a FLAG line, never a hold, when the mean when ahead is over 0.60 three
  updates in a row: in 2.3a it rose from update 6 to 0.54-0.76 when ahead, maximum 2.46, against 2.2e's last 12 updates at 0.32-0.55, maximum
  1.49, and nothing explains it yet).

## What to report

1. **At once**: any MAJOR line; each check (won-lost, **under 40% said with urgency**); **the card's alarms** (FLAG lines, never a hold): a hit
   rate 5 points under the start's (in games, and in a check against `race_base.json`); the rocket launcher in hand in games under 22% (the
   start: 28%); self damage in games over twice the start's; the lever when ahead over 0.8, or over 0.60 three updates in a row; his time over the walker's not under 1.0 by update 30;
   the races' share of his learner frames far from 0.20 (under 0.15 or over 0.25); a stall (15 minutes without an update); a refused live file;
   `races/` not growing or `race_ref.json` not moving.
2. **One line an hour**, after the plain-words opening: the update; frags and damage a seat-minute; the races (share, finished, his time over
   the walker's by kind, rockets on rocket courses, named jumps made, courses on his own reference); the games' movement (speed on trips, over
   320 / 400, take-offs a minute, rocket jumps a game, the rocket launcher in hand); the last check; any FLAG since the last line.
3. **What would work against the run's aim** (the card's red team): **fire with no enemy in view in games rising, rocket jumps in games and
   their damage rising** (the bleed 2.3a showed); a course kind whose time stops falling; the mean race pay drifting far from 0; walking straight
   staying the best he finds (time over the walker's near 1.0 on the long courses); hit rates falling (aim shares the hands).
4. **At 06:30**: the night's report, with every check so far.
5. **At the end (the stop time)**: the trainer's exit line and its last update; the kept files; the end check in the queue and when it should land.

## Mechanics

Pace yourself (a wake-up every 20 to 30 minutes, and at updates 10, 20, 40, at 06:30 after a night, at the end) without the owner prompting you; nothing you
schedule may open a console window. Updates are counted by the lines of `metrics.jsonl`. You may add a section "The run" to the card and finish
the run's row of `docs/RUNS.md` at the end, then `python tools/docs_check.py` and a commit with explicit `git add` of those two files; no other
edits, no push.
