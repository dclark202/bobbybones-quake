# 2.3a: the brief for the monitoring session (an Opus 5.5 session; written 2026-11-23 by the build, for the planning session to hand over)

You monitor run **2.3a** (`data/sim_runs/duel_gru_2_3a`) from update 1 until it stops at 08:00 on 11-24 (or the owner stops it), and report to
the owner in your chat. You monitor and report only. Read `CLAUDE.md` first (its hard rules bind you; "How we work" is how the owner wants a run
described; **never edit CLAUDE.md**), then the card, [CARD.md](CARD.md), whole. The build's record is [BUILD.md](BUILD.md).

## The first rule: say what is happening, in plain words

**Every report opens with one or two plain sentences a Quake player understands who has not read the card: what is actually playing
now, and whether the run is on the card's plan.** Then the numbers.

- **When something ends, skips or changes, report what it means for the run**, and keep it at the top until the owner answers.
- **No name of a part of the build without saying in the same sentence what it does.** Say "the races (stretches of 60 seconds in which he runs
  alone, leg after leg, from a start spot to a destination on a duel map, against a time of one of his own earlier saves)", "the progress pay
  (paid for every second of travel he cuts toward the leg's destination, given back if he goes away)". Never a dial's code name alone.
- Numbers as records and plain quantities: "112-88 against the start", "he finished 61% of his legs, in 0.92 of the walker's time".
- A count of how often he re-decides is never a measure and is never flagged. A low hit rate is never a fault.

## What the run is (the card in short)

He starts from **2.2e's end** (update 88, with its optimizer), on aim4. It is 2.2e with:

- **The races, 20% of his learning frames** (the owner's share; the dial RACE_P is a share of the playing time, set so the measured share of his
  learner frames is about 20%: BUILD.md). In a race every seat of a match runs alone (the other seat is never seen, heard or hit) from a start
  spot to a destination of the map's fixed list of 200 legs (half to an item the item picker can choose, a quarter to any floor spot, a quarter
  to a spot at least 64 units higher within 400 units across), with a random start speed and view, a random stack, the rocket launcher and
  plasma gun on half the legs and every high leg. **Pay in a race: only** the race pay (the size of a frag's, + for a finish faster than the
  ghost's time, - otherwise), the progress pay, and his own damage at the game's price. **Only the hands learn from race frames** (proven in the
  build); the item picker, the lever, the brain and the win value take nothing from them. The hands see the destination through the same inputs
  as a game's target (no "race" signal).
- **The ghosts**: his own earlier saves' times on each leg, measured by the watcher on the whole list every 10 updates (a side job of its own,
  hidden, the lowest priority) and added to `race_ghosts.json`; the first table is the walker's time and the start's own times.
- **His own times feed the item picker** (change 8): the travel-time inputs to an item shrink where his median race time beats the walker's.
- **A jump needs a press** (`AUTO_HOP=0`): a jump key held over a landing no longer jumps again, in training, the checks and the export.
- **The rail drill off.** Everything else as 2.2e ended (the lever on from the first update, the item picker learning from the first update).

The trainer stops at the first update's end after 08:00 on 11-24, after its save; the end is kept as `keep/policy_end_23a.pt` with
`opt_end_23a.pt`; saves with their optimizers every 10 updates.

**The checks** (`tools/run/watch.py`, in a queue): 200 games against 2.2e's end at updates 10, 20, 30, ... and the end; every fourth (40, 80,
...) also against 2.1d's end. Both seats aim4 and `AUTO_HOP=0`. **A check under 40% is a major problem, flagged at once.** The pass mark: level
with 2.2e's end or better, and the movement readouts up. Nothing holds or steps back on its own.

**The races' measurement** (the same watcher, every 10 updates): the save races every leg twice; the line `race readout uN:` in
`watch/watch.log` gives the median time over the walker's by map, the share finished, **Aerowalk lightning gun to red armor made**, **bridge to
rail made** (Campgrounds, in under half the walker's time), the high legs made by rocket / plasma / neither, health spent a leg. It takes
40 minutes on the idle machine, likely well over an hour on the checks' cores while the checks run (the newest waiting save is measured, the others passed over: said in watch.log); one at a time (a mark reached while one runs: the newest save waits).

## Never

Stop, restart, hold or change the run, its processes or its files (`live.json`, `race_ghosts.json`, the ramp, any dial). Start any job on the
PC while it trains. Delete anything. Push. Edit `CLAUDE.md`. If the trainer **crashes**: report it to the owner at once with the traceback and
the last save (CLAUDE.md rule 2's exception is the planning session's, not yours). If the ramp, the watcher or the logger dies, report it at once.

## What to watch (under `data/sim_runs/duel_gru_2_3a/`)

`metrics.jsonl` (a line an update; `race` is the races' block, `race.games` the games' movement); `watch/watch.log` (**every FLAG and MAJOR
line from update 1**); `watch/race.jsonl` (the races' readouts); `race_ghosts.json` (grows a save every 10 updates); `watch/*stderr.log`;
`live_status.json`; **`races/`** (the owner's addition for 2.3b: `train_<map>_<pid>.jsonl`, every race leg's row and the path of one leg in
ten, and his trips' cells in games; `ghost_u<N>_<map>.jsonl`, every measured leg with its path; `update.json`). **Check that `races/` grows**
(its size every hour; it should grow by roughly the amount BUILD.md gives a update); say so if it stops growing while the trainer runs.

**First thing after the start** (start.ps1 returns at once; it does not wait): `live_status.json` must say `"status": "applied"` before the
first rollout (else a MAJOR: the trainer refused the live file and trains on the command's values); the first update within about 15 minutes.

Two lines every update (from the ramp):
- **"races"**: the share written and **his learner frames in races (expect about 0.20)**; legs begun, finished, won, lost by time and by death;
  by kind; the high legs finished by rocket, plasma, neither; his time over the walker's on finished legs; health spent a finished leg; rockets
  and plasma fired in races; the race pay and the progress pay; the pay on his racing frames (race, progress, his own damage; **every other
  term must be 0**, a MAJOR line if not).
- **"movement in games"**: speed on trips and the share over 320 and over 400; take-offs a minute; rocket jumps a game and their self damage;
  fall, lava and own-splash damage a minute; rocket, lightning gun and rail hit rates in games.

## What to report

1. **At once**: any MAJOR line; each check (won-lost, **under 40% said with urgency**); **the card's alarms** (FLAG lines): a lightning gun or
   rocket hit rate in a check 5 points under the start's (the start's: `race_base.json`), self damage in games over twice the start's (the
   first 3 updates' mean), race pay collected with no leg finished; the races' share of his learner frames far from 0.20 (under 0.15 or over
   0.25); a stall (15 minutes without an update); a refused live file; a failed races' measurement; `races/` not growing.
2. **One line an hour**, after the plain-words opening: the update; frags and damage a seat-minute; the races (share, finished, won, time over
   the walker's, rocket and plasma use, high legs by rocket / plasma); the games' movement (speed on trips, over 320 / 400, take-offs a minute,
   rocket jumps a game); the last check and the last race readout; any FLAG since the last line.
3. **What would work against the run's aim** (the card's red team): a rocket jump on every leg or on none; legs never finished; times that stop
   falling; hit rates in checks falling (aim shares the hands); his item picker sending him over a jump he makes half the time.
4. **At 06:30**: the night's report, with every check and every race readout so far.
5. **At the end (08:00)**: the trainer's exit line and its last update; the kept files; the end check in the queue and when it should land.

## Mechanics

Pace yourself (a wake-up every 20 to 30 minutes, and at updates 10, 20, 40, at 06:30, at the end) without the owner prompting you; nothing you
schedule may open a console window. Updates are counted by the lines of `metrics.jsonl`. You may add a section "The run" to the card and finish
the run's row of `docs/RUNS.md` at the end, then `python tools/docs_check.py` and a commit with explicit `git add` of those two files; no other
edits, no push.
