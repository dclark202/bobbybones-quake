# 2.3a postmortem, and what a reviewer is asked to judge

Written 2026-11-24 by the planning session for an outside review. It stands alone: a reader needs no earlier conversation. The owner's
verdict on the run: "this run is shit". Every number below is read from the run's own files (listed at the end). What is measured and
what is a guess is kept apart: section 4 is measured, section 5 is hypothesis.

## 1. What the project is, in five lines

BobbyBones is a Quake Live duel bot trained by self-play (PPO) in a fast simulator. One network with several parts: the **hands**
(view, keys, fire, weapon: every 1/40 s), the **item picker** (which item to go for), an **aggression lever** (adds to the score of
heading for the enemy), a **brain** (forecasts of the enemy), and a **win-chance judge** that turns the game state into pay. The owner's
one goal is winning games. Ground rules that bind any proposal are in `CLAUDE.md` (hard rules 10 to 13 especially: nothing from the
pros as a target, nothing dealt or forced in games, no hand-built rule brought back, his own network always drives).

## 2. What 2.3a was meant to do

The owner (11-23) wants him to learn movement: strafe jumping for speed, the standard jumps (first Aerowalk's jump from the lightning
gun to the red armor, and Campgrounds' bridge to rail), rocket jumps, and climbing a wall with the plasma gun. Every earlier attempt
(five, listed in `docs/HISTORY.md` and the card's "Why races") started him at a named jump and paid only for landing; he never landed
one by chance, so nothing was learnt.

2.3a's design (`CARD.md`), started from run 2.2e's end:

1. **Races**: 20% of his learning frames. A seat runs alone from a start spot to a destination on a fixed list of 200 legs a map (100
   to items, 50 to floor spots, 50 to spots at least 64 units higher within 400 units), random start speed, view, health and armor;
   rockets and plasma on half the legs and all high legs.
2. **Race pay**: +1 for finishing faster than a time drawn from his own earlier saves' times on that leg ("ghosts"), -1 otherwise
   (slower, dead, or over the time limit of twice the scripted walker's time). First ghosts: the walker's time and the start's own.
   Ghosts were to be measured again every 10 updates.
3. **Progress pay**: each frame, 0.999 x potential(after) - potential(before), potential = share of the leg's walking time already
   covered. A whole leg sums to about 1.
4. **Own damage** costs what damage taken costs in games.
5. **Only the hands learn** from race frames. The hands get **no signal that a frame is a race**: the destination is shown through the
   same inputs as an item he heads for in a game.
6. **His own race times shorten the item picker's travel-time inputs** in games (dial at 1 from the start).
7. **A jump needs a press** (`AUTO_HOP=0`: holding jump over a landing no longer jumps again), in training and checks.
8. The rail drill of 2.2e off. Everything else as 2.2e ended.

## 3. What happened

Started 11-23 21:59, trainer ended by the clock at 11-24 08:00 at update 92 (exit 0). End kept as
`data/sim_runs/duel_gru_2_3a/keep/policy_end_23a.pt` with its optimizer; every tenth update in `keep/`.

**Games: he became worse than his start and stayed there.** 200-game checks against 2.2e's end (both seats the same aim and
`AUTO_HOP=0`; a 200-game check moves about 7 points by chance):

| Update | Record | |
|---|---|---|
| 10 | 106-94 | |
| 20 | 94-106 | |
| 30 | 74-126 | major problem (under 40%) |
| 40 | 86-114 | 92-108 against the older control (2.1d's end) |
| 50 | 82-118 | |
| 60 | 82-118 | |
| 70 | 90-110 | |
| 80 | 78-122 | major problem; red armor share 32% against the opponent's 41% |
| 90, end | not played | the checks fell behind and were stopped by the owner |

Updates 30 to 80 together: 492-708 (41%). The drop came between updates 10 and 30 and did not deepen after.

**Movement: nothing was learnt.**

| | Update 2 | 10 | 30 | 50 | 70 | 92 |
|---|---|---|---|---|---|---|
| Legs finished (of those not cut by the stretch's end) | 92% | 82% | 90% | 87% | 90% | 91% |
| Finished legs won against the ghost | 52% | 52% | 54% | 57% | 55% | 58% |
| His time over the walker's, finished legs | 1.10 | 1.09 | 1.08 | 1.07 | 1.07 | 1.06 |
| High legs finished by rocket / by plasma / neither | 1 / 2 / 586 | 0 / 2 / 389 | 4 / 0 / 736 | 2 / 6 / 646 | 1 / 7 / 680 | 0 / 0 / 633 |
| Rockets fired in all races of the update | 12 | 10 | 23 | 15 | 12 | 8 |

He stayed slower than the scripted walker on average for the whole run. In games: speed on trips 317 to 321 units a second
throughout (2.2e's end: 317), share of trip time over 320 flat at 44 to 48%, take-offs 17 a minute, rocket jumps 0.4 to 0.5 a game
(they fell slightly). The one finished measurement on the fixed legs (update 10): Aerowalk lightning gun to red armor made 0 of 2,
bridge to rail 0 of 2.

## 4. What is measured about why

**4.1 The ghosts never became his own times.** The measurement of his times on the whole leg list was to run every 10 updates. It
ran at the lowest priority beside the checks; update 10's took from about 00:15 to 06:23, and it was the only one that finished. So
for 77 of 92 updates the times he raced were the walker's and the start network's. The mechanism the card rests on ("the bar is his
own earlier saves, so it rises with him") did not run. The counter `ghost_reads` in the race record is 0 on every update; what it
counts was not checked (see section 6).

**4.2 Almost all race pay was paid for finishing, not for speed.** At update 92, summed over all race frames: progress pay +2,769,
race pay +106 (1,679 wins less 1,573 losses), own damage -27. The progress pay is a potential, so a finished leg collects about the
same total (about 0.95) whether it took 4 seconds or 8. Only the +1 / -1 race pay depends on speed, and it nets to about zero because
he wins about half. Of what the hands were paid on race frames, about 96% did not depend on how fast he went. This is how the card
specified it ("it changes how soon he finds a line, not which line is best"); it is a design fault, not a build fault.

**4.3 Race frames paid about ten times what game frames pay.** Positive pay on race frames: about 10 a racing seat-minute. In games
a frag pays 1 and he gets about 1.1 a seat-minute. Both streams train the same hands and the same value estimate of the hands.

**4.4 The checks were sized wrong.** A 200-game check took about an hour; ten updates took about 65 minutes; the races' measurement
ran on the same cores. Checks queued (the check of update 80 finished at 08:42), three were never played.

**4.5 Nobody watched the run.** The separate monitoring session could not be started (the app refused it over Remote Control) and
the planning session did not watch in its place. The 74-126 at update 30 (02:23) reached the owner six hours late.

**4.6 The trainer's consistency check failed twice, slightly.** The check that the learner's log-probability of the played target
equals the one that was played: 0.0121 at update 16 and 0.0112 at update 45 against a bar of 0.01; under 0.003 on the other updates
looked at. Not investigated.

**4.7 The real game was never compared with the simulator** for a pressed jump, the Aerowalk circle jump, bridge to rail or the plasma
climb (the lab recordings were lost on 10-28). The owner approved starting without it. In the simulator alone the plasma climb exists
(238 units up Blood Run's wall at 60 degrees look-down, for 198 health and armor).

**4.8 What did not change in self-play.** Per game-minute (the run's per-minute numbers are diluted by the 18 to 20% of racing time
and must be divided by about 0.82): frags, mega and red armor pickups, hit rates (lightning gun 0.42, rockets 0.47 to 0.50) are level
with 2.2e's end. Two things moved: the rocket launcher's share of his frags 18% to 13 to 15% and of his time in hand 28% to 24%; and
the aggression lever grew (mean 0.12 at update 1, 0.83 at update 92; when ahead 0.23 to 1.37; 2.2e ended at 0.41 when ahead).
Against copies of himself he looks unchanged; against the fixed control he loses.

## 5. Hypotheses for the fall in games (none verified)

In the order the planning session holds them:

1. **The hands' value estimate cannot tell a race from a game** (4.3 with design point 5). A state "heading for an item, no enemy in
   view" is worth about +1 within seconds in a race and about nothing in a game, with the same inputs. The value estimate must
   average them, which puts an error into the advantage of every game frame on the way to an item. Fits: the fall came fast and then
   held. Test: the hands' value error on game frames (explained variance) against 2.2e's, split by "enemy in view" or not.
2. **The item picker's inputs were changed from the first update**, not left identical at the start as the card says. The build put
   the start's own race times into the first ghost table, so the travel-time inputs shrank at once wherever the start beat the walker
   on a leg. The item picker had never seen those values. Test: 200 games of 2.2e's end against itself with the dial at 1 and at 0.
3. **Race frames taught the hands a habit that is wrong in games**: in races firing rockets costs health and nothing is gained by
   holding the rocket launcher (4.8: its share fell). Test: the weapon and fire outputs on matched game states, start against end.
4. **Twenty percent fewer game frames while the lever kept moving**: the lever tripled when ahead in the last 15 updates. This cannot
   explain update 30.
5. **`AUTO_HOP=0`** is the same for both seats of a check and cost nothing measurable at update 0; held as unlikely.

## 6. Not known

- Whether the simulator's processes re-read the ghost table after 06:23 (`ghost_reads` 0 throughout).
- Which of 5.1 to 5.4 is the cause. No ablation was run.
- Whether the pressed jump, the circle jump, the bridge jump and the plasma climb in the simulator match the real game.
- Whether the two consistency failures (4.6) are a wiring fault introduced by the race frames (they involve the item picker's target,
  which is masked on race frames).
- Whether any update's save plays better than the end. Update 10 is the only one that checked level or better.

## 7. What every movement attempt so far has shared (the planning session's reading)

The five earlier attempts paid only for landing a named jump. 2.3a removed that, and still shares one thing with them: **nothing in
the pay made going faster worth more than arriving.** Earlier it was "land or nothing"; here it was "arrive and collect about 1, and
a coin flip on top". He already arrives by walking, so there was no gradient toward speed, and none toward a rocket jump that costs
health for the same arrival pay.

## 8. Questions for the reviewer

Please judge, and say what you would change:

1. **Is racing the right structure at all**, or should speed be paid inside games (for example through the win-chance pay alone,
   with shorter travel making items come sooner)? What does a player-like way of learning strafe jumping look like under rules 10
   to 12?
2. **The pay for speed.** Options the planning session sees: pay per second saved against the ghost instead of win or lose; drop the
   progress pay's "arrival" total by paying only the time derivative against a moving ghost; pay the finish by rank among several
   ghosts. Which gives a gradient toward acceleration without a farm?
3. **Should the hands know they are racing?** The design denied them a race signal so the skill would carry into games. Hypothesis
   5.1 says that this is what broke games. Alternatives: a race signal to the value estimate only and not to the policy; a separate
   value output for race frames; pay scales matched so the two cannot differ by ten times.
4. **How should race learning reach games** if only the hands learn it and the item picker's travel times are fed by his own times?
   Is change 6 sound, and how should it be made identical at the start?
5. **The ghosts.** How to measure his own times cheaply enough to refresh often (from the training races themselves, which already
   log every leg's time in `races/`, instead of a separate measurement)?
6. **Rocket jumps and the plasma climb**: 8 to 23 rockets fired across about 3,500 legs an update. Is exploration the block (he never
   fires down while jumping), and what brings it out without dealing or scripting it?
7. **What to start the next run from**: 2.2e's end again (the planning session's default: nothing in 2.3a's end is better), or a
   2.3a save?
8. **Process**: checks that cannot keep up; a run that went unwatched. What gate would you put before a start?

## 9. The planning session's own proposal, for the reviewer to attack

- Start again from 2.2e's end.
- Before any run: find the cause of the fall with the three tests of section 5 (each is under an hour of play), and compare the
  simulator's jumps with the real game.
- Race pay becomes seconds saved against the ghost, scaled so a typical leg's spread is about the size of a frag; the progress pay
  is cut to a small share or removed once legs are finished at all.
- The hands' value estimate gets its own output for race frames; the policy still gets no race signal.
- Ghost times come from the training races' own log, refreshed every update.
- The item picker's travel times stay the walker's until his race times are measured to be faster, and the dial opens from 0.
- Checks at 100 games every 10 updates on cores of their own, and a monitoring session confirmed running before the start counts as
  done.

## 10. Where the evidence is

| What | Where |
|---|---|
| The card (design, red team) and the build's record (every test and decision) | `docs/runs/2.3/2.3a/CARD.md`, `BUILD.md` |
| Per-update records (the `race`, `pace`, `fight`, `pull`, `pay_terms`, `pickups_per_player_min` keys) | `data/sim_runs/duel_gru_2_3a/metrics.jsonl` |
| Checks, flags, major lines, the race lines | `data/sim_runs/duel_gru_2_3a/watch/watch.log`, `watch/checks_prev.jsonl`, `watch/race.jsonl` |
| Every training leg (result, time, shots, speeds; one path in ten) | `data/sim_runs/duel_gru_2_3a/races/`, read with `tools/run/race_paths.py` |
| The ghost table | `data/sim_runs/duel_gru_2_3a/race_ghosts.json`; the first one `docs/runs/2.3/2.3a/race_ghosts_start.json` |
| The race code | `sim/duel_env.py` (search `RACE`), `sim/train_duel_rnn.py` (search `rdr` code 3, `RCE_ON`) |
| 2.2e, the start and the control | `docs/runs/2.2/2.2e/CARD.md`, `data/sim_runs/duel_gru_2_2e/metrics.jsonl` |
| Earlier movement attempts | `docs/HISTORY.md`, `docs/design/TRICK_JUMPS.md`, `docs/runs/1.8/` |
| Every run | `docs/RUNS.md` (2.3a is row 64) |
