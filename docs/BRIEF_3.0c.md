# The brief: run 3.0c with the aim that won (aim_a or aim_b)

Written 2026-12-06 by the planning session of the first repository, on the owner's word: "Send it the instructions for running
the 3.0c train session as well with whatever aim_a/b config wins. I want this out of the existing repo." For a session started in
this folder, so that this repository's `CLAUDE.md` is its rules.

Read first: `docs/research/AIM.md` (the whole of it: the measurements, the two configs, the tests), `STATE.md`, `WORKLOG.csv`, and
in the first repository (`C:\Users\dacla\Documents\gh\BobbyBones`) `docs/runs/3.0/3.0b/CARD.md`, `BUILD.md`, `REPORT.md`,
`PLAYED.md`, and `docs/runs/2.4/2.4i/CARD.md`.

## What 3.0c is

3.0a and 3.0b run again with an aim that feels human: the old stack, from 2.2e's end, as the candidate teacher for the meld
(3.1). 3.0a (aim6) shook; 3.0b (aim7) halved his hitscan and he stopped using the lightning gun. Neither is a teacher the owner
wants.

**The owner's requirement (12-06):** the aim style "feels comparable to human aim so that the game play feels natural. That's
all." It may be "a little better than humans". Hitscan between the lightning-dominant play of before and the last two runs. He
does not need to aim like the owner.

## Which aim

| | |
|---|---|
| **aim_a** | 2.4i's aim as it ended. `docs/research/AIM.md`, section 5, with every setting's name and value |
| **aim_b** | Planned movements: he chooses an aim point and an arrival speed every 50 ms. Same section |
| **Standing choice** | **aim_a** (the owner, 12-06: "Let's do this", on the recommendation after the rig comparison) |
| **What can change it** | The learning test (`AIM.md`, section 10), still running when this was written |

The rule for the learning test's result:

1. **Its own check fails** (the learner under aim6 does not come out shaky, or under aim_a does not come out smooth): it cannot
   judge. aim_a stands.
2. **Its check passes and aim_a's learner is as smooth and as strong as aim_b's, or better:** aim_a stands.
3. **Its check passes and aim_b's learner is clearly smoother or stronger than aim_a's** (beyond the spread over its seeds): this
   goes to the owner with the numbers before anything is built. aim_b cannot be a 3.0c of the old stack as it is: it needs two
   new outputs per axis and aim learned from scratch, and it then fits the meld's new hands better than another 3.0 run. He
   decides.

Either way the result is written into `AIM.md` section 10 and a `WORKLOG.csv` row.

## 3.0c with aim_a: the changes from 3.0b

3.0b's command as it ran is the base (first repository, `docs/runs/3.0/3.0b/train.cmd` with the "Played" column of its
`PLAYED.md`). Changes:

1. **The hand and eyes are aim_a's**, every value in `AIM.md` section 5's table, in place of aim7's: `HAND6` 0 and `HAND7_AVG` 0
   (the old chain), `AIM2_SMOOTH_K` 1, `HB_FC` 4, `HB_BETA` 0.5, `HB_CODIR` 1, `MOTOR_NOISE` 0.05, `MOTOR_BASE` 0.015,
   `PERCEPT_SIGMA` 0.38, `AIM3_SIZE_B` 1.0, `--react-ms 75`, `--acquire-ms 125`, `VEL_DELAY_MS` 125, `PROJ_NOTICE_MS` 75, the
   flinch (0.008 / 0.5 / 0.25), `MID_BIAS_LEVEL` 1, `AIM5_LEAD` 0. **Before the card: check each against 2.4i's own live file
   (`data/sim_runs/duel_gru_2_4i/live.json`) and report every difference from that table; the live file wins.** 2.4i's `train.cmd`
   carries its start values and is not the reference.
2. **Kept from 3.0b** (the owner's separate decisions and the audit's fixes): zoom off, the weapon keys on their own hold, the
   round mix as commanded, the cover and splash inputs on the brain's belief, the movement network's reload inputs off, the checks
   built from the command, 64 key actions a second with every finger's 100 ms hold.
3. **Nothing else.** Same pay, same league, same control (2.2e's end, and 2.1d's end every fourth check).

Forks that are the owner's, to bring with the card (recommendation first):

| Fork | Recommendation | Why |
|---|---|---|
| The start | 2.2e's end | 3.0b's weapon habits (lightning shots 180 down to 38 a minute) came from aim7 |
| 3.0's event delay (`EVT_DELAY`: nothing about the enemy reaches him faster than his reaction time) | Keep, on aim_a's 75 ms | It is a fairness fix, not part of the hand |
| The bonus for a wide turn and pitch distribution (0.00125 each) | Check what 2.4i ran with and keep that | His wide per-frame turn choice is the open problem (`AIM.md` section 4); changing it is a second change beside the aim |
| The length | Ask him (120 updates or 14 hours was 3.0b's) | Rule on run length |

## Where it runs

3.0c is a run of the old stack: its simulator, trainer and tools are the first repository's, and this repository has no code yet.
The run's command, live file, data and helpers are therefore the first repository's (`docs/runs/3.0/3.0c/`,
`data/sim_runs/duel_gru_3_0c`), built and started by a worker from there, while its decisions, its record (`WORKLOG.csv`,
`STATE.md`) and its research live here. **This is a fork for the owner** ("I want this out of the existing repo"): say it to him
before building, and ask whether that split is what he means or whether the old stack is first carried over.

## How it is done (this repository's rules; nothing skipped)

1. **The card** for his go: the changes above, each hand-set or assumed part and what would show it wrong, the weaknesses unasked,
   the research check, the stages, the length. aim_a's values open on the clock from 2.2e's own (aim4) over the first updates,
   each on its live dial, as 3.0a and 3.0b opened theirs.
2. **The build** by an Opus worker. The three tests and no more: the "off = identical" replay in the tree the run starts from, the
   start script's dry run, two updates at full size. A network that is played or measured goes through the one entry that maps
   its inputs by name (the fault of 12-05).
3. **The start** on his go, from the start script; the row in the run log at once; a separate monitoring session.
4. **Checks** of 200 games every 20 updates against 2.2e's end. At every check, for both seats, beside the record:

   | Readout | Why | For scale (not a target) |
   |---|---|---|
   | Lightning and machine gun hit rate, by seat | Hitscan strength | 2.4i 37-41%; 3.0a 31%; 3.0b 17% |
   | Lightning shots a minute, by seat | Whether he still uses it | 3.0b fell from 180 to 38 |
   | Change of view speed per frame, typical and large, lightning firing with the enemy in view | The feel | People 0.4-0.5 / 1.4-1.9; 2.4i 0.61 / 2.2; 3.0a 3.4 / 19.5 |
   | Share of his view speed explained by the enemy's motion | Tracking against sawing | People 0.26-0.56; 2.4i 0.55; 3.0a and 3.0b 0.07 |
   | Share of frames whose most likely turn step is the fastest; the spread of his turn distribution | The habit under the hand | 3.0b 34%; 5.6° a frame |

   The per-seat hit rate is the seat's own field, never the per-map field that mixes both seats (the fault of 12-06).
5. **What would show it wrong:** after 40 updates his view still changes speed by more than 1.5 typical, or the lightning hit
   rate is under 25%, or lightning shots a minute are falling as in 3.0b. Reported at once; he decides.
6. **The end:** helpers stopped (and their child workers: stopping a job does not stop its workers), the docs written, unasked;
   the comparison with the start in each game; the image rebuilt and a play test. The owner plays it and decides whether its end
   is the meld's teacher.

## Not decided here

The length; the forks in the table above; where the run's files live. The owner's go is on the card, not on this brief.
