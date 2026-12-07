# The trainer of 3.0c's network, carried (stage 7b, W-045)

Status: **built to the point where it runs here to its first learning step; not yet proven equal to the first repository's on
this repository's game, and not startable** (the network's modules and the checks are W-039's and not on its branch yet). What is
done, what is proven, and what is left are below; the left list is exact so a fresh worker can continue.

## 1. Inventory: what runs when 3.0c trains

Measured, not read: the first repository's trainer at 3.0c's commit (47f2017) run for two updates from 3.0c's end with 3.0c's
command (2 workers, 8 matches a worker, 4 minibatches, CPU), every line it executed recorded in the trainer's process and in its
workers (`teacher/train/proof/driver.py`, `coverage_table.py`; the table: `data/carry/proof/w045/ref/p1c/coverage_table.json`).
"Statements" are the lines that start a statement; "ran" those executed at least once (module-level definitions count as ran).

| Part | Files | Lines | Statements | Ran in two updates |
|---|---|---|---|---|
| The trainer, `sim/train_duel_rnn.py` (one module; its `main()` alone 13,500 lines) | 1 | 14,950 | 11,749 | 6,515 (6,283 in the trainer's process, 494 in the workers) |
| The modules it imports for the network and its lessons (head2 1,933; outlook 702; branch 668; fightnet 513; btoken 495; tracker 467; slowhalf 433; legs_unify 412; attn 392; desc22 375; mapsense 365; readouts24 359; win_value 233; control 228; ahead 215; appraise 213; spawnodds 189; belief 174; slowplan 158; track 152; input_list 147; fightodds 141; spaceread 138; track_z 129; stay 121; passodds 116; h2freeze 108; change_kinds 106; knownodds 106; fight22 91; rule_fade 88; judge_guard 67) | 32 | 10,034 | 7,078 | 2,701 |
| Total, the training path without the game | 33 | 24,984 | 18,827 | 9,216 |
| The game it runs (duel_env_ffa 21,313, movement_env 757, qsim 385, win_judge 214, rocket_jumps 144, pvs 119, jump_links 108, zonemap 47, fastnp 31, duel_env_ffa30c 55): carried by stages 1 to 4 | 10 | 23,173 | | |

Not in the two updates: the watcher and the checks (`tools/run/watch.py`, a separate process on its own cores; W-039 carries the
checks), the ramp (`docs/runs/3.0/3.0c/ramp_30c.py`, replaced by the run file's schedules), the self-play logger.

### The arguments and the environment of 3.0c's `train.cmd`, by mark

Made by `teacher/train/proof/inventory.py` (`data/carry/proof/w045/carry/inventory.json`, one row each).

| | kept (a trainer setting) | game (`settings/game.toml`) | cut | not a setting |
|---|---|---|---|---|
| The trainer's 443 arguments | 225 | 28 | 190 | |
| ... of them named in 3.0c's command (156) | 113 | 20 | 23 | |
| The environment 3.0c's command leaves (303 names) | 1 (GPU_MEM_FRACTION) | 190 | 105 | 7 |

- **kept**: `settings/train30.toml`, 249 names: the 225 arguments the carried trainer still reads, 41 of 3.0c's live dials that its
  live file set (each now a setting named for its dial in lower case, at its value at 3.0c's end), and 6 new names
  (`runs_dir`, `gpu_mem_fraction`, `seed`, `check_every`, `way_trips_min`, `trainer_cpu_mask`) minus the overlaps.
- **game**: every value checked against what 3.0c played (its command's value, or its final live file's where that set it: the rule of
  `PLAYED.md`). **No game value differs from what 3.0c played.** Five rows differ only in form (`BIG_PICK_SEQ` and `ITEM_FLAT` as
  lists/tables against the command's text, three paths written relative in `game.toml`).
  The trainer arguments that were the game's (the worker's set-up: react and acquire ms, kind shares, loadout, drill weapons, the
  curriculum's close share, round length, damage pay, the way pay) are read from `settings/game.toml` now, not from the trainer.
- **cut**: an argument nothing kept reads: its branches folded at 3.0c's value, or its part cut at zero (rule 7). An environment
  name not in `game.toml` was cut with its part by the game's carry (stages 3, 1b, part 1).
- **not a setting**: ROOT, PYTHONFAULTHANDLER, OPENBLAS_NUM_THREADS, LEARN (it carried `--overlap 1 --learn-nosync 1`, both kept),
  and the four start minutes (WV_START, CTL_START, H2_START, RF_START: they became the arguments `--win-value-start` etc., kept).

## 2. How it was carried

1. **Folded** (`teacher/train/proof/fold30.py`): every `if`, `x if T else y` and `assert` whose test 3.0c's own values decide is
   kept one way, the other deleted: the trainer's arguments as its process held them after its live file's first read, its
   environment, its simulator module's plain values, and every name `main()` binds once to a known value (found again after each
   pass). 14,950 -> 11,388 lines, 1,252 folds (`data/carry/proof/w045/carry/fold1.json` lists each, with the names its test read).
   **Proven equal**: the folded trainer, run in a copy of the first repository in the original's place, equals the original to the
   bit on all 167 quantities compared over two updates from 3.0c's end (section 3).
2. **The live file cut** (`livecut.py`): the block that read `<run>/live.json` before each rollout is gone; each one-number cell it
   set (41) is read as the setting of its dial; the 9 arguments it set are settings at their end values. The ramp, the live file, its
   accept checks and `live_settings.env` are gone with it. A value that changes during a run is a schedule in the run's own file
   (`settings30.run_file`, `apply_schedules`: a straight line on the update clock, a function of the update alone, so it never holds
   or steps back). 26 cells are also written by the resume from the save (the network's own blend dials: turn_mid_g, dead_tok_fade,
   legs_yaw, lev_g, held_g, pull_g, ...): they are not settings; they come from the save, as they did.
3. **Folded again** with the live values known (61 more folds).
4. **Edited by hand** (each a commit): the worker builds this repository's game by `new_game()` from `settings/game.toml` and gives
   list 30c's 907 inputs taken by name (`teacher/train/game30.py`, `teacher/inputs_30c.flatten`); its replies are the first
   repository's at 3.0c's values (no shared-memory transport, no instruction, no frozen-moment rounds, no live messages); the
   arguments are `settings/train30.toml` (`settings30.load`: no defaults, a missing or unknown name an error, and a value that would
   take a branch the fold deleted refused: `folded.json`, see "left"); the run's name, length and stop time are its own file's; no
   environment read anywhere; the save carries the per-player block of `game.toml` whole and the input statement by name; the habits
   (HABIT_P 0, and the pros' tables they read) and the rail drill's reads (RDRILL_P 0) cut; the checks are called every
   `check_every` updates through W-039's entry point, and fail loudly while it is missing.

`teacher/train/trainer30.py` is now 9,129 lines (from 14,950).

## 3. Proofs

| | What | Result |
|---|---|---|
| P1a | The first repository's trainer against itself, same seed (`--seed 7`), rollouts overlapping the learning as 3.0c ran | First rollout equal on every tensor; the learning steps differ (n frames, losses, gradients): the next rollout's thread draws from torch's shared random stream while the learning step draws its pieces from it, and the order of the two threads' draws is timing. The run itself is not repeatable |
| P1b | The same, the next rollout's thread waited for where it starts (`patch.py`; it still plays with the pre-update weights) | Two runs: equal (the folded trainer's run below equals both) |
| P1c | The folded trainer (14,950 -> 11,388 lines) against the original, serialized, seeded, CPU, two updates from 3.0c's end | **Equal to the bit on 167 quantities**: every tensor of both rollouts (inputs, actions, log-probabilities, values, pay, done flags, ... 52 each), every scalar of every learning step (the loss and each term, the gradient's size whole and by parameter), every parameter and buffer of every network (pol, the league's, the fight network's, the win value's, the plan's) and the optimiser's state after each update |
| P1d | The carried trainer on this repository's game against P1b | **Not equal yet.** At the first frame, list 30c's "b24h sight" inputs (columns 840 to 885) are 0 in the first repository and not here: its workers made the first frame's inputs under the command's values (SIGHT24_G 0) before the live file set the end values (1.0); here the game is built at the end values. The reference must be run with PLAYED.md's values set from the start (as the replay proof's recordings were), then compared again. The carried trainer then stopped at the first update's record (`KeyError: 'arena'`: the record reads counters the game's carry cut) |
| P2 | `tools/train30_start.ps1 -Run _template30 -DryRun` | Runs every check and refuses, correctly: the network's 33 modules missing, the checks missing, the start folder missing. Log: `data/carry/proof/w045/p2_dryrun.log` |
| P3 | Two updates at full size here | Not run (P1d first) |

## 4. Left, in order

1. **P1d to equality.** Run the reference (`teacher/train/proof/run_ref.py`) with the environment at PLAYED.md's values from the
   start (the command's `set` values laid over by the final live file's simulator names, and `--turn-mid-g 1 --dead-tok-fade 1`), and
   compare with `run_here.py`'s run (`compare.py`). Then cut, from the update's record, every counter the game no longer gives (the
   first: `agg["arena"]`; list them from the game's `env.stats` keys against the record's `agg[...]` reads), and run again until
   every quantity is equal (the hint-kill count's `G == 2 and` test and the rail drill's zeros are already the same by construction).
2. **The network's modules from W-039.** `trainer30.py` imports 33 modules of the first repository by name (the list in the dry run's
   log); the proof runs put the first repository's `sim/` last on the path. When `carry-teacher` has them in `teacher/`, the imports
   change to them (and the `Policy` class and its helpers that still sit inside `main()`, copied from the first repository, are
   replaced by W-039's, with P1 run again).
3. **The checks' entry point from W-039**: `checks/trainer_entry.py` with `start(run_dir=, save=, update=)` (the name is the trainer's
   proposal; W-039 decides it).
4. **`folded.json`**: write, from the fold logs, each kept setting's folded tests (the test, its outcome, the other names' values), so
   `settings30.check_folded` refuses a value that would take a deleted branch. Until then the loader checks names only.
5. **Parts at zero still in the code** (rule 7): settings at 0 whose code is not behind an `if` on them and so was not folded (for
   example `h2_copy`, `h2_wpg`, `item_floor_w`, `intent_teach_w`, `rj_teach_w`, `brain_human_w`, `ord_kl`, `pass_w`, `sfade`,
   `logit_l2`, `cgaz_seed_w`, `keep_teach`): each is a cut by hand, with P1 after.
6. P3 at full size (30 workers, 168 matches, 360 minibatches) with seconds per update beside 3.0c's (`metrics.jsonl` "time").
7. 3.0c's end copied under `data/runs/` as a start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/): a copy out of the first
   repository, on the owner's word.

## 5. Found in the old trainer that does not do what its name says (not changed)

- `--seed` is "checks only" in its help, yet it is the only thing that makes two runs of the trainer start the same; and with
  `--overlap 1` even a seeded run is not repeatable (P1a), because the overlapped rollout and the learning step share torch's random
  stream.
- The live file's values do not reach the first frame: the workers send their first inputs before the trainer applies `live.json`,
  so a run's first frame is played under its command's start values whatever the live file says (P1d).
- `habit_push` is called on every league frame of every rollout and adds zeros when HABIT_P is 0; its tables are the pros' own
  choices (a weapon by distance), a use of people's recordings rule 13 forbids, at zero in 3.0c.
