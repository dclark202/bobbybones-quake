# The trainer of 3.0c's network, carried (stage 7b, W-045)

Status: **proven equal to the first repository's trainer on this repository's game (P1, two updates from 3.0c's end, every
quantity of the learning; the only differences are the cut parts' own numbers); not startable**: the network's 32 modules and the
checks are W-039's and are not on its branch (`carry-teacher` at 8941852 holds the names' tests and SPEC.md only). What is done,
what is proven, and what is left are below; the left list is exact so a fresh worker can continue.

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
   or steps back). 26 cells the live file set are also written elsewhere (listed in 5 below).
3. **Folded again** with the live values known (61 more folds).
4. **Edited by hand** (each a commit): the worker builds this repository's game by `new_game()` from `settings/game.toml` and gives
   list 30c's 907 inputs taken by name (`teacher/train/game30.py`, `teacher/inputs_30c.flatten`); its replies are the first
   repository's at 3.0c's values (no shared-memory transport, no instruction, no frozen-moment rounds, no live messages); the
   arguments are `settings/train30.toml` (`settings30.load`: no defaults, a missing or unknown name an error, and a value that would
   take a branch the fold deleted refused: `folded.json`, see "left"); the run's name, length and stop time are its own file's; no
   environment read anywhere; the save carries the per-player block of `game.toml` whole and the input statement by name; the habits
   (HABIT_P 0, and the pros' tables they read) and the rail drill's reads (RDRILL_P 0) cut; the checks are called every
   `check_every` updates through W-039's entry point, and fail loudly while it is missing.

5. **The dials the save holds** (W-045 carry 8). The live file set 26 cells that other code also writes. Ten are blend dials a save
   of 3.0c's line holds, which the first repository took from the save unless the command named the argument (in silence): here
   the save's value plays, the trainer prints each beside the settings file's value and **refuses to start when they differ**, and
   `start30.py` does the same check before a start (and in the dry run). 3.0c's end save: turn_mid_g 1.0 (`turn_mid30.g`; also
   `turn_mid_g` 1.0), dead_tok_fade 1.0, legs_yaw 1.0 (`legs_yaw_g`), legs_smooth_m 0, mid_bias_level 0, unmap_fade 0, legs_pos_yaw 0,
   legs_soft_floor 0, legs_yaw_gate 0, legs_look_fade 0. The settings file had turn_mid_g 0 and dead_tok_fade 0 (the command's values,
   which the save overrode in silence): now 1.0 and 1.0 (PLAYED.md). Three are settings the trainer fills into the network over the
   save's value, each printed beside the save's: pull_g 2.0 (save 2.0), held_g 1.0 (save 1.0), head2_gate 0.0 (save 0.0). lev_g 1.0,
   fgt_gate 0.0 and h2_wadd 0.0 are settings only (the save has none). fgt_g, fgt_w, practice_p are set to 0 after they are read
   (marked "NOTHING ACTS ON IT HERE"). The rest are the network's own numbers for parts 3.0c's network does not have (cmb_g, padd,
   fadd, keep_g, keepq_g, w24's g; h2 mix 0.0 from the save, h2_hscale off): no setting, nothing to check.
6. **The record and rule 7** (carry 7, 8): the update's record no longer reads the 35 counters the carried game never fills (list in
   carry 7's commit); 15 settings cut with their code (intent_teach x4, rj_teach_w/warm/band/done, brain_human_w, info_pay/delay/warm,
   h2_wpg, ord_kl, cgaz_seed_w); game30.py's nine values for cut parts removed (its four block sizes stay: the saved network's layouts
   are counted in them). `settings/train30.toml`: 234 names, each with its unit and one line read from the code path that uses it.

`teacher/train/trainer30.py` is now 8,888 lines (from 14,950).

## 3. Proofs

| | What | Result |
|---|---|---|
| P1a | The first repository's trainer against itself, same seed (`--seed 7`), rollouts overlapping the learning as 3.0c ran | First rollout equal on every tensor; the learning steps differ (n frames, losses, gradients): the next rollout's thread draws from torch's shared random stream while the learning step draws its pieces from it, and the order of the two threads' draws is timing. The run itself is not repeatable |
| P1b | The same, the next rollout's thread waited for where it starts (`patch.py`; it still plays with the pre-update weights) | Two runs: equal (the folded trainer's run below equals both) |
| P1c | The folded trainer (14,950 -> 11,388 lines) against the original, serialized, seeded, CPU, two updates from 3.0c's end | **Equal to the bit on 167 quantities**: every tensor of both rollouts (inputs, actions, log-probabilities, values, pay, done flags, ... 52 each), every scalar of every learning step (the loss and each term, the gradient's size whole and by parameter), every parameter and buffer of every network (pol, the league's, the fight network's, the win value's, the plan's) and the optimiser's state after each update |
| P1d | The carried trainer on this repository's game (`here/p1g`) against the reference run at 3.0c's END values from frame 0 (`ref/p1i`: `run_ref.py --played-end`: every simulator name of the final live.json and live_settings.env in the environment, `--turn-mid-g 1 --dead-tok-fade 1`; its log shows the live file changing no simulator value, only trainer cells set before the first rollout's first action) | **Equal to the bit on 165 of 167 quantities**; the two others are `hb_acc` of each rollout, the cut habits' record counters, in the reference only. The first frame's "b24h sight" difference of the earlier run was the reference's start values (SIGHT24_G 0 before the live file's 1.0), not the game. The update record (`compare_record.py`): every field the carried trainer writes equals the reference's (1,806 and 1,869 fields; the reference's others are the cut counters', the habits' and the live file's) |
| P1e | The same after the rule-7 cuts, the dials' check and game30's cuts (`here/p1i` against `ref/p1i`) | **163 equal**; the four others are the cut parts' own: `hb_acc` (twice) and `ik_l`, the cut item-rule lesson's loss (0.0 in every step of the reference). Record: 1,801 and 1,864 fields, all equal (the five fewer: the cut parts' fields) |
| P2 | `tools/train30_start.ps1 -Run _template30 -DryRun` (after carry 8) | Runs every check and refuses, correctly: the network's 32 modules missing, the checks missing, the start folder missing. Log: `data/carry/proof/w045/p2b_dryrun.log` |
| P3 | Two updates at full size here | Not run: it needs the network's modules in this repository (W-039) |

## 4. Left, in order

1. **The network's modules from W-039** (`carry-teacher` had none at 8941852). The swap, when they are there: `git merge
   carry-teacher`; the trainer's 32 bare-name imports (ahead, appraise, attn, belief, branch, btoken, change_kinds, control, desc22,
   fight22, fightnet, fightodds, h2freeze, head, head2, knownodds, legs_unify, mapsense, outlook, passodds, readouts24, rule_fade,
   slowhalf, slowmem, slowplan, spaceread, spawnodds, stay, track, track_z, tracker, win_value) become imports of teacher/'s modules;
   the `Policy` class inside `main()` (trainer30.py, `class Policy(nn.Module)` and its helpers JumpCat, KeyCat: copied from the first
   repository) is replaced by W-039's, the save loaded through W-039's loader; the worker's inputs already go through
   `teacher.inputs_30c.flatten` by name; the actions through W-039's decoder if it has one. Then P1 again (`run_here.py` without
   `--modules`) against `ref/p1i`, and the dry run.
2. **The checks' entry point from W-039**: `checks/trainer_entry.py` with `start(run_dir=, save=, update=)` (the trainer's proposal).
3. **P3** at full size (30 workers, 168 matches, 360 minibatches, the graphics card) with seconds per update beside 3.0c's
   (`metrics.jsonl` "time"), after 1.
4. **Rule 7, the rest** (each a cut with its code, P1 after):
   - the 63 settings marked "NOTHING ACTS ON IT HERE" in `settings/train30.toml` (read, but the value changes nothing: read after a
     return, overwritten, stored and never read, functions never called, printed or recorded only, parts 3.0c's network lacks);
   - the pass-odds part (pass_odds 0: PASS_ON False; pass_w, pass_warm), sfade (0: the strategy columns times 1; it is a gate inside
     the old network's forward, `pol.rfg2`, so it goes with W-039's network), the weapon key's ratio buffers that fed only the cut
     h2_wpg terms (`b_lpw`, `LPW_PX`, `WP_ACC`), and EN_I/TG_I (used only by the cut item-rule lesson);
   - the rail drill's and the races' frames: the worker sends `delta["rdr"]` zeros, and from them the trainer builds rdr_np, b_rdr,
     b_rdx, b_rce, b_rcr, FRD_, B_RDR/B_RDRF/B_HO, RDR_NF, RDR_SKIP, RDR_ACC (all zeros or no-ops); to cut together. `pol.rdr_emb` and
     its Adam (`rdr_opt` in the save) are in the saved network's state: they stay until W-039's network decides;
   - zero_unconditional terms found (multiplied by 0, not behind an `if`): aux_trunk 0 (`0 * h + h.detach()`), h2_wadd 0 (head2's
     weapon add), head2_cap/head2_gate 0 (head2's gate times its plan input), track_parts' `vel:0`, ent_heads' eight zero weights.
5. **`folded.json`**: write, from the fold logs, each kept setting's folded tests, so `settings30.check_folded` refuses a value that
   would take a deleted branch. Until then the loader checks names only.
6. 3.0c's end copied under `data/runs/` as a start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/): on the owner's word.

## 5. Found in the old trainer that does not do what its name says (not changed)

- `--seed` is "checks only" in its help, yet it is the only thing that makes two runs of the trainer start the same; and with
  `--overlap 1` even a seeded run is not repeatable (P1a), because the overlapped rollout and the learning step share torch's random
  stream.
- The live file's values do not reach the first frame: the workers send their first inputs before the trainer applies `live.json`,
  so a run's first frame is played under its command's start values whatever the live file says (P1d).
- The save's blend dials overrode the command's values in silence: 3.0c's command says `--turn-mid-g 0 --dead-tok-fade 0`, its save
  holds 1.0 for both, and the save's played (a resumed run with no argument named takes the save's).
- `habit_push` is called on every league frame of every rollout and adds zeros when HABIT_P is 0; its tables are the pros' own
  choices (a weapon by distance), a use of people's recordings rule 13 forbids, at zero in 3.0c.
