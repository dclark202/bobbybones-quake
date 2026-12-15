# 3.0g: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). His word for this run is given (W-198, W-200): the actual
3.0g, from 3.0d's end, 100 updates or 12 hours, whichever comes first, started by the design session once the pre-start passes. From the main
checkout on `main` (the repository's root, which holds `data/`), on Linux, in a shell. The card: `CARD.md` beside this file; the build plan:
`BUILD.md`; the run's values: `run.toml`; the run tools' settings (the replays, the readouts, the alarms): `tools.toml`; what the monitoring
session reads: `MONITOR.md`. The mechanical steps are the `run` skill's (`.claude/skills/run/SKILL.md`); this page gives 3.0g's own commands
and values. Built 12-14 (the second build, stages H1 to H4: `WORKLOG.csv` W-199, W-201, W-204, W-205); not started.

**The folders.** The run: `data/runs/duel_gru_3_0g_b`. Its start: `data/runs/start_30g_b_from_30d`. The test run of 12-13 (W-196) and its
start, `data/runs/duel_gru_3_0g` and `data/runs/start_30g_from_30d`, are kept untouched for good; the test run's file is `run_test.toml`
beside this page. The run is called 3.0g everywhere (`-Run 3.0g`, `docs/runs/3.0g/`).

## The shell

Nothing to set. The pinned interpreter is `.venv/bin/python` (`settings/interpreter.toml` [where] linux); the game's data and engine are
the settings loader's defaults under `data/game`. `QLBOT2_PY`, `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## Before the start

1. The start folder `data/runs/start_30g_b_from_30d` (made 12-14 by H4, W-205; made again only into a new folder: the maker refuses one
   that exists):

       .venv/bin/python -m teacher.train.make_start_30g --dst data/runs/start_30g_b_from_30d

   It reads `data/runs/duel_gru_3_0d` (3.0d's end, its optimiser, its record, its league) and changes nothing there. It is the test run's
   start made again by today's code: H3 widened the item picker's item facts from 19 to 20 columns per row of his seat numbers (the six pad
   columns of rockets, rail and lightning), the new columns at zero, so the start of 12-13 no longer loads. Its test:
   `.venv/bin/python -m tests.g30.test_start_30g --dst data/runs/start_30g_b_from_30d` (strict loads, no side.wfade, every new weight zero,
   the block, opt.pt's groups, and his network under 3.0d's block playing as 3.0d's end on two maps but for the click trigger's forced-off
   frames: passed 12-14, `h4/test_start_30g.log`).

2. The start's own check (rule 21; 12-14, H4): the start itself against 3.0d's end, 200 games with each seat under its own settings and
   200 with the same settings on both seats. Its records: "Measured before the start" below.

3. Rule 20's three tests and the check of the save after them, one command (the design session runs it; it refuses while a run is going):

       .venv/bin/python tools/run/prestart.py --run 3.0g --dry      # first: every command and file it would make
       .venv/bin/python tools/run/prestart.py --run 3.0g            # a. the replays of tools.toml; b. the dry run; c. two updates at full
                                                                     # size; d. the 200-game check of the save after them against 3.0d's end

   The two updates at full size train in their own folder, `data/runs/duel_gru_3_0g_b_accept_<stamp>` (never the run's folder), and the
   check plays that folder's save. The replays (`tools.toml`): the real matches with copies off and on equal to the bit and a copy given the
   real match's own option playing its source's frames (`tests.g30.test_copies_exact` on `replay_small.toml`, whose folder
   `data/runs/duel_gru_3_0g_tiny_h4replay` H4 made from the new start with `python teacher/train/start30.py docs/runs/3.0g/replay_small.toml`);
   the start folder (`tests.g30.test_start_30g --dst data/runs/start_30g_b_from_30d`); the learner with the new terms at zero
   (`tests.f30.test_learner_off_30f`); the learner's restarts at a copy's start (`tests.g30.test_restarts`); the credit term against a hand
   computation (`tests.g30.test_credit`); the kept weapon reaching no seat but a copy slot's (`tests.g30.test_keep_reach`). Results:
   `docs/runs/3.0g/pre_start/<stamp>/`, the summary `accept_tests_summary.txt`.

## The start (the design session, three commands)

1. Set `until` in `run.toml` to the start time plus 12 hours, with the editor tool: the line

       until = "2026-12-14 00:00"                # ... or this local time. ...

   becomes, for a start at 23:40 on 2026-12-14 say, `until = "2026-12-15 11:40"` (`"YYYY-MM-DD HH:MM"`, local, the quotes kept, the comment
   left). The file's placeholder is in the past and the start script refuses a stop time less than an hour away, so the run cannot start
   without it. `updates = 100` stays: the run ends at whichever comes first.

2. The dry run (every check; nothing is copied or started):

       bash tools/train30_start.sh -Run 3.0g -DryRun

   It must end with `DRY RUN: every check passed`. Its log: `docs/runs/3.0g/start_dryrun.log`.

3. The start:

       bash tools/train30_start.sh -Run 3.0g

What it does: `teacher/train/start30.py` checks again and copies the start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/) into
`data/runs/duel_gru_3_0g_b`, writes `checks.json` and `start.json` there; the trainer starts in a session of its own (setsid: closing the
terminal does not end it; no window) on the settings' cores (`trainer_cpu_mask` FF, by taskset; its 30 workers inherit them), its log
`data/runs/duel_gru_3_0g_b/trainer.log`; then `tools/run/reaper.py` starts beside it (setsid, no window), watching the trainer's process.
The script's log: `docs/runs/3.0g/start.log`.

**How it ends, with no session attending.** The trainer checks the clock and the update count before each update: at 100 updates or once
`until` has passed it finishes the update in flight (a rollout already started for the next is stopped unlearnt), saves, starts the end
check (200 games, unless the last update was already checked) and exits. When the trainer has exited, the reaper gives the run's checks up
to 150 minutes to finish, then stops anything left that names the run's folder and writes `done: nothing of the run is left` to
`data/runs/duel_gru_3_0g_b/watch/reaper.log`. Proved 12-13 by `tests/run_tools/until_end_proof.py` (W-195). The test run of 12-13 trained
40 updates from 22:24:47 to 04:25 (W-196), its checks beside it.

## Measured before the start (12-14, H4)

Start against 3.0d's end (200 games each): each seat under its own settings 101-99, the same settings on both seats 102-98. Pre-start 20261214_2356: replays, dry run and two full-size updates passed; the check after them 109-91. Two updates: 5,789 and 7,266 steps a second; host memory peak 63 GB used, 37 GB swap; the critic 0.509 then 0.605 (mark passed at update 2); kept frames median 21 to 28; credit push 0.025 (weapon), 0.108 (fire) of the usual pay's; the price 0. At the start his mega share 0.456 to 0.480, red share 0.376 to 0.382 and contacts ahead per behind 0.99 to 1.00 are under the alarm levels 0.50, 0.40 and 1.15 (levels from the test run while it led): read those three as a fall from their own peak. Started 2026-12-15 00:42:54 (W-206).

## 3.0g's settings: each one changes by `settings/train30.toml` [g30] alone

The owner (W-194, through the design session): every part of the copies changes by a setting, with no code edit and no new start save.
A changed value is read at the trainer's start (a stopped run continued with `-Resume` reads the file again). None needs a new start save:
none is in his saves.

| Setting | Now | What it changes in play |
|---|---|---|
| `g30_copy_share` | 1/3 | The share of each group of a worker's matches that are copy slots (0: no copies at all) |
| `g30_weapon_on`, `g30_fire_on`, `g30_strafe_on` | on, on, **off** | Each kind of moment sampled or left out whole (H4: strafe copies off for this run, the owner W-198; the code stays, the kind returns in 3.1) |
| `g30_len_weapon`, `g30_len_fire`, `g30_len_strafe` | 120, 60, 16 frames | How long each kind's copies play (3.0 s, 1.5 s, 0.4 s) |
| `g30_cap_fire`, `g30_cap_strafe` | 0.20, 0.15 | The largest share of a worker's copy frames click fire and strafe may take (weapon the rest) |
| `g30_weapon_loaded2` | 3 | How much more readily a weapon moment is sampled where he owns two or more main weapons loaded |
| `g30_weapon_keep` | "shot" | (H2) In a weapon copy the given weapon is kept from the frame after its given frame until "shot": its first shot has left, or "up": it is in his hand and can fire; his weapon key is replaced only where it would leave it, every other output is his own. Only in copy slots |
| `g30_keep_sight` | 20 frames | (H2) A kept weapon is also released after the enemy has been out of his view this many frames in a row (0.5 s), counted only once he has seen the enemy in that copy |
| `g30_weapon_precontact` | 0.40 | (H2) The share of weapon moments sampled before contact (the enemy not in his view, believed recent and near) |
| `g30_pre_recent`, `g30_pre_near` | 80 frames, 900 units | (H2) A moment before contact: he noticed or heard the enemy within this many frames (the game's `seen_t`), and believes him within this distance (the game's `known`) |
| `g30_weapon_far` | 3 | (H2) How much more readily an in-view weapon moment is sampled with the enemy beyond lightning's reach (768 units) |
| `g30_credit_form` | "advantage" | The credit term's form: "advantage" moves each live option's scores by its advantage itself (its value less the live options' plain mean); "chance" by his chance of each value times it (G3's form). Either way a weapon he did not own before the copy (a gift) takes no part (H1) |
| `g30_credit_cap` | 3 | The credit term's push on an output at most this times the usual pay's on the same output |
| `g30_credit_gate` | 0.2 | (H1: each option on its own) An option's credit term stops on a moment once its own chance has moved past 1 +/- this the way the term pushes it |
| `g30_credit_floor` | 0.01 | (H1) A losing option's credit term is scaled by its chance / this when its chance is under this: a rare key is not pushed further down for ever |
| `g30_mem_cap` | 0.5 | (H1: the aim label's alone) The aim label's push on his memory at most this times the usual pay's |
| `g30_mem_cap_credit` | 0.25 | (H1) The credit terms' push on his memory at most this times the usual pay's, capped apart from the aim label's |
| `g30_aim_budget_turn`, `g30_aim_budget_pitch` | 0.03193, 0.02936 | How far turn and pitch may move in an update (H1: the mean of the last `g30_aim_budget_window` minibatches' measures) before the aim label stops on them |
| `g30_aim_budget_window` | 64 | (H1) How many of the update's latest minibatches the aim budget's mean is taken over (no stop before that many have run) |
| `g30_aim_pull` | 0.2 | The pull of every aim layer toward where it started (H1: on the steps the aim label pushed on its output only) |
| `g30_pi_aim_pull` | 0.2 | (H1) The pull of the policy's turn and pitch rows toward where they started, every step |
| `g30_fire_pull` | 0.2 | (H1) The pull of the hold trigger's fire add (`move_aim.fire`, `wrow.fire_*`) toward where it started, every step |
| `g30_chooser_pull` | 0.2 | The pull of the weapon chooser's last layer toward zero |
| `g30_side_clip` | 0.5 | The side part's own gradient clip |
| `g30_critic_lr`, `g30_critic_share`, `g30_critic_batch` | 0.0003, 0.25, 4096 | The critic that sees the truth: its learning rate, the share of frames it learns on, its minibatch |
| `g30_critic_mark` | 0.60 | (H1) The critic values nothing until it explains this share of the short return on the held-out matches after an update's lesson: until then no credit term and no worth lesson, and the copies' cuts are valued by his own value outputs |
| `g30_trip_keep` | 0.8 | (H3) The gift copies' measure of each main weapon's worth (the trip's pay W, sent to the games each update): the share of the earlier updates' sums kept each update (about the last five updates' gifts). Fed only once the critic has passed its mark; before that W is the pickup pay by order. The game's own values of the trip's pay are `settings/game.toml`'s `BIG_PICK_SEQ` (0.12, 0.16, 0.20) and `BIG_TRIP_CAP` (0.30, W's most from the measure) |
| `f30_level`, `f30_scale_max`, `f30_level_min_frames` ([f30]) | 1, 1e6, 50 | The aim label's multiplier (only falling) |

Not a setting (fixed in the code): the options given (lightning, rail, rockets; fire or not; strafe left, none, right); "under fire" for a
strafe moment (the game's truth column `en_shoot_me`, 0.5 s, which the brain's truth reads too); a strafe moment's weight (one less his
largest strafe chance). `DEVIATIONS.md` row 30.

## The stop

    bash tools/train30_stop.sh -Run 3.0g -DryRun     # what would be stopped
    bash tools/train30_stop.sh -Run 3.0g             # stops the trainer and its workers; the checks are left to finish

The reaper then ends the rest as above.

## Continuing a stopped run

    bash tools/train30_start.sh -Run 3.0g -Resume

The trainer continues from `data/runs/duel_gru_3_0g_b`'s save at its run-update (`until` still at least an hour away: set it again first).

## The checks

At run-updates 5 and 10, 100 games (10 a map; `run.toml` [checks] early, early_games), at 20, 40, 60, 80 and 100, 200 games (20 a map), and
at the end if the clock stops the run between: against 3.0d's end (`data/runs/start_30g_b_from_30d/control_30d_end.pt`, label
`control_30d_end`) on the ten maps, on the 12 cores beside the trainer's (`procs = 12`), one check at a time. Both sides play through the
checks' one player (`checks/torch_seats.py`), his seats through the one seat runner (`teacher/seat30f.py`). Results:
`data/runs/duel_gru_3_0g_b/checks/`. The run changes the game's pay (the pickup pay and the trip's pay), and the card asks each check to be
read also in the start's own game and with each seat under its own settings (rule 21): the trainer's checks play each seat under its own
saved block already; the start's own check (above) gives the reference for both.

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps, on `data/runs/duel_gru_3_0g_b`. Nothing of 3.0g's own.
