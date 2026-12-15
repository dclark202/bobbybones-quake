# 3.0g: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the main checkout on `main` (the repository's root,
which holds `data/`), on Linux, in a shell. The card: `CARD.md` beside this file; the build plan: `BUILD.md`; the run's values: `run.toml`;
the run tools' settings (the replays, the readouts, the alarms): `tools.toml`; what the monitoring session reads: `MONITOR.md`. The
mechanical steps are the `run` skill's (`.claude/skills/run/SKILL.md`); this page gives 3.0g's own commands and values. Built 12-13
(stage G4, `WORKLOG.csv` W-195); not started. The owner's word (W-194): a test run overnight, at most 40 updates, ending no later than
08:00 on 2026-12-14.

## The shell

Nothing to set. The pinned interpreter is `.venv/bin/python` (`settings/interpreter.toml` [where] linux); the game's data and engine are
the settings loader's defaults under `data/game`. `QLBOT2_PY`, `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## Before the start

1. The start folder `data/runs/start_30g_from_30d` (made 12-13 by the build, W-195; made again only into a new folder: the maker refuses
   one that exists):

       .venv/bin/python -m teacher.train.make_start_30g

   It reads `data/runs/duel_gru_3_0d` (3.0d's end, its optimiser, its record, its league) and changes nothing there. It is 3.0f's start made
   again by today's code: 3.0d's end converted to list 30e, its layouts widened and made 3.0f-shaped, without the old weapon scores' fade
   (`side.wfade`, deleted in G3). 3.0f's own start folder `data/runs/start_30f_from_30d` is left as it is (it no longer loads). The side
   part's and the chooser's seeded hidden layers differ from 3.0f's start (the seeded streams moved onto the match's dice in G1); every
   one of them sits behind a layer at zero, so the start plays as 3.0f's did. Its test: `python -m tests.g30.test_start_30g` (strict
   loads, no side.wfade, every new weight zero, the block, opt.pt's groups, and his network under 3.0d's block playing as 3.0d's end on two
   maps but for the click trigger's forced-off frames: passed 12-13, W-195).

2. Rule 20's three tests and the start check, one command (the design session runs it; about an hour and a half; it refuses while a run is
   going):

       .venv/bin/python tools/run/prestart.py --run 3.0g --dry      # first: every command and file it would make
       .venv/bin/python tools/run/prestart.py --run 3.0g            # a. the replays of tools.toml; b. the dry run; c. two updates at full
                                                                     # size; d. the 200-game check of the save after them against 3.0d's end

   The replays (`tools.toml`): the real matches with copies off and on equal to the bit and a copy given the real match's own option
   playing its source's frames (`tests.g30.test_copies_exact` on `replay_small.toml`, whose folder `data/runs/duel_gru_3_0g_tiny_g4replay` the
   build made with `python teacher/train/start30.py docs/runs/3.0g/replay_small.toml`); the start folder (`tests.g30.test_start_30g`); the
   learner with the new terms at zero (`tests.f30.test_learner_off_30f`); the learner's restarts at a copy's start
   (`tests.g30.test_restarts`); the credit term against a hand computation (`tests.g30.test_credit`). Results:
   `docs/runs/3.0g/pre_start/<stamp>/`, the summary `accept_tests_summary.txt`.

3. Set `until` in `run.toml` to the stop time (`"YYYY-MM-DD HH:MM"`, local; 08:00 on 2026-12-14 at the latest), with the editor tool.
   The file's placeholder is in the past and the start script refuses a stop time less than an hour away, so the run cannot start
   without it. `updates = 40` stays: the run ends at whichever comes first.

4. The dry run (every check; nothing is copied or started):

       bash tools/train30_start.sh -Run 3.0g -DryRun

   It must end with `DRY RUN: every check passed`. Its log: `docs/runs/3.0g/start_dryrun.log`.

## The start

    bash tools/train30_start.sh -Run 3.0g

What it does: `teacher/train/start30.py` checks again and copies the start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/) into
`data/runs/duel_gru_3_0g`, writes `checks.json` and `start.json` there; the trainer starts in a session of its own (setsid: closing the
terminal does not end it; no window) on the settings' cores (`trainer_cpu_mask` FF, by taskset; its 30 workers inherit them), its log
`data/runs/duel_gru_3_0g/trainer.log`; then `tools/run/reaper.py` starts beside it (setsid, no window), watching the trainer's process. The
script's log: `docs/runs/3.0g/start.log`.

**How it ends, with no session attending.** The trainer checks the clock and the update count before each update: at 40 updates or once
`until` has passed it finishes the update in flight (a rollout already started for the next is stopped unlearnt), saves, starts the end
check (200 games, unless the last update was already checked) and exits. When the trainer has exited, the reaper gives the run's checks up
to 150 minutes to finish, then stops anything left that names the run's folder and writes `done: nothing of the run is left` to
`data/runs/duel_gru_3_0g/watch/reaper.log`. So the trainer stops a few minutes after `until`, and the end check runs past it (a 200-game
check took 32 minutes on the Windows machine on 20 cores; here it plays on the 12 cores beside the trainer's). Proved 12-13 by
`tests/run_tools/until_end_proof.py` (a tiny run whose stop time was 6 minutes ahead: see W-195).

## Measured at the pre-start (12-13, `pre_start/20261213_2135/`, W-195)

| | Update 1 | Update 2 | 3.0f's on Windows (update 1, 2) |
|---|---|---|---|
| Steps a second | 5,550 | 7,078 | 3,378, 5,507 |
| Rollout, learning (s) | 378, 287 | 442, 208 | 506, 637; 569, 259 |
| Workers idle in the rollout (s, least and most of 30) | 217 to 274 | 272 to 354 | 166 to 217; 208 to 286 |
| The card: torch's peak, held (GB); nvidia-smi's largest for the card | 11.35, 13.68 | 9.33, 11.05; 15.2 of 16 | 10.51, 14.18; 8.68, 10.22 |
| Copy slots idle | 16.9% | 12.5% | |
| Learner against played, largest | 0.0036 | 0.0009 | 0.0009, 0.0010 |

An update takes about 6.5 to 7.5 minutes once the rollouts overlap (the rollout's 442 s): 40 updates take about 5 hours. The workers wait
on the networks most of the rollout (the seats' step runs on the card in the trainer; the CPU trainer's one torch thread of G1 applies only
without a card, `teacher/train/setup_layout30.py`, so nothing at full size runs on it). **Host memory:** the machine's 62 GB were full
during the two updates (62.6 GB used at most, swap rising from 14.2 to 31.3 GB; the trainer's own resident memory 31.5 GB; about 20 GB
used before it started, the desktop's programs among them). With a check beside the trainer (12 games at once) the run will use more swap.
The 200-game check took 25 minutes on 20 processes.

## 3.0g's settings: each one changes by `settings/train30.toml` [g30] alone

The owner (W-194, through the design session): every part of the copies changes by a setting, with no code edit and no new start save.
A changed value is read at the trainer's start (a stopped run continued with `-Resume` reads the file again). None needs a new start save:
none is in his saves.

| Setting | Now | What it changes in play |
|---|---|---|
| `g30_copy_share` | 1/3 | The share of each group of a worker's matches that are copy slots (0: no copies at all) |
| `g30_weapon_on`, `g30_fire_on`, `g30_strafe_on` | on, on, on | Each kind of moment sampled or left out whole |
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

The trainer continues from the run folder's save at its run-update (`until` still at least an hour away).

## The checks

At run-updates 5 and 10, 100 games (10 a map; `run.toml` [checks] early, early_games), at 20 and 40, 200 games (20 a map), and at the end
if the clock stops the run between: against 3.0d's end (`data/runs/start_30g_from_30d/control_30d_end.pt`, label `control_30d_end`) on the
ten maps, on the 12 cores beside the trainer's (`procs = 12`), one check at a time. Both sides play through the checks' one player
(`checks/torch_seats.py`), his seats through the one seat runner (`teacher/seat30f.py`). Results: `data/runs/duel_gru_3_0g/checks/`.

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps. Nothing of 3.0g's own (3.0f's close step, dropping the old weapon rows, is deleted: the old weapon scores
stay and learn).
