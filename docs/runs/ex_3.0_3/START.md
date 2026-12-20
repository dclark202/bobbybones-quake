# ex_3.0_3: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the main checkout on `main` (the repository's
root, which holds `data/`), on Linux, in a shell. The card: `docs/exploiters/ex_3.0_3.md`; the run's values: `run.toml`; the run tools'
settings (the replays, the readouts, the alarms): `tools.toml`; what the monitoring session reads: `MONITOR.md`. The mechanical steps are
the `run` skill's (`.claude/skills/run/SKILL.md`); this page gives ex_3.0_3's own commands and values. Built 12-19 (W-227); not started.

**The folders.** The run: `data/runs/duel_gru_ex_3_0_3`. Its start: `data/runs/start_ex303_from_30d`. The run is called ex_3.0_3
everywhere (`-Run ex_3.0_3`, `docs/runs/ex_3.0_3/`). Its network at the end is copied to `data/exploiters/ex_3.0_3/policy.pt`, its checks'
saves beside it (`docs/exploiters/README.md`). Scratch folders of the build, kept and never the run's: `data/runs/duel_gru_ex_3_0_3_tiny` (made
from `replay_small.toml` for `tests/ex302/test_bfill_ex302.py`; nothing trains in it), `data/runs/duel_gru_ex_3_0_3_smoke` and `_smoke_W244` (two small updates each).

## The shell

Nothing to set. The pinned interpreter is `.venv/bin/python` (`settings/interpreter.toml` [where] linux); the game's data and engine are
the settings loader's defaults under `data/game`. `QLBOT2_PY`, `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.
The start script exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` itself.

## What the run is

3.0d's end in ex_3.0_2's shape (`data/runs/start_ex302_from_30d`), the seven readers of its weapon rows widened to ex_3.0_3's 71 columns (the
18 rocket columns, the splash spot's five among them, and their known flags, read at zero), its triggers' facts after the turn to 9 (the rocket's four, read at zero), its
weapon chooser bounded (1.5 either way), its player block's pay ex_3.0_3's: `DMG_W` "rl 1.5, rg 1, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1,
g 1", `UNOWNED_IN_PAY` "lg", `RAIL_FAR_PAY` 0, and `PREDICTS_ENEMY_RIGHT` true (`game/game_seats.py` SEAT_OWN): every input of his that says where the enemy is
now or will be is made right by one computation (`game/enemy_ahead.py`; W-238, `DEVIATIONS.md` 34 and 35); and `SEES_ENEMY_RIGHT` true: what he senses and remembers of the
enemy (W-244, `DEVIATIONS.md` 36). At update 0 he plays 3.0d's end but for those inputs. He owns, holds and
fires every weapon as anyone. Every match is a league match (`league_share` 1): his seat the even one, the odd one 3.0d's end
(`snapshots/anchor_30d_end.pt`, the control's bytes), frozen, under its own saved block (every weapon's damage 1, its own far-rail bonus, `PREDICTS_ENEMY_RIGHT`
and `SEES_ENEMY_RIGHT` false: the inputs it trained with),
drawn every rollout (`anchor_p` 1; his own snapshots saved every 20 minutes and never drawn). The lessons (the card's sections 3 and 5) are the
run file's: the aim lesson judges the rockets, machine gun, shotgun, heavy machine gun and gauntlet; the fire-now-or-wait lesson the rockets
and the shotgun; the out-of-sight aim lesson the rockets; the rail in none; and the first two judge his rockets at a hidden enemy too (`lesson_hidden_rockets`, their weight `lesson_hidden_level`). The run's own trainer values: `run.toml` [settings].

## Before the start

1. The start folder `data/runs/start_ex303_from_30d` (made 12-19, last for W-244 with the splash spot's columns and `SEES_ENEMY_RIGHT` true; the three
   before it are kept: `data/runs/start_ex303_from_30d_before_W235`, `_before_W238` and `_before_W244`; made again only into a new folder: the maker refuses one that exists):

       .venv/bin/python -m teacher.train.make_start_ex303 --dst data/runs/start_ex303_from_30d

   It reads ex_3.0_2's start folder `data/runs/start_ex302_from_30d` and changes nothing there. Its test:
   `.venv/bin/python -m tests.ex303.test_start_ex303`.

2. Rule 20's three tests and the check of the save after them, one command (it refuses while a run is going):

       .venv/bin/python tools/run/prestart.py --run ex_3.0_3 --dry      # first: every command and file it would make
       .venv/bin/python tools/run/prestart.py --run ex_3.0_3            # a. the replays of tools.toml; b. the dry run; c. two updates at full
                                                                         # size; d. the 200-game check of the save after them against 3.0d's end

   The replays and what each shows: `tools.toml`. The reference tree is 8147bd1 (branch `ref/2835a32-maps`): 2835a32, the last commit
   before ex_3.0_3's code, with the corrected maps of W-234. **The pre-start of 12-19 13:34 was played on the old maps, with the old inputs and without the splash spot and the hidden lessons: run it
   again before the start.** Its results:
   `pre_start/` beside this file and `MONITOR.md` "Known before the start".

3. **The baseline check (the card: update 0).** Not a separate step: `run.toml` [checks] `baseline = true` makes the trainer start the
   check of the start save itself (200 games against 3.0d's end) before its first rollout, as the check of run-update 0
   (`data/runs/duel_gru_ex_3_0_3/checks/u245`: the start brings 245 update records).

## The start (three steps)

1. Set `until` in `run.toml` to the start time plus the run's length, with the editor tool: the line

       until = "2026-12-01 00:00"                # ... or this local time ...

   becomes `until = "YYYY-MM-DD HH:MM"` (local time, the quotes kept, the comment left). The length:
   250 updates of about 530 s (the pre-start's second rollout 527 s, before the splash spot: take it again from the next pre-start; ex_3.0_2 ran at about 512 s) are about 37 hours, longer as his rockets
   are in hand more; 44 hours leaves room, so a start at 18:00 on 2026-12-19 has `until = "2026-12-21 14:00"`. The placeholder is in the
   past and the start script refuses a stop time less than an hour away, so the run cannot start without it. `updates = 250` stays: the run
   ends at whichever comes first.

2. The dry run (every check; nothing is copied or started):

       bash tools/train30_start.sh -Run ex_3.0_3 -DryRun

   It must end with `DRY RUN: every check passed`. Its log: `docs/runs/ex_3.0_3/start_dryrun.log`.

3. The start:

       bash tools/train30_start.sh -Run ex_3.0_3

What it does: `teacher/train/start30.py` checks again and copies the start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/) into
`data/runs/duel_gru_ex_3_0_3`, writes `checks.json` and `start.json` there; the trainer starts in a session of its own (setsid: no window) on
the settings' cores (`trainer_cpu_mask` FF), its log `data/runs/duel_gru_ex_3_0_3/trainer.log`; then `tools/run/reaper.py` starts beside it.
The trainer refuses to start when the start save's own `NO_LG`, `DMG_W`, `UNOWNED_IN_PAY`, `RAIL_FAR_PAY`, `PREDICTS_ENEMY_RIGHT` or `SEES_ENEMY_RIGHT` differ from the run's
(`teacher/train/setup_league30.py` his_seats_no_lg), and prints `league: 5040 of 5040 matches (100% ...); his seats' NO_LG False, DMG_W 'rl
1.5, rg 1, lg 0, ...', UNOWNED_IN_PAY 'lg', RAIL_FAR_PAY 0.0, PREDICTS_ENEMY_RIGHT True, SEES_ENEMY_RIGHT True`, `lessons: the aim lesson judges rl, mg, sg, hmg, g; the fire-now-or-wait
lesson rl, sg; the out-of-sight aim lesson rl; rockets at a hidden enemy in the first two: yes, level 1.0` and `league anchors: 1`. The script's log: `docs/runs/ex_3.0_3/start.log`.

**How it ends, with no session attending.** As every run of this trainer: at 250 updates or once `until` has passed it finishes the update
in flight, saves, starts the end check (200 games, unless the last update was already checked) and exits; the reaper gives the checks up to
150 minutes, then stops anything left that names the run's folder.

## The stop

    bash tools/train30_stop.sh -Run ex_3.0_3 -DryRun     # what would be stopped
    bash tools/train30_stop.sh -Run ex_3.0_3             # stops the trainer and its workers; the checks are left to finish

## Continuing a stopped run

    bash tools/train30_start.sh -Run ex_3.0_3 -Resume

The trainer continues from `data/runs/duel_gru_ex_3_0_3`'s save at its run-update (`until` still at least an hour away: set it again
first). The baseline check is not played again.

## The checks

At run-update 0 (the start save, before any learning: `baseline`) and every 20 updates, 200 games (20 a map); at 5 and 10, 100 games
(10 a map; `early`, `early_games`); and at the end if the clock stops the run between: against 3.0d's end
(`data/runs/start_ex303_from_30d/control_30d_end.pt`, label `control_30d_end`) on the ten maps, on the 12 cores beside the trainer's
(`procs = 12`), one check at a time. Each side plays under its own saved block (rule 10). The checks swap the seats half the games, as
always; training never does (he is always even). The rocket lessons' readouts (`ex303`) are training's alone; the fight readouts are in each
check's `summary.seats.{he,opponent}.fights` and `.weapons`.

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps, on `data/runs/duel_gru_ex_3_0_3`; then the end network copied to `data/exploiters/ex_3.0_3/policy.pt`, its
checks' saves beside it (`docs/exploiters/README.md`).
