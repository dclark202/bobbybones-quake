# 3.0d-rr: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). His word for this run (W-215, the card's status line):
"build, test/validate and then start": the design session starts it once the pre-start passes. From the main checkout on `main` (the
repository's root, which holds `data/`), on Linux, in a shell. The card: `CARD.md` beside this file; the run's values: `run.toml`; the run
tools' settings (the replays, the readouts, the alarms): `tools.toml`; what the monitoring session reads: `MONITOR.md`. The mechanical steps
are the `run` skill's (`.claude/skills/run/SKILL.md`); this page gives 3.0d-rr's own commands and values. Built 12-15 (stage C of W-217,
beside stage B's click label in the same tree); not started.

**The folders.** The run: `data/runs/duel_gru_3_0d_rr`. Its start: `data/runs/start_30drr_from_30d`. The run is called 3.0d-rr everywhere
(`-Run 3.0d-rr`, `docs/runs/3.0d-rr/`). Scratch folders of the build, kept and never the run's: `data/runs/duel_gru_3_0d_rr_tiny` and
`data/runs/duel_gru_3_0d_rr_tiny2` (one small update each, before and after stage B's commit: the proof of the league and the ban), `data/runs/duel_gru_3_0d_rr_mem` and `data/runs/duel_gru_3_0d_rr_mem480` (the full-size memory
measurements).

## The shell

Nothing to set. The pinned interpreter is `.venv/bin/python` (`settings/interpreter.toml` [where] linux); the game's data and engine are
the settings loader's defaults under `data/game`. `QLBOT2_PY`, `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## What the run is

3.0d's end, made 3.0g-nc-shaped (stage A, `data/runs/start_30gnc_from_30d`), with `NO_LG` true in its player block: the lightning gun is
never his, in any seat any save of his plays (`settings/game.toml` [player.weapons] NO_LG; `game/game_seats.py` SEAT_OWN). Every match is
a league match (`league_share` 1): his seat is the even one, the odd one is 3.0d's end (`snapshots/anchor_30d_end.pt`, the control's
bytes), frozen, under its own saved block (no ban), drawn every rollout (`anchor_p` 1; his own snapshots are still saved every 20 minutes
and never drawn). The run's own trainer values are `run.toml` [settings]: 3.0g's (3.0d's end's) values, `no_lg` true, `league_share` 1,
`anchor_p` 1, and the rollout's steps (see "Frames per update" below).

## Before the start

1. The start folder `data/runs/start_30drr_from_30d` (made 12-15; made again only into a new folder: the maker refuses one that exists):

       .venv/bin/python -m teacher.train.make_start_30drr --dst data/runs/start_30drr_from_30d

   It reads 3.0g-nc's start folder `data/runs/start_30gnc_from_30d` and changes nothing there. **If stage B (the click label) changes the
   shape of 3.0g-nc's start**, 3.0g-nc's start is made again first (its own maker), then this one into a new folder (say
   `data/runs/start_30drr_b_from_30d`), and `run.toml`'s `start` and `[checks] control` follow it. Its test:
   `.venv/bin/python -m tests.rr.test_start_30drr` (3.0g-nc's start to the bit but `NO_LG` true in its block; the league one file).

2. Rule 20's three tests and the check of the save after them, one command (the design session runs it; it refuses while a run is going):

       .venv/bin/python tools/run/prestart.py --run 3.0d-rr --dry      # first: every command and file it would make
       .venv/bin/python tools/run/prestart.py --run 3.0d-rr            # a. the replays of tools.toml; b. the dry run; c. two updates at full
                                                                        # size; d. the 200-game check of the save after them against 3.0d's end

   Before it: `tools.toml`'s first replay names `{tree:REFERENCE}`: write in its place a commit with stage B's game and none of stage
   C's (the comment there says why stage B's commit 63657ab itself does not serve: its `game/game_weapons.py` does not parse). The replays: NO_LG off = identical to the reference tree to the bit, on = his side never owns the gun
   (`tests.rr.test_identical_rr`); the ban on every path (`tests.rr.test_no_lg`); the league (`tests.rr.test_league_rr`); the start folder
   (`tests.rr.test_start_30drr`); the two seats alike (`tests.rr.test_seats_alike`: 3.0d's end against itself, him always even, 20 games a
   map); and stage B's own, which its worker writes into the marked place.

3. **The baseline check (the card: update 0).** Not a separate step: `run.toml` [checks] `baseline = true` makes the trainer start the
   check of the start save itself (200 games against 3.0d's end) before its first rollout, as the check of run-update 0
   (`data/runs/duel_gru_3_0d_rr/checks/u<start records>`, u245 for this start: the start brings 245 update records). Proved by the tiny run
   (12-15: `data/runs/duel_gru_3_0d_rr_tiny/checks/u245`).

## Frames per update (the card, change 2)

The card keeps 3.0d's learner frames an update by 1.5 times the rollout steps (576 against 384). Measured 12-15 at full size (30 workers,
168 matches each): see `MONITOR.md` "Known before the start" for the numbers. `run.toml` holds the value the measurement allows; the stop
time follows from the measured update time.

## The start (the design session, three commands)

1. Set `until` in `run.toml` to the start time plus the run's length (80 updates at the pre-start's measured update time), with the editor
   tool: the line

       until = "2026-12-15 12:42"                # ... or this local time. ...

   becomes, for a start at 08:00 on 2026-12-16 and a length of 20 hours say, `until = "2026-12-17 04:00"` (`"YYYY-MM-DD HH:MM"`, local, the
   quotes kept, the comment left). The file's placeholder is in the past and the start script refuses a stop time less than an hour away,
   so the run cannot start without it. `updates = 80` stays: the run ends at whichever comes first.

2. The dry run (every check; nothing is copied or started):

       bash tools/train30_start.sh -Run 3.0d-rr -DryRun

   It must end with `DRY RUN: every check passed`. Its log: `docs/runs/3.0d-rr/start_dryrun.log`.

3. The start:

       bash tools/train30_start.sh -Run 3.0d-rr

What it does: `teacher/train/start30.py` checks again and copies the start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/) into
`data/runs/duel_gru_3_0d_rr`, writes `checks.json` and `start.json` there; the trainer starts in a session of its own (setsid: no window) on
the settings' cores (`trainer_cpu_mask` FF), its log `data/runs/duel_gru_3_0d_rr/trainer.log`; then `tools/run/reaper.py` starts beside it.
The trainer refuses to start when the start save's own `NO_LG` differs from the run's `no_lg` (`teacher/train/setup_league30.py`
his_seats_no_lg), and prints `league: 5040 of 5040 matches (100% ...); his seats' NO_LG True` and `league anchors: 1`. The script's log:
`docs/runs/3.0d-rr/start.log`.

**How it ends, with no session attending.** As every run of this trainer: at 80 updates or once `until` has passed it finishes the update
in flight, saves, starts the end check (200 games, unless the last update was already checked) and exits; the reaper gives the checks up to
150 minutes, then stops anything left that names the run's folder.

## The stop

    bash tools/train30_stop.sh -Run 3.0d-rr -DryRun     # what would be stopped
    bash tools/train30_stop.sh -Run 3.0d-rr             # stops the trainer and its workers; the checks are left to finish

## Continuing a stopped run

    bash tools/train30_start.sh -Run 3.0d-rr -Resume

The trainer continues from `data/runs/duel_gru_3_0d_rr`'s save at its run-update (`until` still at least an hour away: set it again first).
The baseline check is not played again (it is played only at run-update 0 of a fresh start).

## The checks

At run-update 0 (the start save, before any learning: `baseline`), 20, 40, 60 and 80, 200 games (20 a map); at 5 and 10, 100 games (10 a
map; `early`, `early_games`); and at the end if the clock stops the run between: against 3.0d's end
(`data/runs/start_30drr_from_30d/control_30d_end.pt`, label `control_30d_end`) on the ten maps, on the 12 cores beside the trainer's
(`procs = 12`), one check at a time. Each side plays under its own saved block (rule 10): his with the ban, 3.0d's end's without. The checks
swap the seats half the games, as always; training never does (he is always even). The card's "how he loses" readouts are in each check's
`summary.seats.{he,opponent}.fights` (`game/fight_readouts.py` fight_record) beside the kept weapon readouts (`summary.seats.<w>.weapons`).

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps, on `data/runs/duel_gru_3_0d_rr`. Nothing of 3.0d-rr's own.
