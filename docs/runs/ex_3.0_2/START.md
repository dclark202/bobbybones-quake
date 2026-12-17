# ex_3.0_2: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). His word for this run (W-219, the card's status line):
"Start the build ... start when ready if everything is good": the design session starts it once the pre-start passes. From the main
checkout on `main` (the repository's root, which holds `data/`), on Linux, in a shell. The card: `docs/exploiters/ex_3.0_2.md`; the
run's values: `run.toml`; the run tools' settings (the replays, the readouts, the alarms): `tools.toml`; what the monitoring session reads:
`MONITOR.md`. The mechanical steps are the `run` skill's (`.claude/skills/run/SKILL.md`); this page gives ex_3.0_2's own commands and
values. Built 12-16 (W-221); not started.

**The folders.** The run: `data/runs/duel_gru_ex_3_0_2`. Its start: `data/runs/start_ex302_from_30d`. The run is called ex_3.0_2
everywhere (`-Run ex_3.0_2`, `docs/runs/ex_3.0_2/`). Its network at the end is copied to `data/exploiters/ex_3.0_2/policy.pt` (the
exploiters' folder, `docs/exploiters/README.md`). A scratch folder of the build, kept and never the run's: `data/runs/duel_gru_ex_3_0_2_tiny`
(the trainer's rollout on the CPU for `tests/ex302/test_bfill_ex302.py`, made from `replay_small.toml`; nothing trains in it).

## The shell

Nothing to set. The pinned interpreter is `.venv/bin/python` (`settings/interpreter.toml` [where] linux); the game's data and engine are
the settings loader's defaults under `data/game`. `QLBOT2_PY`, `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.
The start script exports `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` itself.

## What the run is

3.0d's end, made 3.0g-nc-shaped (`data/runs/start_30gnc_from_30d`), its weapon rows' seven readers widened to the 53 columns of ex_3.0_2's
game (the 17 new columns, the rail's flick inputs and the out-of-sight inputs, and their known flags, read at zero), its player block's pay
values ex_3.0_2's: `DMG_W` "rl 1.25, rg 1.75, lg 0, mg 1, sg 1, gl 1, pg 1, hmg 1, g 1" and `UNOWNED_IN_PAY` "lg" (`settings/game.toml`
[player.weapons]; `game/game_seats.py` SEAT_OWN). No ban: he owns, holds and fires the lightning gun as any weapon; its damage and its
pickup pay him nothing and the win judge counts it never his. Every match is a league match (`league_share` 1): his seat the even one, the
odd one 3.0d's end (`snapshots/anchor_30d_end.pt`, the control's bytes), frozen, under its own saved block (its pay's weights 1), drawn
every rollout (`anchor_p` 1; his own snapshots saved every 20 minutes and never drawn). The lessons (the card's section 3): the aim label
judges the rail by its flick and the pre-aim on the rail and the rockets, the lightning gun out of it; the click label in pay units with
its near zone; `f30_click_pull` 0.001. The run's own trainer values: `run.toml` [settings].

## Before the start

1. The start folder `data/runs/start_ex302_from_30d` (made 12-16; made again only into a new folder: the maker refuses one that exists):

       .venv/bin/python -m teacher.train.make_start_ex302 --dst data/runs/start_ex302_from_30d

   It reads 3.0g-nc's start folder `data/runs/start_30gnc_from_30d` and changes nothing there. Its test:
   `.venv/bin/python -m tests.ex302.test_start_ex302` (the readers widened by name, the block's three changes, the widened start playing
   3.0d's end to the bit).

2. Rule 20's three tests and the check of the save after them, one command (it refuses while a run is going):

       bash server/stop.sh qlduel_ex301b                                # the local play-test server of ex_3.0_1 (the container kept)
       .venv/bin/python tools/run/prestart.py --run ex_3.0_2 --dry      # first: every command and file it would make
       .venv/bin/python tools/run/prestart.py --run ex_3.0_2            # a. the replays of tools.toml; b. the dry run; c. two updates at full
                                                                         # size; d. the 200-game check of the save after them against 3.0d's end

   The replays (`tools.toml`, the reference tree 7681deb: the card's commit, none of ex_3.0_2's code): the start; a save made before
   ex_3.0_2 to the bit (ex_3.0_1's end); off = identical (the labels off: the tree before's game, the widened tables on its columns); the
   17 columns' scenes; the B columns filled alike by the checks' player and the trainer; the lessons; the pay; the run file and the
   trainer's refusal; the click label; the aim label; the side tables; the network's names; the ban.

3. **The baseline check (the card: update 0).** Not a separate step: `run.toml` [checks] `baseline = true` makes the trainer start the
   check of the start save itself (200 games against 3.0d's end) before its first rollout, as the check of run-update 0
   (`data/runs/duel_gru_ex_3_0_2/checks/u245`: the start brings 245 update records).

## Frames per update

480 rollout steps, as 3.0d-rr (`DEVIATIONS.md` 33: 576 did not fit the graphics card). ex_3.0_2's rows are wider (53 columns against 36):
the pre-start's two updates measure its peak; see `MONITOR.md` "Known before the start".

## The start (the design session, three commands)

1. Set `until` in `run.toml` to the start time plus the run's length (100 updates at the pre-start's measured update time), with the editor
   tool: the line

       until = "2026-12-16 12:00"                # ... or this local time. ...

   becomes, for a start at 08:00 on 2026-12-17 and a length of 18 hours say, `until = "2026-12-18 02:00"` (`"YYYY-MM-DD HH:MM"`, local, the
   quotes kept, the comment left). The placeholder is in the past and the start script refuses a stop time less than an hour away, so the
   run cannot start without it. `updates = 100` stays: the run ends at whichever comes first.

2. The dry run (every check; nothing is copied or started):

       bash tools/train30_start.sh -Run ex_3.0_2 -DryRun

   It must end with `DRY RUN: every check passed`. Its log: `docs/runs/ex_3.0_2/start_dryrun.log`.

3. The start:

       bash tools/train30_start.sh -Run ex_3.0_2

What it does: `teacher/train/start30.py` checks again and copies the start folder (policy.pt, opt.pt, metrics.jsonl, snapshots/) into
`data/runs/duel_gru_ex_3_0_2`, writes `checks.json` and `start.json` there; the trainer starts in a session of its own (setsid: no window) on
the settings' cores (`trainer_cpu_mask` FF), its log `data/runs/duel_gru_ex_3_0_2/trainer.log`; then `tools/run/reaper.py` starts beside it.
The trainer refuses to start when the start save's own `NO_LG`, `DMG_W` or `UNOWNED_IN_PAY` differ from the run's `no_lg`, `dmg_w`,
`unowned_in_pay` (`teacher/train/setup_league30.py` his_seats_no_lg), and prints `league: 5040 of 5040 matches (100% ...); his seats'
NO_LG False, DMG_W 'rl 1.25, rg 1.75, lg 0, ...', UNOWNED_IN_PAY 'lg'` and `league anchors: 1`. The script's log:
`docs/runs/ex_3.0_2/start.log`.

**How it ends, with no session attending.** As every run of this trainer: at 100 updates or once `until` has passed it finishes the update
in flight, saves, starts the end check (200 games, unless the last update was already checked) and exits; the reaper gives the checks up to
150 minutes, then stops anything left that names the run's folder.

## The stop

    bash tools/train30_stop.sh -Run ex_3.0_2 -DryRun     # what would be stopped
    bash tools/train30_stop.sh -Run ex_3.0_2             # stops the trainer and its workers; the checks are left to finish

## Continuing a stopped run

    bash tools/train30_start.sh -Run ex_3.0_2 -Resume

The trainer continues from `data/runs/duel_gru_ex_3_0_2`'s save at its run-update (`until` still at least an hour away: set it again
first). The baseline check is not played again.

## The checks

At run-update 0 (the start save, before any learning: `baseline`), 20, 40, 60, 80 and 100, 200 games (20 a map); at 5 and 10, 100 games
(10 a map; `early`, `early_games`); and at the end if the clock stops the run between: against 3.0d's end
(`data/runs/start_ex302_from_30d/control_30d_end.pt`, label `control_30d_end`) on the ten maps, on the 12 cores beside the trainer's
(`procs = 12`), one check at a time. Each side plays under its own saved block (rule 10). The checks swap the seats half the games, as
always; training never does (he is always even). The card's readouts are in each check's `summary.seats.{he,opponent}.fights`
(`game/fight_readouts.py` fight_record: now with `rl_blind`, `sightings` and `sight_damage`) beside the weapon readouts.

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps, on `data/runs/duel_gru_ex_3_0_2`; then the end network copied to `data/exploiters/ex_3.0_2/policy.pt`
(`docs/exploiters/README.md`).
