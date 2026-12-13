# 3.0f: how to start, stop, resume and close it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the main checkout on `main`, the one that holds
`data\` (the repository's root), in PowerShell. The card: `CARD.md` beside this file; the build plan and its answers: `BUILD.md`; the
run's values: `run.toml`; the run tools' settings (the replays, the readouts, the alarms): `tools.toml`. The mechanical steps are the
`run` skill's (`.claude/skills/run/SKILL.md`); this page gives 3.0f's own commands and values. Built 12-13 (stage S6, `WORKLOG.csv`
W-177); not started.

## The shell

Nothing to set. The game's data folder and its engine are the settings loader's defaults (`settings/__init__.py`): `data\game` and
`data\game\qsim5.dll` (since 12-12: the library with the calls that save and load one player's state, the dodge's label) at the
repository's root. `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## Before the start

1. The start folder `data\runs\start_30f_from_30d` (made 12-13 by the build, W-177; made again only if 3.0d's end or the conversion
   changes, into a new folder: the maker refuses one that exists):

       C:\Users\<you>\anaconda3\python.exe -m teacher.train.make_start_30f

   It reads `data\runs\duel_gru_3_0d` (3.0d's end `keep\policy_end_30d.pt`, the run folder's `policy.pt` to the bit; its optimiser, its
   record, its league) and changes nothing there. What it writes, file by file: `teacher\train\make_start_30f.py`'s note. His
   `policy.pt` is 3.0d's end converted to list 30e, its layouts widened (the brain's shot count, the readout ahead's and the tracker's new
   readouts, the item picker's item facts, the lever's fight facts) and made 3.0f-shaped (the side part, the version-3 movement-and-aim
   part with the chooser and the click trigger), every new weight written into the file and zero where its part starts at zero, under the
   settings file's [player] block (SIDE_TABLES and COUNTERFACTUALS on; AIM_DICE_MEMORY_MS 127, 3.0d's end's). `control_30d_end.pt` and
   every league file in `snapshots\` are 3.0d's, converted to list 30e under their own blocks: they play as themselves (no side part).
   Its own test: `python -m tests.f30.test_start_30f` (strict loads, every new weight zero, the block, opt.pt's groups, and his network
   under 3.0d's block playing as 3.0d's end on two maps but for the click trigger's forced-off frames: passed 12-13, W-177).

2. **On the owner's word only: rule 20's three tests and the start check** (`tools/run/prestart.py`, one command; about an hour and a
   half; it refuses while a run is going):

       python tools\run\prestart.py --run 3.0f --dry      # first: every command and file it would make; it runs and writes nothing
       python tools\run\prestart.py --run 3.0f            # a. the replays of tools.toml; b. the dry run; c. two updates at full size;
                                                          # d. the 200-game check of the save after those two updates against 3.0d's end

   a. the "off = identical" replays named in `tools.toml` (`[[prestart.replay]]`): S0's deletions against 47a3cf96, the dodge's label,
      the brain's widened layouts, the start folder (`tests.f30.test_start_30f`), the learner with the new terms at zero;
   b. the start script's dry run on the run's own file (`until` set for the dry run and put back to the byte);
   c. two updates at full size into `data\runs\duel_gru_3_0f_accept_<stamp>` (30 workers, 168 duels each), the trainer's own
      played-against-learner check in each update's record (`d30.played_vs_learner_logp`);
   d. the start check (card, "Before the start"): 200 games, the save after the two updates against 3.0d's end, through the checks'
      player. The card expects it level apart from four named differences: the senses' thin line, the weapon-key mask, the absent-target
      mask, and the click trigger's forced-off frames (on 3.0d's own play: 8.35% of seat-frames on Blood Run, 2.54% on Campgrounds, all
      rockets; `tests.f30.test_start_30f`'s numbers). A check under 40% is flagged (rule 18).

   The results: `docs\runs\3.0f\pre_start\<stamp>\`, the summary `accept_tests_summary.txt`. Each test gets its `WORKLOG.csv` row when it
   starts and its result when it ends. Report them to the owner as they stand; the go is his.

3. On the day of the start, in `docs\runs\3.0f\run.toml`, set `until` to the stop time, 12 hours on (the card: "100 updates or 12
   hours, whichever comes first"), as `"YYYY-MM-DD HH:MM"` (local time), with the editor tool (no byte-order mark). The file's
   placeholder is in the past, and the start script refuses a stop time less than an hour away, so the run cannot start without it.

4. The dry run (every check; nothing is copied or started):

       powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0f -DryRun

   Its log: `docs\runs\3.0f\start_dryrun.log`. It must end with `DRY RUN: every check passed`. (Run 12-13 by the build on a copy of
   `run.toml` with `until` 3 hours on: passed; its output is in `WORKLOG.csv` W-177.)

## The start

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0f

What it does: `teacher\train\start30.py` checks again and copies the start folder `data\runs\start_30f_from_30d` (policy.pt, opt.pt,
metrics.jsonl, snapshots\) into `data\runs\duel_gru_3_0f`, writes `checks.json` and `start.json` there; the trainer starts hidden on the
settings' cores (`trainer_cpu_mask`), its log `data\runs\duel_gru_3_0f\trainer.log`; then `tools\run\reaper.py` starts hidden (pythonw)
beside it, watching the trainer's process. When the trainer ends, the reaper gives the run's checks (the end check) up to 150 minutes to
finish and then stops anything left that names the run's folder (its log: `data\runs\duel_gru_3_0f\watch\reaper.log`). The script's log:
`docs\runs\3.0f\start.log`. Then the `run` skill's steps 8 to 11 (the time, the commit, `monitor 3.0f`, stop).

The run's values: `settings\train30.toml` (its `[f30]` table: every value of the card's hand-set table and of `BUILD.md`'s answers; its
`ent_heads` the weapon's 0.02), with `run.toml`'s `[settings]` (every value 3.0d ended at: the part on, its cost 0.01, the dice's memory
127 ms, the item picker's whole pay, not held; the learning rate's warm-up again from the start save's minute; the pull's floor 0.01) and
its one schedule (the old weapon scores' share `wfade` 1 at run-update 0 to 0 at run-update 24, then 0). The game's every other value
and his per-player block: `settings\game.toml`. Each league file's seats play under its own saved block. Each update's record holds
`d30f` (`teacher\train\metrics_30f.py`: the signals' pushes and alarms, the readouts of the card's "What it should show", the weapon
readouts) and `d30` (3.0d's, `played_vs_learner_logp` among them).

## The stop

    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0f -DryRun     # what would be stopped
    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0f             # stops the trainer, its workers, its launcher

The reaper then ends the rest as above.

## Continuing a stopped run

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0f -Resume

The trainer continues from the run folder's save at its run-update, `wfade` at that run-update's value (`until` still at least an hour
away).

## The checks

Every 20 updates and at the end: 200 games on the ten maps against 3.0d's end (`data\runs\start_30f_from_30d\control_30d_end.pt`, label
`control_30d_end`), the one control. Both sides play through the checks' one player (`checks\torch_seats.py`), his seats through the one
seat runner (`teacher\seat30f.py`, the trainer's and the server's too), each side's seats under its own save's whole player block.
Results: `data\runs\duel_gru_3_0f\checks\`; each check's summary holds each side's weapon readouts (`summary.seats.<side>.weapons`:
owning the main three loaded, in hand by distance and by the enemy's weapon as seen, rail shots a minute owning rail, lightning far,
trigger off the point, shots on a crossing). What to read: the card's section "What the monitoring session reads".

## Closing (rule 22, when the run has ended)

The `run` skill's "Close" steps, and one of 3.0f's own, after the end check:

    C:\Users\<you>\anaconda3\python.exe -m teacher.train.close_30f

It drops the old weapon rows (`BUILD.md` ANSWERS 5, rule 7; `teacher\side30f.py` drop_old_weapon_rows): from the run's last save, whose
`wfade` is 0 from update 25, it writes the NEW file `data\runs\duel_gru_3_0f\keep\policy_end_30f.pt` in which the weapon key's scores are
the chooser's alone and pi's old weapon rows 107:117 are zero and read by nothing (its test: `tests.f30.test_close_30f`). The run's own
`policy.pt` is left as it is. Until then the rows stay in his saves at a share of 0 from update 25 (`DEVIATIONS.md`).
