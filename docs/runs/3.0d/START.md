# 3.0d: how to start and stop it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the checkout that holds `data\` (the
repository's root, with branch `d30` merged), in PowerShell.

## Before the start

1. In `docs\runs\3.0d\run.toml`, set `until` to the start time plus 12 hours, as `"YYYY-MM-DD HH:MM"` (local time). The file's
   placeholder is in the past, and the start script refuses a stop time less than an hour away, so the run cannot start without it.
   The run stops at 100 updates or at that time, whichever comes first.
2. The dry run (every check; nothing is copied or started):

       powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0d -DryRun

   Its log: `docs\runs\3.0d\start_dryrun.log`. It must end with `DRY RUN: every check passed`.

## The start

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0d

What it does: `teacher\train\start30.py` checks again and copies 3.0c's end (`data\runs\start_30c_end`: policy.pt, opt.pt,
metrics.jsonl, snapshots\) into `data\runs\duel_gru_3_0d`, writes `checks.json` there; the trainer starts hidden on the settings'
cores (`trainer_cpu_mask`), its log `data\runs\duel_gru_3_0d\trainer.log`; then `tools\run\reaper.py` starts hidden (pythonw)
beside it, watching the trainer's process. When the trainer ends, the reaper gives the run's checks (the end check) up to 150
minutes to finish and then stops anything left that names the run's folder (its log: `data\runs\duel_gru_3_0d\watch\reaper.log`).
The script's log: `docs\runs\3.0d\start.log`.

The run's values: the settings file `settings\train30.toml` (3.0c's), with `run.toml`'s `[settings]` (the part on, cost 0.01,
the holding places out, the item picker not held) and its two schedules (the dice memory 0 to 127 ms over updates 0 to 25; the
item picker's fight pay 0 to 1 over updates 0 to 10). The trainer prints every value at its start (`3.0d: ...` line).

## The stop

    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0d -DryRun     # what would be stopped
    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0d             # stops the trainer, its workers, its launcher

The reaper then ends the rest as above.

## What the checks do and do not do yet

Every 20 updates and at the end: 200 games on the ten maps against 3.0c's end (`data\runs\start_30c_end\policy.pt`, label
`control_30c_end`). **2.2e's end every fourth check is not wired**: the run file's `[checks]` names one control; it needs a second
control and its period in `[checks]` (settings30.run_file, checks_json) and `checks\trainer_entry.py` playing both on those checks.
**A 3.0d save is not yet played right by the checks**: the checks' player (`teacher\policy.py`, numpy) has no movement-and-aim part,
no dice memory and no holding-place mask (see the build's report, W-059 stage 2a). Until that is built, a check of a 3.0d save
plays it without them.
