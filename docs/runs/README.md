# Runs

One folder a run: `docs/runs/<run>/`. A run on the carried trainer has its own file `run.toml` (its name, start folder, most
updates, stop time, its own settings and schedules; `_template30/run.toml` is the template), its card, its start page `START.md`,
and the start script's logs (`start.log`, `start_dryrun.log`). The run's own folder, with its saves, records and checks, is
`data/runs/<name>/`, outside git. `3.0c/` holds the records of 3.0c, which ran in the first repository; its scripts stayed there.

## Start and stop

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run <run> [-DryRun]
    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run <run> [-DryRun]
    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run <run> -Resume     # a stopped run continues from its last save (3.0d/START.md)

Only on the owner's word (CLAUDE.md rules 17 and 18). The start script runs `teacher/train/start30.py`'s checks, then starts the
trainer hidden on the settings' cores and the reaper beside it.

## A run's helpers end with it (owner 2026-12-07)

The start script launches `tools/run/reaper.py` hidden (`pythonw`), right after the trainer:

    pythonw tools/run/reaper.py data/runs/<name> --trainer-pid <trainer>

It takes `--helper <pid>` (stopped as soon as the trainer exits) and `--finishing <pid>` (given up to `--end-grace` minutes, 150 by
default, to end on its own) for a run that has such helpers. When the trainer's process exits, it stops the helpers, treats every
check the trainer started (`checks.trainer_entry` naming the run's folder, the end check among them) as finishing, and then stops every
process left whose command line names the run's folder or its log: a monitoring session's `tail -f`, a wait loop, a stray helper.
Each step goes to `data/runs/<name>/watch/reaper.log`. A helper should still end itself after its end work; the reaper is the
guarantee, not the excuse.
