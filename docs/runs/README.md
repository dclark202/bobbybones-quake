# Runs

One folder a run: `docs/runs/<run>/`. A run on the carried trainer has its own file `run.toml` (its name, start folder, most
updates, stop time, its own settings and schedules; `_template30/run.toml` is the template), its card, its start page `START.md`,
and the start script's logs (`start.log`, `start_dryrun.log`). The run's own folder, with its saves, records and checks, is
`data/runs/<name>/`, outside git. `3.0c/` holds the records of 3.0c, which ran in the first repository; its scripts stayed there.

The card is `CARD.md` in the run's folder, from `_template30/CARD.md`: the whole design, and the result when it ends (the first three
exploiters' cards are in `docs/exploiters/`). What every run showed, in a line: `docs/HISTORY.md`.

## Start and stop

    bash tools/train30_start.sh -Run <run> [-DryRun]
    bash tools/train30_stop.sh -Run <run> [-DryRun]
    bash tools/train30_start.sh -Run <run> -Resume     # a stopped run continues from its last save

Only on the owner's word; the steps around them are the skill `run` (`.claude/skills/run/SKILL.md`). The start script runs
`teacher/train/start30.py`'s checks, then starts the trainer on the settings' cores and the reaper beside it. (On Windows:
`tools/train30_start.ps1` and `tools/train30_stop.ps1` with the same switches.)

## A run's helpers end with it (owner 2026-12-07)

The start script launches `tools/run/reaper.py`, with no window, right after the trainer:

    python tools/run/reaper.py data/runs/<name> --trainer-pid <trainer>

It takes `--helper <pid>` (stopped as soon as the trainer exits) and `--finishing <pid>` (given up to `--end-grace` minutes, 150 by
default, to end on its own) for a run that has such helpers. When the trainer's process exits, it stops the helpers, treats every
check the trainer started (`checks.trainer_entry` naming the run's folder, the end check among them) as finishing, and then stops every
process left whose command line names the run's folder or its log: a monitoring session's `tail -f`, a wait loop, a stray helper.
Each step goes to `data/runs/<name>/watch/reaper.log`. A helper should still end itself after its end work; the reaper is the
guarantee, not the excuse.

## The run tools (W-135): before, during and after a run

    python tools/run/prestart.py --run <run> [--skip-check] [--dry]       # rule 20's three tests and the start save's check
    python tools/run/readout.py --run <run> [--every N] [--key] [--checks]  # the run's numbers, read-only
    python tools/run/readout.py --run <run> --paths | --path <p> [<p> ...]   # any number by its path (the card's section)
    python tools/run/watch.py --run <run> [--once]                         # waits for the next event worth saying, prints it
    python tools/run/report.py --run <run> --event <EVENT> [--check u<n>]   # the text to post for it
    python tools/run/report.py --run <run> --append-note <file> [--event <EVENT>]   # the session's own reading, to MONITOR.md

What each reads beside `run.toml`: `docs/runs/<run>/tools.toml` (`[[prestart.replay]]` the run's "off = identical" replays,
`[readout]` the numbers it turns on, `[monitor]` what to expect, the card's "shown wrong by" lines as `[[monitor.alarm]]` entries the
tools compare themselves (or plain `wrong_if` strings), the hourly line (off: `hourly_minutes = 0`) and the morning report's time; the format is in
`tools/run/runfiles.py`'s head). The trainer never reads it (it refuses any other table in `run.toml`). `prestart.py` writes its
results to `docs/runs/<run>/pre_start/<stamp>/` and never starts the run; its two-update test starts through the start script's
`-RunFile` and `-LogFile`. `watch.py` keeps what it already said in `data/runs/_watch/<run>.json` (outside git, outside the run
folder). `quiet_watch.sh <run>` runs it again after each check, so that a session wakes only for what cannot wait. The steps around a
run, in order: `.claude/skills/run/SKILL.md`.

## The card's section for the monitoring session (W-141)

Every card carries, before a go, a section titled "What the monitoring session reads", near its end (3.0e's is the first). It is a
plain list written from the card's own content, never new aims: for each thing the card hopes or fears (its aim, each change with a
visible effect, every hand-set line with its "shown wrong by", every weakness, the win rate against the control over the checks), one
line: what to look at; the readout paths that hold it, each in backticks (in that section a span in backticks is a readout path and
nothing else; a path starting "summary." is a check's, "{he,opponent}" reads his seat | the control's); and what the card expects,
in its words, and by when. Where no readout holds it, the line says "no number: cannot be read". The paths are listed with
`python tools/run/readout.py --run <run> --paths` (`--check u<n>` for a check's) and read with `--path <p> [<p> ...]`;
`tests/run_tools/test_card_reads.py` checks 3.0e's. The 7am and 7pm reports read the card against the numbers through it.
