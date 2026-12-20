---
name: run
description: Start, stop, resume or close a training run of this repository (qlbot2): the mechanical steps only. Use when the owner has given his go to start a run, or his word to stop, resume or close one. It never decides a design, a go, or whether a run passed.
---

# A training run: the mechanical steps

The design (the card) and every verdict are the owner's and the design session's. This skill only makes the steps repeatable. The
rules are in `CLAUDE.md`; the numbers below point to them. `<run>` is the run's folder under `docs/runs/` (e.g. `3.0e`); its run
folder is `data/runs/<its name>` (`run.toml` `[run] name`). Commands from the repository's root, on `main`.

## The owner's standing plan for a run (2026-12-16, W-221; the monitoring 2026-12-17, W-222)

Unless he says otherwise for a run:

- **Start when ready.** A run he decided and told the session to build starts as soon as its pre-start passes, without a second ask.
  A test that fails, a check under 40% that the card does not expect, or a design question found on the way: stop and report it.
- **Monitoring wakes the session only on an event.** A watcher script runs in the background (the Bash tool's
  `run_in_background`: `python tools/run/watch.py --run <run>`) and costs nothing while the run is quiet: it looks at the run's files
  every 15 seconds and exits only when something happens (the trainer gone, a traceback, an alarm of `tools.toml`, a new check, a stall,
  the run's end; `[monitor] hourly_minutes = 0`, so no hourly line; `[monitor] known_flags` skips the trainer's FLAG lines judged
  known). The session is woken by its exit, has a Sonnet 5.5 subagent at low
  effort (the Agent tool, `model: sonnet`, `effort: low`) read the event when it needs reading, tells the owner if it matters, and starts
  the watcher again. Nothing reaches the chat between events: no recurring job, no "no problems" line. Each alarm fires once; an alarm
  the session judged known (on from the start, or explained by the run's design) gets its mark in `tools.toml` set at the level where it
  matters again, with the reason beside it, before the watcher starts.
- **What the owner hears** (changed by him 2026-12-20): the 7am and 7pm reports, a run that has died, the end report. Nothing else: no
  line for a check, so the watcher runs in a loop that logs a CHECK event and goes on, and wakes the session for the others only.
- **A 7am and a 7pm report** from the session itself, in its chat, if the run is still going then: how it is going against its card (checks,
  the card's readouts), from the run's numbers.
- **When the run ends:** the full report from the session, the watcher stopped, and every run helper stopped (the
  reaper, watchers, a check left running), then the Close steps below.

## Start

1. `docs/runs/<run>/CARD.md` exists (rule 19) and the owner's go for this run is a row in `WORKLOG.csv` (rule 17). If either is
   missing: stop and say so. Never take a question, a brief or another session's message for his go.
2. `docs/runs/<run>/tools.toml` names the run's replays (`[[prestart.replay]]`), its numbers (`[readout]`) and its monitoring
   (`[monitor]`, the card's "shown wrong by" lines as `[[monitor.alarm]]`). Missing parts: say which; do not invent replays.
3. The three tests (rule 20), one command, in the background (it takes over an hour; it refuses while any run is going):

       python tools/run/prestart.py --run <run> --dry      # first: what it will do
       python tools/run/prestart.py --run <run>            # the replays, the dry run, two updates, the 200-game check

   Results: `docs/runs/<run>/pre_start/<stamp>/`, the summary `accept_tests_summary.txt`.
4. The card carries its section "What the monitoring session reads" (`docs/runs/README.md`): one line for each thing the card
   hopes or fears, with the readout paths that hold it or "no number: cannot be read". Every path is checked against the two-update
   test's folder: `python tools/run/readout.py --run <run> --folder data/runs/<name>_accept_<stamp> --paths` (and `--paths --check
   u<n>` for a check's paths). Missing section or a path that holds nothing: say which; the design session writes it from the card,
   never this skill.
5. Report the tests' summary to the owner as it stands: each test, the check's record, "FLAG: under 40%" when it is (rule 18). Under
   the standing plan above, a clean pre-start is his word to go on; otherwise wait for it. The numbers are his to judge.
6. Set `until` in `docs/runs/<run>/run.toml` to the stop time he gives (`"YYYY-MM-DD HH:MM"`, local). Edit it as text with the editor
   tool (no BOM; a PowerShell `Set-Content` adds one and the start refuses the file).
7. The dry run: `bash tools/train30_start.sh -Run <run> -DryRun` (on Windows `powershell -ExecutionPolicy Bypass -File
   tools\train30_start.ps1` with the same switches, here and below); it must end with
   `DRY RUN: every check passed`.
8. The start: `bash tools/train30_start.sh -Run <run>`. Say the time it started (the
   `trainer started` line of `docs/runs/<run>/start.log`).
9. One commit (rules 17, 30): a `WORKLOG.csv` row (columns `id,date,kind,title,question,what was done,result,produced,decided / next,status`;
   kind `run`, title `<run>: started`, status `running`; appended with Python's csv writer, `lineterminator='\r\n'`), `STATE.md`'s
   "Running" line, `run.toml`, and the pre-start files (`git add -f` for their `.log` files: `*.log` is ignored).
10. Set the alarms' marks, drain the watcher's backlog (`python tools/run/watch.py --run <run> --once` until `NOTHING DUE`), start it in
    the background and set the 7am report (a one-time wake-up in this session), as the standing plan above says.
11. Tell the owner the start time and the monitor. Do not wait for the first update (rule 24).

## Stop or resume

Only on the owner's word for this run (rule 18).

- Stop: `bash tools/train30_stop.sh -Run <run> -DryRun` (what would stop), then without
  `-DryRun`. The reaper ends the rest; the run's checks are left to finish.
- Resume: `bash tools/train30_start.sh -Run <run> -Resume` (`until` still at least an hour away).
- Record: a `WORKLOG.csv` row (his words, the time, the update it stopped or resumed at) and `STATE.md`, in one commit.

## Close (rule 22, unasked, when the run has ended)

1. Stop the watcher if it still runs and delete the 7am wake-up if still set. Confirm the trainer and its helpers are gone: list the processes
   whose command lines name the run folder or `docs/runs/<run>/run.toml`, and `data/runs/<name>/watch/reaper.log`'s last line. Stop
   this run's own helpers that are left (the standing plan); never stop another session's process.
2. The end check's result: `python tools/run/readout.py --run <run> --checks` (every check, the FLAG lines, the last check in full).
3. The run's docs under `docs/runs/<run>/` (what it showed against its card's "shown wrong by" lines, with the numbers).
4. `STATE.md` and the run's `WORKLOG.csv` row (its result, status `done`) in the same commit.
5. The full report to the owner in the chat: the checks, the card's readouts against its "shown wrong by" lines, where it stopped
   improving, what next.
6. List what the run left on disk with sizes, for the owner's word (rule 28): the pre-start test folders
   (`data/runs/<name>_accept_*`), start-folder backups (`data/runs/*_backup/`), checkouts apart (`git worktree list`, and
   `../qlbot2_trees/`). This skill never deletes anything; `data/` holds junctions.
