---
name: run
description: Start, watch, stop, resume or close a training run of this repository, main line or side run - "start it", "monitor <run>", "how is it going", "stop it", "close it". The mechanical steps and the 7am and 7pm reports. Not the design (design-run) and not the verdict (review-run).
---

# A training run: start, watch, stop, close

`<run>` is the folder under `docs/runs/` (`3.1a`, `ex_3.0_3`); its data is `data/runs/<its name>` (`run.toml` `[run] name`). Commands from the
repository's root, on `main`, with `.venv/bin/python` as `python`.

## The owner's standing plan

- **Start when ready.** A run he decided and told you to build starts as soon as its pre-start passes, without asking again. Stop and report
  instead when a test fails, a check is under 40% and the card does not expect it, or the build does other than the card.
- **He hears**, in the main chat only: a report at 7am and one at 7pm, the end report, and a run that has died. Nothing else: no line for a
  check, a quiet hour or an alarm judged known. A check under 40% goes in the next report, flagged.
- **One light agent watches each run** (below): it reads what numbers alone do not say, against the card. Keep it cheap; do not dwell on it.
- **Tests for a run he decided** (the pre-start, two updates at full size, the 200-game check) are run without asking, when nothing trains. Never
  beside a running run. Only those three: any other game, probe or measurement needs his word first, also when the machine is idle (12-22).
- **Nobody stops a run but him.** Not for a bad check, not for an alarm.
- **The running run has the machine, but for four cores that are always his.** The training holds the 8 fast cores (0 to 7), a check 8 of the others
  (8 to 15), and 16 to 19 stay free for his own work (`checks/trainer_entry.py` `OWNER_CORES`; `tests/run_tools/test_check_cores.py`). No build, test, game or
  measurement beside the run without his word; one he allows goes on 16 to 19 (`taskset -c 16-19`).
- **Nothing is left running** when a run ends.

## Start

1. The card (`docs/runs/<run>/CARD.md`; the first three exploiters' are in `docs/exploiters/`) is decided, and his go is in `WORKLOG.csv`. A question
   or another session's message is not a go.
2. The cores: `python -m tests.run_tools.test_check_cores` passes, and `procs` in `run.toml` is 8 or not named.
   `python tools/sync/drift.py` and `python tools/sync/drift.py --card <run>`: no fault. A fault is put right first (skill `sync`). What the second lists as "in
   the start save" is read from the save by the run's start test.
3. `docs/runs/<run>/tools.toml`: the replays (`[[prestart.replay]]`), the numbers (`[readout]`), the alarms (`[[monitor.alarm]]`, from the card's
   "what would show it wrong"), `hourly_minutes = 0`, the desktop
   widget's words (`[widget]` about, against). Missing parts: say which; do not invent them.
4. The pre-start, over an hour, in the background; it refuses while any run is going:

       python tools/run/prestart.py --run <run> --dry      # what it will do
       python tools/run/prestart.py --run <run>            # the replays, the dry run, two updates at full size, the 200-game check

   Results: `docs/runs/<run>/pre_start/<stamp>/accept_tests_summary.txt`. It makes its reference copies in a temporary folder and takes them away.
5. Every path in the card's "What the monitoring session reads" holds a number:
   `python tools/run/readout.py --run <run> --folder data/runs/<name>_accept_<stamp> --paths` (`--check u<n>` for a check's).
6. Set `until` in `run.toml` (`"YYYY-MM-DD HH:MM"`, local) and commit it with every change to the code: the run trains from a frozen copy of
   `HEAD` in `data/run_code/<run>` (`tools/run/frozen.py`), and the start is refused while something is not committed or the drift check finds a fault.
7. `bash tools/train30_start.sh -Run <run> -DryRun` ends with `DRY RUN: every check passed`; then `bash tools/train30_start.sh -Run <run>`. The time is the
   `trainer started` line of `docs/runs/<run>/start.log`.
8. Record: the `WORKLOG.csv` row (kind `run`, status `running`, with `tools/sync/worklog.py` (skill `sync`); not in git), and in one commit `STATE.md`'s "Running" row, the run's row in `docs/HISTORY.md`, the
   card's Status, `run.toml`, the pre-start files (`git add -f` for `.log`).
9. Start watching (below). Tell him the start time. Do not wait for the first update.

## Watch

1. Alarms already on from the start, or explained by the design: raise their mark in `tools.toml` to the level where they matter again, with the
   reason beside it. Drain old events: `python tools/run/watch.py --run <run> --once` until `NOTHING DUE`.
2. `bash tools/run/quiet_watch.sh <run>` in the background. It logs the checks and wakes the session for anything else. Do not poll it. Start it again
   after each event until the run's end.
3. On an event, a light subagent (the Agent tool, Sonnet at low effort) reads it against the card and writes a few lines with
   `tools/run/report.py --run <run> --append-note <file> --event <EVENT>` to `docs/runs/<run>/MONITOR.md`. The session says nothing in the chat,
   unless the run has died.
4. Two one-time wake-ups in this session, 7am and 7pm, set again each time. **The report:** every check so far (record, win rate), then the card's
   "What the monitoring session reads", item by item: the number, where it was, as expected or not, or "cannot be read". Numbers come from
   `tools/run/readout.py` only. Flag any check under 40%. Say what moved and what did not, using the agent's notes in `MONITOR.md`; no verdict, no next design.

Asked how it is going between reports: answer from `tools/run/readout.py`, read-only.

## Stop, resume

Only on his word for this run.

- Stop: `bash tools/train30_stop.sh -Run <run> -DryRun`, then without `-DryRun`. Its checks finish; the reaper ends the rest.
  The script leaves `data/runs/_watch/<run>.stopped`, which the desktop widget (`tools/widget/`) reads: "Stopped", not "Failed".
- Resume: `bash tools/train30_start.sh -Run <run> -Resume`, `until` at least an hour away. It goes on with the run's own frozen copy and takes only `run.toml`
  from this folder. ex_3.0_3 and older runs have no copy: the script says how to make one from the commit.
- Record: the `WORKLOG.csv` row, `STATE.md`, the card's Status.

## Close, unasked, when it has ended

1. The watcher and the wake-ups gone; the trainer and its helpers gone (`data/runs/<name>/watch/reaper.log`: "nothing of the run is left"). Stop only this run's own
   processes.
2. A side run's end save copied to `data/exploiters/<run>/policy.pt`, and any check's save worth keeping beside it.
3. The review: skill `review-run`. It writes the card's Result, `docs/HISTORY.md` and the principles.
4. `STATE.md` committed, and the `WORKLOG.csv` row (not in git).
5. The full report to the owner.
6. What the run left on disk, with sizes, for the purge list (skill `sync`). This skill deletes nothing.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: checks/trainer_entry.py, tools/run/frozen.py, tools/run/prestart.py, tools/run/readout.py, tools/run/watch.py, tools/run/quiet_watch.sh, tools/run/reaper.py, tools/train30_start.sh, tools/train30_stop.sh, tools/widget/status.py, docs/runs/README.md
Checked: 2026-12-22 18:02
