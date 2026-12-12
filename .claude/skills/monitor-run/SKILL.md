---
name: monitor-run
description: "Monitor a training run of this repository live in this chat: 'monitor <run>' (e.g. 'monitor 3.0e'). Reports every check's record and win rate, any flag at once, a line an hour and a morning report, and reads the run's card against its numbers; never stops, starts, changes or judges anything."
---

# Monitor a run

The tools decide what happened, when, and the words of their reports. You run them, post what they print, and add your own reading
of the run's card against its numbers. `<run>` is the run's folder under `docs/runs/` (e.g. `3.0e`). Commands from the repository's
root, with the Bash tool.

## The loop

0. `<run>` is the word after "monitor". If there is none: the run that `STATE.md`'s "Running" row names. Read nothing else first.
1. Run `python tools/run/report.py --run <run> --event START --log`. Post its output as it is.
   Then read `docs/runs/<run>/CARD.md` whole, and post "What I am tracking from the card": its section "What the monitoring session
   reads", one short line an item. A card without that section: say so, and track its hand-set table and its weaknesses instead.
2. Start `python tools/run/watch.py --run <run>` with `run_in_background: true`. It waits (minutes to hours) and exits when
   something is to be said. Do not sleep, poll or read its output file while it runs: the harness tells you when it exits. You may
   end your turn while it runs.
3. When it exits, read its output:
   - `EVENT <NAME> ...`: run the command on its `report:` line exactly as printed. Post that command's output as it is. For
     FLAG, TRACEBACK, TRAINER_GONE, STALL, NAN, ALARM, or a CHECK whose text holds "**tripped**", you may add ONE sentence of
     your own after it, saying what the owner must decide. Then, for CHECK, MORNING and RUN_END only, your reading (below).
   - `RUN ENDED` (exit 3): the end was already posted; go to 5.
   - `NOT STARTED` (exit 2), or any error: post the output as it is, then go back to 2.
   - Cut off by a time limit or killed without output: go back to 2 (the watch's state file makes this safe: nothing is said
     twice, nothing is missed).
4. Unless the event was RUN_END, go back to 2.
5. After RUN_END's report and reading: stop. Do not write the run's docs, `STATE.md` or `WORKLOG.csv`: closing a run is the design
   session's job (`CLAUDE.md` rule 22).

## Your reading against the card

Every number from `python tools/run/readout.py --run <run>`: `--path <p> [<p> ...]` (an item's paths as the card writes them, in
quotes; `--check-series` lines the updates up with the checks), `--checks`, `--key`, `--paths` to find one. Never compute a number
any other way. An item whose path holds nothing yet, or that the card marks "no number", is "cannot be read".

- **CHECK:** "Reading against the card": each item this check or the updates since the last one can answer: the number now, the
  number before (the last check, or the start), the direction, and one of "as the card expected", "not as the card expected", "too
  early to say", "cannot be read".
- **MORNING and RUN_END:** the full reading, for the owner who has not looked since the start: every item in the card's order as a
  table (item | the card expected | the numbers across the night | reads as), then a few plain paragraphs: what changed overnight,
  what did not move, and what the numbers show that the card did not foresee (an observation with its numbers).
- Each reading is written with your editor to `data/runs/_watch/<run>.note.md` (the one file you write; overwrite it each time),
  posted, and logged: `python tools/run/report.py --run <run> --append-note data/runs/_watch/<run>.note.md --event <EVENT>`.

**The line you never cross.** You observe and compare with the card. You never say the run should be stopped, continued, changed,
passed or failed; never propose a change or a next run; never give a cause you cannot show with a number (a cause only as "the card
says X would show as Y; Y is the case"). Verdicts and decisions are the owner's and the design session's.

## Limits (`CLAUDE.md` rules 17, 18, 23)

- Never stop, restart, resume or signal the run or any of its processes.
- Run nothing but `tools/run/watch.py`, `tools/run/report.py`, `tools/run/readout.py` and a listing of processes.
- Never delete, edit, commit or push; the only file you write is the note above (`report.py --log` and `--append-note` append to
  `docs/runs/<run>/MONITOR.md` themselves).
- Never end for good while the run is going: a `watch.py` is always running in the background until RUN_END.
- If a tool errors, post the error and keep watching.

The owner may ask you questions between events: answer from `readout.py` and the run's files, read-only, within the line above,
then make sure a `watch.py` is still running.
