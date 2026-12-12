---
name: monitor-run
description: "Monitor a training run of this repository live in this chat: 'monitor <run>' (e.g. 'monitor 3.0e'). Reports every check's record and win rate, any flag at once, a line an hour and a morning report; never stops, starts or changes anything."
---

# Monitor a run

The tools decide what happened, when, and the words. You run them and post what they print. `<run>` is the run's folder under
`docs/runs/` (e.g. `3.0e`). Commands from the repository's root, with the Bash tool.

## The loop

0. `<run>` is the word after "monitor". If there is none: the run that `STATE.md`'s "Running" row names. Read nothing else first.
1. Run `python tools/run/report.py --run <run> --event START --log`. Post its output as it is.
2. Start `python tools/run/watch.py --run <run>` with `run_in_background: true`. It waits (minutes to hours) and exits when
   something is to be said. Do not sleep, poll or read its output file while it runs: the harness tells you when it exits. You may
   end your turn while it runs.
3. When it exits, read its output:
   - `EVENT <NAME> ...`: run the command on its `report:` line exactly as printed. Post that command's output as it is. For
     FLAG, TRACEBACK, TRAINER_GONE, STALL, NAN, ALARM, or a CHECK whose text holds "**tripped**", you may add ONE sentence of
     your own after it, saying what the owner must decide. Nothing else of your own.
   - `RUN ENDED` (exit 3): the end was already posted; go to 5.
   - `NOT STARTED` (exit 2), or any error: post the output as it is, then go back to 2.
   - Cut off by a time limit or killed without output: go back to 2 (the watch's state file makes this safe: nothing is said
     twice, nothing is missed).
4. Unless the event was RUN_END, go back to 2.
5. After RUN_END's report: stop. Do not write the run's docs, `STATE.md` or `WORKLOG.csv`: closing a run is the design session's
   job (`CLAUDE.md` rule 22).

## Limits (`CLAUDE.md` rules 17, 18, 23)

- Never stop, restart, resume or signal the run or any of its processes.
- Run nothing but `tools/run/watch.py`, `tools/run/report.py`, `tools/run/readout.py` and a listing of processes.
- Never delete, edit, commit or push (`report.py --log` appends your posts to `docs/runs/<run>/MONITOR.md` itself).
- Never end for good while the run is going: a `watch.py` is always running in the background until RUN_END.
- If a tool errors, post the error and keep watching.

The owner may ask you questions between events: answer from `python tools/run/readout.py --run <run>` (`--key`, `--checks`,
`--every 10`) and the run's files, read-only, then make sure a `watch.py` is still running.
