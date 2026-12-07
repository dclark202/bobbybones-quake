# Runs

One folder a run: `docs/runs/<run>/`, with its card, build notes, start script, monitoring brief, report and `PLAYED.md`.

## A run's helpers end with it (owner 2026-12-07)

Every start script launches `tools/run/reaper.py` hidden (`pythonw`), right after the trainer and its helpers:

    pythonw tools/run/reaper.py data/sim_runs/<run> --trainer-pid <trainer> --finishing <watcher> --helper <ramp> --helper <self-play logger>

When the trainer's process exits, it stops every `--helper` at once and gives every `--finishing` helper (the watcher, which plays the end
check) up to 150 minutes to end on its own. Then it stops every process left whose command line names the run's folder or its log: a
monitoring session's `tail -f`, a wait loop, a stray helper. Each step goes to `data/sim_runs/<run>/watch/reaper.log`.
A helper should still end itself after its end work (3.0c's ramp and self-play logger did not, and ran on after the trainer); the
reaper is the guarantee, not the excuse. A start script's dry run checks the reaper starts and its log opens.
