# The sessions' checklists (skills)

Claude Code skills in `.claude/skills/`: each is a fixed list of steps around scripts that exist, for a session working in this
repository. None decides anything; each acts only on the owner's word and says what it never does.

| Skill | For | Its scripts |
|---|---|---|
| `playtest-server` | Starting, checking and stopping a local, unlisted play-test server on this PC with a saved network | `server/start.sh`, `server/checks.sh` (the image's three checks: settings, inputs, a game against the game's bot; pass or fail each), `server/stop.sh` (stops only a container `server/start.sh` started; kept, never removed) |
| `monitor-run` | Watching a running training run in a session's chat. The owner opens a session and types **`monitor 3.0e`** (the run's folder under `docs/runs/`). The session posts what the tools print: the start, every check's record and win rate at once ("MAJOR: under 40%" when it is), any flag, traceback, stall, nan, tripped alarm or lost trainer at once, a line an hour, a morning report, the run's end. It never stops, starts or changes anything | `tools/run/watch.py --run <run>` (waits for the next event, says each once; its state in `data/runs/_watch/<run>.json`), `tools/run/report.py --run <run> --event <EVENT>` (the text to post; `--log` appends it to `docs/runs/<run>/MONITOR.md`) |
| `release-weights` | Publishing one named run's network and the game data as a GitHub release (not every version is released) | `tools/release/pack.py --run <run>` (the two downloads and their sha256 lists, read from `docs/runs/<run>/run.toml`) |
