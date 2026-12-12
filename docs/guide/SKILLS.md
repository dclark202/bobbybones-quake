# The sessions' checklists (skills)

Claude Code skills in `.claude/skills/`: each is a fixed list of steps around scripts that exist, for a session working in this
repository. None decides anything; each acts only on the owner's word and says what it never does.

| Skill | For | Its scripts |
|---|---|---|
| `playtest-server` | Starting, checking and stopping a local, unlisted play-test server on this PC with a saved network | `server/start.sh`, `server/checks.sh` (the image's three checks: settings, inputs, a game against the game's bot; pass or fail each), `server/stop.sh` (stops only a container `server/start.sh` started; kept, never removed) |
| `release-weights` | Publishing one named run's network and the game data as a GitHub release (not every version is released) | `tools/release/pack.py --run <run>` (the two downloads and their sha256 lists, read from `docs/runs/<run>/run.toml`) |
