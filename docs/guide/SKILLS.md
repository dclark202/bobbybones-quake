# The skills

Claude Code skills in `.claude/skills/`. The work on this repository runs on them: each holds how one job is done, and is corrected when the job
goes wrong. They keep each other in step: `design-run` reads the history, `review-run` writes it, `sync` checks both.

    sync  ->  design-run  ->  run  ->  review-run  ->  sync

| Skill | For |
|---|---|
| `design-run` | The design of a main run or a side run (an exploiter, a test), from the history to a decided card |
| `run` | Starting, watching, stopping and closing a run; the 7am and 7pm reports |
| `review-run` | What a run showed, written into its card, `docs/HISTORY.md` and the principles |
| `sync` | Pages, skills, history and code agreeing; the purge of what is finished with. Its script: `tools/sync/drift.py` |
| `ask-owner` | Putting a question, a decision or a report to the owner |
| `add-input` | Anything he is told: fair, right on every map, tested, switched on |
| `outside-review` | A review by another model: the prompt, and testing its claims |
| `playtest-server` | A local, unlisted server with a saved network to play against |
| `release-weights` | Publishing a run's network as a GitHub release |

Every skill ends with the files it describes and when it was last checked against them. `drift.py` reports a skill whose files changed since.
