# State

What is true now, on one page. It changes in the same commit as the thing it describes; what is over is deleted from here (`docs/HISTORY.md` and
`WORKLOG.csv` keep it). Last updated: 2026-12-22.

**The goal of 3.1** (the owner, 2026-12-20, W-254): prepare for the meld. Several weapons in use, reasonable limits on his aim, and "avoid" as a
strategy that works. Until then the network stays the old stack with parts added. Then the meld, 4.0, retrains it as one network.

## Now

| | |
|---|---|
| **Running** | Nothing. The last: ex_3.0_3, the rocket exploiter, stopped by the owner on 2026-12-22 after update 271, a success: `docs/runs/ex_3.0_3/RESULT.md` |
| **Next** | **3.1a**, the next main line, with the exploiters in his league: `docs/runs/3.1a/CARD.md`, a draft; its open points are on its first page. Before its build: the repository's clean-up, `CLEANUP_TODO.md` |
| **Waiting on the owner** | 3.1a's open points, and the clean-up's go. For 4.0, the approval of `docs/design/BRAIN.md`, `HEAD.md`, `HANDS.md` and `CRITIC.md` (W-113, W-114); no network code for it before that |
| **The machine** | Linux (CachyOS), 62 GB of memory, one 16 GB graphics card. The trainer with a check beside it fills the memory: no second job beside a run without the owner's word |

## The networks

| | |
|---|---|
| **Best main line** | **3.0d's end**: `data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`. The control of every run since, and the public bot. The meld's teacher is whatever network ends generation 3 (owner, 12-20). 93.5% of his frags are the lightning gun's |
| **Lightning exploiter** | 3.0d's end, the same file |
| **Rail exploiter** | ex_3.0_2 at update 260: `data/exploiters/ex_3.0_2/policy_u260.pt`. 117-83 against 3.0d's end, 94% of his frags the rail's |
| **Rocket exploiter** | ex_3.0_3 at update 271: `data/exploiters/ex_3.0_3/policy.pt`. 122-78 against 3.0d's end at update 260, 97% of his frags the rockets' |

What every run showed: `docs/HISTORY.md`.

## Servers

| | |
|---|---|
| **Public** | One server, US Chicago. Live since 2026-12-20 06:31 UTC: image `qlbot:7756e8f`, branch `server-version`. 3.0d by default; `!version rg` is the rail player, shown as 3.0-rg and never rated. How it is run: the private skill `public-server` |
| **Not the same as `main`** | The server's branch has none of the corrected maps and inputs (W-234 to W-244), and `main` has none of the server's fixes (W-229 to W-243). Nothing trains, so they can be merged now (`CLEANUP_TODO.md`, step 1); live on the owner's word |
| **Local play test** | None running. The last: `qlduel_ex303`, ex_3.0_3 at update 177 (`docs/runs/ex_3.0_3/server/SERVER.md`). He is too slow for the four free cores beside a run until the server's trims are in `main`. Skill: `playtest-server` |

## The game in force

| | |
|---|---|
| **Settings** | `settings/game.toml`, one file for training, checks and server. The trainer's: `settings/train30.toml`, and each run's `run.toml` |
| **Hand and eyes** | `aim_1.0`: reaction 100 ms, 175 ms to notice, the mouse pad 600 degrees, turn cap 1,200 degrees a second (`docs/runs/3.0c/CARD.md`) |
| **Keys** | Every 25 ms; every finger held at least 100 ms, the fire finger too |
| **Rounds** | 75% whole games, 25% starts from recorded moments |
| **Maps** | The ten duel maps |
| **What he reads, does and is paid** | `SPEC.md`, written from the code |

## The network's shape

| Part | Today | Decided for the meld (4.0) |
|---|---|---|
| Brain | 256, trained on the simulator's truth | 512, reads rows and the game's events, forecasts the next |
| Head | Item picker 256, a fight lever and a plan's pull, summed | One network of 1024, 5 times a second, gives each item and the enemy a share of its attention |
| Hands | 512, a movement network, a part for movement and aim, weapon rows with a last layer for each weapon | 512, 40 times a second, body, weapon, aim and fire as one chain |
| Critic | Value outputs that read what he senses | Its own network, sees the truth, training only |

## Where things are

| | |
|---|---|
| Runs | Cards and files `docs/runs/<run>/` (the first three exploiters' cards `docs/exploiters/`); data `data/runs/`, outside git |
| Design | `docs/design/`: the principles, one page a part, the meld, the long-term plan for strategy (`STRATEGY_PLAN.md`) |
| Built differently from what was asked | `DEVIATIONS.md` |
| Open work | `BACKLOG.md` |
| The first repository | `../BobbyBones`, read-only context. Its history: `git show legacy-final:docs/HISTORY.md` |
| Public | `github.com/dclark202/bobbybones-quake` `main` is this repository: every push is public. Release `3.0d` is the latest |
