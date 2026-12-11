# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-11.

## Now

| | |
|---|---|
| **Running** | Nothing. **3.0d** is closed (owner 12-09, W-078). It ran 2026-12-08 20:17 to 2026-12-09 06:23 (`WORKLOG.csv` W-075, W-076): 100 updates, no errors, everything of the run stopped. Its end save: `data/runs/duel_gru_3_0d/policy.pt`. Against 3.0c's end (200 games): update 20 81-119, 40 128-72, 60 159-41, 80 164-36, 100 172-28 (86.0%, frag share 68.3%). He chooses "the enemy" 12.1% of the time (3.8% for 3.0c's end), 19.0% when ahead on stack; the aim did not smooth: turn spread 5.30 (control 4.45), the view's change of speed 1.66 (1.26). The local play-test server of 3.0d's end is up (below) |
| **Server** | 3.0d's end on a local, unlisted play-test server (`WORKLOG.csv` W-081, `docs/runs/3.0d/server/SERVER.md`): container `qlduel_v30d` (image `qlbot:30d-6ff8ee7`), `connect 127.0.0.1:27970`, no password; mind view `http://localhost:8765/`, games site `http://localhost:8766/history/` (this container's own; `server/start.sh` starts neither since 12-10, W-112); stop: `docker stop qlduel_v30d`. Plays the save under its own block through this repository's game and network (0 differences in its settings; its inputs replayed equal to the bit); a real game against the Nightmare bot 14-2. Where it reads the real game differently from the simulator: `DEVIATIONS.md` 7 |
| **Next** | 3.0d's two end comparisons are played (`WORKLOG.csv` W-077, 200 games each against 3.0c's end): in 3.0c's own game 175-25 (87.5%, frag share 71.1%); each seat under its own settings 171-29 (85.5%, 69.2%). The aim shakes as much with fresh dice (turn spread 5.30 against 4.40; the view's change of speed 1.91 against 1.23). Found on the way: the run's five checks played 3.0d's seats with the free contact at 0 and weapon-own off, because the trainer's saves do not carry those two values and `checks/run.py` `seat_settings` falls back to off (`BACKLOG.md` B-11). The owner's play test of the aim is open. Then 3.1, the meld, with 3.0d's end as teacher: the brain, head, hands and critic pages come first. The hand (the shake) is the next thing to look at, on his word (`WORKLOG.csv` W-076) |
| **Being built** | **3.0e, built to ready-to-start, not started** (12-11, `WORKLOG.csv` W-119, W-123, W-126: change 18, the aim and the trigger that know the weapon in his hand (its row, the predicted aim point, the turn to come), and the clock of 120 updates; its card `docs/runs/3.0e/CARD.md`, how to start it `docs/runs/3.0e/START.md`, its start folder `data/runs/start_30e_from_30d`): games without lightning and plasma, lightning's damage pay on the points he deals, the fixed opponents, the weapon keys' mask, the leftover decay gone, the rocket inputs for an owned launcher, input list 30e (918: the eleven "weapon choice" inputs), own splash at the enemy's price, W-105's thin line for his shots and senses. The start, its `until` and the two updates at full size wait for the owner's word. Before it: the tree on `main` after W-073: 288 tracked files, 192 `.py`, 41,160 lines; `game/` (declares the 907 inputs the network reads), `teacher/` (the 3.0c-shape network and its trainer in `teacher/train/`, entry `trainer30.py`, loop `train_loop30.py`), `runtime/`, `checks/`, `tests/`, `tools/`. What was run before the start, with its logs: `docs/runs/3.0d/pre_start/` (`accept_*` is the last: the tests, the dry run, two updates at full size under the warm-up, the rebuilt start save 110-90 against the control). The trainer was accepted by running, not by an off = identical comparison (`DEVIATIONS.md` 3). A check beside the trainer peaked at 93.8 GB of the machine's 103.4 GB commit limit (W-072). **For 3.1, built 12-09 on the game side (tests in `tests/tables/`; none read by a network yet; the teacher's inputs proven unchanged by replay):** the spot facts, 24 facts for every standing point (`game/spot_facts.py`, W-095, W-098); the places drawn from them, 22 to 64 a map (`game/places.py`, W-104, W-107); the event list, 256 rows a seat (`game/events.py`, W-101); a belief and a route for every item (`game/item_rows.py`, W-102); one perception shared by the two (W-108); the engine's map-loading fault fixed in source (`game/engine/sim_api.c`, W-103; the library not yet replaced); a check's seats play the target rules they trained with (`checks/run.py`, W-089). **Waiting:** the point trace for the student's senses and the instant shots (W-105); the changes from Gemini's review |
| **Waiting on the owner** | **Six decisions from Gemini's review of the 3.1 pages** (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md` section 2; the review is `GEMINI_REVIEW_pages.md`, its code claims tested in `GEMINI_REVIEW_pages_check.md`: 86 of 109 true): how the head's pull treats rows the teacher has no target for; which pickups make a sound (today a silent pickup in earshot marks its pad's row from the truth, in 3.0d's game too); a meeting's end as its own event row; no teacher pull on the critic; 45 bodies, not 54; messy games in the brain's pre-training. Then his approval of `docs/design/BRAIN.md`, `HEAD.md`, `HANDS.md`, `CRITIC.md` (written 12-09, W-106; changed after his word), and only then the network's and trainer's code. Also his word to put the engine's fixed library live (`BACKLOG.md` B-17). The run's mechanics are reviewed once the code is built |
| **Limits** | The running run has priority (rule 23): no side job on the machine without the owner's word. The page file is 80 GB (commit limit 143.4 GB); the trainer with a check beside it peaked at 93.8 GB in the tests |

## The best network

| | |
|---|---|
| **For play** | 3.0a's end, first repository: `data/sim_runs/duel_gru_3_0a/keep/policy_end_30a.pt`. Owner's play test 12-05: better than 2.2e and better weapon use, but the lightning aim is far too jittery |
| **How it was judged** | 175-25 against 2.2e's end in 3.0a's game; 45-155 with each under its own hand; 31-169 in 2.2e's game. Each wins only in the game it trained in |
| **The meld's teacher** | 3.0d's end: `data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`, a second copy on `T:\qlbot2_backup\2026-12-09_policy_end_30d` (owner 12-07, `WORKLOG.csv` W-046; closed as a success by the owner 12-09, W-078, his play test still to confirm). 3.0d trained in this repository from 3.0c's end (first repository, `data/sim_runs/duel_gru_3_0c/keep/policy_end_30c.pt`) with the fixes of W-046 and the changes of its card (`docs/runs/3.0d/CARD.md`) |
| **The control for 3.0c** | 2.2e's end |
| **On the public servers** | **3.0d** on the public US Chicago server since 2026-12-10, image `qlbot:e3fe1e0` since 18:52 UTC (`WORKLOG.csv` W-S02 to W-S05; `docs/runs/3.0d/server/PUBLIC_CHECKS.md`): one aim, no `!version`, versions shown by number on the leaderboard; the EU server is gone (its games a frozen copy on the board). The server's brain is faster on one core with his numbers equal to the bit (W-S03: the frame's median on one PC core 8.15 to 8.48 ms against 9.99 to 10.36), and plays Lost World as trained (W-S04: the movement field's nearest point found by training's numpy search on every machine; before, the image's scipy broke one tie, the brain restarted every few seconds there and his scores differed from training's). Late frames: the first image live with people 3.39% over 25 ms (57 minutes, frame median 18.87 ms); the new image's live numbers to come (W-S05). The owner accepts late frames on this server (no faster server is possible); updates go straight on, never back to 2.2e. Backups: `T:\qlbot2_backup\2026-12-10_chicago` (2.2e and the old server), `2026-12-09_server_3_0d`, `2026-12-10_server_3_0d_fast`, `2026-12-10_server_3_0d_fast2` (`qlbot:e3fe1e0`) |

## The game in force

| | |
|---|---|
| **Settings file** | `settings/game.toml` on `main` (rule 6: one file is the game; 314 values). Training (`teacher/train/trainer30.py` + `settings/train30.toml`), checks (`checks/`), and `game/` all run on `main` |
| **Hand and eyes** | `aim_1.0` (`docs/runs/3.0c/CARD.md`, decisions 7 to 9): 2.4i's hand as it ended, one stage at 4 Hz. Reaction 100 ms, notice 175 ms, sight error 0.25 x the enemy's apparent size, the flinch capped at 0.25, the mouse pad 600 degrees, zoom out, turn cap 1,200 degrees a second |
| **Keys** | Every 25 ms, 64 key actions a second, every finger a 100 ms hold, the fire finger included; the weapon keys on a hold of their own; he is given each finger's state as inputs |
| **Rounds** | 75% whole games, 25% starts from the pros' recorded moments, by time |
| **Maps** | The ten duel maps. No map is held out (owner 12-09, `WORKLOG.csv` W-093: House of Decay and Dismemberment dropped) |

## The network's shape

| Part | The teacher (3.0c's end, the old stack) | Decided for the meld |
|---|---|---|
| Brain | 256, trained on truth | 512, trained on truth, reads rows, answers per row; reads the game's events (256 rows) as a sequence and forecasts the next |
| Head | Item picker 256 + fight lever + plan pull, summed | One network, 1024, 5 times a second: gives each row (in 3.1: the map's items and the enemy) a share of its attention, no target drawn; sends a learnt signal; alone with the brain sees the timers, the forecasts and the events |
| Hands | 512 + a bolted movement network | 512, 40 times a second, no movement network; weigh the rows themselves from the head's shares; body (54), weapon key, aim, fire as one chain |
| Critic | Value outputs on the hands and the item picker, reading only what he senses | Its own network, sees the truth, training only |

## Open

| | |
|---|---|
| **Deviations open** | 3 (see `DEVIATIONS.md`: 1, the play-test plugin's older differences from training; 4, narrowed: the off parts that need the saves rewritten or the outputs changed stay until the meld; 7, where 3.0d's server reads the real game differently from the simulator). The first repository's twenty are listed in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4 |
| **Decided 12-06** | The head weighs the rows and no target is drawn (`docs/design/STRATEGY_PLAN.md`, top; `WORKLOG.csv` W-022); "if it backfires we'll go back to what we had before" |
| **Decided 12-06** | `aim_1.0`: 2.4i's hand as it ended with 100 / 175 ms eyes (`WORKLOG.csv` W-027; `docs/runs/3.0c/CARD.md`). No network has trained under it in this line yet: 3.0c is its first run. 3.0c changes the game in the old network; 3.1 changes the network |
| **Built 12-06** | 3.0c, in the first repository's code (`WORKLOG.csv` W-028; first repository `docs/runs/3.0/3.0c/BUILD.md`). The server side for the play test built 12-07 (W-053; first repository commit 7971acf) and the server is up |
| **Decisions open** | The meld page's two open points; the length of 3.1 and of its fade (discussed when the code is built); who he trains against after the meld; raising the turn cap to 1,800 (after 3.0b's jitter and aim error are seen). Decided on 12-05 evening (`docs/BRIEF_3.1.md`, "Decided in the review"): 3.1 keeps 3.0b's pay, judge included; the judge is deleted in the run after |
| **Known faults left in the teacher's stack** | Fourteen per-player settings apply to all seats at once and the league anchors play under 3.0c's hand (`BACKLOG.md` B-9, B-10); the pros' holding places are masked for 3.0d's seats, not removed. Fixed for 3.0d's seats (the card): "the enemy" goal leads to the believed place; 50 of the 54 inputs measured |

## Where things are

| | |
|---|---|
| The first repository | `../BobbyBones`, beside this repository: kept as context and as the teacher's home. Read it; change nothing in it |
| **The long-term plan for strategy** | `docs/design/STRATEGY_PLAN.md`: what strategy has to become, what the meld builds for it, what comes after, each line marked decided, proposed or open |
| The decisions behind this repository | First repository, `docs/design/PROPOSAL_2026-12-05.md` (the status block at its top wins over its text) |
| The research notes | `docs/research/`, carried over as written; their links to `PLAN.md`, `HISTORY.md` and run folders point into the first repository |
| Runs' data | `data/` (not in git) |
| Backups | `T:\BobbyBones_backup` (the first repository's; none yet for this one) |
| Hosting | **Public:** `github.com/dclark202/bobbybones-quake` `main` is this repository (since 2026-12-10, `WORKLOG.csv` W-112, W-113; remote `origin`): every push is public (rule 29). The first generation on branch `legacy` and tag `legacy-final`, its six releases unchanged; release `3.0d` (latest) carries `bobbybones-3.0d.zip` and `bobbybones-game-data.zip` (built by `tools/release/pack.py`). A newcomer serves and trains by `README.md` and `docs/guide/`. The private `qlbot2` repository stays as remote `qlbot2-private`. Review files (`*GEMINI_REVIEW*`, `*CLAUDE_REVIEW*`, `docs/runs/*/REVIEW.md`) are untracked and ignored |
| Runs' docs and scripts | `docs/runs/<run>/` in this repository (owner 12-06), also while a run executes in the first repository's code |
