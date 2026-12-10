# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-10.

## Now

| | |
|---|---|
| **Running** | Nothing. **3.0d** is closed (owner 12-09, W-078). It ran 2026-12-08 20:17 to 2026-12-09 06:23 (`WORKLOG.csv` W-075, W-076): 100 updates, no errors, everything of the run stopped. Its end save: `data/runs/duel_gru_3_0d/policy.pt`. Against 3.0c's end (200 games): update 20 81-119, 40 128-72, 60 159-41, 80 164-36, 100 172-28 (86.0%, frag share 68.3%). He chooses "the enemy" 12.1% of the time (3.8% for 3.0c's end), 19.0% when ahead on stack; the aim did not smooth: turn spread 5.30 (control 4.45), the view's change of speed 1.66 (1.26). The local play-test server of 3.0d's end is up (below) |
| **Server** | 3.0d's end on a local, unlisted play-test server (`WORKLOG.csv` W-081, `docs/runs/3.0d/server/SERVER.md`): container `qlduel_v30d` (image `qlbot:30d-6ff8ee7`), `connect 127.0.0.1:27970`, no password; mind view `http://localhost:8765/`, games site `http://localhost:8766/history/`; stop: `docker stop qlduel_v30d`. Plays the save under its own block through this repository's game and network (0 differences in its settings; its inputs replayed equal to the bit); a real game against the Nightmare bot 14-2. Where it reads the real game differently from the simulator: `DEVIATIONS.md` 7 |
| **Next** | 3.0d's two end comparisons are played (`WORKLOG.csv` W-077, 200 games each against 3.0c's end): in 3.0c's own game 175-25 (87.5%, frag share 71.1%); each seat under its own settings 171-29 (85.5%, 69.2%). The aim shakes as much with fresh dice (turn spread 5.30 against 4.40; the view's change of speed 1.91 against 1.23). Found on the way: the run's five checks played 3.0d's seats with the free contact at 0 and weapon-own off, because the trainer's saves do not carry those two values and `checks/run.py` `seat_settings` falls back to off (`BACKLOG.md` B-11). The owner's play test of the aim is open. Then 3.1, the meld, with 3.0d's end as teacher: the brain, head, hands and critic pages come first. The hand (the shake) is the next thing to look at, on his word (`WORKLOG.csv` W-076) |
| **Being built** | Nothing. The tree on `main` after W-073: 288 tracked files, 192 `.py`, 41,160 lines; `game/` (declares the 907 inputs the network reads), `teacher/` (the 3.0c-shape network and its trainer in `teacher/train/`, entry `trainer30.py`, loop `train_loop30.py`), `runtime/`, `checks/`, `tests/`, `tools/`. What was run before the start, with its logs: `docs/runs/3.0d/pre_start/` (`accept_*` is the last: the tests, the dry run, two updates at full size under the warm-up, the rebuilt start save 110-90 against the control). The trainer was accepted by running, not by an off = identical comparison (`DEVIATIONS.md` 3). A check beside the trainer peaked at 93.8 GB of the machine's 103.4 GB commit limit (W-072) |
| **Waiting on the owner** | The meld's page: its seven forks decided 12-06 (`docs/design/MELD.md` section 7; `WORKLOG.csv` W-036); hearing's "coming or going" decided 12-07 as a live input of the new network (section 7; W-042); the gauntlet's ammo decided 12-07; two points open (section 8: the key budget, a pay line that reads the enemy's target). Next for him: the brain, head, hands and critic pages. No code for a part before its page is approved |
| **Limits** | The running run has priority (rule 23): no side job on the machine without the owner's word. The page file is 80 GB (commit limit 143.4 GB); the trainer with a check beside it peaked at 93.8 GB in the tests |

## The best network

| | |
|---|---|
| **For play** | 3.0a's end, first repository: `data/sim_runs/duel_gru_3_0a/keep/policy_end_30a.pt`. Owner's play test 12-05: better than 2.2e and better weapon use, but the lightning aim is far too jittery |
| **How it was judged** | 175-25 against 2.2e's end in 3.0a's game; 45-155 with each under its own hand; 31-169 in 2.2e's game. Each wins only in the game it trained in |
| **The meld's teacher** | 3.0d's end: `data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`, a second copy on `T:\qlbot2_backup\2026-12-09_policy_end_30d` (owner 12-07, `WORKLOG.csv` W-046; closed as a success by the owner 12-09, W-078, his play test still to confirm). 3.0d trained in this repository from 3.0c's end (first repository, `data/sim_runs/duel_gru_3_0c/keep/policy_end_30c.pt`) with the fixes of W-046 and the changes of its card (`docs/runs/3.0d/CARD.md`) |
| **The control for 3.0c** | 2.2e's end |
| **On the public servers** | **3.0d** on the public US Chicago server since 2026-12-10 (`WORKLOG.csv` W-S02): image `qlbot:7de29d0` from this repository's `server/`, one aim, no `!version`, versions shown by number on the leaderboard; the EU server is gone (its games kept as a frozen copy on the board). Its 20-minute spar failed the smoothness mark (W-S01: 1.4% of frames over 25 ms against 2.2e's 0.07%; the brain 18 ms a frame on the server's one 2.0 GHz core); the owner put it up anyway (no faster server is possible); a faster brain on one core is built, not deployed (W-S03, branch `server-public`): image `qlbot:4777141`, his inputs, scores, memories and draws equal to the bit to the live image's on every map of the pool (64,932 frames), the frame's median on one PC core 8.15 to 8.48 ms against 9.99 to 10.36 (`docs/runs/3.0d/server/PUBLIC_CHECKS.md`); on Lost World the live image's brain restarts every few seconds (W-S03). Fixed, not deployed (W-S04, branch `server-public`): image `qlbot:e3fe1e0`. The cause: the training interpreter's scipy never loads, so training's movement field always found nearest points by a numpy search, while the image's scipy loaded; on Lost World one jump's landing is an exact tie and went to the other point (3 of 17,625 links; the table named `b3febd52` instead of training's `305812e1`; his scores differed from training's from the first hunt over that jump). Now one numpy search with no BLAS, training's answers to the bit on every map, and the tables read at the brain's load; every map's 20 tables are in the data already sent. Lost World on the check server: 7-3 against the Nightmare bot, 0 brain restarts, 0 errors; Blood Run equal to the bit to `qlbot:4777141`; (a) 0 differences, (b) all inputs equal, (c) 8-1 (`docs/runs/3.0d/server/PUBLIC_CHECKS.md`). Backups: `T:\qlbot2_backup\2026-12-10_chicago` (2.2e and the old server), `2026-12-09_server_3_0d` (3.0d), `2026-12-10_server_3_0d_fast` (`qlbot:4777141`), `2026-12-10_server_3_0d_fast2` (`qlbot:e3fe1e0`) |

## The game in force

| | |
|---|---|
| **Settings file** | `settings/game.toml` on `main` (rule 6: one file is the game; 314 values). Training (`teacher/train/trainer30.py` + `settings/train30.toml`), checks (`checks/`), and `game/` all run on `main` |
| **Hand and eyes** | `aim_1.0` (`docs/runs/3.0c/CARD.md`, decisions 7 to 9): 2.4i's hand as it ended, one stage at 4 Hz. Reaction 100 ms, notice 175 ms, sight error 0.25 x the enemy's apparent size, the flinch capped at 0.25, the mouse pad 600 degrees, zoom out, turn cap 1,200 degrees a second |
| **Keys** | Every 25 ms, 64 key actions a second, every finger a 100 ms hold, the fire finger included; the weapon keys on a hold of their own; he is given each finger's state as inputs |
| **Rounds** | 75% whole games, 25% starts from the pros' recorded moments, by time |
| **Maps** | The ten duel maps in training; House of Decay and Dismemberment held out |

## The network's shape

| Part | The teacher (3.0c's end, the old stack) | Decided for the meld |
|---|---|---|
| Brain | 256, trained on truth | 512, trained on truth, reads rows |
| Head | Item picker 256 + fight lever + plan pull, summed | One network, 1024, 5 times a second: gives each row (in 3.1: the map's items and the enemy) a share of its attention, no target drawn; sends a learnt signal |
| Hands | 512 + a bolted movement network | 512, 40 times a second, no movement network |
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
| The first repository | `C:\Users\dacla\Documents\gh\BobbyBones`: kept as context and as the teacher's home. Read it; change nothing in it |
| **The long-term plan for strategy** | `docs/design/STRATEGY_PLAN.md`: what strategy has to become, what the meld builds for it, what comes after, each line marked decided, proposed or open |
| The decisions behind this repository | First repository, `docs/design/PROPOSAL_2026-12-05.md` (the status block at its top wins over its text) |
| The research notes | `docs/research/`, carried over as written; their links to `PLAN.md`, `HISTORY.md` and run folders point into the first repository |
| Runs' data | `data/` (not in git) |
| Backups | `T:\BobbyBones_backup` (the first repository's; none yet for this one) |
| Hosting | Private GitHub repository `qlbot2` (first push 2026-12-06). No push without the owner's word |
| Runs' docs and scripts | `docs/runs/<run>/` in this repository (owner 12-06), also while a run executes in the first repository's code |
