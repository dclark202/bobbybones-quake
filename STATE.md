# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-13.

## Now

| | |
|---|---|
| **Running** | Nothing. **3.0f failed** (the owner, 12-13: "call f = failure, and hope g = good"; `WORKLOG.csv` W-186): a pilot on the owner's word (W-177, W-181; card `docs/runs/3.0f/CARD.md`), ran 2026-12-13 06:40 to 13:25, 38 of 100 updates, stopped by the owner (W-182: "it's not doing the right thing"). Check at update 20 against 3.0d's end: 13-187. His weapon use flipped to the rail (in hand 50% of frames, lightning 7.6%). The review and the redesign: W-183, W-184; every label that replayed the recorded fight with one thing swapped was wrong in the same way, and only the aim label of the instant weapons is kept (3.0g's card). Run folder `data/runs/duel_gru_3_0f` (kept). Before it: **3.0e** ran 2026-12-11 21:50 to 2026-12-12 11:21, all 120 updates, its end check done 12:20 (`WORKLOG.csv` W-139; card `docs/runs/3.0e/CARD.md`; run folder `data/runs/duel_gru_3_0e`). Against 3.0d's end: 41-159, 45-155, 44-156, 41-159, 54-146, 58-142 at updates 20 to 120 (every check under 40%). Rockets rose to 32% of his frags while lightning was held back and fell to 9.5% once the real game returned (3.0d's end 7.2%); rail stayed under 1%; his lightning hit rate 40.5% against 3.0d's 42.8% at the end. Not judged yet: the owner's play test and a post mortem come first; a 3.0f only if the post mortem gives a reason. Before it: 3.0d, closed (owner 12-09, W-078) |
| **Server** | No play-test server on this machine since the move to Linux (2026-12-13, W-185); none has been started on Linux yet. The last one ran on Windows: 3.0e after 80 updates (`WORKLOG.csv` W-144, `docs/runs/3.0e/server/SERVER.md`). No mind view or games site in this repository (W-112) |
| **Next** | **3.0g**, decided with the owner 12-13 (card `docs/runs/3.0g/CARD.md`, `WORKLOG.csv` W-184, W-186): 3.0f's replay labels replaced by copies of the game played on, from 3.0d's end. Being built (below); Gemini reviews the card on the owner's hand. The design session runs the build's checks, the full-size ones on Linux included (the owner, 12-13: "don't wait for 'my word' for the checks"; W-185's owed ones among them: the pre-start check at full size, the rest of `tests.names` with the toxicity ranges); the start waits for the owner's word. Then 3.1, the meld, with 3.0d's end as teacher |
| **Being built** | **3.0g** (`WORKLOG.csv` W-187; the plan `docs/runs/3.0g/BUILD.md`, stages G0 to G4). Stage G0 done (W-188): 3.0f's weapon, fire, dodge and freelook labels, the price's shift of the item picker, the rail-only floor, the usual pay's cut shares and the per-minibatch matching of every label but the aim deleted; rockets and plasma out of the aim label; the side part clipped on its own; the aim's shared layers pulled toward where they started; the fight's close and the enemy's weapon records on his own delayed senses (the first review's b.1, f.1, f.2, f.3). Stage G1 done (W-189, W-190): every random number of a match's play is the match's dice (game/dice.py, game/game_dice.py; a match plays the same frames in a game of 3 and of 7 on the ten maps), and one match is copied whole into a copy slot of its worker, the game's side and the rollout's (game/match_copy.py, teacher/train/copy30.py; the copy plays out as its source on the ten maps: 246 moments, 59,040 copy frames, every compare equal). Stage G2 done (W-191): a third of each group of each worker's matches are copy slots; moments of three kinds (weapon, click fire, strafe) sampled on his seats on any frame by the game's own rules, the real match copied into free slots, one output given on each copy's first frame (teacher/train/copies30g.py, draw30.Given), the copies played freely for 120, 60, 40 frames and carried across rollouts; the records the learner reads (copy frames and marks, the memories at each copy's start, each credited moment's options, chances and values); readouts `d30g.copies`; the aim label scored against the real shot's box and the spread weapons by the share of their spread that hits. Copy frames are not learnt until G3. Next: G3, the learner |
| **Waiting on the owner** | **Six decisions from Gemini's review of the 3.1 pages** (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md` section 2; the review is `GEMINI_REVIEW_pages.md`, its code claims tested in `GEMINI_REVIEW_pages_check.md`: 86 of 109 true): how the head's pull treats rows the teacher has no target for; which pickups make a sound (today a silent pickup in earshot marks its pad's row from the truth, in 3.0d's game too); a meeting's end as its own event row; no teacher pull on the critic; 45 bodies, not 54; messy games in the brain's pre-training. Then his approval of `docs/design/BRAIN.md`, `HEAD.md`, `HANDS.md`, `CRITIC.md` (written 12-09, W-106; changed after his word), and only then the network's and trainer's code. Also his word to put the engine's fixed library live (`BACKLOG.md` B-17). The run's mechanics are reviewed once the code is built |
| **Limits** | The running run has priority (rule 23): no side job on the machine without the owner's word. The machine runs Linux (CachyOS) since 2026-12-13 (W-185): 62 GB of memory and 126 GB of swap. On Windows the trainer with a check beside it peaked at 93.8 GB; not measured on Linux |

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
| **Deviations open** | See `DEVIATIONS.md` (rows 12 to 20 added 12-13 with 3.0f's build, W-177; 15 and 19 brought up to date by 3.0g's stage G0, W-188; 21 to 25 added by 3.0g's stage G2, W-191: free copy slots stepped, copy frames not learnt until G3, the gift's inputs a frame late, the machine guns' aim chance approximate, "under fire" by the truth's shot clock). Earlier: 1, the play-test plugin's older differences from training; 4, narrowed: the off parts that need the saves rewritten or the outputs changed stay until the meld; 7, where 3.0d's server reads the real game differently from the simulator). The first repository's twenty are listed in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4 |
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
