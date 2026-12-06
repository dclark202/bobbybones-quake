# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-06, evening.

## Now

| | |
|---|---|
| **Running** | 3.0c, in the first repository (`duel_gru_3_0c`, its commit `47f2017`): started 2026-12-06 14:17:52, stops after the first save at or past 06:00 on 12-07. From 2.2e's end; card `docs/runs/3.0c/CARD.md`; `WORKLOG.csv` W-029. Before it: 3.0b ended 12-06 07:59 after 120 updates, kept `keep/policy_end_30b.pt` |
| **Next** | 3.1, the meld, which changes the network. Before it: the meld's page rewritten for the head that weighs the rows; the server side of 3.0c for the play test (on the owner's word) |
| **Being built** | The carry: the game brought here from the first repository at 3.0c, on branch `carry` (plan `docs/design/CARRY_PLAN.md`). Stages 0 to 4 are built and replay identical on 20 recordings (`WORKLOG.csv` W-032; the branch's `docs/design/CARRY_REPORT.md`); not merged. Not as asked: `step` and the set-up are not split into phases, unused input groups are still computed, 104 switches keep both branches. The proof needs 3.0c's interpreter (Python 3.12.7, numpy 2.0.2, scipy 1.13.1): the game's numbers change under newer ones. Stages 5 to 7 next. `main` holds rules, notes and 3.0c's run folder; no game code yet |
| **Waiting on the owner** | The meld's page and the game's page (`docs/design/MELD.md`, `GAME.md`), each proposed with its forks. Then the brain, head, hands and critic pages. No code for a part before its page is approved |
| **Limits while 3.0c runs** | CPU work only, at most 4 cores outside the trainer's (the trainer holds mask `0xC03C3`, the run's helpers `0x3C3C`), below-normal priority. No graphics-card work until 3.0c has ended |

## The best network

| | |
|---|---|
| **For play** | 3.0a's end, first repository: `data/sim_runs/duel_gru_3_0a/keep/policy_end_30a.pt`. Owner's play test 12-05: better than 2.2e and better weapon use, but the lightning aim is far too jittery |
| **How it was judged** | 175-25 against 2.2e's end in 3.0a's game; 45-155 with each under its own hand; 31-169 in 2.2e's game. Each wins only in the game it trained in |
| **The meld's teacher** | 3.0b's end, when it exists: first repository, `data/sim_runs/duel_gru_3_0b/keep/policy_end_30b.pt` |
| **The control for 3.0b** | 2.2e's end |
| **On the public servers** | As the first repository's records have it; nothing from this repository |

## The game in force

| | |
|---|---|
| **Settings file** | None yet in this repository (rule 6: one file is the game) |
| **Hand and eyes** | aim7: aim6 with the turn command averaged over the last 4 frames (100 ms), then aim6's two smoothing stages at 8 Hz. Reaction 100 ms, notice 175 ms, the mouse pad 600 degrees, zoom out, turn cap 1,200 degrees a second |
| **Keys** | Every 25 ms, 64 key actions a second, every finger a 100 ms hold; the weapon keys on a hold of their own |
| **Maps** | The ten duel maps in training; House of Decay and Dismemberment held out |

## The network's shape

| Part | The teacher (3.0b's stack) | Decided for the meld |
|---|---|---|
| Brain | 256, trained on truth | 512, trained on truth, reads rows |
| Head | Item picker 256 + fight lever + plan pull, summed | One network, 1024, 5 times a second: picks a goal from a list (in 3.1: the map's items and the enemy), sends a learnt signal |
| Hands | 512 + a bolted movement network | 512, 40 times a second, no movement network |
| Critic | Value outputs on the hands and the item picker, reading only what he senses | Its own network, sees the truth, training only |

## Open

| | |
|---|---|
| **Deviations open** | 0 (see `DEVIATIONS.md`). The first repository's twenty are listed in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4 |
| **Decided 12-06** | The head weighs the rows and no target is drawn (`docs/design/STRATEGY_PLAN.md`, top; `WORKLOG.csv` W-022); "if it backfires we'll go back to what we had before" |
| **Decided 12-06** | `aim_1.0`: 2.4i's hand as it ended with 100 / 175 ms eyes (`WORKLOG.csv` W-027; `docs/runs/3.0c/CARD.md`). No network has trained under it in this line yet: 3.0c is its first run. 3.0c changes the game in the old network; 3.1 changes the network |
| **Built 12-06** | 3.0c, in the first repository's code (`WORKLOG.csv` W-028; first repository `docs/runs/3.0/3.0c/BUILD.md`). The server side for the play test is not built |
| **Decisions open** | Whether 3.0b's end is the teacher (the owner plays it and decides); the length of 3.1 and of its fade (discussed when the code is built); who he trains against after the meld; raising the turn cap to 1,800 (after 3.0b's jitter and aim error are seen). Decided on 12-05 evening (`docs/BRIEF_3.1.md`, "Decided in the review"): 3.1 keeps 3.0b's pay, judge included; the judge is deleted in the run after |
| **Known faults left in the teacher's stack** | "The enemy" goal leads to the nearest item or holding place; 54 inputs with unmeasured averages; league opponents on the learner's settings; the pros' holding places |

## Where things are

| | |
|---|---|
| The first repository | `C:\Users\dacla\Documents\gh\BobbyBones`: kept as context and as the teacher's home. Read it; change nothing in it while 3.0b runs |
| **The long-term plan for strategy** | `docs/design/STRATEGY_PLAN.md`: what strategy has to become, what the meld builds for it, what comes after, each line marked decided, proposed or open |
| The decisions behind this repository | First repository, `docs/design/PROPOSAL_2026-12-05.md` (the status block at its top wins over its text) |
| The research notes | `docs/research/`, carried over as written; their links to `PLAN.md`, `HISTORY.md` and run folders point into the first repository |
| Runs' data | `data/` (not in git) |
| Backups | `T:\BobbyBones_backup` (the first repository's; none yet for this one) |
| Hosting | Private GitHub repository `qlbot2` (first push 2026-12-06). No push without the owner's word |
| Runs' docs and scripts | `docs/runs/<run>/` in this repository (owner 12-06), also while a run executes in the first repository's code |
