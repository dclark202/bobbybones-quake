# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-05, 19:20.

## Now

| | |
|---|---|
| **Running** | Nothing. 3.0b ended in the first repository (`duel_gru_3_0b`): 120 updates, 2026-12-05 18:48 to 12-06 07:59 (the trainer's own stop); kept `keep/policy_end_30b.pt`. Last full check update 100: 192-8 against 2.2e's end; the end check was stopped on the owner's word at 08:24 after 4 of 10 maps (78-2, not a check result). First repository: `docs/RUNS.md` #77, `docs/runs/3.0/3.0b/REPORT.md` |
| **Next** | 3.0c: the old stack from 2.2e's end again with an aim that feels human (aim_a, 2.4i's, unless the learning test reverses it; `docs/BRIEF_3.0c.md`, `docs/research/AIM.md`). Then 3.1, the full-model meld, taught by the teacher the owner accepts |
| **Being built** | This repository. It holds its rules and notes only; no code yet. The order of work is in `docs/BRIEF_3.1.md` |
| **Waiting on the owner** | The design pages (one per part), each before its code is written |
| **Limits while 3.0b runs** | CPU work only, at most 4 cores outside the trainer's (the trainer holds mask `0xC03C3`, the run's helpers `0x3C3C`), below-normal priority. No graphics-card work until 3.0b has ended |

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
| Head | Item picker 256 + fight lever + plan pull, summed | One network, 1024, 5 times a second: picks a goal from a list, sends a learnt signal |
| Hands | 512 + a bolted movement network | 512, 40 times a second, no movement network |
| Critic | Value outputs on the hands and the item picker, reading only what he senses | Its own network, sees the truth, training only |

## Open

| | |
|---|---|
| **Deviations open** | 0 (see `DEVIATIONS.md`). The first repository's twenty are listed in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4 |
| **Decisions open** | The pay for holding a place and denying an item; who he trains against; what becomes of the win-chance judge; raising the turn cap to 1,800 (after 3.0b's jitter and aim error are seen) |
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
| Hosting | Local only. No GitHub repository and no push without the owner's word |
