# State

**The one current place.** Updated in the same commit as anything that changes it. Other documents point here and never restate
it. Last updated: 2026-12-08.

## Now

| | |
|---|---|
| **Running** | No run. A local play-test server of 3.0c's end (container `qlduel_v30c`, `connect 127.0.0.1:27970`, unlisted; `docs/runs/3.0c/server/SERVER.md`, `WORKLOG.csv` W-053). 3.0c ended 2026-12-07 06:00:55 after 146 updates, exit 0; its end 177-23 against 2.2e's end in 3.0c's game, lightning 42%, but the view not smooth (1.23 / 4.27 deg/frame against 2.4i's 0.61 / 2.2). Report `docs/runs/3.0c/REPORT.md`; `WORKLOG.csv` W-029 |
| **Next** | 3.0d: 3.0c's network for 100 updates or 12 hours on the modularized trainer (`teacher/train/trainer30.py`, `docs/runs/3.0d/run.toml`, `docs/runs/3.0d/CARD.md`; `WORKLOG.csv` W-046, W-052, W-057, W-058, W-059, W-067), ready to start on the owner's word. Then Phase 2: 3.1, the meld, with 3.0d's end as teacher, and unified `server/` on the one code path |
| **Being built** | Nothing currently building; Phase 1 cleanup, consolidation, and modularization complete and verified on `main` (`WORKLOG.csv` W-067). `carry` and `d30i` are merged to `main`, all stale worktrees and branches are cleaned up, `data/game/qsim.dll` is in its default path, and `C:` has ~193.6 GB free. Modularized codebase (0 live `.py` files over 550 lines; 768 `.py` files pass `py_compile`): `game/` (67 files, max 520 lines), `teacher/` + `teacher/train/` (58 files, max 507 lines), `runtime/` (`FastCat`, `ShmPool`; 3 files, max 151 lines), and batched `checks/` (7 files, max 396 lines; batched matches per `(map, swap)`, ~711 seat-fps per single-thread worker vs ~62–76 seat-fps prior). Proof/carry scripts consolidated under `tools/carry_proofs/`. Verified under pinned Python 3.12.7 / NumPy 2.0.2 / SciPy 1.13.1 without `QLBOT2_QSIM`: settings loaders, `tests/test_inputs_declared.py` (45 groups, 915 inputs), all 10 `tests/d30/test_*.py` suites, `tests.names --jobs 4` (3,219 passed, 1 skipped, 7 xfailed), `tools/spec_writer.py --check`, `tests.d30.replay_30c` (`off = equal` identical on `n_bloodrun.npz` & `n_aerowalk.npz`), `start30.py --dry-run`, and a 2-update `trainer30.py` + `checks` (`u147`) end-to-end smoke test |
| **Waiting on the owner** | The meld's page: its seven forks decided 12-06 (`docs/design/MELD.md` section 7; `WORKLOG.csv` W-036); hearing's "coming or going" decided 12-07 as a live input of the new network (section 7; W-042); the gauntlet's ammo decided 12-07; two points open (section 8: the key budget, a pay line that reads the enemy's target). Next for him: the brain, head, hands and critic pages. No code for a part before its page is approved |
| **Limits** | None from a run: nothing runs |

## The best network

| | |
|---|---|
| **For play** | 3.0a's end, first repository: `data/sim_runs/duel_gru_3_0a/keep/policy_end_30a.pt`. Owner's play test 12-05: better than 2.2e and better weapon use, but the lightning aim is far too jittery |
| **How it was judged** | 175-25 against 2.2e's end in 3.0a's game; 45-155 with each under its own hand; 31-169 in 2.2e's game. Each wins only in the game it trained in |
| **The meld's teacher** | 3.0d's end, when it exists (owner 12-07, `WORKLOG.csv` W-046): 3.0d trains in this repository from 3.0c's end (first repository, `data/sim_runs/duel_gru_3_0c/keep/policy_end_30c.pt`) with the fixes of W-046 and the changes of its card (`docs/runs/3.0d/CARD.md`) |
| **The control for 3.0c** | 2.2e's end |
| **On the public servers** | As the first repository's records have it; nothing from this repository |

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
| **Deviations open** | 1 (see `DEVIATIONS.md`: the play-test plugin's older differences from training). The first repository's twenty are listed in its `docs/design/PROPOSAL_2026-12-05.md`, Part 4 |
| **Decided 12-06** | The head weighs the rows and no target is drawn (`docs/design/STRATEGY_PLAN.md`, top; `WORKLOG.csv` W-022); "if it backfires we'll go back to what we had before" |
| **Decided 12-06** | `aim_1.0`: 2.4i's hand as it ended with 100 / 175 ms eyes (`WORKLOG.csv` W-027; `docs/runs/3.0c/CARD.md`). No network has trained under it in this line yet: 3.0c is its first run. 3.0c changes the game in the old network; 3.1 changes the network |
| **Built 12-06** | 3.0c, in the first repository's code (`WORKLOG.csv` W-028; first repository `docs/runs/3.0/3.0c/BUILD.md`). The server side for the play test built 12-07 (W-053; first repository commit 7971acf) and the server is up |
| **Decisions open** | The meld page's two open points; the length of 3.1 and of its fade (discussed when the code is built); who he trains against after the meld; raising the turn cap to 1,800 (after 3.0b's jitter and aim error are seen). Decided on 12-05 evening (`docs/BRIEF_3.1.md`, "Decided in the review"): 3.1 keeps 3.0b's pay, judge included; the judge is deleted in the run after |
| **Known faults left in the teacher's stack** | "The enemy" goal leads to the nearest item or holding place; 54 inputs with unmeasured averages; league opponents on the learner's settings; the pros' holding places |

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
