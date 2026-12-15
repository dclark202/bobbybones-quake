# 3.0g: what the design session saw, for the session that diagnoses it

Written 2026-12-15 by the session that built, started and watched the run (W-206). The run is not judged and not diagnosed. The
numbers below were read from the run's `metrics.jsonl` and its checks during the hourly looks; they were not read again when this
page was written, so a diagnosis reads them again from the files. Everything under "Leads" is a guess to test, not a finding.

## Where things are

| What | Where |
|---|---|
| The run (outside git, read only) | `data/runs/duel_gru_3_0g_b`: `metrics.jsonl`, `trainer.log`, `checks/checks.jsonl`, `trip_worth.json` |
| Saves | `data/runs/duel_gru_3_0g_b/snapshots` (`snap_27109` to `snap_27512`, among them updates 20 and 40), `policy.pt` (the end), `critic30g.pt` |
| Its start | `data/runs/start_30g_b_from_30d` (against 3.0d's end over 200 games: 101-99 under own settings, 102-98 same settings) |
| The test run before it (40 updates, first build) | `data/runs/duel_gru_3_0g`; its file `docs/runs/3.0g/run_test.toml`; its diagnosis `docs/runs/3.0g/measure/diag_*.{py,md}` |
| Checks, one table | `.venv/bin/python tools/run/readout.py --run 3.0g --checks` |
| Update numbers | the files count on from the start's 245: this page's update 20 is 265 in `checks.jsonl`, the end is 327 |
| The run's own numbers | the `d30g` block of each record in `metrics.jsonl`. Print chosen fields of chosen records, never a whole record |
| Card, build, alarms | `docs/runs/3.0g/CARD.md`, `BUILD.md`, `tools.toml`, `MONITOR.md`; pre-start `pre_start/20261214_2356` |
| Records | `WORKLOG.csv` W-200 to W-207; `DEVIATIONS.md` 31, 32 |

## Checks against 3.0d's end (200 games each)

| Update | Record | Lightning hit | Mega share | Red share | Contacts begun ahead per behind |
|---|---|---|---|---|---|
| 5 | 55-45 (100 games) | 0.446 | 0.52 | 0.38 | 1.03 |
| 10 | 78-22 (100 games) | 0.485 | 0.53 | 0.42 | 1.26 |
| 20 | 179-21 | 0.523 | 0.59 | 0.47 | 1.76 |
| 40 | 167-33 | 0.507 | 0.53 | 0.45 | 1.46 |
| 60 | 58-142 | 0.426 | 0.39 | 0.37 | 0.85 |
| 80 | 18-182 | 0.391 | 0.31 | 0.30 | 0.58 |
| 82, the end | 19-181 | 0.385 | 0.36 | 0.30 | 0.63 |

The test run: 60-40, 73-27, 170-30 (update 20), 109-91 (update 40).

Also in the checks, update 20 to the end: rail in hand 0.004 to 0.021; all three weapons loaded 0.11 to 0.05 (mark 0.35); rail
shots a minute while owning it 0.21 to 1.75; rockets in hand 0.08 to 0.13.

## In training

- **Aim.** Lightning hit 0.534 at update 40, about 0.42 in the 60s. The policy's turn and pitch rows ended 5.8 from their start,
  the fire add 2.0, the aim's shared layers 15.4 (1.97 times their start's size), the aim scale 16.65. The alarm `aim.budget`
  was on from about update 60: the aim label was stopping near minibatch 300 of 1080.
- **What the test run's fall went with did not happen.** The weapon-key rows moved 0. His target the enemy: 0.052 at the start,
  0.118 (update 15), 0.067 (update 42), 0.117 (update 79); the test run's fall went with 0.23.
- **The chooser.** Its last layer went from 0 to 22.5; the pull (`g30_chooser_pull` 0.2) was meant to keep it near 5.
- **Credit.** Ratio for the weapon about 0.03 to 0.04, for fire about 0.08 to 0.09; gated share 0.11 to 0.15; floored share about
  0.36. The critic passed its mark (0.60 on held-out matches) at update 2 of the pre-start.
- **Rail and rockets.** The price for rockets and rail started at 0 and fell all run, to -0.13 and -0.21; lightning +0.03. The
  gift copies' measure: rockets -0.3 to -0.4, rail -0.43 to -0.54, lightning +0.4 to +0.63 (its worth capped at 0.30).
  Third-weapon pickups 0.02 to 0.10 a minute (mark 0.35).
- **Weapon copies.** A copy given rail or rockets ended worse than his real play in every class of moment (update 42: rail -0.40
  before contact, -0.62 near; rockets -0.24); given lightning, +0.28 to +0.34. About 0.7 shots of the given rail or rockets per
  copy. After the given weapon was released, he left it within 1 second in 0.81 of copies.

## An error of this session's on the card

The item alarms' levels (mega share under 0.50, red under 0.40, ahead per behind under 1.15) were taken from the test run while it
was leading. The even start sits at 0.456 to 0.480, 0.376 to 0.382 and 0.99 to 1.00, so those alarms are on from the first
check; read them as a fall from the run's own peak.

## Leads (guesses, to test on the saves)

1. The collapse after update 40 is aim first, then items: the hit rate and the aim layers move before the item shares do. The
   soft pulls did not bound anything they were set on (chooser 22.5 against 5; aim layers twice their size).
2. Which term moved the aim layers is not known: the aim label (stopped by its budget from about update 60), the credit term's
   fire part, or the pay through the kept frames. Updates 40 to 60 are where to look; the saves between are in `snapshots`.
3. The price and the trip pay read the gift copies' measure, and that measure is how he plays the weapon now. A weapon he plays
   badly is priced down, so he gets it less and plays it less: a circle. The measure was negative for rail and rockets from the
   first update.
4. The copies taught him that rail and rockets lose, which is true of his play with them, in under one shot per copy.

## Owed

- The verdict (rule 22): where it stopped improving, what the collapse shares with the test run's fall and with 3.0e (W-115 to
  W-121, W-139), the assumption they share, concrete changes.
- W-207 (open): a proposal with numbers for the owner's three pay changes (lightning's pay down; rail's pay up, and its pickup
  pay?; inside a weapon copy pay only for the weapon in use), every one keeping damage given to taken at 1 / 0.9. The damage-pay
  path has to be read first (`settings/game.toml`: `DMG_REWARD` 0.005, `DMG_TAKEN_W` 0.9, `DMG_ENEMY_ONLY`); `LG_QUIET_COST` sits
  at 0.0 and is either live or to delete (rule 7). This session's worries, unproven: paying a copy only for the given weapon must
  leave the credit term comparing like with like; the price should not read a negative gift measure (lead 3); the chooser needs
  a hard bound, not a soft pull.

## Left behind

Git worktrees of this session in `/tmp/claude-1000/s/755115633652/scratchpad` (`h3/head`, `wt_00521d0`, `wt_1cf7fc2`,
`wt_838aed6`, `wt_head`), all detached and holding no work; `git worktree prune` clears their entries once the folder is gone.
The small-run and pre-start folders under `data/runs/` (`duel_gru_3_0g_tiny_h2*`, `_h3*`, `_h4replay`, `_h4startcheck`,
`duel_gru_3_0g_b_accept_*`) are kept.
