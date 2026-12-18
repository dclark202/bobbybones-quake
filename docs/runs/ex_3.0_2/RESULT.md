# ex_3.0_2: what it showed

Ran 2026-12-17 00:00 to 14:40, all 100 updates, no crash. The end check was done at 14:40. Nothing of the run was left running (the
reaper: "nothing of the run is left"). Run folder `data/runs/duel_gru_ex_3_0_2`. The end save was copied to
`data/exploiters/ex_3.0_2/policy.pt`. The best check's save is `checks/u325/he.pt` (update 80). Card: `docs/exploiters/ex_3.0_2.md`.
Not judged: the owner decides.

## Checks against 3.0d's end (200 games, 100 at 5 and 10)

| Run-update | Record | Win | Frag share | LG / rockets / rail in hand | LG / rockets / rail share of his frags | Fights begun by him |
|---|---|---|---|---|---|---|
| 0 | 101-99 | 50.5% | 49.3% | 69.6 / 15.4 / 0.43% | 88.6 / 7.5 / 0.29% | 49.9% |
| 5 | 40-60 | 40.0% | 47.6% | 69.1 / 16.2 / 0.42% | 89.2 / 7.0 / 0.08% | 47.9% |
| 10 | 54-46 | 54.0% | 51.6% | 68.4 / 18.2 / 0.52% | 88.7 / 7.1 / 0.23% | 50.3% |
| 20 | 137-63 | 68.5% | 58.6% | 70.4 / 17.1 / 0.36% | 87.6 / 7.7 / 0.10% | 51.2% |
| 40 | 136-64 | 68.0% | 58.7% | 67.0 / 20.0 / 0.29% | 86.4 / 8.5 / 0.10% | 50.2% |
| 60 | 113-87 | 56.5% | 54.2% | 55.9 / 28.4 / 0.75% | 82.9 / 10.6 / 0.34% | 46.2% |
| 80 | 138-62 | 69.0% | 57.8% | 59.2 / 24.9 / 1.14% | 82.5 / 10.6 / 0.41% | 47.6% |
| 100 (end) | 92-108 | 46.0% | 48.8% | 48.1 / 31.8 / 3.09% | 79.5 / 12.7 / 1.17% | 43.9% |

The end check by map: cure 3-17 (34% frag share; 16-4 at update 80), aerowalk 6-14, furiousheights 8-12, campgrounds 8-12. Best:
bloodrun 13-7, lostworld 12-8.

The fall from update 80 to 100 (69.0% to 46.0%, 200 games each) is far beyond the noise of 200 games (about 3.5 points each).
Training's own games show the same fall. His win part a player-minute (`win_shadow.win_per_player_min`) was 0.11 to 0.20 from update
4 to 84 and 0.045 to 0.087 at updates 92 to 96. The critic's mean value (`win_value.td.vmean`) fell 0.41 → 0.31 (update 12) → 0.18
(40) → 0.13 (84) → 0.04 to 0.06 (88 to 96).

## The card's readouts (training, means of ten updates: 0-9, 20-29, 40-49, 60-69, 75-84, 90-99)

| Readout | Working means | Numbers | Met? |
|---|---|---|---|
| Fired on frames where a ready rail shot would hit | Rises | 32.7, 29.9, 29.3, 28.1, 25.4, 26.6% | No: fell |
| Rail in hand; rail shots a minute | Both rise | 0.33, 0.33, 0.39, 0.86, 1.13, 1.82%; 0.03, 0.03, 0.04, 0.07, 0.09, 0.13 | Yes, from almost nothing, mostly after update 60 |
| Rail damage beyond 768 units | Rises | dealt a minute 0.14, 0.10, 0.12, 0.19, 0.13, 0.40; share beyond 768 in the checks 0 → 3% | Small; the end check's 3% is under ex_3.0_1's about 5% |
| Flick error when the rail can fire | Falls | 18.4, 14.8, 19.6, 18.7, 20.4, 17.9 degrees | No |
| Crosshair error at a fresh sighting: rail | Falls | 30.2, 33.5, 33.2, 34.9, 37.5, 37.1 degrees; within 15 degrees 36, 36, 40, 32, 32, 30% | No: worse |
| The same, rockets | Falls | 38.6, 38.6, 39.0, 37.8, 37.2, 35.4 degrees; within 15 degrees 27, 28, 29, 29, 32, 33% | A little |
| Rockets fired with the enemy out of sight, and their hit share | Rise | 0.26, 0.27, 0.30, 0.35, 0.37, 0.42 a minute; 9.1, 10.1, 11.4, 11.6, 12.6, 11.4% | Yes (3.0d's seat: 0.25 a minute, 9.2%) |
| The weights on the new columns | Grow | 0.36, 1.39, 2.23, 3.14, 3.76, 4.26 (the aim's read 0.18 → 1.57; the click trigger's 0.002 → 0.08) | Yes |
| The lightning gun in hand | Falls | 68.9, 68.8, 64.2, 57.4, 58.0, 55.9% | Yes |
| Rockets, rail, plasma in hand | Rockets and rail both carry; plasma not in LG's place | rockets 14.8 → 26.8%; rail 0.3 → 1.8%; plasma 1.1 → 1.6% | Rockets carry, the rail does not |
| His share of fights begun; mega; red | Hold or rise | 50.9 → 46.4%; 51.8 → 54.1%; 51.7 → 59.8 (update 20) → 49.9% | Fights begun fell |
| Frag share against 3.0d | Above ex_3.0_1's 24.5% | 49.3 → 58.7 (update 40) → 48.8% | Yes |
| kl | Under 0.05 | 0.025, 0.043, 0.045, 0.046, 0.044, 0.045 | Yes (alarm raised to 0.08 at update 59; never reached) |

## Against the card's "shown wrong if"

- **The new columns' scales: shown wrong.** The fine columns were clipped on 96 to 97% of their known frames, the whole run
  (`ex302.cols.fine_clipped_max`). Its alarm mark was raised to 0.97 before the start, then to 0.99. The columns mostly carry the
  sign of the error, not its size.
- **The crossing horizon (A7):** "none" on 48 to 49% of rail frames in contact, under half all run. Not shown wrong, but it sits at
  the edge.
- **The flick lesson's start, the misses' weight, a flick row with some hit: shown wrong.** The flick error at the ready moment did
  not fall (18.4 → 17.9 degrees). Flick rows grew 735 → 2,811 an update as he held the rail more, so the lesson was not starved of
  rows at the end.
- **The pre-aim's target:** shown wrong for the rail (30 → 37 degrees), not for rockets (39 → 35).
- **Damage weights: shown wrong on the second line.** Rockets crowd the rail out: rockets 27% in hand against the rail's 1.8%.
  Rail damage rose in the last 20 updates (0.13 → 0.40 a minute beyond 768) while his frag share fell (57.8 → 48.8% in the checks).
- **The click trigger's pull:** its add reached 0.050 at update 84, against the hold trigger's 0.0015. The card's line (larger than
  the hold trigger's) was met from the start, at sizes judged noise (W-221). At the end it is half of ex_3.0_1's 0.114. The mark was
  raised 0.05 → 0.08 at update 84.
- **The near zone and the wait's damage:** `hold_better` 0.13 to 0.21 against `fire_better` 0.34 to 0.44 on rail frames. Not shown
  wrong.
- **B1-B9's weights:** grew. Not shown wrong.

## Flags all run

- The aim's pull: the aim's shared layers moved 0.27 → 1.80 times their start's size. This was known since 3.0g. Its alarm is over
  1.0, and the trainer flagged it on every update from about update 10.
- The trainer's line "the enemy as his target in contact" (`d30g.en_contact` 0.10 to 0.12): inherited from 3.0g, judged known
  (ex_3.0_1 ran at 0.01 to 0.03); the run's own alarm on it (under 0.04) never tripped.

## Where it stopped improving

The checks rose from update 0 to 20 (50.5 → 68.5%) and held to 80, apart from update 60's 56.5%. That rise came with the lightning
gun still about 70% in hand and 87% of his frags. So it is not a weapon change: the likely source is more training against a frozen
copy of the same network (any training does that), together with the click lesson.

From update 60 the lightning gun's unpaid damage moved him off it: in hand 64% (40-49) to 56% (90-99), and 48% in the end check.
Rockets took most of that time and the rail a little. His rail aim did not improve to match:
- The fired share on ready-hit frames fell 33 → 27%.
- The flick error did not fall.
- The rail's pre-aim got worse.

He began fewer fights (51 → 44%). In the last 20 updates the wins fell, in training's own games and in the check.

# The second 100 updates (W-223)

The owner, 12-17 after the end report: "Yeah no promotion obviously, but I'm curious if we give him another 100 updates what happens,
can you let it run for longer". Resumed 2026-12-17 14:47 from the save at run-update 100 with nothing changed. `updates` was raised to
200. Ended 2026-12-18 05:44, all 200 updates, no crash; nothing of the run left running. The end save:
`data/exploiters/ex_3.0_2/policy_u200.pt` (`policy.pt` there stays update 100's).

## Checks against 3.0d's end (200 games)

| Run-update | Record | Win | Frag share | LG / rockets / rail in hand | LG / rockets / rail share of his frags | Rail shots a minute, hit rate | Fights begun by him |
|---|---|---|---|---|---|---|---|
| 100 | 92-108 | 46.0% | 48.8% | 48.1 / 31.8 / 3.1% | 79.5 / 12.7 / 1.2% | 0.20, 54% | 43.9% |
| 120 | 87-113 | 43.5% | 46.7% | 50.1 / 29.5 / 1.9% | 78.4 / 12.5 / 1.1% | 0.16, 53% | 43.8% |
| 140 | 61-139 | 30.5% | 41.5% | 37.2 / 41.4 / 4.3% | 73.1 / 18.2 / 2.0% | 0.32, 59% | 36.4% |
| 160 | 35-165 | 17.5% | 32.5% | 25.3 / 46.2 / 10.4% | 55.4 / 25.2 / 11.5% | 0.98, 64% | 32.9% |
| 180 | 52-148 | 26.0% | 37.2% | 20.3 / 39.4 / 19.2% | 25.9 / 21.3 / 44.1% | 2.38, 72% | 38.2% |
| 200 (end) | 79-121 | 39.5% | 42.0% | 13.2 / 26.3 / 42.0% | 9.9 / 9.8 / 73.5% | 4.35, 76% | 47.3% |

At update 200 his damage a minute by range is mostly the rail:

| Range | Rail | Rockets | LG |
|---|---|---|---|
| Inside 500 | 174 | 56 | 19 |
| 500 to 768 | 70 | 6 | 2 |
| Beyond 768 | 21 | 1 | 0 |

So 8% of his rail damage comes from beyond 768, against 3% at update 100.

By map at the end: aerowalk 20-0 (64% frag share), bloodrun 16-4, hektik 16-4. The worst: campgrounds 0-20 (12%), battleforged 1-19,
cure 2-18. From update 100 to 160 he left the lightning gun mostly for rockets and lost more, to 17.5%. From 160 to 200 he took the rail
up and won part of it back, to 39.5%.

## The card's readouts, updates 100 to 200 (means of ten updates: 90-99, 100-109, 120-129, 140-149, 160-169, 180-189, 190-199)

| Readout | Numbers |
|---|---|
| Fired on frames where a ready rail shot would hit | 26.6, 26.0, 26.8, 24.6, 28.0, 33.1, 38.3% |
| Flick error when the rail can fire | 17.9, 22.3, 18.0, 14.6, 13.2, 15.7, 17.9 degrees |
| Crosshair error at a fresh sighting, rail; within 15 degrees | 37.1, 36.2, 34.4, 33.5, 30.1, 26.7, 28.6 degrees; 30, 34, 33, 37, 42, 45, 43% |
| The same, rockets | 35.4, 35.3, 35.0, 35.1, 37.0, 41.0, 42.6 degrees |
| LG / rockets / rail in hand | 56 / 27 / 1.8% -> 52 / 26 / 1.7 -> 51 / 29 / 2.4 -> 39 / 39 / 4.5 -> 25 / 45 / 12 -> 20 / 39 / 21 -> 15 / 32 / 33% |
| Rail shots a minute; rail damage a minute beyond 768 | 0.13, 0.14, 0.21, 0.39, 1.28, 2.58, 3.71; 0.40, 0.41, 0.53, 1.19, 4.08, 10.8, 17.3 |
| Rockets out of sight a minute, hit share | 0.42, 0.48, 0.45, 0.44, 0.40, 0.32, 0.25; 11, 11, 11, 14, 15, 16, 15% |
| Fights begun; mega; red | 46 / 54 / 50% -> 45 / 54 / 54 -> 44 / 47 / 50 -> 37 / 38 / 42 -> 32 / 30 / 32 -> 38 / 32 / 39 -> 43 / 31 / 40% |
| The new columns' weights | 4.26, 4.61, 5.16, 5.67, 6.35, 7.05, 7.47 |
| Flick rows an update | 2,811, 2,876, 4,456, 8,486, 25,240, 44,890, 63,960 |
| Fine columns clipped (max) | 0.97 throughout |
| A7 at "none" on rail frames in contact | 49, 49, 51, 54, 57, 58, 58% (over half from about update 130: the card's A7 line now shown wrong) |
| The click trigger's add | 0.051, 0.049, 0.059, 0.088, 0.24, 0.43, 0.51 (ex_3.0_1's 0.114; its alarm at 0.08 did not wake the session: see below) |
| Frames keeping the weapon in hand | 0.986 -> 0.969 (a switch every 33 frames; alarm under 0.97 from update 164) |
| The aim's pull | 1.77 -> 2.00 |
| kl | 0.045 to 0.054 |
| Training's win part a player-minute | 0.05, 0.08, -0.07, -0.21, -0.32, -0.21, -0.11 |

## A fault in the watcher, found and fixed

`tools/run/watch.py` remembered a fired alarm by its number alone. A mark the session raised (the click add's 0.05 -> 0.08 at update 84)
therefore never fired again: the click add passed 0.08 at about update 140 and reached 0.51 without an event. Fixed: the mark is part of
the fired key; `tests/run_tools/test_watch.py::test_a_raised_mark_fires_again_once` (it fails on the old code).

# The third stretch, updates 200 to 260 (W-224)

The owner, 12-18 after the second report: "I think we should give him 100 more updates. Make sure this checkpoint 200 is saved". Resumed
2026-12-18 07:28 from the save at run-update 200 with nothing changed (`updates` 300). At update 258 the owner said "end this when it
hits u250"; update 250 had passed and no save of it was kept, so on his choice it ran to update 260, its check took its copy of the
save, and the trainer was stopped at 16:07 (`tools/train30_stop.sh`). The check finished at 16:51; nothing of the run is left running
(`reaper.log`: "nothing of the run is left"). The end save: `data/exploiters/ex_3.0_2/policy_u260.pt`, read-only, sha256 equal to the
run folder's `policy.pt` and the check's `he.pt` (89e5df7e...).

## Checks against 3.0d's end (200 games)

| Run-update | Record | Win | Frag share | LG / rockets / rail in hand | LG / rockets / rail share of his frags | Rail shots a minute, hit rate | Fights begun by him |
|---|---|---|---|---|---|---|---|
| 200 | 79-121 | 39.5% | 42.0% | 13.2 / 26.3 / 42.0% | 9.9 / 9.8 / 73.5% | 4.35, 76% | 47.3% |
| 220 | 110-90 | 55.0% | 49.4% | 4.2 / 13.7 / 63.8% | 0.8 / 3.4 / 91.5% | 6.07, 78% | 53.9% |
| 240 | 114-86 | 57.0% | 50.7% | 2.3 / 13.4 / 66.9% | 0.5 / 3.3 / 92.3% | 6.29, 80% | 54.0% |
| 260 (end) | 117-83 | 58.5% | 50.0% | 1.1 / 11.2 / 70.8% | 0.1 / 2.8 / 93.8% | 6.65, 77% | 57.0% |

At update 260 his rail damage a minute: 244 inside 500, 124 from 500 to 768, 43 beyond 768 (10% from beyond 768). The lightning gun
deals 0.5 a minute.

## By map at update 260: he wins where he holds the rail

| Map | Record | Frag share | Rail held, his time alive | The enemy's | Rail's share of his frags | Record at update 0 |
|---|---|---|---|---|---|---|
| bloodrun | 20-0 | 77% | 92% | 15% | 97% | 10-10 |
| aerowalk | 20-0 | 69% | 88% | 30% | 96% | 7-13 |
| hektik | 19-1 | 66% | 90% | 29% | 97% | 11-9 |
| furiousheights | 18-2 | 63% | 84% | 26% | 95% | 9-11 |
| sinister | 15-5 | 60% | 88% | 36% | 98% | 14-6 |
| toxicity | 12-8 | 56% | 80% | 24% | 92% | 14-6 |
| battleforged | 6-14 | 40% | 83% | 44% | 97% | 13-7 |
| cure | 5-15 | 34% | 64% | 57% | 95% | 8-12 |
| campgrounds | 2-18 | 14% | 47% | 40% | 94% | 5-15 |
| lostworld | 0-20 | 23% | no rail on the map | - | 0% (rockets 85%) | 10-10 |

Lostworld has no railgun (`server/plugin/duel_items.json`): there he has only rockets left and holds the lightning gun 17% of his time,
and loses every game (10-10 at the start). Campgrounds and cure are the rail maps where he holds the rail least and the enemy as often.

## The card's readouts, updates 190 to 260 (means of ten updates: 190-199, 200-209, 220-229, 240-249, 250-259)

| Readout | Numbers |
|---|---|
| Fired on frames where a ready rail shot would hit | 38.3, 36.6, 33.3, 29.9, 33.6% |
| Flick error when the rail can fire | 17.9, 18.2, 17.1, 14.9, 13.8 degrees |
| Crosshair error at a fresh sighting, rail; within 15 degrees | 28.6, 31.0, 33.4, 32.7, 32.5 degrees; 43, 40, 37, 37, 38% |
| The same, rockets | 42.6, 42.5, 42.7, 40.7, 42.9 degrees |
| LG / rockets / rail in hand | 15 / 32 / 33 -> 13 / 23 / 41 -> 5 / 13 / 63 -> 2 / 13 / 69 -> 2 / 14 / 69% |
| The new columns' weights | 7.47, 7.91, 8.69, 9.57, 9.94 |
| Flick rows an update | 63,955, 76,692, 104,650, 111,531, 110,694 |
| A7 at "none" on rail frames in contact | 58, 56, 56, 56, 57% |
| The click trigger's add | 0.51, 0.60, 0.74, 0.75, 0.77 |
| Frames keeping the weapon in hand | 0.969, 0.977, 0.981, 0.984, 0.985 |
| The chooser's spread (its largest less smallest score, the three main weapons) | 3.48, 4.06, 4.85, 5.56, 5.94 (alarm over 5.0 from update 232) |
| The aim's pull | 2.00, 2.06, 2.06, 2.11, 2.12 |
| kl | 0.050 to 0.052 |
| Training's win part a player-minute | -0.11, -0.13, 0.08, 0.12, 0.12 |

## The chooser's regularization did not hold its output

`g30_chooser_pull` (0.2) pulls the chooser's last layer's weights (`move_aim.v3.ch_out.*`) toward zero after every step
(`teacher/train/ppo_epoch30.py:256`). Those weights' distance from zero stayed at 1.13 to 1.15 from about update 120, while the chooser's
spread rose from 2.9 to 6.05 (rail about 400 times another main weapon's odds from the chooser alone, his frames' mean): the layers below
it are not pulled. To decide with the owner: a cost on the chooser's output, not its weights, and the spread read by range and by
whether he holds the rail before its size is set.

## What it leaves

A rail player: 58.5% against 3.0d's end, 93.8% of his frags with the rail, the lightning gun given up (1% in hand). He beats 3.0d on
the maps where he holds the rail and loses where he cannot. Kept as an exploiter at update 260; promotion: none (owner). A rail hit rate
of 77% is to be checked against human limits (rule 12) before people play this save.
