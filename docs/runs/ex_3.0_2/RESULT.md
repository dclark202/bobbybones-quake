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
