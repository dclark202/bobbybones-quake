# Three rail triggers on 3.0d's end (W-130)

`WORKLOG.csv` W-130; the card's "A measurement once the build is in" (`docs/runs/3.0e/CARD.md`), W-128 item 3. Script:
`tests/e30/measure_rail_triggers.py` (its note says how); numbers: `rail_triggers.json` beside this file.

**What was played.** The control save `data/runs/start_30e_from_30d/control_30d_end.pt` (3.0d's end on list 30e, under 3.0d's own
block) against itself in the checks' arena (`checks/arena.py` play, `checks/torch_seats.py`), `settings/game.toml` as it is, 4 whole
matches on each of the 10 maps (one process a map, CPU only, pinned to logical cores 2-5 and 10-17, mask 0x3FC3C), 1,958,400
seat-frames, 277,624 qualifying (he and the enemy alive, the enemy noticed in view), 18.8 minutes of wall time. Nothing he did was
changed.

**What is counted.** T1: the main inputs' "crosshair on him" (the seen place, 100 ms old, his sight error). T2 before: the railgun
row's "crosshair on the point". T2 after: `weapon_rows.after_turn` on the railgun's aim point with the turn he chose
(`game_hand.shot_view_change`, no noise), made for the railgun on every seat whatever he holds (the game makes it only for the weapon
that will be in his hand). T3: a rail leaving on that frame truly hits: the game's own `_shot_line` and `_seg_box` from the
eye and yaw of the frame's first substep with its end pitch (his hand's noise in it) against the enemy's box at the frame's start, as
`_shot_instant` does, with nothing fired. **The probe checked against the game:** on every real shot of a qualifying seat that left
on its frame, the same line and box at the weapon's range gave the game's own result on 90,172 of 90,172 lightning shots (43,042
hits) and 20 of 20 rails (11 hits). P(hit | flag) is per frame: every frame the flag is on counts, not only the first frame a
trigger would fire on.

## 1. How often each flag is on, and how often a rail on a flagged frame truly hits

| band | frames | T3 hit available | T1 on him (seen place) on / P(hit) (frames) | T2 on the point, before the turn on / P(hit) (frames) | T2 on the point, after the turn on / P(hit) (frames) |
|---|---|---|---|---|---|
| overall | 277,624 | 39.1% | 36.2% / 60.1% (100,401) | 40.8% / 76.7% (113,252) | 42.7% / 77.9% (118,663) |
| under 400 | 138,378 | 49.7% | 46.9% / 62.6% (64,929) | 50.2% / 81.4% (69,489) | 52.4% / 81.4% (72,586) |
| 400-768 | 113,365 | 32.0% | 28.1% / 56.6% (31,897) | 34.7% / 70.6% (39,321) | 36.5% / 73.7% (41,333) |
| 768-1200 | 22,769 | 15.2% | 15.0% / 45.0% (3,427) | 18.7% / 56.6% (4,254) | 19.9% / 62.7% (4,535) |
| 1200 and over | 3,112 | 4.0% | 4.8% / 33.8% (148) | 6.0% / 39.9% (188) | 6.7% / 47.9% (209) |

The share of hit frames each flag catches (P(flag | hit available)): overall T1 55.6%, T2 before 80.0%, T2 after 85.1%; at 768-1200
44%, 69%, 82% (of 3,472 hit frames); 1200 and over 40%, 60%, 80% (of 125).

## 2. The true crosshair error (degrees, his shot view against the box's middle) and his view's jitter

| band | frames | left-right p25 / p50 / p75 / p90 | up-down p25 / p50 / p75 / p90 | half width p50 | half height p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| overall | 277,624 | 1.344 / 3.127 / 6.706 / 14.103 | 0.82 / 1.912 / 4.338 / 9.421 | 2.642 | 3.995 | 1.609 / 6.176 (268,798) |
| under 400 | 138,378 | 1.791 / 3.989 / 8.038 / 15.403 | 0.952 / 2.207 / 4.941 / 10.253 | 4.181 | 6.211 | 2.181 / 7.57 (135,440) |
| 400-768 | 113,365 | 1.063 / 2.395 / 4.999 / 10.71 | 0.707 / 1.623 / 3.554 / 7.822 | 1.955 | 2.991 | 1.208 / 4.565 (109,240) |
| 768-1200 | 22,769 | 0.99 / 2.447 / 6.132 / 19.381 | 0.75 / 1.764 / 4.305 / 10.653 | 1.101 | 1.801 | 0.725 / 4.36 (21,403) |
| 1200 and over | 3,112 | 1.72 / 5.416 / 26.313 / 61.449 | 0.991 / 2.702 / 7.509 / 14.198 | 0.726 | 1.205 | 0.615 / 6.295 (2,715) |

## 3. P(true hit | flag) by the enemy's sideways speed (his true velocity across the line from the eye, units a second)

| band | sideways speed | frames | T3 share | P(hit given T1) (frames) | P(hit given T2 before) (frames) | P(hit given T2 after) (frames) |
|---|---|---|---|---|---|---|
| overall | under 100 | 71,450 | 41.4% | 77.0% (27,861) | 76.2% (29,258) | 79.4% (30,464) |
| overall | 100-250 | 95,560 | 38.6% | 65.9% (37,044) | 74.3% (39,571) | 75.9% (41,464) |
| overall | 250 and over | 110,614 | 38.1% | 40.7% (35,496) | 79.1% (44,423) | 78.8% (46,735) |
| under 400 | under 100 | 33,754 | 54.1% | 81.4% (17,201) | 82.0% (17,263) | 83.9% (17,921) |
| under 400 | 100-250 | 46,624 | 49.9% | 69.1% (23,631) | 79.0% (24,234) | 79.5% (25,118) |
| under 400 | 250 and over | 58,000 | 46.9% | 42.8% (24,097) | 83.2% (27,992) | 81.5% (29,547) |
| 400-768 | under 100 | 30,142 | 33.8% | 71.8% (9,511) | 69.5% (10,679) | 74.5% (11,147) |
| 400-768 | 100-250 | 39,108 | 31.2% | 61.5% (11,920) | 68.2% (13,577) | 71.2% (14,446) |
| 400-768 | 250 and over | 44,115 | 31.4% | 37.3% (10,466) | 73.6% (15,065) | 75.4% (15,740) |
| 768-1200 | under 100 | 6,513 | 15.9% | 55.2% (1,097) | 55.6% (1,252) | 62.5% (1,335) |
| 768-1200 | 100-250 | 8,646 | 16.2% | 50.1% (1,425) | 57.4% (1,686) | 63.9% (1,813) |
| 768-1200 | 250 and over | 7,610 | 13.6% | 24.6% (905) | 56.5% (1,316) | 61.4% (1,387) |
| 1200 and over | under 100 | 1,041 | 4.0% | 40.4% (52) | 34.4% (64) | 54.1% (61) |
| 1200 and over | 100-250 | 1,182 | 5.4% | 42.6% (68) | 54.0% (74) | 62.1% (87) |
| 1200 and over | 250 and over | 889 | 2.1% | 0.0% (28) | 26.0% (50) | 21.3% (61) |


## 4. How long a hit stays available

Runs of consecutive frames of one seat with T3 true (all distances): 24,196 runs, 108,616 frames. Median 3 frames (75 ms), mean
4.49, 90th percentile 11. Runs of 1 frame 27.9%, 2 frames 18.8%, 3 frames 12.1%, 4 or more 41.2%; the runs of 4 or more hold 77.3%
of the hit frames. Not split by distance (the runs were not tagged with it).

## 5. Which is the limit

The stale place is a real limit and the predicted place removes it: against an enemy crossing at 250 a second or more, a rail on a
T1 frame truly hits 40.7% of the time (35,496 frames) and on a T2 frame 79.1% (44,423); against a near-still enemy the two are equal
(77.0% and 76.2%); overall T1 60.1% against T2 76.7%, and T1 catches 55.6% of the hit frames against T2's 80.0%. The trigger's
blindness to the turn costs little up close (81.4% before and after, under 400) and grows with distance (768-1200: 56.6% to 62.7%,
catching 69% to 82% of the hit frames; 1200 and over: 39.9% to 47.9% on 188 and 209 frames). The jitter sets how often a hit exists
at all: a hit is there on 49.7% of frames under 400, 32.0% at 400-768, 15.2% at 768-1200 and 4.0% beyond, as the enemy's half width
falls from 4.18 to 1.10 to 0.73 degrees while his median left-right error stays 2.4 to 2.5 degrees from 400 to 1,200 and his yaw moves
0.73 degrees a frame at the median and 4.36 at the 90th percentile at 768-1200. Beyond 768 even the best-informed trigger (T2 after)
is right on 62.7% of its frames, and 37.3% of the frames it is on are misses made by the view's error itself. Up to 768 the
information is the limit (T1 to T2); beyond 768 the hand is: a hit is available on 15.2% of frames, about 9 frames in a rail's 1.5 s
reload, in runs whose median is 3 frames, so a trigger whose finger holds 100 ms (4 frames) must fire inside a window that is often
already closing.
