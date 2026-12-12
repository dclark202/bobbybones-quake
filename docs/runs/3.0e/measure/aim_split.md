# Where his crosshair error at range comes from (W-132): stopped after V0 and V1

`WORKLOG.csv` W-132; the question is in `docs/runs/3.0e/AIM_AT_RANGE.md` (action 2). Script: `tests/e30/measure_aim_split.py` (its note
says how). Numbers: `aim_split.json` beside this file.

**Stopped.** The owner dropped the measurement on 12-11 ("we can forego the aim test"). Only V0 (as he is) and V1 (turn and pitch played
at the median of his odds) were played in full. **Not run:** V2 (the hand's noise off) and V3 (the sight error off) were playing when
the stop came and were ended unfinished, so they have no records. V4 (the dice's memory 0), V4b (500 ms), V5p and V6 (V1 + V2 + V3)
were never started. V5 as asked (every stage of the hand off) cannot be played through the hand's settings or arguments: the first
stage, the mouse's inertia (MOUSE_SMOOTH, MOUSE_SMOOTH_FINE), is a constant in `game/game_base1_aim.py` and `game/game_base1_const.py`,
not a setting. The script's V5p would have turned off only the second stage (HB_FC = 1e6) and the noise. It was not run.

**What was played.** The control save `data/runs/start_30e_from_30d/control_30d_end.pt` (3.0d's end on list 30e, under its own block)
against itself in the checks' arena, both seats alike, `settings/game.toml` as it is. Each variant played the same 10 maps with the
same seeds (5000 + 7 x the map's index), 2 whole matches a map, 960,000 seat-frames. CPU only, logical cores 2-5 and 10-17, except
that 8 of V1's 10 processes ran on all 20 cores for their first minutes, until the coordinator's change of plan. The hit probe is
W-130's. It matched the game's own hit on 44,897 of 44,897 (V0) and 42,247 of 42,247 (V1) real lightning shots on qualifying frames,
and on 13 of 13 and 2 of 2 rails.

**V0 against W-130.** At 768-1200: hit available on 15.1% of 9,424 frames (W-130: 15.2% of 22,769); median left-right error 2.56 deg
(2.45); half width 1.09 (1.10); yaw change a frame while tracking 0.73 / 4.26 (0.73 / 4.36). V0 reproduces W-130 within noise.
**Lightning:** his whole-game hit rate is 42.6% here, not the brief's 37%. These are all his lightning shots against himself in
3.0d's own game, every seat counted. The 37% was not traced to its check.

## Part 1. Each variant, by band (degrees; frames are qualifying seat-frames)

**overall**

| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| V0 | 137,723 | 39.4% | 3.16 / 6.91 / 14.58 | 1.94 / 4.40 / 9.39 | 2.68 | 1.63 / 6.29 (133,433) |
| V1 | 127,661 | 42.1% | 2.97 / 6.50 / 13.93 | 1.69 / 4.00 / 9.07 | 2.74 | 1.61 / 6.28 (123,430) |

**under 400**

| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| V0 | 70,383 | 49.1% | 4.03 / 8.28 / 16.37 | 2.24 / 5.05 / 10.39 | 4.19 | 2.24 / 7.78 (68,834) |
| V1 | 66,105 | 51.7% | 3.83 / 7.86 / 15.49 | 2.00 / 4.67 / 9.82 | 4.19 | 2.23 / 7.84 (64,652) |

**400-768**

| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| V0 | 56,203 | 32.3% | 2.42 / 5.06 / 10.63 | 1.65 / 3.54 / 7.43 | 1.97 | 1.19 / 4.53 (54,207) |
| V1 | 49,287 | 35.7% | 2.19 / 4.56 / 9.96 | 1.39 / 3.14 / 7.47 | 1.96 | 1.15 / 4.38 (47,438) |

**768-1200**

| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| V0 | 9,424 | 15.1% | 2.56 / 6.70 / 20.22 | 1.80 / 4.62 / 11.08 | 1.09 | 0.73 / 4.26 (8,854) |
| V1 | 10,328 | 17.7% | 2.29 / 6.20 / 19.67 | 1.40 / 3.57 / 10.02 | 1.11 | 0.66 / 4.29 (9,615) |

**1200 and over**

| variant | frames | hit available | left-right p50 / p75 / p90 | up-down p50 / p75 / p90 | half width p50 | yaw change a frame tracking p50 / p90 (frames) |
|---|---|---|---|---|---|---|
| V0 | 1,713 | 5.5% | 4.76 / 28.01 / 66.06 | 2.53 / 8.17 / 18.27 | 0.74 | 0.77 / 6.53 (1,538) |
| V1 | 1,941 | 7.6% | 4.03 / 21.01 / 75.80 | 1.98 / 5.39 / 13.55 | 0.76 | 0.48 / 5.47 (1,725) |

**The variants' whole games** (every seat, every shot; the probe's check on qualifying frames)

| variant | what | seat-frames played | lightning hit rate (shots) | rail hit rate (shots) | probe = game, lightning | probe = game, rail |
|---|---|---|---|---|---|---|
| V0 | as he is | 960,000 | 42.6% (52,943) | 7.7% (13) | 44,897 of 44,897 | 13 of 13 |
| V1 | turn and pitch at the median of his odds (the lean held at z = 0 at the draw) | 960,000 | 45.7% (49,944) | 50.0% (2) | 42,247 of 42,247 | 2 of 2 |

## Part 2. Per frame, V0 (as he is)

**a. The spread of his final odds within a frame** (degrees of command a frame)

| band | frames | turn sd p25 / p50 / p75 (mean; mean clamped to +-30) | turn interquartile range p50 / p75 | turn two-sided | pitch sd p50 (mean) | pitch interquartile range p50 / p75 | pitch two-sided |
|---|---|---|---|---|---|---|---|
| overall | 137,723 | 2.40 / 5.23 / 8.71 (5.93; 5.80) | 0.28 / 8.00 | 29.3% | 4.51 (4.69) | 2.40 / 7.50 | 35.5% |
| under 400 | 70,383 | 2.40 / 5.42 / 9.03 (6.06; 5.98) | 0.18 / 8.40 | 24.0% | 4.51 (4.66) | 3.52 / 7.52 | 33.9% |
| 400-768 | 56,203 | 2.44 / 5.13 / 8.49 (5.84; 5.69) | 0.65 / 8.03 | 32.9% | 4.48 (4.68) | 2.10 / 7.50 | 36.6% |
| 768-1200 | 9,424 | 2.18 / 4.66 / 7.96 (5.61; 5.23) | 0.67 / 7.00 | 44.2% | 4.78 (4.94) | 1.72 / 7.50 | 40.1% |
| 1200 and over | 1,713 | 2.22 / 4.54 / 7.79 (5.42; 5.21) | 0.34 / 6.00 | 48.2% | 4.49 (4.68) | 1.40 / 7.50 | 38.2% |

**b. The middle of his odds against the needed turn** (view degrees at the shot, each step's change by game_hand.shot_view_change without noise; the floor: the error left with the needed step)

| band | frames | left-right floor p50 / p75 | needed step reaches the box (frames) | turn \|median - needed\| p50 / p75 | turn \|drawn - needed\| p50 / p75 | the same on reaching frames: median / drawn p50 | turn in command deg: \|median - needed\| / \|drawn - needed\| p50 | up-down floor p50 | pitch \|median - needed\| / \|drawn - needed\| p50 |
|---|---|---|---|---|---|---|---|---|---|
| overall | 137,723 | 1.15 / 5.05 | 66.9% (92,107) | 1.33 / 2.18 | 1.39 / 2.21 | 1.27 / 1.30 | 30.03 / 31.00 | 0.30 | 0.92 / 1.04 |
| under 400 | 70,383 | 1.96 / 6.43 | 69.4% (48,851) | 1.40 / 2.22 | 1.45 / 2.25 | 1.46 / 1.49 | 30.00 / 30.82 | 0.39 | 0.97 / 1.12 |
| 400-768 | 56,203 | 0.54 / 3.25 | 66.6% (37,431) | 1.20 / 2.11 | 1.26 / 2.16 | 1.13 / 1.15 | 30.00 / 30.82 | 0.23 | 0.88 / 0.96 |
| 768-1200 | 9,424 | 0.61 / 4.80 | 55.0% (5,181) | 1.41 / 2.22 | 1.46 / 2.24 | 1.10 / 1.11 | 45.00 / 45.00 | 0.27 | 0.91 / 1.04 |
| 1200 and over | 1,713 | 2.80 / 25.89 | 37.6% (644) | 1.91 / 2.25 | 1.96 / 2.25 | 1.06 / 1.06 | 47.00 / 50.50 | 0.64 | 1.40 / 1.40 |

**d. The error carried in against this frame's turn** (degrees, medians)

| band | frames | left-right at the frame's start | left-right at the shot | his turn reduced it | up-down at the start | up-down at the shot | his turn reduced it |
|---|---|---|---|---|---|---|---|
| overall | 137,723 | 3.43 | 3.16 | 59.0% | 2.12 | 1.94 | 56.4% |
| under 400 | 70,383 | 4.41 | 4.03 | 61.5% | 2.47 | 2.24 | 57.1% |
| 400-768 | 56,203 | 2.60 | 2.42 | 56.1% | 1.78 | 1.65 | 55.3% |
| 768-1200 | 9,424 | 2.70 | 2.56 | 57.1% | 1.91 | 1.80 | 55.9% |
| 1200 and over | 1,713 | 5.06 | 4.76 | 63.1% | 2.71 | 2.53 | 61.1% |

In b., "command deg" is the step's size in the turn's own table. A shot leaves at the frame's first substep (8 of the frame's 25 ms),
after the mouse's inertia and the 4 Hz stage. So the 61 steps move the shot's yaw by only about +-2.3 deg, and wherever the box is out
of reach the needed step sits at +-60. The view degrees are the measure to read.

## Part 2c. What the trainer's d30 aim readouts count (`teacher/train/aux_track30.py` d30_frame, lines 386-402, and d30_record)

They are computed on the final logits after `draw30.frame`, every add in (`teacher/train/rollout_step30.py` line 393).
- `turn_sd`: the mean, over his alive frames, of the standard deviation of that frame's turn odds over the turn's steps clamped to
  +-30 deg. This is the spread within a frame.
- `two_sided`: the share of frames with at least 10% of the odds below zero and at least 10% above.
- `fastest`: the share of frames whose most likely step is +-30 deg or more.
- The `_view` versions count the same on frames where `fg_state` column 2 is set (`env.visible`: the enemy in sight, not "noticed").

None of them is the spread of the drawn turn across frames.

## Reading (V0 and V1 only)

At 768-1200 his median left-right error is 2.56 deg against a half width of 1.09 deg. Playing the middle of his odds (V1) brings it
to 2.29 deg, 0.27 deg or 11% less, and raises the frames with a hit available from 15.1% to 17.7%. The spread of his turn odds is
therefore a small part of the error.

Within a frame the middle of his odds is about as far from the needed turn as the drawn turn is: 1.41 against 1.46 view degrees at
the shot. On the frames where the box can be reached it is 1.10 against 1.11.

The error is mostly carried in from earlier frames. It is 2.70 deg at the frame's start and 2.56 deg at the shot, and his turn
reduces it on 57.1% of frames.

The hand's noise (V2), the sight error (V3), the dice's memory (V4) and the floor with a perfect hand and eyes (V6) were not
measured. The split between the eyes, the hand and his untrained aim is therefore not settled.
