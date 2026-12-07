# 3.0c: the report

Ran 2026-12-06 14:17:52 to 2026-12-07 06:00:55 in the first repository (`duel_gru_3_0c`, commit `47f2017`): 146 updates, exit 0.
Kept: `keep/policy_end_30c.pt` + `opt_end_30c.pt` (first repository, `data/sim_runs/duel_gru_3_0c/`). `PLAYED.md` in this folder
is the settings as played. Read from `watch/watch.log` (every check, flag and readout) on 2026-12-07; helpers (ramp, self-play
logger, the monitoring session's log tails) stopped the same morning.

## Verdict

He adapted to the new game and his hitscan came back: 177-23 against 2.2e's end at the last check, lightning 42% (above 2.4i's
37-41%), rockets kept at 47%. The card's three alarms on the aim never fired. **His aim is not smooth**: the view's change of
speed 1.23 / 4.27 deg/frame (typical / large) against 2.4i's 0.61 / 2.2 and people's 0.4-0.5 / 1.4-1.9, and it barely moved in
145 updates. The hand did not make him smooth; the hit rate rose because he tracks the enemy more, not because he moves less.
Not yet measured (rule 21): the record in 2.2e's own game and with each seat under its own hand.

## The record against the control (2.2e's end in 3.0c's game, 200 games, about +-7 points by chance)

| Update | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 145 (end) |
|---|---|---|---|---|---|---|---|---|
| Record | 80-120 | 122-78 | 136-64 | 146-54 | 165-35 | 165-35 | 168-32 | 177-23 |
| % | 40.0 | 61.0 | 68.0 | 73.0 | 82.5 | 82.5 | 84.0 | 88.5 |

Against 2.1d's end at update 80: 162-38 (81%). Update 20's 40% is the expected ramp dip (the card), not under 40%.
From 100 to 140 the record is flat within chance; 145 is 4.5 points above 140.

## The aim, his seat | the control's seat (lightning firing, enemy in view)

| Update | LG hit | MG hit | RL hit | LG shots/min | Change of view speed p50 / p90 | Enemy's motion explains | Jitter deg/frame² | Above 8 Hz | Reversals /s | Aim error deg |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 33.0 \| 34.3 | 29.9 \| 31.4 | 46.1 \| 46.8 | 130 \| 127 | 1.32 / 4.47 \| 1.23 / 4.27 | 0.24 \| 0.27 | 2.94 \| 2.83 | 10% \| 12% | 17.2 \| 18.2 | 12.7 \| 12.2 |
| 80 | 38.1 \| 32.2 | 33.8 \| 29.7 | 47.2 \| 46.6 | 145 \| 116 | 1.23 / 4.17 \| 1.41 / 4.47 | 0.32 \| 0.24 | 2.76 \| 2.98 | 13% \| 11% | 18.3 \| 18.5 | 11.4 \| 13.0 |
| 145 | 42.0 \| 31.0 | 37.2 \| 29.8 | 46.7 \| 47.0 | 144 \| 102 | 1.23 / 4.27 \| 1.48 / 4.57 | 0.36 \| 0.24 | 2.79 \| 3.05 | 14% \| 11% | 18.6 \| 18.6 | 11.0 \| 13.4 |

For scale: 2.4i 37-41% hitscan, 0.61 / 2.2, explains 0.55; 3.0a lightning 31%;
3.0b lightning 17% and 4.98 jitter; people 0.4-0.5 / 1.4-1.9, explains 0.26-0.56; the owner's jitter 0.91, the pros' 1.37.
His turn choice at the end: the most likely step is the fastest in 29% of frames (3.0b 34%), spread 4.65 deg a frame (3.0b 5.6).

## The rest of the game, at the end (his | the control's)

- Mega share 52.4% | 40.5%; red armor 38.6% | 38.4% (red was 5+ points under the control's at checks 20 to 80, flagged; closed by 100).
- Speed 309 | 297; time above 400 u/s 13.4% | 13.2% (under the control's at 20 and against 2.1d at 80, flagged; then level).
- Out-stacked: he dies 0.42, gets away 0.42 (control 0.64 / 0.31; pros 0.30 / 0.64). Weaker side hits first 0.33 (control 0.19;
  pros 0.47). Bigger stack wins 0.92 (pros 0.78).
- Target changes a minute, in / out of contact: 87.5 / 75.7 (76.1 / 59.5 at 20; 3.0b 68). The churn grew.
- Key changes asked / refused a second: 15.7 / 5.7, 36% refused (card: wrong if it stays near 39%). The finger inputs cut
  refusals by 3 points.
- Empty weapon in hand 1.35% | 0.66% (over 1.5% at 80, 100, 120, flagged; 3.0b's 12.9% did not return).
- Round mix as played: 75.3% whole games / 24.7% pro starts (asked 75 / 25).
- Behaviour flags: campgrounds, camped near the lightning gun 20% of the time (control 9%).
- `unify.first_err` at most 4.8e-6. No MAJOR line. One STALL line at 06:15, after the trainer's planned end.

## Against the card

| The card said | What happened |
|---|---|
| Hitscan between 2.4i's and 3.0b's, aim that feels natural | Hitscan above 2.4i's. Smoothness at 2x 2.4i's typical and large change of view speed, 3x people's |
| Shown wrong after 40 updates by view change over 1.5 typical | 1.29 at 40, 1.23 at the end: passed, but the bar was set at 2.5x 2.4i |
| Lightning hit under 25% | 35.8% at 40, 42% at the end |
| Lightning shots falling | 130 → 147 → 144 |
| Weakness: no small learner came out as smooth as a person under any hand (1.3-1.7 with 2.4i's hand) | Repeated: 1.23. 2.4i's 0.61 did not repeat |
| No width bonus: turn choice collapsing early | Did not collapse: spread 4.70 → 4.65 |

## What the failures at smooth aim share

aim6, aim7, 3.0a, 3.0b and now 3.0c each put the smoothing in the hand, after a turn step drawn fresh every 25 ms from a
distribution 4.65 degrees a frame wide. The hand filters the draw; the network never chooses a smooth path. His jitter (2.79) is
the same as the control's (3.05) under the same hand, so the hand sets it, not the training. The shared assumption is that
smoothness can be added after the choice. Rule 5 says change the structure: the hands choose a movement over a span of time (the
planned movement, `aim_b` in W-018), and the draw is held over that span, not redrawn each frame (W-021, where the randomness
comes from). It does not block the meld (owner 12-07, W-043): the aim config is the game, and the run after the meld changes it and
retrains the melded network on pay, as 3.0c retrained 2.2e's end.

## Not done yet

- Rule 21: 3.0c's end against 2.2e's end in 2.2e's own game, and with each seat under its own hand (3.0a's were 31-169 and 45-155).
- The server side for the owner's play test (on his word).
