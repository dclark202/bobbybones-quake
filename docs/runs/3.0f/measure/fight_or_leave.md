# Fight or leave, played both ways: is the difference steady enough to teach from? (W-162)

The stretch item of `docs/runs/3.0f/CARD.md` ("The stretch item: fight or leave, by playing both out"). This page gives only the
numbers and what each one is. No verdict: the design session and the owner decide.

## How it was done (ten lines)

1. The player: 3.0d's end converted to list 30e (`data/runs/start_30e_from_30d/control_30d_end.pt`, 3.0e's control) against itself, through the checks' own job (`checks/run.py` build_jobs), seats (`checks/torch_seats.py`) and the arena's set-up (`checks/arena.py` play(), copied line for line into `tests/branch/game.py`), one match a process, seat 0 his, each seat under the save's own block. 3.0d's keep (`data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`) loads and plays in this tree too; the control was used because it is what the 3.0e checks played as 3.0d.
2. The copy (`Game.copy`): one deepcopy of the game and both sides (network memories, held draw, slow plan, lever, brain, token, the draw's lean, the clocks), the torch streams by their states, and the movement library's own player state (`static playerState_t *players` in `game/engine/sim_api.c`, which no Python object holds) by its bytes (`tests/branch/cstate.py`: found in the process's memory, copied in and out as the stepping game changes). Nothing in `game/` was changed.
3. Moments: his item picker's readings (the frame its tick falls on), both alive, the enemy in his view on that frame or within the last 40 frames (1 s), at least 120 frames (3 s) after the last moment, from frame 200 on, not in the last 640 frames of regulation. Taken before the reading's frame, so both branches play that frame too.
4. Branches: F, his target held at "the enemy" (EN); L, held at the target with the highest score (his target logits after the pull and the lever) that is not EN, not absent (`tabsent`) and not masked (score above -1e4). "none" could be L (it was, at 22 of 903 moments). Held 80 frames (2.0 s) through the game's own measurement hook `env.force_intent` (`game/game_targets_intent.py`: read at once, past the lock, held) and his action's column 10; then free. The enemy free throughout; everything else his own draws.
5. Dice: K = 4 seed sets a moment; both branches of a set reseed every random stream alike (the game's 11 numpy streams in place, the draw's, the dice's, both held draws').
6. Values to 160 and 240 frames: "pay" = sum of gamma^t x his frame pay (the game's reward for seat 0 with the trainer's pay values: DMG_REWARD 0.005, DMG_TAKEN_W 0.9, LG_DMG_PAY 1, from `settings/game.toml`, as the trainer's game set-up sets them; the check's game builds with 0.004 and 2.0), gamma 0.999; "trainer" = pay + gamma^H v(H) + [long head's return - short head's return on r_long, each bootstrapped by its v2 column at H] (ppo_prep30 `_gae`: adv + long_c (adv2_long - adv2_short), long_c taken as 1, long_gamma 0.9998); v and v2 are his network's heads on his memory after the network step of frame H; "dmg" = damage he dealt minus damage he took (the pay terms dmg_dealt / dmg_taken divided back by their factors; with DMG_ENEMY_ONLY on, a fall's damage counts 1/0.9).
7. 16 worker processes (below normal, no window), maps in turn; started 17:14, stopped 18:15. Rows are whole moments only.

## The copy is the game (the proof)

`tests/branch/prove_copy.py`, 4 maps (bloodrun, toxicity, campgrounds, hektik; seed 711) x 5 moments (frames 399, 699, 999, 1299,
1599) = 20 moments; at each, a copy and the original each stepped 240 frames with no forcing and the dice as they were (started 17:06,
before 17:30's code). On all 4,800 compared frames: every action (both seats), every seat's pay, every pay term, r_long, the draw's lean,
both sides' network memory, held draw, slow plan odds, lever, brain state, token, and the movement library's player bytes were equal,
and so was every attribute of the game hashed by `tests/replay/common.py` state_digest, but two:

- `_en_ways_tables` (differs in 12 of 20 moments) and `_en_row_cache` (3 of 20): caches in `game/enemy_way.py` keyed by `id(field)`.
  A copy's fields are new objects with new ids, so the copy misses the cache once and rebuilds the same rows (the ways do not change
  during a game); the caches then hold a different number of entries. Hashed by their values (as `tests/e30/test_identical_30e.py`
  hashes them) they still differ by those extra entries. Nothing the game plays reads them differently: the actions and pay above are equal.
- Not hashed every frame (over 5 ms each, as the digest's own rule; hashed once at the start): the map's static fields, `item_rows`
  (his item beliefs: dynamic; its effect reaches his inputs, and his network memory was equal on every frame), `events_kept`, `teacher`.

So the copy plays identically to the original over 240 frames at 20 of 20 moments; the noise floor from the copy is zero. Each moment
took 330 to 680 s to prove under the load of the measurement (a state digest every frame).

## Common random numbers hold

`tests/branch/prove_crn.py` (toxicity, seed 701, 5 moments): run at 17:00, when the forcing was column 10 alone (see "Not what was asked"): two copies reseeded alike and forced alike played 240 frames with equal actions and pay on every frame at all 5 moments; a third copy with another seed set differed from frame 3 on at all 5. CRN HOLDS.

## The numbers

N = 903 moments x 4 seed sets; by map: {'bloodrun': 120, 'aerowalk': 130, 'lostworld': 97, 'sinister': 107, 'furiousheights': 111, 'battleforged': 103, 'campgrounds': 56, 'hektik': 62, 'toxicity': 61, 'cure': 56}

| horizon, value | mean F-L | spread across moments (SD of the moment means) | noise: mean SD over a moment's 4 seed sets | noise RMS SD | signal var / noise var (raw) | (signal var - noise var/4) / noise var | all 4 agree on sign | 3 of 4 agree | all 4 exactly 0 |
|---|---|---|---|---|---|---|---|---|---|
| 160 pay | 0.006 (se 0.018) | 0.530 | 0.660 | 0.862 | 0.38 | 0.13 | 22% | 69% | 0% |
| 160 trainer | -0.044 (se 0.019) | 0.576 | 0.714 | 0.917 | 0.39 | 0.14 | 24% | 69% | 0% |
| 160 dmg | 2.097 (se 0.993) | 29.838 | 41.112 | 50.685 | 0.35 | 0.10 | 12% | 51% | 4% |
| 240 pay | -0.004 (se 0.019) | 0.573 | 0.765 | 0.957 | 0.36 | 0.11 | 20% | 72% | 0% |
| 240 trainer | -0.049 (se 0.021) | 0.622 | 0.838 | 1.036 | 0.36 | 0.11 | 20% | 70% | 0% |
| 240 dmg | 1.336 (se 1.100) | 33.064 | 47.999 | 56.975 | 0.34 | 0.09 | 14% | 56% | 2% |

160 pay: stack: behind by over 50 -0.089 (n 260), behind by 0 to 50 -0.098 (n 150), level -0.471 (n 1), ahead by 0 to 50 0.052 (n 155), ahead by over 50 0.106 (n 337); dist: under 400 0.065 (n 286), 400 to 768 -0.020 (n 418), over 768 -0.024 (n 199); weapon: lightning 0.048 (n 646), rail -0.350 (n 3), rockets -0.088 (n 134), other -0.108 (n 120); drawn: drew the enemy 0.171 (n 168), drew the leave target -0.037 (n 647), drew another 0.005 (n 88)

160 trainer: stack: behind by over 50 -0.076 (n 260), behind by 0 to 50 -0.145 (n 150), level -0.704 (n 1), ahead by 0 to 50 -0.077 (n 155), ahead by over 50 0.043 (n 337); dist: under 400 0.021 (n 286), 400 to 768 -0.071 (n 418), over 768 -0.080 (n 199); weapon: lightning -0.007 (n 646), rail -0.525 (n 3), rockets -0.103 (n 134), other -0.164 (n 120); drawn: drew the enemy 0.118 (n 168), drew the leave target -0.092 (n 647), drew another -0.002 (n 88)

160 dmg: stack: behind by over 50 2.247 (n 260), behind by 0 to 50 3.480 (n 150), level -22.111 (n 1), ahead by 0 to 50 -2.631 (n 155), ahead by over 50 3.613 (n 337); dist: under 400 3.181 (n 286), 400 to 768 2.175 (n 418), over 768 0.377 (n 199); weapon: lightning 4.041 (n 646), rail -16.167 (n 3), rockets -1.957 (n 134), other -3.383 (n 120); drawn: drew the enemy 4.000 (n 168), drew the leave target 1.094 (n 647), drew another 5.843 (n 88)

240 pay: stack: behind by over 50 -0.069 (n 260), behind by 0 to 50 -0.122 (n 150), level -1.115 (n 1), ahead by 0 to 50 0.006 (n 155), ahead by over 50 0.097 (n 337); dist: under 400 0.051 (n 286), 400 to 768 -0.033 (n 418), over 768 -0.021 (n 199); weapon: lightning 0.035 (n 646), rail -0.578 (n 3), rockets -0.101 (n 134), other -0.089 (n 120); drawn: drew the enemy 0.170 (n 168), drew the leave target -0.054 (n 647), drew another 0.032 (n 88)

240 trainer: stack: behind by over 50 -0.074 (n 260), behind by 0 to 50 -0.180 (n 150), level -0.711 (n 1), ahead by 0 to 50 -0.090 (n 155), ahead by over 50 0.049 (n 337); dist: under 400 0.008 (n 286), 400 to 768 -0.076 (n 418), over 768 -0.076 (n 199); weapon: lightning -0.014 (n 646), rail -0.697 (n 3), rockets -0.135 (n 134), other -0.130 (n 120); drawn: drew the enemy 0.101 (n 168), drew the leave target -0.099 (n 647), drew another 0.028 (n 88)

240 dmg: stack: behind by over 50 2.364 (n 260), behind by 0 to 50 0.758 (n 150), level -40.111 (n 1), ahead by 0 to 50 -3.701 (n 155), ahead by over 50 3.239 (n 337); dist: under 400 3.081 (n 286), 400 to 768 1.096 (n 418), over 768 -0.669 (n 199); weapon: lightning 3.677 (n 646), rail -28.417 (n 3), rockets -4.136 (n 134), other -4.412 (n 120); drawn: drew the enemy 3.363 (n 168), drew the leave target 0.096 (n 647), drew another 6.580 (n 88)

away: {'branches': 3612, 'dist': 0.4390919158361019, 'los': 0.7787929125138427, 'either': 0.8480066445182725}
drawn: {'enemy': 0.18604651162790697, 'leave_target': 0.716500553709856, 'p_enemy_median': 0.00021668459727004416, 'p_enemy_p90': 0.9554144651617574, 'p_enemy_max': 0.9999970487426577, 'leave_names': {'LG': 174, 'MH': 138, 'RA': 190, 'RG': 28, 'RL': 72, 'YA': 204, 'YA2': 75, 'none': 22}}
deaths in 6 s: {'F': 0.3178294573643411, 'L': 0.26578073089701, 'F_killed': 0.3333333333333333, 'L_killed': 0.2655038759689923}
his game target the forced one, share of the hold's frames: {'F': 1.0, 'L': 1.0}
cost: {'secs_per_moment_mean': 53.08474572974846, 'secs_per_moment_median': 51.64264535903931, 'frames_per_moment': 1928, 'frames_a_second': 37.333486435402584, 'added_match_frames_per_match_frame_one_seat': 6.0, 'added_match_frames_per_match_frame_both_seats': 12.0}

What each line is:

- mean F-L: the mean over moments of a moment's mean over its 4 seed sets of (F's value - L's value); se: its standard error over moments.
- spread across moments: the standard deviation over moments of those moment means (the signal, with a quarter of the noise variance still in it).
- noise: the standard deviation of F-L over a moment's 4 seed sets, its mean over moments, and its root mean square (the square root of the mean variance).
- signal var / noise var (raw): the variance across moments of the moment means over the mean variance within a moment; the next column takes the noise's share out of the first (var of means - noise var / 4), so it is the moments' own variance over one seed set's noise variance. F-19's gate (a) is the raw form of this ratio.
- all 4 agree / 3 of 4 agree: the share of moments whose 4 seed sets give F-L all above zero or all below (3 of 4 the same side); zeros count on neither side; "all 4 exactly 0": the share with no difference at all.
- The splits (stack = his health + armor minus the enemy's at the moment; distance at the moment; the weapon in his hand; what his own draw gave as target on the moment's frame): the mean of the moment means in each bin, n moments. "Rail" has n 3; "level" n 1.
- away: of the 3,612 L branches, the share where the distance to the enemy at the hold's end (frame 80) was above the distance at the moment ("dist"), where on some frame of the hold neither saw the other while he was alive ("los"), and either.
- drawn: the share of moments whose drawn target on the moment's frame was the enemy or the leave target; p_enemy: his probability of the enemy target from his target scores (median, 90th centile, max); leave_names: what L was.
- deaths in 6 s: the share of branches in which he died (F, L) or killed the enemy (F_killed, L_killed) within 240 frames.
- his game target the forced one: the share of the hold's 80 frames on which the game's own target (env.intent) was the forced one.
- cost: seconds of wall clock per moment (2 branches x 4 seed sets x 241 frames, with the copies) in one worker process on one core, while 16 to 20 such processes shared 20 logical cores; frames a second = 1928 / the median. A moment adds 2 x 4 x 240 = 1,920 frames of a two-seat match. At one moment per 8 s (320 frames) of game per seat, that is 6.0 frames of extra play per frame of the rollout for one seat's moments, 12.0 for both seats': 600% and 1,200% of the rollout's play, before any batching across matches (the trainer steps its games in batches; this measurement steps one match a process, so seconds here are not the trainer's seconds).

## What could not be done, and what is not as asked

- The first 238 moments (16:58 to 17:14, in `data/branch_30f/colforce/`, not in these tables) forced the target through his action's column 10 alone. The game reads that column only at its readings and not while its lock holds (`game/game_targets_intent.py`: `live & may`), so the forced target may not have been his target in the game on many of those frames (not measured). Those plays were stopped at 17:14 and restarted with the game's own hook `env.force_intent`; on the restart the forced target was the game's target on 100% of the hold's frames in both branches. `tests/branch/prove_crn.py` ran before the change (column-10 forcing); what it shows (same seeds, same plays; other seeds, other plays) does not depend on how the target is forced.
- The end value is his network's own v and v2 (as the brief asked), not the truth-seeing critic or win judge F-19's gate (b) names; long_c is taken as 1 (the trainer caps it per update).
- 3.0d's game: the pay values are the trainer's (DMG_REWARD 0.005, DMG_TAKEN_W 0.9, LG_DMG_PAY 1); the rest of the game is the checks' (the checks' seat settings from the save: hold 8 s, free contact 1, weapon own 1; no item runs, no staggered starts).
- Copies share one thing by reference: the movement library's handle (`World`), whose player state is copied by bytes. Caches keyed by `id()` in `game/enemy_way.py` refill in a copy (see the proof).
- The owner put the 3.0f build ahead of this measurement at 17:30: every play in these tables ran in processes started at 17:14 (the 16 workers) or 17:06 (the four proofs), before 17:30's code; the launcher was stopped at 17:30 so no new process started; the workers were stopped at 18:15 (8 by pid, the others had already exited on their own stop time); the moments in progress then were not written.

