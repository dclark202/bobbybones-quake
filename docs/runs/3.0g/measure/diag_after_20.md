# 3.0g: where and why he got worse after update 20 (W-197)

The owner's word (2026-12-14 morning): "Yes run some tests now to diagnose the late trend downward." Facts only; no design. The run
folder `data/runs/duel_gru_3_0g` was read, never written. Scripts beside this file:

| Script | What it does |
|---|---|
| `diag_checks.py` | The 200-game checks of the saves between, as the run's checks played them (checks.run, 20 games a map of 10 min, the run's control) |
| `diag_compare_checks.py` | Every number of the checks' check.json, flattened, he and the opponent side by side; a by-map table |
| `diag_trend.py` | The trainer's 40 records as tables, with a shape for each column (`diag_trend.md`) |
| `diag_weights.py` | How far each named layer group moved from the start to update 20 and from 20 to 40 |

**Which save is which update.** A snapshot of the run is named by the minutes at the end of update N's rollout and holds the network
after update N-1: `snapshots/snap_28818.pt` equals `checks/u265/he.pt` (the save of update 20) weight for weight. So snap_28847 is
after update 24, snap_28902 after 30, snap_28956 after 36 (snap_28929 after 33; snap_28984 after 39). The run's checks folder names
checks by the league's update count: u250 = run update 5, u255 = 10, u265 = 20, u285 = 40. Every save carries its player block; the
checks played each with the run's own network settings (check.log's "played" line equals the run's: wkey_mask, absent_target_mask, part,
aim_dice_memory_ms 127 for him).

## 1. Checks of the saves between

200 games each (20 a map on the ten maps, 10 minutes, checks.run as `checks/trainer_entry.py` calls it, against
`data/runs/start_30g_from_30d/control_30d_end.pt`), one at a time, 20 processes at nice 10, 2026-12-14 16:10 to 18:15 (23.7 to 26.9
minutes a check). Updates 24, 30, 36 at seed 100 (the run's checks' seed); updates 20 and 40 played again at seed 300 (seed 100 would
play the run's own games again). The number of processes changes only the time: each of a check's 20 jobs is seeded by itself.

| Update (save) | Record | Win | Frag share | rl frags | rg frags | lg frags | in hand rl | in hand rg | in hand lg | all three loaded | rail shots/min owning rail | lg far owning rl/rg | dmg/s under enemy lg | hit lg | hit rl | hit rg | mega | red |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 (run's check, seed 100) | 170-30 | 85.0% | 66.5% | 0.040 | 0.004 | 0.911 | 0.085 | 0.003 | 0.787 | 0.089 | 0.378 | 0.740 | 115.4 | 0.486 | 0.414 | 0.574 | 0.562 | 0.469 |
| **20 again (seed 300)** | **176-24** | **88.0%** | 66.6% | 0.039 | 0.005 | 0.912 | 0.093 | 0.004 | 0.776 | 0.099 | 0.478 | 0.732 | 114.6 | 0.481 | 0.406 | 0.528 | 0.572 | 0.457 |
| **24 (snap_28847)** | **171-29** | **85.5%** | 67.8% | 0.031 | 0.004 | 0.925 | 0.064 | 0.004 | 0.816 | 0.077 | 0.521 | 0.797 | 115.1 | 0.478 | 0.431 | 0.384 | 0.584 | 0.484 |
| **30 (snap_28902)** | **146-54** | **73.0%** | 59.9% | 0.034 | 0.003 | 0.918 | 0.095 | 0.004 | 0.767 | 0.071 | 0.533 | 0.742 | 114.2 | 0.462 | 0.398 | 0.464 | 0.496 | 0.413 |
| **36 (snap_28956)** | **119-81** | **59.5%** | 54.1% | 0.057 | 0.004 | 0.883 | 0.109 | 0.004 | 0.724 | 0.058 | 0.735 | 0.693 | 115.8 | 0.456 | 0.433 | 0.650 | 0.462 | 0.362 |
| 40 (run's check, seed 100) | 109-91 | 54.5% | 51.5% | 0.064 | 0.003 | 0.877 | 0.135 | 0.004 | 0.700 | 0.048 | 0.694 | 0.674 | 115.8 | 0.448 | 0.441 | 0.339 | 0.435 | 0.341 |
| **40 again (seed 300)** | **120-80** | **60.0%** | 53.8% | 0.054 | 0.001 | 0.890 | 0.124 | 0.005 | 0.714 | 0.053 | 0.576 | 0.645 | 116.1 | 0.452 | 0.443 | 0.229 | 0.445 | 0.358 |

(Bold: this job's. The columns are `tools/run/readout.py --run 3.0g --checks`'s, read with `--folder data/runs/duel_gru_3_0g_tiny_diag`
and `--folder data/runs/duel_gru_3_0g_tiny_diag_replay`. Rail hit rates rest on a few dozen shots a check.)

By map:

| Map | 20 | 20 again | 24 | 30 | 36 | 40 | 40 again |
|---|---|---|---|---|---|---|---|
| bloodrun | 14-6 | 18-2 | 13-7 | 13-7 | 8-12 | 9-11 | 9-11 |
| aerowalk | 18-2 | 19-1 | 16-4 | 13-7 | 16-4 | 11-9 | 14-6 |
| lostworld | 18-2 | 18-2 | 17-3 | 14-6 | 10-10 | 12-8 | 16-4 |
| sinister | 18-2 | 16-4 | 18-2 | 16-4 | 14-6 | 13-7 | 14-6 |
| furiousheights | 14-6 | 20-0 | 15-5 | 14-6 | 10-10 | 10-10 | 10-10 |
| battleforged | 16-4 | 19-1 | 20-0 | 15-5 | 14-6 | 13-7 | 12-8 |
| campgrounds | 20-0 | 17-3 | 19-1 | 18-2 | 12-8 | 15-5 | 13-7 |
| hektik | 17-3 | 18-2 | 17-3 | 16-4 | 12-8 | 9-11 | 11-9 |
| toxicity | 19-1 | 18-2 | 18-2 | 13-7 | 8-12 | 7-13 | 11-9 |
| cure | 16-4 | 13-7 | 18-2 | 14-6 | 15-5 | 10-10 | 10-10 |

**What it says.** Update 20's 170-30 repeats (176-24 on other dice) and update 40's 109-91 repeats (120-80). The replays of 20 and 40 at seed 300 show the same changes as the run's checks (mega share 0.572 / 0.445, the fire add 0.126 /
0.397, lightning trigger off the point 0.379 / 0.418, contacts begun ahead over behind 1.50 / 0.84). The fall is not at 20: the
save after update 24 is as good as 20's (171-29), and from there it falls steadily: 146-54 at 30, 119-81 at 36, 109-91 / 120-80 at 40,
every map lower at 40 than at 24 (not every map at every step). The run's checks at 5 and 10 (60-40, 73-27, 100 games each) were before the peak. The readouts that move with the record
over 24 -> 40 are in item 2.

## 2. Where the checks' games were lost

From the check.json files (`diag_compare_checks.py`; u20 and u40 the run's own checks, u24, u30, u36 this job's, all seed 100). "M."
numbers are the ten maps' mean of the per-map readouts, "S." the summary's pooled ones. He | the opponent (3.0d's end, the same network
in every check).

| Readout | u20 | u24 | u30 | u36 | u40 |
|---|---|---|---|---|---|
| Record | 170-30 | 171-29 | 146-54 | 119-81 | 109-91 |
| Frags a game (M.kills) | 20.4 / 10.5 | 21.3 / 10.5 | 18.2 / 12.4 | 18.0 / 15.2 | 17.1 / 16.2 |
| Lives begun a minute | 2.24 / 4.25 | 2.24 / 4.45 | 2.62 / 3.80 | 3.20 / 3.77 | 3.41 / 3.59 |
| Own deaths a game | 0.18 / 0.40 | 0.23 / 0.42 | 0.23 / 0.31 | 0.33 / 0.36 | 0.39 / 0.36 |
| Mega share of spawns | 0.562 / 0.384 | 0.584 / 0.363 | 0.496 / 0.445 | 0.462 / 0.489 | 0.435 / 0.520 |
| Red armour share | 0.469 / 0.297 | 0.484 / 0.284 | 0.413 / 0.348 | 0.362 / 0.401 | 0.341 / 0.412 |
| Yellow armour a minute | 1.10 / 1.51 | 0.97 / 1.62 | 1.11 / 1.46 | 1.07 / 1.43 | 1.02 / 1.44 |
| Time with 150+ stack | 0.515 / 0.355 | 0.509 / 0.354 | 0.455 / 0.398 | 0.382 / 0.403 | 0.355 / 0.427 |
| Time bare | 0.098 / 0.167 | 0.095 / 0.184 | 0.111 / 0.154 | 0.134 / 0.153 | 0.139 / 0.149 |
| Weapons picked a minute | 1.68 / 2.94 | 1.68 / 3.02 | 1.95 / 2.69 | 2.29 / 2.63 | 2.42 / 2.50 |
| Contacts begun ahead / behind on stack | 1.48 / 0.68 | 1.44 / 0.70 | 1.11 / 0.89 | 0.91 / 1.10 | 0.80 / 1.27 |
| Frags within 10 s of a contact he began on the enemy, per such contact | 0.632 / 0.524 | 0.608 / 0.540 | 0.607 / 0.509 | 0.545 / 0.531 | 0.527 / 0.567 |
| His target: the enemy (all his time) | 0.149 / 0.058 | 0.175 / 0.055 | 0.130 / 0.069 | 0.212 / 0.080 | 0.218 / 0.089 |
| His target: the enemy, in contact | 0.255 / 0.097 | 0.297 / 0.094 | 0.241 / 0.113 | 0.357 / 0.129 | 0.375 / 0.142 |
| Target readings mega / red / yellow | .170 .215 .159 | .163 .226 .140 | .155 .193 .171 | .129 .166 .152 | .128 .159 .123 |
| Target readings mega / red / yellow, the opponent | .119 .167 .196 | .116 .157 .202 | .130 .176 .187 | .137 .186 .175 | .143 .189 .167 |
| Target changes a minute out of contact | 65.8 / 47.2 | 59.9 / 45.9 | 73.1 / 50.2 | 78.7 / 52.2 | 82.5 / 53.4 |
| The side part's fire add, rms in contact | 0.127 / 0.005 | 0.180 / 0.005 | 0.260 / 0.005 | 0.307 / 0.005 | 0.396 / 0.005 |
| The side part's aim add, rms in contact | 0.465 / 0.177 | 0.499 / 0.176 | 0.354 / 0.177 | 0.334 / 0.178 | 0.312 / 0.178 |
| LG trigger with the crosshair off the point | 0.375 / 0.490 | 0.382 / 0.488 | 0.412 / 0.491 | 0.417 / 0.481 | 0.423 / 0.482 |
| LG shots within a frame of crossing onto the point | 0.221 / 0.264 | 0.222 / 0.264 | 0.242 / 0.263 | 0.249 / 0.263 | 0.247 / 0.263 |
| LG hit rate | 0.481 / 0.418 | 0.474 / 0.417 | 0.457 / 0.413 | 0.452 / 0.423 | 0.444 / 0.422 |
| LG view: change of speed p50 (deg/frame) | 1.38 / 1.55 | 1.48 / 1.59 | 1.62 / 1.59 | 1.82 / 1.62 | 1.82 / 1.62 |
| LG view: jitter (deg/frame^2) | 2.98 / 3.13 | 3.05 / 3.16 | 3.14 / 3.13 | 3.27 / 3.16 | 3.30 / 3.16 |
| LG view: turns at the fastest step | 0.344 / 0.379 | 0.362 / 0.379 | 0.392 / 0.378 | 0.416 / 0.384 | 0.417 / 0.386 |
| LG view: aim error rms (deg) | 9.54 / 9.94 | 9.77 / 10.13 | 9.42 / 9.91 | 9.87 / 10.17 | 9.93 / 10.19 |
| MG hit rate | 0.500 / 0.412 | 0.489 / 0.407 | 0.470 / 0.407 | 0.467 / 0.411 | 0.451 / 0.405 |
| In hand mg | 0.106 / 0.173 | 0.106 / 0.189 | 0.121 / 0.159 | 0.148 / 0.158 | 0.150 / 0.154 |
| Owning loaded lg / rg / all three | .791 .111 .089 | .817 .099 .077 | .768 .091 .071 | .724 .076 .058 | .700 .072 .048 |
| Frag share lg / rl / mg | .911 .040 .029 | .925 .031 .031 | .918 .034 .036 | .883 .057 .043 | .877 .064 .044 |
| LG shots a minute | 147 / 121 | 156 / 120 | 149 / 126 | 154 / 134 | 153 / 137 |
| Speed (units/s); share at 400+, he | 314 / 310; 0.135 | 315 / 310; 0.140 | 312 / 311; 0.125 | 311 / 312; 0.120 | 311 / 313; 0.118 |

Read off the table, no more: from update 24 on, in step with the record, he takes the mega and the red armour less and the opponent
more (on every map at 40: by-map table below), his time with 150+ falls and his time bare rises, the contacts he begins are more often
begun behind on stack, his target leaves the mega and the red armour (and, more slowly, the enemy grows), his target changes more often
out of contact, the side part's fire add grows threefold, his lightning trigger is pulled more often with the crosshair off the point,
his lightning and machine-gun hit rates fall, and his lightning view turns harder (change of speed, jitter, fastest-step share all up
while the opponent's stay put). His lightning aim error (rms) barely moves (9.5 to 9.9). Deaths by the enemy's weapon (the opponent's
frag share by weapon) did not change: lg 0.853 / 0.844 / 0.857 / 0.853 / 0.854, rl 0.099 to 0.108 (the maps' mean).

By map (mega share he / the opponent; record):

| Map | u20 | u40 |
|---|---|---|
| bloodrun | 14-6, 0.554 / 0.411 | 9-11, 0.423 / 0.540 |
| aerowalk | 18-2, 0.566 / 0.455 | 11-9, 0.440 / 0.586 |
| lostworld | 18-2, 0.639 / 0.271 | 12-8, 0.461 / 0.458 |
| sinister | 18-2, 0.557 / 0.388 | 13-7, 0.467 / 0.475 |
| furiousheights | 14-6, 0.543 / 0.403 | 10-10, 0.449 / 0.516 |
| battleforged | 16-4, 0.548 / 0.429 | 13-7, 0.446 / 0.528 |
| campgrounds | 20-0, 0.648 / 0.292 | 15-5, 0.516 / 0.458 |
| hektik | 17-3, 0.572 / 0.420 | 9-11, 0.385 / 0.601 |
| toxicity | 19-1, 0.449 / 0.484 | 7-13, 0.350 / 0.566 |
| cure | 16-4, 0.545 / 0.286 | 10-10, 0.411 / 0.467 |

Not used: the per-map readouts the checks take from the game's own counters (dmg_dealt, frags_by, hit_rate, shots_per_min,
in_hand_by_distance under maps.<map>.he, closing, in_view_by_strength, dropped_weapons). They count every seat not run by a script
(`game_weapons.py`: `stats["dmg_h"] += dmg * (script == 0)`), so in a check of two networks they pool both players and do not say who.
Damage dealt and taken per side is therefore not in the checks; the per-seat damage readout there is only "damage taken a second under
the enemy's lightning" (115.4 / 136.1 at 20, 115.8 / 126.9 at 40). Fights by distance per side: only weapon in hand by distance.

## 3. The trainer's trend, all 40 updates

The tables: `diag_trend.md` (updates 1, 2, 4, ..., 40; a shape for each column from the slopes over 1-20 and 21-40). One caution read
first: each update's rollout plays one league opponent for the whole rollout (an anchor on updates 6, 10, 13, 18, 22, 23, 24, 29, 31,
36, 40, else his own snapshot), and several play readouts jump with it (trips a minute 60-90 against snapshots, 164-219 against anchors;
mega pickups 0.3 to 1.9 a player-minute from one update to the next). The update-1 values (mega 1.87, lightning in hand 0.38, machine gun
0.41) are of a rollout that began 3,808 rounds at once and are not comparable with the rest.

**Settled by update 8 to 10 and flat after (not a turn at 20):** kl 0.043-0.065, clip fraction 0.35-0.38, the learning rate (1e-4 from
update 9), kl on turn 0.018-0.026 and pitch 0.015-0.031 (these two are 80-90% of the kl; every other output under 0.0022), the aim
label's move_turn / move_pitch at its budget (0.030-0.037), the aim layers' distance from where they started (aim_pull.dist 9.1 at 16,
9.7-10.1 from 20 on; rel 1.28, its alarm on), keep share 0.997, the aim multiplier 19.2 from update 6, the critic's explained share
(short 0.76 to 0.83, long 0.49 to 0.55).

**Rising steadily from update 1 through 40 (no turn at 20):**

| | u1 | u10 | u20 | u30 | u40 |
|---|---|---|---|---|---|
| d30g.aim.mem_ratio (the labels' push into his memory over the usual pay's) | 0.111 | 0.245 | 0.650 | 0.713 | 0.876 |
| d30g.aim.mem_capped_share | 0 | 0.025 | 0.444 | 0.502 | 0.624 |
| d30g.chooser_spread | 0 | 0.265 | 1.714 | 1.634 | 2.659 |
| d30g.en_contact (enemy his target in contact) | 0.090 | 0.160 | 0.227 | 0.269 | 0.420 |
| intent.share.EN | 0.055 | 0.102 | 0.134 | 0.152 | 0.234 |
| d30.en_item_picker (the item picker's score of the enemy) | -2.49 | -2.63 | -2.05 | -2.01 | -1.55 |
| d30.move_aim_rms.fire (the fire add's size) | 0.0056 | 0.034 | 0.107 | 0.243 | 0.367 |
| owning all three loaded (training) | 0.141 | 0.109 | 0.107 | 0.109 | 0.078 |
| owning rail loaded (training) | 0.169 | 0.135 | 0.132 | 0.129 | 0.102 |
| intent.share.YA2 | 0.066 | 0.081 | 0.062 | 0.055 | 0.032 |
| ppo.entropy | 0.577 | 0.556 | 0.551 | 0.545 | 0.533 |
| item picker raw_max | 13.1 | 13.1 | 11.2 | 10.4 | 10.4 |

**Turning near update 20 (up to about 20, down after, or the reverse):**

| | u1 | u10 | u16 | u20 | u22 | u26 | u30 | u34 | u40 |
|---|---|---|---|---|---|---|---|---|---|
| hit rate lg (training) | 0.450 | 0.432 | 0.493 | 0.494 | 0.460 | 0.473 | 0.468 | 0.480 | 0.439 |
| acc_visible lg | 0.529 | 0.526 | 0.601 | 0.601 | 0.555 | 0.585 | 0.579 | 0.580 | 0.527 |
| on_target_visible | 0.321 | 0.327 | 0.377 | 0.380 | 0.351 | 0.373 | 0.371 | 0.377 | 0.333 |
| hit rate rg (training) | 0.432 | 0.481 | 0.491 | 0.434 | 0.424 | 0.420 | 0.412 | 0.436 | 0.382 |
| move_aim_rms.aim (the aim add's size) | 0.167 | 0.305 | 0.448 | 0.417 | 0.498 | 0.398 | 0.342 | 0.345 | 0.330 |
| d30g.aim_weapon_rms | 0.004 | 0.144 | 0.218 | 0.208 | 0.247 | 0.201 | 0.177 | 0.180 | 0.175 |
| d30.turn_sd_view | 6.19 | 5.68 | 5.38 | 5.45 | 5.38 | 5.49 | 5.52 | 5.53 | 5.63 |
| d30.fastest_view (share of turns at the fastest step) | 0.416 | 0.367 | 0.341 | 0.356 | 0.359 | 0.374 | 0.379 | 0.415 | 0.433 |
| win value td explained | - | 0.580 | 0.563 | 0.529 | 0.537 | 0.508 | 0.509 | 0.493 | 0.467 |
| in hand lg / rl (training) | 0.378 / 0.186 | 0.759 / 0.124 | 0.735 / 0.113 | 0.748 / 0.100 | 0.758 / 0.099 | 0.774 / 0.081 | 0.779 / 0.083 | 0.742 / 0.098 | 0.717 / 0.121 |
| intent.share.YA | 0.139 | 0.183 | 0.159 | 0.184 | 0.179 | 0.159 | 0.171 | 0.129 | 0.123 |
| rail shots a minute owning rail | 0.304 | 0.128 | 0.120 | 0.371 | 0.264 | 0.266 | 0.456 | 0.413 | 0.482 |
| item_decay pay a player-minute | -0.002 | -0.019 | -0.020 | -0.020 | -0.020 | -0.029 | -0.022 | -0.011 | -0.003 |

The credit term's own readouts change nothing near 20: its push against the usual pay's on its output weapon 0.065-0.079, fire
0.16-0.22, strafe 0.06-0.075, never capped; the real option's chance moved by under 0.2% on average in an update (p90 1.000 weapon,
1.02 strafe). The weapon copies were left within 1 s by 0.78-0.84 from update 12 on (owned 0.94-0.97). The options' values (pay
units): weapon real 0.25-0.70 against its copies 0.07-0.55 on every update; fire real -0.34 to -0.83 against copies -0.52 to -1.00.
His own value outputs' explained variance is not recorded (only their loss, ppo.value_loss, 0.059-0.070 from update 10, flat).

Item 1 puts the checks' peak at update 24, not 20; the training readouts that turn do so between updates 16 and 24, and those in the
first table rise through the whole run with no turn.

## 4. Which lesson moved which output

From the records and the code (teacher/train/ppo_epoch30.py `_aim_budget`, `_memory_cap`, the minibatch loop; cf_loss30f.py
`signal_loss`; credit30g.py `loss`; ppo_prep30.py `_gae`; ppo_loss30.py `head2_and_teachers_loss`; head2_train.py `gae`).

**Turn and pitch.**
- *What the budget counts:* the output's whole move, not the label's. `_aim_budget` measures, on each minibatch, the mean fall of the
  output's log-chance of the played values now against the proximal pass (LPJ_PX), under the importance and frame weights; that move is
  made by every term that reaches the output (the usual pay through the policy's turn and pitch rows and his memory, the aim label through
  the aim add). When it passes 0.03193 (turn) or 0.02936 (pitch) the aim label is set to zero on that output for the rest of the update
  (`signal_loss`: the gradient is multiplied by `not stop`); the usual pay goes on moving it for the remaining minibatches.
- *When it stopped:* pitch was stopped in 32 of the 40 updates (all but 1-7 and 12) and turn in 26 (not on 1-7, 9, 11, 12, 14, 15,
  19, 21); from update 22 on both stopped in every update, at minibatch 124 to 1,019 of 1,080 (from update 18 the median minibatch
  395 for turn, 323 for pitch). So after update 16 the aim label was on
  for roughly the first third of an update and the usual pay alone moved turn and pitch for the rest.
- *How much of the move was the label's:* the records cannot split it. What they hold: d30f.push.aim.ratio, the label's gradient on
  the aim scores (after its multiplier, x19.2) over the usual pay's gradient on the same frames' turn and pitch scores, averaged over all
  1,080 minibatches with the stopped ones at zero: 1.02 at updates 1-2 (no stop), 0.86-0.98 to update 14, then 0.24-0.83 (0.26 at 40).
  Before a stop the label pushes as hard as the usual pay on the frames it labels; the usual pay acts on every frame. kl_heads (measured
  at the last of the three epochs, the whole move) turn 0.018-0.026 and pitch 0.015-0.031 from update 8 to 40, flat: the move a update did
  not change near update 20. move_turn / move_pitch (the largest move seen within the update) sit at the budget, by construction.
- *His memory:* the labels' push into his memory's output (the aim label's and the three credit terms' together; `_memory_cap` measures
  their gradient on his memory against the usual pay's, every minibatch) rose from 0.11 to 0.88 of the usual pay's, and the cap of 0.5
  bound on 62% of minibatches at the end; the records do not split it between the aim label and the credit terms. d30f.memory (the
  first minibatch of each update only, before any stop; on the parameters gru, enc, attn) rose the same way: ratio gru 0.10 at update 1,
  0.17 at 10, 0.36 at 20, 0.77 at 30, 0.60 at 40. Over the 40 updates his memory's parameters moved more after 20 than before (item 5).

**The weapon key, fire, strafe (the credit term).** The credit term reaches only those three outputs (credit30g KIND_OUT = 6, 5, 1),
on the real match's frame of each credited moment. Two facts of its code:
- *A gift's key moves where no chance sees it.* For a gift (a weapon he did not own), the key is masked "never" on the real match's
  frame; the term moves that key's score before the mask (u.WKPRE_), by its advantage over the played options' average. That move
  changes no chance on that frame, so neither the gate (which reads only the real option's chance) nor the usual pay (whose gradient on
  a masked key is zero) ever pushes it back; only the cap (3x the usual pay's push on the whole output; never reached, 0.065-0.079) bounds
  it. The weapon key rows of the policy's last layer grew 6.3 -> 10.7 -> 21.8 in norm, all of it on the rl, rg and lg keys (item 5).
  Whether that growth is the credit term's or the usual pay's is not in the records.
- The options' mean values: the copies' given weapons were worth less than the real match's choice on every update (weapon real 0.25 to
  0.70, copies 0.07 to 0.55), fire's "the other choice" less than the real one (-0.52 to -1.00 against -0.34 to -0.83).

**The target (intention) output; what moved EN from 5.5% to 23%.** Its scores are the policy's intention rows plus the item picker's
scores. What reaches them (code):
- the usual pay's PPO term on output 10 on every learnt frame, copy frames included; on a copy's frames the advantage's trace stops at
  the copy's last frame and takes the critic that sees the truth's value there (ppo_prep30 `_gae`, u.G30_CUT, G30_BOOT);
- the item picker's own PPO term (ppo_loss30 `head2_and_teachers_loss`, its own advantages ADV_H from its own value, head2_lam 0.998)
  on the same frames. **Its advantages take no cut at a copy's end:** `head2_train.gae` reads only b_done, and b_done is not set on a
  copy's last frame (the break is set on the frame before the next copy lands, copies30g line 244, which is after the frame that values
  the copy's end); so on copy frames the item picker's trace runs past the copy's end into the slot's frames that nobody learns from (the
  valuing frame, free frames) and bootstraps from its own value there, never from the critic. This is a reading of the code, not
  measured;
- the pull of head2.target toward its start (f30_read_pull, F30_PULL_PFX);
- not the credit terms (outputs 6, 5, 1 only) and not the aim label (turn and pitch through the aim add).
  Through his memory (which the intention reads) the aim label and the credit terms reach it indirectly, capped as above.
The records do not say which of these moved it. What they show: the item picker's score of the enemy (d30.en_item_picker) rose
steadily -2.49 -> -2.05 (u20) -> -1.55 (u40) and its pull (en_pull) -6.0 -> -4.8 -> -3.8; kl on the intention output was flat
0.0018-0.0021 from update 8; the intention rows of the policy's last layer moved 0.79 then 0.90, the item picker's target output 0.47
then 0.51 (item 5). EN rose at the same pace before and after 20 (0.055, 0.102, 0.134, 0.152, 0.234 at 1, 10, 20, 30, 40) and the checks
show it in real play (his target the enemy 0.149 of his time at 20, 0.218 at 40).

**Real-match frames against copy frames.** The records split only: the learner's against the played log-chance (copy frames max 0.0012
at update 21, like the real ones); the options' values (real against copies, above); the copy frames a kind (his copy frames weapon
654k, fire 60k, strafe 125k at update 21). No pay, kl, advantage or intention share is recorded apart for copy frames.

**What the records cannot tell:** the label's share of the turn and pitch move; the aim label's against the credit terms' share of the
push into his memory; which term moved the weapon key's rl/rg/lg rows; which term moved the intention toward the enemy; any number of
copy frames apart from real ones beyond the three above. Each would need a probe that splits the gradients on a saved rollout.

## 5. The weights

`diag_weights.py`: the start (`data/runs/start_30g_from_30d/policy.pt`), update 20 (`checks/u265/he.pt`), update 40 (`policy.pt`).
Change = the norm of the difference of the group's weights; rel = that over the larger of the start's and update 20's norm. **Bold**:
the 20->40 change is larger than the start->20 change.

| Group | norm start / u20 / u40 | change start->20 | change 20->40 | rel start->20 | rel 20->40 |
|---|---|---|---|---|---|
| aim, shared layers (move_aim.aim) | 7.78 / 8.26 / 7.93 | 5.76 | 2.62 | 0.697 | 0.317 |
| aim, per-weapon hidden weight on the weapon row (wrow.aim_in) | 0 / 2.90 / 3.02 | 2.90 | 1.00 | 1.000 | 0.345 |
| aim, per-weapon final layers (wrow.aim_w, aim_b) | 0 / 4.05 / 4.11 | 4.05 | 2.31 | 1.000 | 0.572 |
| aim, version-3 reading layer (v3.read_aim) | 0 / 5.99 / 6.12 | 5.99 | 2.39 | 1.000 | 0.400 |
| **fire add, shared (move_aim.fire)** | 3.21 / 3.26 / 3.44 | 0.56 | 1.04 | 0.172 | 0.319 |
| **fire add, per-weapon (wrow.fire_*)** | 0 / 0.26 / 0.50 | 0.26 | 0.31 | 1.000 | 1.177 |
| **click trigger (v3.click)** | 8.49 / 8.49 / 8.49 | 0.21 | 0.26 | 0.025 | 0.031 |
| **keys add (move_aim.keys)** | 5.12 / 5.22 / 5.35 | 1.09 | 1.23 | 0.209 | 0.236 |
| **v3 reading layers keys, hold, click** | 0 / 0.56 / 0.94 | 0.56 | 0.73 | 1.000 | 1.299 |
| weapon chooser, hidden (v3.ch_z, ch_w, ch_read) | 6.58 / 9.80 / 11.73 | 7.67 | 4.76 | 0.783 | 0.485 |
| weapon chooser, last layer (v3.ch_out; pulled toward zero) | 0 / 5.85 / 11.07 | 5.85 | 5.23 | 1.000 | 0.895 |
| old weapon scores (head2.winp, head2.wsc) | 6.94 / 6.94 / 6.94 | 0 | 0 | 0 | 0 |
| **item picker's target output (head2.target)** | 3.80 / 3.85 / 3.91 | 0.47 | 0.51 | 0.123 | 0.131 |
| item picker's value (head2.v) | 1.74 / 1.58 / 1.57 | 0.62 | 0.51 | 0.355 | 0.291 |
| item picker, the rest | 114.9 / 115.4 / 116.1 | 19.0 | 17.8 | 0.165 | 0.154 |
| **his memory: gru / enc / attn** | 208.4 / 125.0 / 130.8 at start | 12.7 / 5.7 / 5.2 | 14.6 / 6.6 / 5.9 | 0.061 / 0.046 / 0.039 | 0.070 / 0.053 / 0.046 |
| side part (side.*) | 13.1 / 15.7 / 17.9 | 8.57 | 6.42 | 0.545 | 0.408 |
| **side.mem (starts at zero)** | 0 / 1.66 / 2.61 | 1.66 | 1.90 | 1.000 | 1.144 |
| his value outputs (v, v2) | 4.73 / 4.71 / 4.70 | 0.11 | 0.08 | 0.024 | 0.018 |
| **brain** | 376.5 / 377.6 / 379.0 | 28.2 | 30.4 | 0.075 | 0.080 |
| **policy's last layer, weapon key rows (pi 107-116)** | 6.33 / 10.66 / 21.83 | 7.56 | 12.50 | 0.709 | 1.174 |
| policy's last layer, turn rows (pi 9-69) | 18.21 / 18.41 / 18.48 | 2.56 | 2.56 | 0.139 | 0.139 |
| **policy's last layer, pitch rows** | 11.58 / 11.65 / 11.70 | 1.73 | 1.83 | 0.148 | 0.157 |
| **policy's last layer, intention rows (pi 123-139)** | 14.68 / 14.73 / 14.79 | 0.79 | 0.90 | 0.053 | 0.061 |

(The other output rows of the policy's last layer moved 0.04 to 0.18 relative, each a little more after 20; legs, aux readouts a
little more after 20, rel 0.03-0.15; zoom, his legs, his way and the old weapon scores did not move at all.)

**Grew the way 3.0f's move_aim.wrow.aim_w did** (a part's norm multiplying, and faster after 20 than before):

- **The weapon key's rows of the policy's last layer.** By key (row norm start / u20 / u40; bias): rl 1.89 / 6.26 / 14.09 (bias -0.43 /
  -0.90 / -1.59); rg 1.93 / 5.55 / 12.59 (-0.50 / -0.91 / -1.51); lg 1.29 / 3.09 / 8.90 (0.06 / 0.32 / 0.88); "press nothing" 0.84 /
  1.06 / 1.50; mg, sg, gl, pg, hmg, gauntlet unchanged (within 0.1). These are exactly the three keys the credit term moves (the three
  given weapons). Their mean row (a shift common to all ten keys, which no chance sees) is 1.84 / 4.49 / 9.57 of the norm; the rest
  (what changes chances) 4.79 / 8.83 / 19.12.
- **The chooser's last layer** (pulled toward zero by g30_chooser_pull 0.2 after each step): 0 / 5.85 / 11.07, bias 0 / 0.32 / 0.63.
- **The fire add's per-weapon layers** (wrow.fire_w 0 / 0.25 / 0.46; fire_in 0 / 0.09 / 0.19; fire_b 0 / 0.012 / 0.030) and the
  shared fire layer's input weights (change 0.56 then 1.04). In play the fire add's size went 0.107 to 0.367 in training (d30.move_aim_rms.fire)
  and 0.127 to 0.396 in contact in the checks (3.0d's end: 0.005).
- **side.mem** (0 / 1.66 / 2.61).

The aim layers did the opposite: most of their move was before update 20 (shared layers 5.76 then 2.62; the per-weapon final layers 4.05
then 2.31), in line with the budget stopping the aim label from update 8.

## 6. The four-dice paired test per kind: not run; what it needs

Not built: it needs more than the hour the brief allowed. What exists and what is missing:

- **No harness plays a moment's options under other dice.** W-162's harness (`tests/branch/`) copies a game by deepcopy and reseeds
  torch streams; it predates stage G1 (every random number of a match is now `game/dice.py`'s hash of the match key, frame, site, side,
  index) and the 3.0g network's seats, and forces only the target output. The trainer's own copies (`teacher/train/copies30g.py`,
  `game/match_copy.py`) give a copy its source's key and refuse a copy whose dice differ (copies30g: "a copy's dice and its source's
  differ"), and land one copy per option.
- **To build:** (1) a drive of the trainer's rollout without learning (`tests/g30/copies_drive.py` does this from a run file) from a
  tiny run folder whose policy is update 20's save (a new `duel_gru_3_0g_tiny_diag_dice` folder made by `teacher/train/start30.py`);
  (2) in the drive only, each moment's options landed four times, each set with its own match key (the same four keys for every option
  of a moment: common dice), which means a copy key setting in `copies30g` / `match_copy.land` and the dice check relaxed for it, and four
  times the copy slots a moment (the kinds' lengths 120, 60, 16 frames); (3) each option's value as the credit term reads it: the pay over
  its frames plus the critic that sees the truth's value at its end (`critic30g.pt` of the run folder at update 40, or the critic
  trained to update 20, which is not saved: only the last critic is kept), discounted as `credit30g.q_values`; (4) 200 moments a kind,
  sampled by the moments' own rules (`moments30g`); (5) the analysis of `tests/branch/analyse.py` (variance of an option's difference
  between moments against within a moment, the F test at 1%, signal over noise for one copy against 16 / the kind's effective moments
  over five updates).
- **What it plays, once built:** per moment, every option x 4 copies of 120 / 60 / 16 frames (weapon, fire, strafe), 200 moments a
  kind, on the trainer's set-up (on the card, or on the CPU at the small runs' 250-300 steps a second); not measured.

The critic's state at update 20 is not kept (the run saves only `critic30g.pt` at its end), so the test "from update 20's save"
would read its option values with a critic 20 updates newer than the network, unless the critic is retrained first.
