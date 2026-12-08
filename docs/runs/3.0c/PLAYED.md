# 3.0c: what played, against what its command says (written 2026-12-07 06:00 by played_30c.py)

> **2026-12-08:** the scripts this folder held (`start.ps1`, `stop_30c.ps1`, `train.cmd`, `aim2_env.cmd`, `ramp_30c.py`, `played_30c.py` and the other `.py` files) were removed from this repository: they ran in the first repository (its `docs/runs/3.0/3.0c/` keeps them) and cannot run here. They stay in this repository's git history before the clean-up commit. The written records here are unchanged.

`train.cmd` is the record of how 3.0c was started and carries the ramp's START values (`ramp_30c.py`, linear over updates 0 to 25).
The trainer read `live.json` before every rollout; the values in force are on every `metrics.jsonl` row (`live.in_force`). This page
is made from the command and the run's final `live.json` (77 names), 145 metrics rows. A later run that starts from 3.0c's end, or a check
or a server that plays it, takes the values in the "Played" column, not the command's.

## The settings whose final value differs from the command

| Name | In the command | Played at the end (final live.json) | From update (in force to the end) | Where the command sets it |
|---|---|---|---|---|
| `AIM2_CAP_ECC` | 2.8 | 0.0 | 28 | `set` |
| `AIM2_CAP_SLIP` | 1.1 | 0.0 | 28 | `set` |
| `AIM2_C_ECC` | 0.01 | 0.0 | 28 | `set` |
| `AIM2_C_SLIP` | 0.007 | 0.0 | 28 | `set` |
| `AIM2_FOCUS_SIG` | 0.7 | 1.0 | 28 | `set` |
| `AIM3_SIZE_B` | 0.49 | 0.390625 | 28 | `set` |
| `DEAD_TOK_FADE` | 0 | 1.0 | 28 | the trainer's argument --dead-tok-fade |
| `FLINCH_MAX` | 0 | 0.25 | 28 | `set` |
| `FLINCH_PER_DMG` | 0 | 0.008 | 28 | `set` |
| `FLINCH_TAU` | 0.3 | 0.25 | 28 | `set` |
| `HB_CODIR` | 0 | 1.0 | 28 | `set` |
| `KNOW_PAY` | 0.25 | 0.0 | 28 | `set` |
| `PAD_DEG` | 240 | 600.0 | 28 | `set` |
| `PREAIM_PAY` | 0.05 | 0.0 | 28 | `set` |
| `RAIM_BELIEF` | 0 | 1.0 | 28 | `set` |
| `RANGE_WEBER` | 0.17 | 0.0 | 28 | `set` |
| `SIGHT24_G` | 0 | 1.0 | 28 | `set` |
| `TRAIL_RELOAD` | 0 | 1.0 | 28 | `set` |
| `TURN_MID_G` | 0 | 1.0 | 28 | the trainer's argument --turn-mid-g |
| `VEL_MIN` | 30 | 0.0 | 28 | `set` |
| `VEL_WEBER` | 0.15 | 0.0 | 28 | `set` |
| `WATCH_PAY` | 0.03 | 0.0 | 28 | `set` |

## The live file's names the command sets to the value that played at the end

`AIM3_FIX_TAU` 0.05, `AIM3_LEAD` 1.0, `AIM3_PURSUIT_GAIN` 1.0, `AIM3_PURSUIT_TAU` 0.1, `AIM3_RELOAD` 0.0, `AIM3_SIZE_A` 0.0, `AIM3_W` 1.0, `CEDE_W` 0.0, `CONTACT_FREE` 1.0, `CONTEST_W` 0.0, `COST_FIRE_W` 0.0, `COST_JERK_W` 0.0, `DMG_REWARD` 0.005, `DMG_TAKEN_W` 0.9, `DODGE_G` 1.0, `FGT_GATE` 0.0, `H2_WADD` 0.0, `HABIT_P` 0.0, `HELD_G` 1.0, `INTENT_HOLD` 8.0, `ITEM_DECAY` 0.002, `ITEM_FLAT` MH:0.35,RA:0.30,YA:0.15, `ITEM_PT_HI` 0.002, `ITEM_PT_LO` 0.004, `ITEM_RATE_AR` 0.002, `ITEM_RATE_HP` 0.0025, `LEVEL_PULL` 1.0, `LEV_G` 1.0, `NEAR_PAY` 0.0, `PULL_G` 2.0, `RAIL_FAR_PAY` 0.2, `RAIL_LINE_PAY` 0.0, `RAIL_PICK_PAY` 0.0, `RDRILL_P` 0.0, `SPEED_PAY` 0.0, `STACK_DIFF` 0.0, `WIN_ADD` 0.33

## The live file's names the command does not set (their value is the live file's, from the start)

`BRAIN_FADE` 1.0, `BTOK_GATE_CAP` 1.0, `FADE_CAP` 1.0, `FADE_V` 0.0, `H2_COPY` 0.0, `H2_GATE_CAP` 0.0, `H2_GATE_OPEN` 0.0, `H2_MIX` 0.0, `H2_PG` 1.0, `H2_WPG` 0.0, `INTENT_TEACH_W` 0.0, `ITEM_PT_MIX` 1.0, `NEAR_OUT` 300.0, `RJ_TEACH_W` 0.0, `VALUE_WARM` 0, `WIN_GAIN` 1.0, `WIN_SHAPE_K` 0.0, `WIN_W` 0.0

Set in the command only (not live, from update 0 to the end): `FIRE_HOLD` 4, `FINGER_IN` 1, `KEY_SETS` 1, `OWN_PROJ_VIEW` 1, `DODGE_SEEN` 1, `MIX_FIRST` 1, `GAME_P` 0.75, `PRO_START_P` 0.25, `MOTOR_NOISE` 0.05, `MOTOR_BASE` 0.015, `PERCEPT_SIGMA` 0.64, `WKEY_FREE` 1, `BEL24_BRAIN` 1, `LEGS_RLD_G` 0, `HAND_BAND` 1, `HB_FC` 4.0, `HB_BETA` 0.5, `VEL_DELAY_MS` 100, `PROJ_NOTICE_MS` 100.
