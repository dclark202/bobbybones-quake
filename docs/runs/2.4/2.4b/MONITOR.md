# 2.4b Monitoring Brief (`duel_gru_2_4b`)

Run **2.4b** (`data/sim_runs/duel_gru_2_4b`) starts from `2.2e` end (`policy_end_22e.pt`, `143/143` tensors equal) and runs ~13 hours (`--minutes 780`, ~115 updates). See [CARD.md](CARD.md), [SPEC.md](SPEC.md), and [BUILD.md](BUILD.md).

## Schedule (What is Playing)
1. **Update 0:** Exact `0.0` logit identity to `2.2e` end (`VIA_G=0, W24_IN=0, LEGS_LOOK_FADE=0, LEGS_YAW=1, H2_CPAY=0, LEV_G=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0`), plus `NEAR23=0, WAY23=0, VIA24=1, PICK23=1 (SMALL_W=1.5), AUTO_HOP=0, KEY_RATE=12, WALK_NO_JUMP=0, NOWAY_MAX=1, WKEY_FREE=1`, `--win-scale-items 1.15 --win-scale-fight 1.15`.
2. **Stage 1a (`u0 -> u15`):** `ramp_24b.py` linearly ramps `VIA_G: 0 -> 1`, `W24_IN: 0 -> 1`, `LEGS_LOOK_FADE: 0 -> 1` (zeroes `c2` wall-staring input while keeping `LEGS_YAW=1`), `H2_CPAY: 0 -> 1`, and `LEV_G: 1 -> 0`.
3. **Stage 1b (`u15 -> u35`):** Stage 1a held; `LEGS_YAW` starts `1 -> 0.67` (60-update gentle handover `u15 -> u75`). Pre-Stage-2 bank at `u35` (`keep/policy_u35.pt` + `opt_u35.pt`).
4. **Stage 2 (`u35 -> u75`):** Clean-slate handover: `H2_HSCALE: 1 -> 0`, `SFADE: 0 -> 1`, `CLEAN_FADE: 0 -> 1`, while `LEGS_YAW` finishes `0.67 -> 0.0`. Post-Stage-2 bank at `u75` (`keep/policy_u75.pt` + `opt_u75.pt`).
5. **Stage 3 (`u75 -> end`):** Full clean-slate hold + `readouts24` & `spaceread` calibration.

## Key Metrics & Alarms (`metrics.jsonl` & `watch/watch.log`)
- **MAJOR `<40%` Check Rule:** 200-game checks at `u10, u20, u40, u60, u80, u100, ...` and end against `2.2e` end (`u80` and end also vs `2.1d` end). Any check below `40%` triggers `MAJOR PROBLEM`.
- **`via24` completion & stability:** Watch `via24.bends`, `via24.taken_per_bend` (target `>= 0.50`), `via24.aborted_per_bend`, `via24.bend_draw_share`, `via24.time_bound_share`, and macro `held.changes_min` (`~30-42/min`).
- **Rule 13 Logit Norm Flags (`> 40`):** `via24.size_mean/size_max`, `head2.raw_max`, `head2.hands_max`.
- **Speed & look decoupling:** Travel speed steady (`>= 315 ups`), `legs_yaw.look_fade: 0 -> 1` (`u0..15`), `legs_yaw.g: 1 -> 0` (`u15..75`).
- **`live_status.json`:** Must show `"status": "applied"` before rollout 1; `"refused"` at any update is `MAJOR PROBLEM`.
