# 2.4a Monitoring Brief (`duel_gru_2_4a`)

Run **2.4a** (`data/sim_runs/duel_gru_2_4a`) starts from `2.2e` end (`policy_end_22e.pt`, `143/143` tensors equal) and runs 18 hours (`--minutes 1080`, ~155 updates). See [CARD.md](CARD.md), [SPEC.md](SPEC.md), and [BUILD.md](BUILD.md).

## Schedule (What is Playing)
1. **Update 0:** Bit-identical to `2.2e` end in network play (`NEAR_ROWS=0, W24_IN=0, LEGS_YAW=1, H2_CPAY=0, LEV_G=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0`), plus updated physics/binds (`AUTO_HOP=0, KEY_RATE=12, WALK_NO_JUMP=0, NOWAY_MAX=1, WKEY_FREE=1, NEAR_FIX24=1`), `--win-scale-items 1.15 --win-scale-fight 1.15`, and `DMG_TAKEN_W=0.9`.
2. **Stage 1a (`u0 -> u15`):** `ramp_24a.py` linearly ramps `NEAR_ROWS: 0 -> 1`, `W24_IN: 0 -> 1` (`N_W24=20`: weapon/range + perceived `_emerge` doorway sightlines + `MH`/`RA` pad sightlines), `LEGS_YAW: 1 -> 0` (decoupling `self.legs` Head 3 Mouse Yaw + `c2` look inputs), `H2_CPAY: 0 -> 1` (`head2` full combat + items + `1.15 * win` via zero-init `pol.h2vc`), and `LEV_G: 1 -> 0`. Readouts (`readouts24`, `spaceread`, `tracker_pass`, `value_parts`) learn silently.
3. **Stage 1b (`u15 -> u40`):** Full Stage 1 features (`NEAR_ROWS=1, W24_IN=1, LEGS_YAW=0, H2_CPAY=1, LEV_G=0`), medium-horizon weapon credit (`--wpn-med-w 0.5`), and decomposed critics (`vpi, vpw, h2vw, h2vc`).
   - **Pre-Stage-2 bank at `u40`:** `keep/policy_u40.pt` + `keep/opt_u40.pt` are explicitly preserved and a 200-game check runs at `u40` before Stage 2 opens.
4. **Stage 2 (`u40 -> u80`):** Clean-slate handover: `H2_HSCALE: 1 -> 0`, `SFADE: 0 -> 1`, `CLEAN_FADE: 0 -> 1` (fading out fast hands' 17 macro target weight, 29 clock/timer cols, and 83 legacy pro-hold/cell/fight cols). Post-Stage-2 bank: `keep/policy_u80.pt` + `keep/opt_u80.pt`.
5. **Hold (`u80 -> end`):** Clean slate held steady (`H2_HSCALE=0, SFADE=1, CLEAN_FADE=1, NEAR_ROWS=1, W24_IN=1, LEGS_YAW=0, H2_CPAY=1, LEV_G=0`). Final bank: `keep/policy_end_24a.pt` + `keep/opt_end_24a.pt`.

## Key Metrics & Alarms (`metrics.jsonl` & `watch/watch.log`)
- **MAJOR `<40%` Check Rule:** 200-game checks run at `u20, u40, u60, u80, u100, u120, ...` and end against `2.2e` end (`u80` and end also vs `2.1d` end). Any check below `40%` win rate triggers `MAJOR PROBLEM` at once.
- **Rule 13 Logit Norm Flags (`> 40`):** `c23.rows_play.size_mean/size_max`, `c23.rows_term.size_mean/size_max/raw_max`, `head2.raw_max`, `head2.hands_max` are checked every update with L2 decay (`H2_L2`) on `near23`, `head2.target`, and `hands_g`. Any value `> 40` prints `FLAG (rule 13)`.
- **`rows_play.share_of_draws_a_row` & `trips taken / choices`:** At `-3.5` baseline offset and 8 per-slot Gumbels (`NEAR_FIX24=1`), initial row draw share should start modest (~5-8% rather than `2.3c`'s 55% churn) and `stuck` should stay low.
- **`w24`, `legs_yaw`, `h2_cpay`/`h2vc`, `wpn_med` & `kl_heads[6]`:** Watch `w24.grad > 0` after `u1`, `legs_yaw.g: 1 -> 0` over `u0..15`, `head2.h2_cpay: 0 -> 1` + `c23.value_parts_ev.item_picker.combat` positive EV, `wpn_med.kl`, and `kl_heads[6]` (weapon key KL).
- **`readouts24` Brier skill & R²:** Verify positive prequential `skill` (1 - Brier/var, AUC, R²) on `fight_win_8s`, `fight_die_8s`, `danger_2s/5s`, `race_mh_10s`, `race_ra_10s`, `net_dmg_2s/5s`, and `win_it_8s`, plus `unseen` and `in_view` splits.
- **`live_status.json`:** Must show `"status": "applied"` before rollout 1; `"refused"` at any update is `MAJOR PROBLEM`.
