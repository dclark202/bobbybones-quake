# 2.4d Monitoring Brief (`duel_gru_2_4d`)

Run **2.4d** (`data/sim_runs/duel_gru_2_4d`) starts from `2.2e` end (`policy_end_22e.pt` + `opt_end_22e.pt`, `143/143` tensors equal) and runs **50 updates max** (`--max-updates 50 --minutes 420` cap). See [CARD.md](CARD.md) and [BUILD.md](BUILD.md).

> **REPORTING RULE:** Always report **Win Rate** (`won-lost = %` vs `control_22e.pt` and `control_21d.pt`) **first and most prominently** in every update/check summary before secondary telemetry!

## Schedule (`u0 -> u50`, no Stage 2)
1. **Update 0 (`0.0` logit shock):** `VIA_G=0.0, W24_IN=0.0, LEGS_LOOK_FADE=0.0, LEGS_YAW=1.0, H2_CPAY=0.0, LEV_G=1.0, H2_HSCALE=1.0, SFADE=0.0, CLEAN_FADE=0.0`, plus `PICK23=1, PICK24=1, SMALL_W=1.0`, `--via-lam 0.998`, `NEAR23=0, WAY23=0, VIA24=1`, `AUTO_HOP=0, KEY_RATE=12, WALK_NO_JUMP=0, NOWAY_MAX=1, WKEY_FREE=1`, `--win-scale-items 1.15 --win-scale-fight 1.15`, `--wpn-med-w 0.5 --wpn-med-lam 0.995`.
2. **Stage 1 opening (`u0 -> u15`):** Linearly ramps `VIA_G: 0 -> 1`, `W24_IN: 0 -> 1`, `LEGS_LOOK_FADE: 0 -> 1`, `LEGS_YAW: 1 -> 0.9`.
3. **Stationary hold (`u15 -> u50`):** All dials held stationary with **Option A** (`H2_CPAY=0.0, LEV_G=1.0`), `H2_HSCALE=1.0`, `SFADE=0.0`, `CLEAN_FADE=0.0` (no Stage 2).
4. **Checkpoints banked:** `policy_u10.pt`, `policy_u15.pt`, `policy_u20.pt`, `policy_u30.pt`, `policy_u40.pt`, `policy_u50.pt` (+ optimizers) and `keep/policy_end_24d.pt` + `opt_end_24d.pt` on exit.

## Key Metrics & Alarms (`metrics.jsonl` & `watch/watch.log`)
- **Win Rate & MAJOR `<40%` Check Rule (PRIMARY):** 200-game checks at `u10, u20, u30, u40, u50` and end vs `2.2e` end (`control_22e.pt`), and at `u50` and end vs `2.1d` end (`control_21d.pt`); `CHECK_END=1, CHECK_CYPHER=1`. Any check `< 40%` triggers `MAJOR PROBLEM`. Watch Red Armor share in checks (`>= 40%`).
- **Macro Intent Share & `via24`:** Watch `intent.share` (`MH`, `RA`, `MH+RA`, `LG`, `RG`, `EN`) logged every update in `watch.log`: ensure `MH + RA` stays strong (`~45–50%+`) and `EN` does not inflate. Watch `via24.taken_per_bend >= 0.50`, `via24.bend_draw_share` (`~0.35–0.45`), `c23.easy.all` (`>= 0.50`), `c23.stuck.at_target` (`<= 2.0 s/min`).
- **Rule 13 Logit Norm Flags (`> 40`):** `via24.size_mean/size_max`, `head2.raw_max`, `head2.hands_max`.
- **Speed & silent readouts:** Travel speed `>= 315 ups`, `legs_yaw.g: 1.0 -> 0.9`, `legs_yaw.look_fade: 0.0 -> 1.0`, `readouts24` AUCs and `space` skill calibrating.
- **`live_status.json`:** Must show `"status": "applied"` before rollout 1; `"refused"` at any update is `MAJOR PROBLEM`.
