# 2.4c Monitoring Brief (`duel_gru_2_4c`)

Run **2.4c** (`data/sim_runs/duel_gru_2_4c`) resumes from `2.4b` update 23 (`keep/policy_u23.pt` + `opt_u23.pt`, `161/161` tensors equal) and runs **40 stationary updates** (`--max-updates 40`, `--minutes 360` cap). See [CARD.md](CARD.md) and [BUILD.md](BUILD.md).

## Schedule (Zero Ramps — Stationary `u0 -> u40`)
1. **Constant dials (`clock 0 -> 40`):** `VIA_G=1.0, W24_IN=1.0, LEGS_LOOK_FADE=1.0, LEGS_YAW=0.9, H2_CPAY=1.0, LEV_G=0.0, H2_HSCALE=1.0, SFADE=0.0, CLEAN_FADE=0.0`, plus `SMALL_W=1.5, READOUTS24_W=1.0, SPACE_W=1.0`, `NEAR23=0, WAY23=0, VIA24=1, PICK23=1`, `AUTO_HOP=0, KEY_RATE=12, WALK_NO_JUMP=0, NOWAY_MAX=1, WKEY_FREE=1`, `--win-scale-items 1.15 --win-scale-fight 1.15`, `--wpn-med-w 0.5 --wpn-med-lam 0.995`.
2. **Checkpoints banked:** `policy_u10.pt`, `policy_u20.pt`, `policy_u30.pt`, `policy_u40.pt` (+ optimizers) and `policy_end_24c.pt` + `opt_end_24c.pt` on exit.

## Key Metrics & Alarms (`metrics.jsonl` & `watch/watch.log`)
- **MAJOR `<40%` Check Rule:** 200-game checks at `u10, u20, u30, u40` (and end) vs `2.2e` end (`control_22e.pt`), and at `u40` (and end) vs `2.4b` `u23` (`control_24b_u23.pt`). Any check `< 40%` triggers `MAJOR PROBLEM`.
- **`via24` & macro stability:** Watch `via24.taken_per_bend` (target `>= 0.50`), `via24.aborted_per_bend` (`~0.20`), `c23.easy.all` (`>= 0.55`), `c23.stuck.at_target` (`<= 2.0 s/min`), and `held.changes_min` (`~30–42/min`).
- **Rule 13 Logit Norm Flags (`> 40`):** `via24.size_mean/size_max`, `head2.raw_max`, `head2.hands_max`.
- **Speed & silent readouts:** Travel speed `>= 315 ups`, `legs_yaw.g = 0.9`, `legs_yaw.look_fade = 1.0`, `readouts24` AUCs and `space` skill continuing to calibrate.
- **`live_status.json`:** Must show `"status": "applied"` before rollout 1; `"refused"` at any update is `MAJOR PROBLEM`.
