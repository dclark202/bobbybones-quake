# Run `2.4c` Build & Verification Report

## Scope Created
- `docs/runs/2.4/2.4c/CARD.md`, `MONITOR.md`, `win_scale_24c.json`
- `docs/runs/2.4/2.4c/make_files.py`, `train.cmd`, `aim2_env.cmd`
- `docs/runs/2.4/2.4c/start_live.py`, `start_values.py`, `ramp_24c.py`, `accept_24c.py`, `start.ps1`
- `docs/RUNS.md` (Row `#67` added for `2.4c`)

## Stationary Configuration (`u0 -> u40`)
- Resumes from `data/sim_runs/duel_gru_2_4b/keep/policy_u23.pt` (`161/161` model tensors) + `opt_u23.pt`.
- Zero ramps: `VIA_G=1.0, W24_IN=1.0, LEGS_LOOK_FADE=1.0, LEGS_YAW=0.9, H2_CPAY=1.0, LEV_G=0.0, H2_HSCALE=1.0, SFADE=0.0, CLEAN_FADE=0.0, SMALL_W=1.5, READOUTS24_W=1.0, SPACE_W=1.0`, `--minutes 360 --max-updates 40`, `--win-scale-items 1.15 --win-scale-fight 1.15`, `--wpn-med-w 0.5 --wpn-med-lam 0.995`.
- League `snapshots/`: `2.2e`'s `anchor_*.pt` (`10` anchors), `anchor_22e.pt`, `anchor_24b_u23.pt`, and `2.2e`'s last 8 `snap_*.pt` (`0` in `2.2e/snapshots`; `0` post-Stage-2 `2.4b` snapshots).
- Controls: `control_22e.pt` (`u10,20,30,40` + end) and `control_24b_u23.pt` (`u40` + end).

## Pre-Launch Validation Gates (Observed in Sandbox Python 3.13)
1. `start.ps1 -DryRun`:
   - `make_files.py 360 40 --win-scale-items 1.15 --win-scale-fight 1.15`: exit `0`.
   - `check_settings.py` vs `2.2e/train.cmd` and vs `policy_u23.pt` (with zero `--allow` needed): `PASS`.
   - `start_values.py` (`67` names): `PASS`.
   - `accept_24c.py` (`ramp_24c.py` clocks `0..41`, `21` boundary pairs, `9` over-range refusals, Rule 14 `k_items=1.15`, `k_fight=1.15`, `scaled win/flat_items=5.799`, `scaled win/flat_fight=8.547`, `win/(items+fight)=3.455`, `161/161` model tensors): `PASS`.
   - Tensor equality `policy_u23.pt` vs `scratch_24c_dryrun/policy.pt`: `161/161 tensors equal`, exit `0`.
   - Nothing live launched (`data/sim_runs/duel_gru_2_4c` not created).
2. `zero_shock_24c.py` (`policy_u23.pt` vs `scratch_24c_dryrun/policy.pt` with `live.json` dials over `32` steps on `bloodrun` in `test_suite.Policy`):
   - `steps=32, via_checks=3, max_act_diff=0.0e+00, max_h_diff=0.0e+00, max_all_lg_diff=0.0e+00, max_tgt_lg_diff=0.0e+00, max_via_lg_diff=0.0e+00`: `PASS`.
3. LF byte check across all new/edited `.py` and `.md` files (`CARD.md, MONITOR.md, BUILD.md, make_files.py, start_live.py, start_values.py, ramp_24c.py, accept_24c.py, docs/RUNS.md`): `TOTAL_CRLF=0`.
