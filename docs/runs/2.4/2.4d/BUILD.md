# Run `2.4d` Build & Verification Report

## Scope Created / Updated
- `docs/runs/2.4/2.4c/POSTMORTEM.md` and `docs/RUNS.md` Row `#67` closed out (`11-30 12:26`, `3 h 15`, `28` updates, `57.5% -> 48.0% -> 43.8%` with 3 proven root causes).
- `docs/RUNS.md` Row `#68` added for `2.4d` (`*pending launch*`).
- `docs/runs/2.4/2.4d/`: `CARD.md`, `MONITOR.md`, `BUILD.md`, `win_scale_24d.json`, `make_files.py`, `train.cmd`, `aim2_env.cmd`, `start_live.py`, `start_values.py`, `ramp_24d.py`, `accept_24d.py`, `start.ps1`, `stop_24d.ps1`, `verify_24d.py`.
- `sim/duel_env_ffa.py` regenerated via `python tools/make_ffa_env.py` so `duel_env_ffa22c` inherits `PICK24=1` from `sim/duel_env.py`.

## Configuration (`u0 -> u50`, no Stage 2)
- Starts from `data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt` + `opt_end_22e.pt` (`143/143` tensors equal).
- Stage 1 opening (`u0 -> u15`): `VIA_G: 0 -> 1`, `W24_IN: 0 -> 1`, `LEGS_LOOK_FADE: 0 -> 1`, `LEGS_YAW: 1 -> 0.9`.
- Stationary hold (`u15 -> u50`): Option A (`H2_CPAY=0.0`, `LEV_G=1.0`), `H2_HSCALE=1.0`, `SFADE=0.0`, `CLEAN_FADE=0.0`, `PICK23=1`, `PICK24=1`, `SMALL_W=1.0`, `--via-lam 0.998`, `--wpn-med-w 0.5 --wpn-med-lam 0.995`, `--win-scale-items 1.15 --win-scale-fight 1.15`, `--space-read 1 --readouts24 1` (`SPACE_TRUTH=1`), `--max-updates 50 --minutes 420`.
- League `snapshots/`: `2.2e`'s `anchor_*.pt`, `anchor_22e.pt`, and `2.2e`'s last 8 `snap_*.pt` (`--pfsp 0`). Controls: `control_22e.pt` (`u10,20,30,40,50` + end) and `control_21d.pt` (`u50` + end), `CHECK_END=1`, `CHECK_CYPHER=1`.

## Validation Suite Results
1. **`verify_24d.py` (`PICK24` reward/`pt_bal`/`nr_cpay` + 200-step Blood Run `PAY_SPLIT=1`):**
   - `RL/LG/RG` lacked pay `0.10, 0.06, 0.05` in order per life (`big_order` zero-sum), `_pick23` returned `0.0` (no double count), and `nr_cpay` matched `0.10 / 0.06 / 0.05` (`0.0` at full ammo when held).
   - `SG/GL/PG` lacked pay `0.04` (`10 * 0.004`, `pick_weapon` zero-sum) and `nr_cpay` matched `0.04`.
   - `+5` health bubble / `+5` armor shard above `100` stack paid `0.002/pt` (`0.010`), incremented `env.pt_bal` by `5.0`, and charged back `-0.002/s` (`item_decay`, zero-sum) over 40 decay frames; `+25` HP under `100` paid `0.004/pt` (`0.080` at `hp=80`) with `pt_bal=0`.
   - 200-step Blood Run rollout (`n_matches=4`, `PAY_SPLIT=1`): `max|sum(pay_terms)-rew|=1.49e-08`, `pickup_frames=116`, `max|zs_rew_sum|=7.45e-09`, `max|pick_terms_sum|=0.00e+00`.
2. **`verify_24d.py` (Zero-shock `u0` forward identity vs `policy_end_22e.pt`):**
   - `ZERO-SHOCK U0 PASS: tensors=143/143, steps=32, action_diffs=0, max_h_diff=0.0e+00, max_all_logit_diff=0.0e+00, max_tgt_logit_diff=0.0e+00`.
3. **`accept_24d.py`:**
   - `start live.json + ramp_24d.py clocks 0..60`: `exit 0; LIVE ACCEPT: PASS`, `21` boundary pairs (`PASS`), `10` over-range refusals (`exit 1`), Rule 14 (`k_items=1.15`, `k_fight=1.15`, `scaled win/flat_items=5.799`, `scaled win/flat_fight=8.547`, `win/(items+fight)=3.455`), `143/143` tensors -> `ALL ACCEPTED (including over-range refusals and Rule 14)`, exit `0`.
4. **`start.ps1 -Minutes 420 -Updates 50 -DryRun -DryRunTag _v1`:**
   - `make_files.py 420 50 --win-scale-items 1.15 --win-scale-fight 1.15`: exit `0`.
   - `check_settings.py` vs `2.2e/train.cmd` and vs `policy_end_22e.pt`: `PASS`.
   - `start_values.py`: `PASS: command matches live.json (67 names)`.
   - `143/143 tensors equal`, `PANEL_SETS` includes `PICK24=1`, `DRY RUN COMPLETE` (`exit 0`, nothing live launched).
5. **LF byte check:**
   - `TOTAL_CRLF=0` across all `.py`, `.md`, `.json`, `.ps1` files (`docs/runs/2.4/2.4d/*`, `docs/runs/2.4/2.4c/POSTMORTEM.md`, `docs/RUNS.md`, `sim/duel_env_ffa.py`), and `.cmd` files (`train.cmd`, `aim2_env.cmd`) use CRLF.
