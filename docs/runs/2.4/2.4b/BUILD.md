# Run `2.4b` Build & Verification Report

## Scope Implemented
- `sim/via24.py`: Learned corridor via-point scorer (`VERSION=1`, `SLOTS=4`, `N_CHOICES=5`, `VIA_F=24`, `S_IN=768`, `CMAX=256`, `OFF=-12.0`, `DEFAULT_BASE=-1.0`, zero-init `v` head, `scores`/`np_scores`, `via_logits`/`np_via_logits`, candidate-indexed `held_noise`/`np_held_noise` via `G[..., cand + 1]`, Rule 13 `size`, `record`, `flags`).
- `sim/duel_env.py` + regenerated `sim/duel_env_ffa.py`: Added `VIA24=0` default switch, `VIA_SLOTS=4`, `VIA_F=24`, `VIA_13_MAP`, `via_c`/`via_t` state, `_via_frame`, `_via_rows`, `via_pack`, `via_in`, waypoint redirection in `_move_labels` and `_intent` while keeping `intent` unchanged, and pickup/death/target-change/timeout clearing.
- `sim/train_duel_rnn.py`: Added `--legs-look-fade` / `LEGS_LOOK_FADE` (separating `xl[..., 61:63]` fade from `LEGS_YAW` Head 3 yaw scaling), `--via24`, `--via-g` / `VIA_G`, `--via-base`, `Policy.via`, `VIA_OPT`, `VIA24_PIPE`, `ADV_VIA` (`lam=0.995`), `pgv_` PPO update, and `rec["via24"]` / `rec["legs_yaw"]` logging.
- `sim/test_suite.py`, `sim/export_duel.py`, `plugins/netpass.py`, `plugins/duelbot.py`, `tools/duel_eval.py`: Wired `via24` inference/eval/export parity and `(1 - legs_look_fade) * legs_yaw_g` look-column scaling (`LU_.np_way(xl_b)` computed after scaling).
- `docs/runs/2.4/2.4b/`: Added `win_scale_24b.json`, `start_live.py`, `start_values.py`, `make_files.py`, `train.cmd`, `aim2_env.cmd`, `ramp_24b.py`, `accept_24b.py`, `start.ps1`, `validate_24b.py`, `MONITOR.md`.

## Ramp Schedule (`ramp_24b.py`)
- `u0 -> u15`: `VIA_G 0->1`, `W24_IN 0->1`, `LEGS_LOOK_FADE 0->1`, `H2_CPAY 0->1`, `LEV_G 1->0`
- `u15 -> u75`: `LEGS_YAW 1->0` (passes `0.67` at `u35`)
- `u35 -> u75`: `H2_HSCALE 1->0`, `SFADE 0->1`, `CLEAN_FADE 0->1`
- Checkpoints banked at every 10 updates + `u35` + `u75`.

## Gate Results (Observed in Sandbox CPU Python 3.13)
1. `start.ps1 -DryRun`:
   - `make_files.py 780 1000 --win-scale-items 1.15 --win-scale-fight 1.15`: exit `0`.
   - `check_settings.py` vs `2.2e` and vs `policy_end_22e.pt`: `PASS`.
   - `start_values.py` (`67` names): `PASS`.
   - `accept_24b.py` (clocks `0..160`, 21 boundary pairs, 9 over-range refusals, Rule 14 `k_items=1.15`, `k_fight=1.15`, `143/143` tensors equal): `PASS`.
   - Nothing launched (`data/sim_runs/duel_gru_2_4b` not created).
2. `validate_24b.py`:
   - **Gate 1 (`u0` zero-shock vs `policy_end_22e.pt`):** `143` tensors, `max_act_diff=0.0e+00`, `max_h_diff=0.0e+00`, `max_logit_diff=0.0e+00`, `via_p0=1.0`.
   - **Gate 2 (behavioral `via24`):** `held_noise_swap_diff=0.0`, `phys_id_match=True`, `cos_sep=0.167`, `xl_via_vs_ra_diff=2.417`, `dist_to_via=168.6->115.7u` (`env.intent[0]==2` RA throughout), `post_pickup_via_c=-1`, `intent_after=2`, `resume_RA_diff=0.0e+00`.
   - **Gate 3 (2+1 smoke + `.npz` export + parity):** `updates=2+1`, `via_readings_checked=3`, `look_fade_leak=0.0e+00`, `max_h_diff=0.00e+00`, `max_tgt_lg_diff=0.00e+00`, `max_via_lg_ts_np=0.00e+00`, `max_via_lg_th_np=0.00e+00`, `u3_readings=20`, `u3_bends=2`.
3. LF byte check across all 15 touched/created `.py` files: `TOTAL_CRLF= 0`.

## Update 4 Crash & CUDA Fix (`2026-11-29 19:02`, `CLAUDE.md` Rule 2)
- **Symptom:** Updates 1–3 (`VIA_G = 0.0`) completed cleanly (`u1` `trip_speed = 324`, `readouts24` `race_mh` AUC `0.856`, `space` skill `0.70`). On Update 4 (`19:02:04`, the first learner pass with `VIA_G = 0.066667 > 0`), `sim/train_duel_rnn.py` exited `1` at line `10151` with `RuntimeError: indices should be either on cpu or on the same device as the indexed tensor (cpu)`.
- **Root cause:** `B_VIAX`, `B_VIAV`, `B_VIAP`, `B_VIAC`, and `B_VIAM` are stored on CPU (`b_via*` `.cpu()`), while `chunk` is on CUDA (`dev`). Because `validate_24b.py` ran inside the CPU-only sandbox (`CUDA_VISIBLE_DEVICES=-1`) without `--overlap 1 --learn-nosync 1`, `chunk` and `B_VIA*` shared `cpu` during pre-launch validation.
- **Fix:** Indexed all host `B_VIA*` buffers in both the decoupled proximal pass (`LPV_PX`, lines `10150–10154`) and the PPO learner pass (`pgv_`, lines `10636–10646`) via `hchunk(chunk)` before `.to(dev)`, updated `ramp_24b.py` so the final end save always overwrites `policy_end_24b.pt` + `opt_end_24b.pt`, and added `docs/runs/2.4/2.4b/cuda_check_24b.py` + `restart_24b.ps1` to verify 3 updates on CUDA (`--overlap 1 --learn-nosync 1` + `onet.via`) before resuming `duel_gru_2_4b` from `u3` for the remaining window to `07:38`.
