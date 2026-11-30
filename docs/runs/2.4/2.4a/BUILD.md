# 2.4a Build & Verification Record (`duel_gru_2_4a`)

See [CARD.md](CARD.md), [SPEC.md](SPEC.md), and [MONITOR.md](MONITOR.md). **No training run (`duel_gru_2_4a`) has been started.**

## 1. Files Modified & Created

### Core Engine, Trainer, Inference, Export, Plugins
- [sim/duel_env.py](../../../sim/duel_env.py) & regenerated [sim/duel_env_ffa.py](../../../sim/duel_env_ffa.py):
  - **Expanded `w24_feat()` (`N_W24 = 20`):** Preserved cols `0..3`; added cols `4..11` (perceived doorway-emergence sightlines reusing `_emerge_path` on `_bel_src("emerge", np.arange(n))` with `bt <= 8.0`, staggered every `EMG_EVERY=4` frames and cached in `w24_emg_pt`/`w24_emg_ok`) and cols `12..19` (`MH` & `RA` pad sightlines `[sin(rad(ey)), cos(rad(ey)), clip(ep/30,-1,1), los]`); guarded `_brain_count` for `key not in BRAIN_READERS`.
- [sim/train_duel_rnn.py](../../../sim/train_duel_rnn.py):
  - **Opponent & expanded `w24` (`W24_N = 20`):** Worker sends `env.w24_feat()` (`[n, 20]` float16) for all `N` seats (player + opponent) at init (`f[7]`) and every step (`delta["w24"]`); wired `w24_t` into `rollout()` (`net.step`, `onet.step`, bootstrap `net.step`), `b_w24`, `CARRY`, `pre_rollout`, `SNAP_WG`/`SNAP_CG`/`SNAP_LYG`, `played_at()`, `seq_pass()`, `W24_OPT` separate clip/step (`0.5`), and live restore.
  - **`LEGS_YAW` (`1.0 -> 0.0` over `u0 -> u15`):** Added `--legs-yaw`, live dial `"LEGS_YAW"` `(0..1)`, `Policy.legs_yaw_g`, `SNAP_LYG`, `CARRY["lyg"]`, `rec["legs_yaw"]`; scaled `c2` look cols `xl[..., 61:63]` before `self.legs` (`legs_x`) and `Head 3` (`TURN` / Mouse Yaw: `UGM.off[3]:UGM.off[4]`) of `legs_gate + legs_motor (+ legs_guide)` while leaving `Heads 0, 1, 2, 7, 8` untouched.
  - **`H2_CPAY` (`0.0 -> 1.0` over `u0 -> u15`) + `pol.h2vc`:** Kept `DMG_TAKEN_W=0.9`; added `--h2-cpay`, live dial `"H2_CPAY"` `(0..1)`, zero-init `pol.h2vc` in `VP_OPT` (excluded from `opt`, optional in `load_net`), `b_vhc`/`b_hrc = H2_CPAY * pay4_[:, 1]`, `b_hr = pay4_[:, 0] + b_hrc + k_items * pay4_[:, 2]`, `RET_HC` GAE + MSE loss, and `VP_EV["item_picker"]["combat"]` / `rec["head2"]["h2_cpay"]`.
  - **`fg_learn_lever` & `fg_pass_learn`:** Skips `FN` optimization when `LEV_G == 0` past `lev_from` (`skipped_zero_lev_g=True` while preserving `win_scale` telemetry); fixed `in_view` / `out_view` splits in `fg_pass_learn` using `en_in_view`.
  - **`NEAR_FIX24` & `near23`:** Fixed `fr_s` and `fr_pre_` slow-plan resets to require `NR_["bound"] < 0`; wired `base` (`-3.5`) and `slot_gumbel` (`SLOTS=8`) into `rollout()` and `nrg_()`.
  - **`WMED` (`--wpn-med-w 0.5`, `--wpn-med-lam 0.995`):** Split `head 6` PPO gradient into `(1 - wmw_) * pg_fast + wmw_ * pg_med` on `b_rew - b_rpi` / `b_val - b_vpi`; updated `--head2-wpg 0` guard (`WCR` active only when `head2_wpg > 0`).
  - **`H2_HSCALE` & Stage 2:** Added `H2HS_ON` (`mix = 1 - hscale`, `add = hscale`), supporting both `--resume` from `policy_end_22e.pt` (`mix=0.0 -> H2_HS=a.h2_hscale`) and mid/post-Stage-2 resumes (`mix > 0.0 -> H2_HS=1-mix`); updated `H2ADD` target mixing to `(1 - k) * hands_g + (k + a) * raw + bias`.
  - **Rule 13 (`> 40` logit norm flags & L2):** Decoupled L2 decay (`H2_L2`) on `near`, `head2.target`, and `hands_g`; added max-abs tracking & `FLAG (rule 13)` prints for `head2` (`raw_max`, `hands_max`, `hands_scaled_max`) and `near23` (`raw_max`, `size_max`).
  - **`readouts24` & telemetry:** Wired `R24_RING`/`R24_HIST`/`readouts24_.batch`/`readouts24_.learn` and logged `rec["readouts24"]`, `rec["clean_fade"]`, `rec["w24"]`, `rec["wpn_med"]`, `rec["head2"]["hscale"]`.
- [sim/spaceread.py](../../../sim/spaceread.py): Added optional `rdx=b_rdx` drill-frame mask to `spaceread_.batch` so `--space-read 1` cleanly runs alongside `RDRILL=1`.
- [sim/test_suite.py](../../../sim/test_suite.py): Synced `rf_clean`, `w24` (`20`), `legs_yaw_g` (`xl[..., 61:63]` + `Head 3` gate/motor/guide scaling), `near23` `base`/`slot_gumbel`, and `w24_feat()` passing in `run_room` / `run_lab_room`.
- [tools/duel_eval.py](../../../tools/duel_eval.py): Passed `w24` to `pol.act` / `opp_pol.act` (delegating `legs_yaw_g` to `test_suite.Policy`) and printed `head2` `add` alongside `mix`.
- [sim/export_duel.py](../../../sim/export_duel.py): Exported `w24_w` `(256, 20)` float32, `w24_g`, `legs_yaw_g`, `rf_clean_cols` (83), `rf_clean_g`, `near23` (`base`, `slot_gumbel`), `head2.mix`/`head2.add`, and `readouts24` weights/layout into `.npz`.
- [plugins/netpass.py](../../../plugins/netpass.py) & [plugins/duelbot.py](../../../plugins/duelbot.py): Synced `rf_clean`, `w24` (`20`), `legs_yaw_g`, and `near23` `base`/`slot_gumbel`.

### Run Package (`docs/runs/2.4/2.4a/`)
- [make_files.py](make_files.py), [train.cmd](train.cmd), [aim2_env.cmd](aim2_env.cmd)
- [start_values.py](start_values.py), [start_live.py](start_live.py), [ramp_24a.py](ramp_24a.py), [accept_24a.py](accept_24a.py)
- [start.ps1](start.ps1), [win_scale_24a.json](win_scale_24a.json), [validate_24a.py](validate_24a.py), [MONITOR.md](MONITOR.md)

## 2. Settings Diff vs `2.2e` (`docs/runs/2.2/2.2e/train.cmd`)

| Setting / Flag | `2.2e` | `2.4a` | Purpose |
|---|---|---|---|
| `--run` | `duel_gru_2_2e` | `duel_gru_2_4a` | Run ID |
| `--minutes` / `--max-updates` | `568` / `1000` | `1080` / `1000` | 18 h window |
| `--win-scale-items` / `--win-scale-fight` | `1` / `1` | `1.15` / `1.15` | Rule 14 (`k_items, k_fight >= 1.15`) |
| `--h2-choice-warm` / `--lev-from` / `--h2-wadd` / `--fgt-gate` | `10`/`10`/`1`/`-30` | `0`/`0`/`0`/`0` | Resume from `2.2e` end |
| `AUTO_HOP` / `KEY_RATE` / `WALK_NO_JUMP` / `NOWAY_MAX` | `1`/`8`/`1`/`unset` | `0`/`12`/`0`/`1` | Physics, key budget, stuck release |
| `WKEY_FREE` / `W24_FEAT` / `--w24` / `--w24-in` / `--wpn-med-w` / `--wpn-med-lam` | unset | `1`/`1 (20)`/`1`/`0`/`0.5`/`0.995` | Weapon switch, doorway/pad sightlines, 4s GAE split |
| `--legs-yaw` / `--h2-cpay` | unset | `1.0` / `0.0` | Yaw decoupling (`1->0` `u0..15`); `head2` combat pay + `h2vc` (`0->1` `u0..15`) |
| `NEAR23`/`NEAR_FIX24`/`PICK23`/`WAY23`/`SMALL_W`/`--near23`/`--near-rows`/`--near-base`/`--near-slot-gumbel` | unset | `1`/`1`/`1`/`1`/`1`/`1`/`0`/`-3.5`/`1` | Bug-fixed learned nearby route pickups |
| `--intent-seek` / `--value-parts` / `--aux-heads` | `1.0`/unset/`place,near` | `0.5`/`1`/`place,near,fight` | Way pay, decomposed value heads, fight aux |
| `RDRILL_P` / `EASY_LOG` / `STUCK_LOG` | `0.10`/unset/unset | `0`/`1`/`1` | Drill off; counters on |
| `--h2-hscale` / `--clean-fade` | unset | `1.0` / `0.0` | Stage 2 clean-slate dials (`u40 -> u80`) |
| `SPACE_TRUTH` / `--space-read` / `--readouts24` | unset | `1` / `1` / `1` | Silent strategic readouts |

## 3. Technical Verification Results (Observed)

1. **LF Line Endings & AST Validation:**
   - All 13 modified/created Python files: **0 CRLF** (`\n` only), **13/13 AST valid**.
2. **`tools/run/check_settings.py`:**
   - vs `docs/runs/2.2/2.2e/train.cmd`: **PASS** (judge guard verified `items_22b.json`).
   - vs `data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`: **PASS** (`AUTO_HOP`, `KEY_RATE`, `WALK_NO_JUMP` allowed).
3. **`accept_24a.py` & `start.ps1 -DryRun -DryRunTag _addendum`:**
   - `start_values.py`: **PASS** (`66/66` live names match `train.cmd`).
   - `live_accept.py --ramp ramp_24a.py` clocks `0..160`: **PASS** (`exit 0`); all boundary dials accepted; all 8 over-range dials (`NEAR_ROWS=1.5`, `SMALL_W=6.0`, `W24_IN=1.5`, `LEGS_YAW=1.5`, `H2_CPAY=1.5`, `H2_HSCALE=1.5`, `CLEAN_FADE=1.5`, `SFADE=1.5`) **REFUSED** (`exit 1`).
   - **Rule 14:** `JUDGE_ITEMS` `accepted=True`, `k_items=1.15` (`scaled win/flat_items=5.799`), `k_fight=1.15` (`scaled win/flat_fight=8.547`, `win/(items+fight)=3.455`).
   - Start checkpoint: `143/143` tensors equal (`policy_end_22e.pt`).
   - `start.ps1 -DryRun -DryRunTag _addendum`: **PASS** (nothing launched).
4. **`validate_24a.py` (CPU Python313 in sandbox, `--scratch "$env:TEMP\val_24a_addendum"`):**
   - **Gate 1 (u0 identity & `N_W24=20`):** `10` real-env frames x `8` seats vs `2.2e` end -> `max_abs_logit_diff = 0.0` (`clean_cols = 83`, `N_W24=20 emg=1 pads=10`).
   - **Gate 2a (2 updates + opp `w24` snapshot + `LEGS_YAW=0.3` + `H2_CPAY=1.0`):** `w24_grad = 0.267762`, `h2vc_norm = 0.01732`, `legs_yaw = 0.3`, `h2_cpay = 1.0`, `r24_rows = 309`, `wpn_med_frames = 1344`, `h2_hscale = 0.5`, `mix = 0.5`, `add = 0.5`, `lev_skipped = True`.
   - **Gate 2b (`--resume` +1 update):** update 3 reloaded `hscale = 0.5`, `mix = 0.5`, `legs_yaw = 0.3`, `h2_cpay = 1.0`, `w24_grad = 0.381976`, `r24_rows = 36`.
   - **Gate 3 (Export & Parity, 8 real-env steps):** `exported_24a.npz` verified (`w24_w (256, 20) float32`, `legs_yaw_g = 0.3`, `head2.mix=0.5`, `head2.add=0.5`, `rf_clean_cols`, `readouts24`); `LEGS_YAW=0.0` decoupling (`c2` invariance + Head 3 zeroing) verified; `test_suite` vs `netpass` logits `max_diff = 0.00e+00`, PyTorch vs `test_suite` target logits `max_diff = 9.78e-06`, `near23` diff `0.00e+00` (`< 1e-4`).
   - *(Note: GPU execution with `C:\Users\dacla\anaconda3\python.exe docs/runs/2.4/2.4a/validate_24a.py` was not approved inside this subagent session due to interactive sandbox-bypass prompt timeout; identical CUDA code paths await owner/GPU verification if desired before `start.ps1`.)*
