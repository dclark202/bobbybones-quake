# 2.4a Addendum Spec (Look/Walk Decoupling, Doorway Sightlines, & Full `head2` Combat+Survival Pay)

Read the updated `docs/runs/2.4/2.4a/CARD.md` and apply these exact incremental updates on top of your completed `2.4a` build. **Still DO NOT start the real `duel_gru_2_4a` training run** — run all verification gates so it is 100% ready to launch the instant the owner gives the start word.

---

## 1. Expand `w24_feat()` in `sim/duel_env.py` (+ regenerate `sim/duel_env_ffa.py`) & `plugins/duelbot.py` (`N_W24 = 4 -> 20`)
Keep `W24_FEAT=0` default = bit-identical (`zeros((n, 20), float32)`). When `W24_FEAT=1`:
- **Cols `0..3` (already built):**
  `0`: `cool / 1.5s` (`[0, 2]`), `1`: `fire_cd / 1.5s` (`[0, 2]`), `2`: `known_dist / 1000` when `visible` (`[0, 3]`), `3`: `1.0` when `visible` and `dist <= 768.0`.
- **Cols `4..11` (Perceived Doorway-Emergence Sightline from `brain_bel` — 8 cols):**
  Reuse the exact BSP visibility + shortest-path logic of `_emerge(self, eye, yaw, pit, visible)` (`duel_env.py:11972-12045`), **fixing one thing**: use `bel, bel_ok, bt = self._bel_src("emerge", np.arange(n))` (check exact `_bel_src` signature in `duel_env.py` around line 6330 so when `BRAIN_READ=1` it reads `self.brain_bel` / `self.brain_ok` with fallback to `v02_bel`, **never** hidden truth!).
  - Active when `alive & ~visible & bel_ok & (bt <= 8.0)` (8s freshness, updated every `EMG_EVERY=4` frames = 0.1s using cached `w24_emg_pt`, `w24_emg_ok` so C++ `self.w.lines` cost is tiny!).
  - Output the exact 8 normalized angular/sightline features (`on`, `sin(ey)`, `cos(ey)`, `clip(ey/30, -1, 1)`, `clip(ep/15, -1, 1)`, `min(d/1500, 2.0)`, `bel_pt_visible`, `has_way`), all `0.0` when `visible` or dead or stale.
- **Cols `12..19` (Perceived `MH` and `RA` Pad Sightlines — 2 items x 4 cols = 8 cols):**
  For the map's Mega Health (`INTENTS` index `1`) and Red Armor (`INTENTS` index `2`) static item coordinates (shifted by `+VIEW_H` or pad height `z+24`, matching how `duel_env` checks item LOS):
  - Compute camera-relative `ey, ep = self._aim_at(eye, pad_pt, yaw, pit)`, `d = norm(pad_pt - eye)`, and `has_los = (self.w.lines(eye, pad_pt) >= 0.999)` (can cache/update `has_los` every 2 or 4 frames or per step — `2*n` rays in C++ `w.lines` takes microseconds!).
  - For each of `MH` (`12..15`) and `RA` (`16..19`): `[sin(rad(ey)), cos(rad(ey)), clip(ep / 30.0, -1, 1), float(has_los)]` (masked by `alive` and item exists on map).
- Regenerate `sim/duel_env_ffa.py` via `python tools/make_ffa_env.py` and verify exit 0.
- Update `W24_N = 20` in `sim/train_duel_rnn.py`, `sim/test_suite.py`, `sim/export_duel.py` (`w24_w` shape `(256, 20)`), `plugins/netpass.py`, and `plugins/duelbot.py` (in `duelbot.py`, populate cols `0..3` + `MH`/`RA` angles/trace if available, and `0` for any unavailable cached table if route isn't loaded, or compute cleanly from `duelbot`'s route/trace).

---

## 2. Decouple Look from Walk: Live Dial `LEGS_YAW` (`1.0 -> 0.0` over `u0 -> 15`)
In `sim/train_duel_rnn.py` (and synced in `sim/test_suite.py`, `tools/duel_eval.py`, `sim/export_duel.py`, `plugins/netpass.py`):
- Add CLI flag `--legs-yaw` (float, default `1.0`) and live trainer dial `"LEGS_YAW"` in `LIVE_TRAINER` & `LIVE_RANGE` (`(0.0, 1.0)`).
- Store `self.legs_yaw_g = 1.0` on `Policy`, save in checkpoint (`ck["legs_yaw_g"]` or inside `rule_fade["legs_yaw"]` — pick the cleanest convention and document it; saving `ck["legs_yaw_g"] = float(pol.legs_yaw_g)` and tracking `SNAP_LYG` for opponent snapshots ensures snapshots play at the exact `legs_yaw_g` they were saved with!).
- **Exact forward-pass math when `legs_yaw_g < 1.0` (both in `Policy.step`, `Policy.pi` / `seq_pass`, `test_suite`, and `netpass`):**
  1. **Input side (`xl` into `self.legs`):** In the 64-col `legs` input `xl`, the `c2` look columns are `xl[..., 61:63]` (`look_angle/90` and `look_on` — **VERIFY exact column indices in `movement_env.py:429-496`!**). Scale those two columns by `legs_yaw_g` (`xl_ = xl.clone(); xl_[..., 61:63] *= legs_yaw_g`) before calling `t_branch(self.legs, xl_, ...)`. At `legs_yaw_g = 1.0`, `xl` is untouched (`0.0` diff at `u0`!). At `legs_yaw_g = 0.0`, `legs` sees `look_angle = 0, look_on = 0` (zero `brain_bel` wall-staring distortion on its hidden state `h2` or `WASD`!).
  2. **Output side (`g_` added to `Policy` action logits):** In `g_ = UGM.add(self.legs_gate(z), lgl, ok) + UGM.place(self.legs_motor(h2) * ok[..., None])`, Head `3` (`TURN` / Mouse Yaw, `23` bins) occupies slice `UGM.off[3] : UGM.off[4]` (`9 : 32` — verify via `UGM.off`!). Multiply `g_[..., UGM.off[3]:UGM.off[4]]` by `legs_yaw_g`!
     - At `legs_yaw_g = 1.0` (`u0`): **100% bit-identical (`0.0` max abs diff) to `2.2e` end!**
     - At `legs_yaw_g = 0.0` (`u15+`): `self.legs` has **zero** influence on Mouse Yaw (`Head 3`), while `Heads 0, 1, 2, 7, 8` (`WASD`, `jump`, `walk`, `zoom`) continue receiving full camera-relative foot guidance!
- Log `rec["legs_yaw"] = {"g": round(float(LY_G[0]), 4), ...}` in `metrics.jsonl` and print in `ramp_24a.py`.

---

## 3. Restore Full Survival & Combat Pay to `head2`: Live Dial `H2_CPAY` (`0.0 -> 1.0` over `u0 -> 15`) + Zero-Init `h2vc` Critic
Keep `DMG_TAKEN_W = 0.9` in `train.cmd`!
In `sim/train_duel_rnn.py`:
- Add CLI flag `--h2-cpay` (float, default `-1.0`; `-1` = off/legacy, `>= 0` = active in `[0, 1]`) and live trainer dial `"H2_CPAY"` in `LIVE_TRAINER` & `LIVE_RANGE` (`(0.0, 1.0)`).
- When `VP_ON` (`--value-parts 1`) and `H2` and `a.h2_cpay >= 0`:
  - Create zero-initialized combat critic head on `Policy`: `self.h2vc = nn.Linear(int(H2L["size"]) + H, 1)` (`weight.zero_(), bias.zero_()`), added to `VP_OPT` alongside `vpi, vpw, h2vw` (and excluded from main `opt` + allowed missing on old checkpoints in `load_net`, just like `h2vw`!).
  - During `rollout()`:
    - Compute `b_vhc[t] = net.h2vc(torch.cat([H2S.s, h], -1)).squeeze(-1).float()` (and bootstrap `b_vhc[T]`), adding `b_vhc` into `b_vh` (`b_vh[t] = v_items + b_vhw[t] + b_vhc[t]`).
    - On `pay4_` frames (`FGT` active): set `b_hrc[t] = float(H2_CPAY_G[0]) * pay4_[:, 1].float()` (where `pay4_[:, 1]` is the exact `fight` stream: `+1` frag, `-1` death, `+0.005` dmg dealt, `-0.0045` enemy dmg taken, `-0.005` self/fall dmg, `+0.2` far rail — **verify `pay4_` column 1 in `sim/fight22.py`!**), and add `b_hrc[t]` into `b_hr[t]`:
      `b_hr[t] = (pay4_[:, 0] + pay4_[:, 7]).float() + b_hrc[t] + float(a.win_scale_items) * pay4_[:, 2].float()`
      *(Wait: check line 8218 vs 8297 of `train_duel_rnn.py`! Earlier line 8218 had `b_rpi[t] = (pay4_[:, 0] + pay4_[:, 7])` where `pay4_[:, 7]` is `way` pay from `WAY23=1`, whereas line 8297 had `pay4_[:, 0]`! Check whether `head2` is supposed to get `pay4_[:, 0]` or `pay4_[:, 0] + pay4_[:, 7]`: remember `way` pay is per-step movement progress for `hands` clawed back on abort, so `pay4_[:, 0]` for `head2` items is right — keep `pay4_[:, 0]` as before + `b_hrc[t]` + `win_scale_items * pay4_[:, 2]`!).*
  - During learning (`VP_ON`):
    - Compute `_, RET_HC = head2_.gae(R["b_hrc"], R["b_vhc"], b_done, gamma, a.h2_lam)` (check exact `gamma`/`lam` used for `RET_HW` around line 9940!) and train `pol.h2vc` with MSE against `RET_HC` inside the same `VP_OPT` loss as `vpi, vpw, h2vw`!
    - Log `h2vc` explained variance in `value_parts_ev` and `h2_cpay` in `rec["head2"]`.
- Set `--win-scale-items 1.15 --win-scale-fight 1.15` in `win_scale_24a.json` / `make_files.py` and verify in `accept_24a.py` that `1.15 * win_abs` exceeds `flat_items_abs + flat_fight_abs` combined (`~3.46x >= 1.0x`, Rule 14!).

---

## 4. Update Schedule & Length (`--minutes 1080` = 18h, ~155 updates) in `make_files.py`, `ramp_24a.py`, `start.ps1`, `MONITOR.md`
- Default `-Minutes 1080` in `start.ps1` and `make_files.py`.
- `SCHEDULE` in `ramp_24a.py`:
  - `"NEAR_ROWS": ((0, 0.0), (15, 1.0))`
  - `"W24_IN": ((0, 0.0), (15, 1.0))`
  - `"LEGS_YAW": ((0, 1.0), (15, 0.0))`
  - `"H2_CPAY": ((0, 0.0), (15, 1.0))`
  - `"LEV_G": ((0, 1.0), (15, 0.0))`
  - `"H2_HSCALE": ((40, 1.0), (80, 0.0))`
  - `"SFADE": ((40, 0.0), (80, 1.0))`
  - `"CLEAN_FADE": ((40, 0.0), (80, 1.0))`
- Checks in `start.ps1`: `CHECK_AT = 20, 40, 60, 80, 100, 120, ...` (every 20 updates, which naturally hits both the `u40` Stage-1 bank and `u80` Stage-2 bank!), `CHECK_REF_AT = 80, 160, ...`.
- `ramp_24a.py` keeps `policy_uN.pt` + `opt_uN.pt` every 10 updates (explicitly noting `u40` pre-Stage-2 bank and `u80` post-Stage-2 bank).
- Update `accept_24a.py` (`live_accept` clocks `0..160`, boundary & over-range checks including `LEGS_YAW` and `H2_CPAY`, Rule 14 check on combined `items + fight` flat pay vs `1.15 * win`), `validate_24a.py` (test `N_W24=20` doorway+item sightlines, `LEGS_YAW=0.0` vs `1.0` identity, `H2_CPAY=1.0` + `h2vc` grad > 0, export/netpass/test_suite parity at `LEGS_YAW=0.3, H2_HSCALE=0.5, W24_IN=1.0`), `MONITOR.md`, and `BUILD.md`.

Return a concise (<35 lines) report with all updated gate numbers, and confirm **no training run was started**.
