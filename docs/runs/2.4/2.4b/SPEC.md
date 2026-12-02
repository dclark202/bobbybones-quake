# 2.4b Technical Build Specification (`via24` Waypoint Bend + Split `LEGS_LOOK_FADE` / `LEGS_YAW`)

Read `docs/runs/2.4/2.4b/CARD.md` in full. Build `2.4b` cleanly on top of the current codebase, run all technical verification gates, and **DO NOT start the real `duel_gru_2_4b` run** (stop after gates pass so Carbon can launch and verify Update 1 with the owner).

---

## 0. Hard Constraints
1. **Never delete anything outside git-tracked files** (Rule 1). Leave `data/sim_runs/duel_gru_2_4a` completely untouched.
2. **Preserve LF (`\n`) line endings** on all `.py` files (verify `0` CRLF via byte check).
3. **Sandbox vs GPU:** Run pure-Python & CPU-PyTorch checks inside the sandbox (`python ...`, `OPENBLAS_NUM_THREADS=1`). Never pass `-c` inline strings to `anaconda3\python.exe`.
4. **Zero-shock `u0` identity:** At `u0` start dials (`VIA_G=0, W24_IN=0, LEGS_LOOK_FADE=0, LEGS_YAW=1, H2_CPAY=0, LEV_G=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0`), forward logits on real env frames MUST have `max_abs_logit_diff == 0.0` vs `policy_end_22e.pt`.

---

## 1. Standalone Module `sim/via24.py` (Numpy Top-Level, Torch Inside — Server/Plugin Safe)
Create `sim/via24.py` following the exact clean pattern of `sim/near23.py`:
- `VERSION = 1`, `SLOTS = 4` (up to 4 local corridor candidates; choice `0` = straight/no bend, choices `1..4` = slot `0..3`), `CMAX = 256`, `OFF = -12.0`, `DEFAULT_BASE = -1.0`.
- **Features per candidate slot (`VIA_F = 24`):**
  - `0..12`: `EZ_KINDS` 13-way one-hot (`bubbles, 25hp, 50hp, shards, ga, rl, rg, lg, sg, gl, pg, ammo, held_wpn_ammo`)
  - `13..15`: camera-frame `(fwd, left, up) / 500.0` clipped `[-2, 2]`
  - `16`: `hi_ / 1.5` (`[0, 2]`, walk seconds to item)
  - `17`: `det_ / 0.75` (`[-2, 2]`, net detour seconds added to reaching current macro `self.intent`)
  - `18`: `nr_cpts / 50.0` (`[0, 2]`)
  - `19`: `nr_cpay * 10.0` (`[0, 2]`)
  - `20`: `float(currently_bound_to_this_cand)` (`1.0` if `via_c == cc_` else `0.0` — lets `via24` know it's mid-bend on this item!)
  - `21`: `float(visible_enemy)` (`1.0` if `self.visible[i]` else `0.0`)
  - `22`: `macro_goal_phi / 10.0` (`[0, 2]`, travel seconds remaining to macro `self.intent`)
  - `23`: `1.0` (bias/active indicator; whole row multiplied by `valid_slot`).
- **Context input (`S_IN = h2_size + hands_H = 256 + 512 = 768`, detached!):**
  - Scorer architecture (`make_module(L, seed=2402)`):
    - `ss = Linear(768, 64, bias=False)`
    - `xs = Linear(24, 64, bias=True)`
    - `v = Linear(64, 1, bias=True)` with `v.weight` and `v.bias` initialized to **exact zero**!
  - `scores(mod, ctx, X)` -> `[..., 4]` scores for the 4 slots.
  - **5-way logit construction (`via_logits(sc, valid, play, via_g, base=-1.0)` & `np_via_logits`):**
    - Choice `0` (`straight`): logit is always **`0.0`**!
    - Choices `1..4` (`slot 0..3`): when `via_g <= 0.0` or `~valid` or `~play`: `-inf`; otherwise `sc + base + OFF * (1.0 - via_g)`.
    - Notice: at `via_g == 0.0`, choices `1..4` are `-inf` and choice `0` (`straight`) has probability `1.0` (`log_prob = 0.0`) — **exact zero-shock identity at `u0`**!
- **Candidate-indexed Held Gumbel Noise (`held_noise(G, cand)` where `G` has shape `[..., CMAX + 1]`):**
  - `G[..., 0]` is the held Gumbel for `0` (`straight`), and `G[..., c + 1]` is the held Gumbel for candidate `c in 0..CMAX-1`!
  - Re-drawn ONLY when a new macro trip starts (`fr_` in `train_duel_rnn.py` / `test_suite.py` / `netpass.py`)!
  - **Verify mathematically:** Because `G` is indexed by `cand + 1` (NOT slot `0..3`!), if candidate `c` moves from slot `2` to slot `0` as he walks toward it, its Gumbel `G[..., c + 1]` is **100% unchanged** — zero rank-swap oscillation!
- **Rule 13 size & L2 helpers:** `size(sc, valid)` (max/mean abs score, flagged if `> 40.0`).

---

## 2. Simulator Support (`VIA24=1`) in `sim/duel_env.py` (+ Regenerate `sim/duel_env_ffa.py`)
Keep `VIA24 = float(os.environ.get("VIA24") or 0.0) > 0` (**off by default = bit-identical!**).
Reuse the precomputed `nr_c`, `nr_tg`, `_nr_init()`, `_nr_look()`, `_nr_value()`, `nr_cbel`, `nr_cok` tables (initialize `_nr_init` when `NEAR23 or VIA24`!):
- State per seat: `self.via_c = np.full(n, -1, np.int64)`, `self.via_t = np.zeros(n, np.float32)`.
- Clear `self.via_c[i] = -1, self.via_t[i] = 0.0` on:
  1. Respawn / death (`hp <= 0`),
  2. Macro target change (`changed` on `self.intent`, or `self.intent == 0`),
  3. **Pickup of `via_c`!** (In the item pickup loop around line `18681`, when `self.nr_cand_of.get(int(it), -2) == self.via_c[i]`: increment `stats["via"][2]` (`taken`), clear `self.via_c[i] = -1, self.via_t[i] = 0.0` — do **NOT** set `self.intent_done[i] = True`! `self.intent` stays on Red Armor!),
  4. Bound item seen empty/unusable (`~self.nr_cok[i, self.via_c[i]]`), or timeout `self.via_t[i] >= 1.5` s, or `hi_[i, self.via_c[i]] > 2.2` s (increment `stats["via"][3]` (`gone_or_timeout`), clear `via_c = -1`).
- **Candidate selection `via_pack(self, refresh=True)`:**
  - Eligible unbound candidates for seat `i` (when `alive` and `self.intent[i] > 0` and `self.intent[i] != EN_INTENT`):
    `elig = self.nr_cok & (hi_ <= 1.5) & (det_ <= 0.75) & (self.nr_seen > 0)`
  - Plus if `self.via_c[i] >= 0` and `self.nr_cok[i, self.via_c[i]]` and `hi_[i, self.via_c[i]] <= 2.2`: **force `self.via_c[i]` to stay eligible** (`elig[i, self.via_c[i]] = True` and give it priority in the top `4` slots so camera turns NEVER drop a bound via-point!).
  - Take up to `SLOTS = 4` smallest `hi_` among `elig`, build `[n, 4, 24]` float16 `feat`, `[n, 4]` int16 `cand` (`-1` if invalid), `[n, 4]` bool `valid`, `[n]` int16 `bound` (`self.via_c`).
- **Action application `via_bind(self, vchoice)` (or passed via worker step / `env.via_choice`):**
  - Check the cleanest way to pass `via_choice` (`0..4`, applied only on keep-reading ticks `kread_` / `live_via` every `8` frames = `0.2 s`!):
    - Setting `env.via_in(vchoice, mask)` right before `env.step(a)` (just like `env.brain_in(ans_)` in `train_duel_rnn.py`, `duel_eval.py`, and `duelbot.py`!) avoids changing `ACTION_DIMS` (`14` heads stay `14` heads, `policy_end_22e.pt` `143/143` tensors stay 100% untouched!!).
    - When `mask[i]` is True (keep-reading frame): `vchoice[i] == 0` -> if `via_c[i] >= 0`, count `aborted` (`stats["via"][4] += 1`) and set `via_c[i] = -1`; `vchoice[i] in 1..4` -> bind `nc = via_slot_c[i, vchoice[i]-1]`; if `nc >= 0 and nc != via_c[i]`: count `bends` (`stats["via"][1] += 1`), set `via_c[i] = nc, via_t[i] = 0.0`.
- **Waypoint prepending in `_move_labels` (`duel_env.py:6443`):**
  - When `VIA24 and getattr(self, "nr_n", -1) == self.n and self.nr_tg`:
    `vb_m = (kk_ > 0) & (kk_ != EN_INTENT) & (self.via_c[ri] >= 0)`
    `tg = np.where(vb_m, n0_ + self.via_c[ri], tg)`
  - Notice: `self.intent` stays `kk_` (e.g. `RA`), `_legs_who` already has `kk_ > 0` (`True`!), and the instant `via_c` is picked up (`via_c = -1`), `tg` immediately reverts to `RA`!
  - Also update `_intent()` (`duel_env.py:8748`)? Wait: if `legs_prep()` steers through `via_c`, should `_intent()` (`hands`'s 3-col next-waypoint vector `rot(wp - pos)/200`) ALSO point to `via_c`'s next waypoint while `via_c >= 0` so `hands` and `legs` agree 100% on the immediate step? **YES!** Check `_intent()` (~line 8735) — pointing `_intent()`'s immediate waypoint `wp` at `via_c` when `VIA24 and via_c >= 0` while leaving `head2`'s held-goal one-hot on `self.intent` (`RA`) means `hands` and `legs` step through the shard in complete harmony while `head2` keeps `RA`!
- Regenerate `sim/duel_env_ffa.py` via `python tools/make_ffa_env.py`.

---

## 3. Split `LEGS_LOOK_FADE` (`u0 -> 15`) from `LEGS_YAW` (`u15 -> 75`)
In `sim/train_duel_rnn.py`, `sim/test_suite.py`, `tools/duel_eval.py`, `sim/export_duel.py`, `plugins/netpass.py`:
- Add `--legs-look-fade` (float, default `0.0`) and live dial `"LEGS_LOOK_FADE"` in `[0.0, 1.0]`, stored on `Policy` as `self.legs_look_fade = 0.0` (saved in `ck["legs_look_fade"]`, tracked in `SNAP_LLF` / `CARRY["llf"]`).
- **Input `c2` scaling (`xl[..., 61:63]`):** Multiply `xl[..., 61:63]` by `(1.0 - self.legs_look_fade) * self.legs_yaw_g`!
  - At `u0` (`LEGS_LOOK_FADE=0, LEGS_YAW=1`): factor is `1.0` (**bit-identical `0.0` diff!**).
  - By `u15` (`LEGS_LOOK_FADE=1, LEGS_YAW=1`): `xl[..., 61:63]` is **`0.0`** (wall-staring `brain_bel` look input is 100% gone!), while `LEGS_YAW` is still `1.0` so he keeps `100%` of his `321 ups` strafe-jump yaw sweeps!
  - Over `u15 -> u75`: `LEGS_YAW` gently ramps `1.0 -> 0.0` (scaling `g_[..., UGM.off[3]:UGM.off[4]]`), giving `hands` 60 full updates to absorb corridor strafe-jump yaw with zero speed loss!

---

## 4. Wire `via24` in `sim/train_duel_rnn.py` + Sync Eval/Export/Plugins
- CLI flags: `--via24` (`0/1`, default `0`), `--via-g` (float, default `0.0`), `--via-base` (float, default `-1.0`), live dial `"VIA_G"` in `[0.0, 1.0]`.
- `Policy.via = via24_.make_module(VIA_L)` when `VIA_ON`; own `VIA_OPT = Adam(pol.via.parameters(), lr=a.lr, eps=1e-5)` (excluded from main `opt`, saved in `opt.pt` as `"via_opt"`, optional in `load_net`, `SNAP_VG` for snapshots!).
- Worker pipe sends `via_pack` on keep-reading ticks and accepts `via_in` on step (for both player and opponent snapshots when `opp.via_g > 0`!).
- **PPO training of `pol.via`:**
  - At each keep reading where `intent > 0 and intent != EN_INTENT` and `VIA_G > 0` and at least 1 candidate slot is valid (`valid.any(-1)`):
    - Record `b_via_feat`, `b_via_valid`, `b_via_ch` (`0..4`), `b_via_lp` (old log-prob of chosen `0..4`).
    - What advantage trains `via24`? Use a medium-horizon (`lam = 0.995`, ~4 s — covering both the immediate `PICK23` pickup reward AND whether a detour cost an item race or took damage!) total advantage `ADV_VIA` computed from full `b_rew` and total fast critic `b_val_tot = b_val + b_vpi + b_vpw`!
    - Apply standard clipped PPO ratio loss + `H2_L2` decoupled L2 decay on `via` scores + Rule 13 `> 40` flag check, stepping `VIA_OPT` (grad clip `0.5`).
- Log `rec["via24"]` (`g`, `bends`, `taken_per_bend`, `gone_per_bend`, `aborted_per_bend`, `bend_draw_share`, `time_bound_share`, `size_mean`, `size_max`, `grad`) in `metrics.jsonl` and print in `ramp_24b.py`.
- Sync `via24` and `legs_look_fade` in `sim/test_suite.py`, `tools/duel_eval.py`, `sim/export_duel.py`, `plugins/netpass.py`, and `plugins/duelbot.py`.

---

## 5. Create `docs/runs/2.4/2.4b/` Run Package (`--minutes 780`)
Create `docs/runs/2.4/2.4b/` (`make_files.py`, `train.cmd`, `aim2_env.cmd`, `start_values.py`, `start_live.py`, `win_scale_24b.json`, `ramp_24b.py`, `accept_24b.py`, `start.ps1`, `validate_24b.py`, `MONITOR.md`, `BUILD.md`):
- Key settings in `2.4b`:
  - `--run duel_gru_2_4b --minutes 780 --max-updates 1000`
  - `NEAR23=0` (`--near23` omitted/0), `WAY23=0`, `--intent-seek 0` (matching `2.2e` — no geodesic penalty on bends!)
  - `VIA24=1 --via24 1 --via-g 0.0 --via-base -1.0`
  - `PICK23=1 SMALL_W=1.5` (clean pickup incentive for bubbles, shards, lacked weapons, needed ammo)
  - `AUTO_HOP=0 KEY_RATE=12 WALK_NO_JUMP=0 NOWAY_MAX=1 WKEY_FREE=1 W24_FEAT=1 EASY_LOG=1 STUCK_LOG=1 SPACE_TRUTH=1`
  - `--legs-look-fade 0.0 --legs-yaw 1.0 --h2-cpay 0.0 --h2-hscale 1.0 --clean-fade 0.0 --value-parts 1 --w24 1 --w24-in 0 --wpn-med-w 0.5 --wpn-med-lam 0.995 --space-read 1 --readouts24 1 --win-scale-items 1.15 --win-scale-fight 1.15`
- **`ramp_24b.py` schedule:**
  - `VIA_G`: `(0, 0.0) -> (15, 1.0)`
  - `W24_IN`: `(0, 0.0) -> (15, 1.0)`
  - `LEGS_LOOK_FADE`: `(0, 0.0) -> (15, 1.0)`
  - `H2_CPAY`: `(0, 0.0) -> (15, 1.0)`
  - `LEV_G`: `(0, 1.0) -> (15, 0.0)`
  - `LEGS_YAW`: `(15, 1.0) -> (75, 0.0)`
  - `H2_HSCALE`: `(35, 1.0) -> (75, 0.0)`
  - `SFADE`: `(35, 0.0) -> (75, 1.0)`
  - `CLEAN_FADE`: `(35, 0.0) -> (75, 1.0)`
  - Keep `policy_uN.pt` + `opt_uN.pt` every 10 updates **plus** `u35` (pre-Stage-2 bank) and `u75` (post-Stage-2 bank).
- **`start.ps1`:** Use the detached WMI `SpawnDetached` (`Win32_Process.Create` + `live_status.json == "applied"` wait) from `docs/runs/2.4/2.4a/start.ps1`, with `CHECK_AT = @(10) + (1..50 | ForEach-Object { $_ * 20 })` (`10, 20, 40, 60, 80, ...`) and `PANEL_SETS` carrying `VIA24=1` (and `NEAR23=0`).
- **Verification Gates (`validate_24b.py`, `accept_24b.py`, `start.ps1 -DryRun`):**
  1. Gate 1: `u0` exact `0.0` max abs logit diff vs `policy_end_22e.pt` (`143/143` tensors equal).
  2. Gate 2: Direct behavioral unit test of `via24` in `duel_env`: bind a seat on `RA` (`intent=2`) to a nearby shard (`via_c`), step 20 frames, verify **(a)** `env.intent` stays `2` (`RA`) throughout, **(b)** `legs_prep` waypoints steer toward the shard (`distance` decreases), **(c)** candidate-indexed `held_noise` stays identical when slot order changes, and **(d)** touching the shard clears `via_c == -1` while `env.intent` is still `2` (`RA`)!
  3. Gate 3: 2-update full-switch smoke (`VIA_G=1, LEGS_LOOK_FADE=1, LEGS_YAW=0.5, H2_CPAY=1, H2_HSCALE=0.5, CLEAN_FADE=0.5`) + `--resume` + `.npz` export parity (`test_suite` vs `netpass` vs PyTorch `< 1e-4`).

Return a concise (<35 lines) report with all gate numbers and confirm **no real `duel_gru_2_4b` run was started**.
