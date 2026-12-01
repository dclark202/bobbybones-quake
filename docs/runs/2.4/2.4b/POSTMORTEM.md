# Run `2.4b` (`#66`) Postmortem & Causal Diagnosis

## 1. Executive Summary: Stage 1 Succeeded (`57.5%`), Stage 2 Collapsed (`12.0%`)

`2.4b` ran two distinct experiments sequentially, separated by a clean pre-Stage-2 bank:

| Phase | Updates | Active Changes | 200-Game Check vs `2.2e` End | Easy Pickups (`0.5 s` in view) | Stuck `at_target` (`s/min`) | `RL / LG / RG` Owned |
|---|---|---|---|---|---|---|
| `2.2e` baseline | `u0` | Start (`policy_end_22e.pt`) | `50.0%` (by def.) | `~39%` | `~1.5` | `70% / 70% / 14%` |
| **Stage 1a ramp** | `u0 -> u15` | `VIA_G, LEGS_LOOK_FADE, H2_CPAY, W24_IN: 0 -> 1`, `LEV_G: 1 -> 0` | `u13`: `96-104` (`48.0%`) | `44.0%` | `1.52` | `70% / 70% / 12%` |
| **Stage 1b hold** | `u15 -> u35` | Stage 1a at `100%`; `LEGS_YAW` `1.0 -> 0.90` at `u23` | **`u23`: `115-85` (`57.5%`)** | **`54.5%`** (weapons lacked **`70.4%`**) | `1.75` | **`70% / 73% / 14%`** (Red `40.2% vs 37.4%`) |
| **Stage 2 start** | `u35 -> u45` | `H2_HSCALE: 1 -> 0.85`, `SFADE/CLEAN_FADE: 0 -> 0.12`, `LEGS_YAW -> 0.58` | `u43`: `97-103` (`48.5%`) | **`61.1%`** (weapons lacked **`77.0%`**) | `1.71` | `67% / 71% / 16%` |
| **Stage 2 mid** | `u45 -> u65` | `H2_HSCALE -> 0.35`, `SFADE/CLEAN_FADE -> 0.62`, `LEGS_YAW -> 0.25` | `u63`: **`50-150` (`25.0%`)** | `58.4%` | **`4.87`** | `45% / 64% / 8%` |
| **Stage 2 end** | `u75 -> u108` | `H2_HSCALE = 0`, `SFADE/CLEAN_FADE = 1`, `LEGS_YAW = 0` | `u83`: **`24-176` (`12.0%`)** (`25-175` vs `2.1d`) | `61.8%` | **`8.10`** | `40% / 51% / 8%` |

**Key takeaway:** Every core goal of `2.4b` Stage 1 — **via-point corridor pickups (`via24`)**, **decoupling `c2` wall-staring (`LEGS_LOOK_FADE = 1`)**, **`w24` weapon/sightline embedding**, **full survival/combat pay on `head2` (`H2_CPAY = 1`)**, and **calibrated `readouts24` + `spaceread`** — **worked and produced a `115-85 = 57.5%` checkpoint (`keep/policy_u23.pt` + `opt_u23.pt`)** that picks up `54.5%` of easy items (`70.4%` of lacked weapons) while beating `2.2e` on Red Armor (`40.2% vs 37.4%`) and frag share (`51.8%`).

What failed was **Stage 2's "clean-slate surgery"** (`u35 -> u75`: stripping `hands`'s target logits, `legs`'s strafe-jump yaw residual, and `112` `hands` input columns all at once on a 50-run co-adapted backbone).

---

## 2. Exact Mathematical & Empirical Root Causes of the Stage 2 Collapse

### Cause 1 (Primary — `stuck at_target` `1.5 -> 8.1 s/min`): Co-Adapted Residual Cancellation When `H2_HSCALE: 1 -> 0`
Since run `1.3b` (`--head2-add 1`), the 17-way macro destination distribution was parameterized as the sum of two vectors:
$$z_{\text{target}}(a) = \text{H2\_HSCALE} \cdot z_{\text{hands}}(a) + z_{\text{head2}}(a) + \text{PULL\_G} \cdot \log p_{\text{plan}}(a)$$
Inspection of the checkpoints (`policy_u23.pt` through `policy_u83.pt`) shows:
- `||z_hands|| = 15.0` (`max = 21.7`), `||z_head2|| = 10.0`, and **their cosine similarity was $\cos(z_{\text{hands}}, z_{\text{head2}}) = -0.60$**!
- Specifically, `hands` (`pi.weight / pi.bias`, running at `40 Hz` with direct item-pad visibility and cooldown inputs) carried **all** the negative veto mass against invalid/idle goals:
  - `hands` bias on static pro hold spots `H1..H8` (`9..16`): **`-3.44` to `-3.65`** (with weight norm `|W| ≈ 2.9` applying `-15` dynamic vetoes on empty pads and bad holds).
  - `hands` bias on `0: none`: **`-1.14`**.
  - `head2` bias on `H1..H8` (`9..16`): **`-0.03` to `+0.07`** (`|W| ≈ 0.55–0.75`), and on `0: none`: **`+0.05` (`|W| = 0.28`)** — `head2` had only ever learned the *positive timing residual* on top of `hands`'s vetoes!
- When `H2_HSCALE` ramped `1.0 -> 0.0` (`u35 -> u75`), `hands`'s `-15` vetoes vanished:
  1. Bobby began frequently drawing `0: none` (`new_draws_min` jumped `33.2 -> 83.6/min` because `cur_h == 0` forces a redraw every `1.0 s`) and `H1..H8` / empty weapon pads (`RL owned` dropped `70% -> 40%`, `LG owned` `73% -> 51%`).
  2. Arriving at a static `H1..H8` hold or an already-taken pad with `changes_min` collapsed (`40.5 -> 9.9/min`) left him standing at the target (`stuck at_target` exploded `1.7 -> 8.10 s/min`).
- **Compounding code bug at `H2_HSCALE == 0.0` (`u78..u108`):** Line `9379` of `sim/train_duel_rnn.py` had `H2A_R = float(R.get("h2a") or 1.0)`. When `R["h2a"]` reached `0.0` at `u78`, Python's `0.0 or 1.0` evaluated to `1.0`, making `k + add = 1.0 + 1.0 = 2.0` in the learner (`h2.raw` jumped `7.78 -> 14.87` at `u80`) while rollouts played `k + add = 1.0` — corrupting `head2`'s PPO importance ratio for `u78..u108`. *(Fixed in `sim/train_duel_rnn.py:9379`.)*
- **Causal ablation proof on `policy_u83.pt` (Blood Run vs `2.2e` end):** Restoring `H2_HSCALE = 1.0` **alone** on `u83` immediately cut `stuck(at_target)` from `7.71 -> 1.94 s/min`, cut `stuck(on_the_way)` from `6.91 -> 1.41 s/min`, restored `RL / LG owned` from `0.25 / 0.41 -> 0.62 / 0.57`, and raised speed from `276 -> 297 ups`.

### Cause 2 (Movement Speed `321 -> 276 ups`): `LEGS_YAW: 1.0 -> 0.0` Removed Strafe-Jump Air-Turn Synchronization
- At `u23` (`115-85 = 57.5%`), `LEGS_LOOK_FADE = 1.0` had **already** completely zeroed `xl[..., 61:63]` (`c2` look-point inputs into `legs`), eliminating the wall-staring artifact while `LEGS_YAW = 0.90` preserved `legs`'s out-of-combat strafe-jump yaw residual (`air_fast = 0.232`).
- Ramping `LEGS_YAW` all the way down to `0.0` (`u15 -> u75`) stripped the strafe-jump yaw timing that `legs`'s `W/A/S/D + jump` keys relied on (`air_fast` fell `0.243 -> 0.168`, speed fell `321 -> 276 ups`).

### Cause 3 (Representation Drift in `hands` & `via24`): `SFADE = 1` + `CLEAN_FADE = 1` Zeroed `112` `hands` Input Columns
- `SF_COLS` (`29` columns) included **all item-pickup memory and cooldown timers** (`mega/red known to be taken`, `since he took nearest RL/RG/LG/MH/RA/health/shard`), while `CLEAN_COLS` zeroed `83` more columns (`112` total out of `hands`'s `enc + attn + gru`).
- Because `hands` (`h_t`) is fed into `pol.via` (`ctx_v = [s_held, h_t]`) and drives weapon switching and movement, zeroing `112` inputs simultaneously with `H2_HSCALE -> 0` and `LEGS_YAW -> 0` degraded both fast execution and `via24`'s abort rate (`aborted_per_bend` crept `0.20 -> 0.37`).

---

## 3. What Worked & How It Shapes `2.5a`

1. **`policy_u23.pt` (`115-85 = 57.5%` vs `2.2e` end) + calibrated `u33`/`u108` readouts give `2.5a` a dramatically stronger starting point than `2.2e`:**
   - `via24` solved the small-item corridor pickup problem cleanly (`54.5%` easy items, `70.4%` lacked weapons, zero rank-swap oscillation, `+7.5%` win rate over `2.2e` end).
   - `LEGS_LOOK_FADE = 1.0` (`c2` wall-staring zeroed) + `LEGS_YAW ≈ 0.9–1.0` decoupled unseen aiming **without** losing `321 ups` strafe-jump speed.
   - `readouts24` and `spaceread` reached high out-of-sample skill (`race_mh` AUC `0.89–0.95`, `race_ra` AUC `0.91–0.92`, `danger_2s` AUC `0.90–0.93`, `fight_win_8s` AUC `0.83`, `space` skill `0.77–0.80`).
2. **Lesson for `2.5a`:**
   - **Start `2.5a` from `2.4b`'s `policy_u23.pt` + `opt_u23.pt`** (or `u23` with the `u33` calibrated `readouts24` weights transplanted — zero effect on `u23`'s `57.5%` play!).
   - **Drop Stage 2 surgical amputations (`H2_HSCALE` stays `1.0`, `SFADE = 0`, `CLEAN_FADE = 0`, `LEGS_YAW` stays `0.90`, `LEGS_LOOK_FADE = 1.0`).** Do *not* delete `hands`'s `-15` pad-availability vetoes or `legs`'s strafe-jump yaw synchronization; instead, mask `H1..H8` (`9..16`) directly in the target mask if desired while keeping `hands + head2` intact, and build `strat25` cleanly on top of `u23`'s `57.5%` checkpoint!
