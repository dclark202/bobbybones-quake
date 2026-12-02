# 2.4b: learned via-point route pickups (`via24`), gentle look/walk decoupling, full macro survival+combat pay, and clean slate for 2.5

**Follows `2.4a` (#65, stopped at u36 by the owner):** `2.4a`'s post-stop ablation on Blood Run proved two decisive facts:
1. Putting small items into `head2`'s macro destination list (`near23`) caused a `0.38 s` rank-swap oscillation (`98.3%` of `24,122` choices aborted mid-trip, `0.6%` taken), dropping Blood Run frag share to `19%` (`0-20`). Turning `NEAR23=0` alone jumped `u20` frag share to `44%` (`3-5`).
2. Restoring `legs`'s strafe-jump yaw sweeps (`NEAR23=0, LEGS_YAW=1`) jumped `u20` to **`71%` frag share (`6-2`, `321 ups`, `61%` Mega, `49%` Red)** — proving `head2`'s restored combat/survival pay (`H2_CPAY`), `w24` sightlines, weapon plumbing, and decomposed critics made him significantly stronger, while dropping `LEGS_YAW` to `0` in just 15 updates cost `14 ups` of strafe-jump speed.

**Structural change (Rule 8 & Principle 1):** Remove the shared false assumption of `2.3c` and `2.4a` (that brushing nearby shards/bubbles replaces Red Armor as his macro destination). In `2.4b`, **`head2` keeps Red Armor / Mega Health as the unbroken macro destination (`NEAR23=0`)**, while a small learned **via-point module (`sim/via24.py`)** decides whether to bend his immediate waypoint $w_0$ through a beneficial item within `<= 1.5 s` walk and `<= 0.75 s` route detour — resuming the remaining path to Red Armor on the exact frame the item is touched. Wall-staring (`LEGS_LOOK_FADE: 1 -> 0`) comes out immediately (`u0 -> 15`), while strafe-jump yaw handover (`LEGS_YAW: 1 -> 0`) spans **60 updates (`u15 -> 75`)** so `hands` absorbs strafe-jump rhythm without losing map speed.

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`, update 88, with `opt_end_22e.pt`; 143 of 143 model tensors equal), on aim4. Nothing of `2.4a`'s weights used. League: 2.2e's anchors, 2.2e's end as control, and 2.2e's last 8 snapshots (`--pfsp 0`). Long-term control = 2.1d's end |
| **The aim** | Sweep beneficial nearby shards, bubbles, weapons, and ammo via learned intermediate waypoint bends (`via24`) *without* ever interrupting `head2`'s macro destination; remove wall-staring (`u0 -> 15`) and gently decouple look from walk (`u15 -> 75`) with zero speed loss; restore survival & combat pay to `head2`; strip legacy motor-target conflict & pro-heatmaps (`u35 -> 75`); and calibrate `readouts24` + `spaceread` for `2.5` |
| **Training** | Full games (65%), fight starts (20%), pro mid-game starts (15%) as 2.2e. `DMG_TAKEN_W = 0.9`, `WAY23 = 0` (`--intent-seek 0`, as 2.2e: no geodesic penalty on sideways pickup bends), `RDRILL_P = 0` |
| **Pass mark** | Games won and lost at least level with 2.2e's end; easy in-view route pickups up from 2.2e's `39%` toward `65-75%+` with via-point completion (`taken / bends`) `>= 50%` (vs `2.4a`'s `0.6%`) and macro `changes_min` steady (`~30-42/min`); travel speed steady (`>= 315 ups`); clean-slate handover (`H2_HSCALE=0, LEGS_YAW=0, CLEAN_FADE=1, SFADE=1`) complete by `u75`. Any check under 40%: MAJOR, flagged at once |
| **Checks** | Update 1 telemetry verified immediately; 200-game checks at updates **10, 20, 40, 60, 80, 100, ...** and end against 2.2e's end (`u80` and end also vs 2.1d's end); pre-Stage-2 bank at `u35` (`policy_u35.pt` + `opt_u35.pt`) and post-Stage-2 bank at `u75` |
| **Length** | ~13 hours (`--minutes 780`, finishing ~07:15 AM on 2026-11-30; ~115 updates) |

## How `via24` ("Via-Point Waypoint Bend") works without macro churn

1. **Macro destination is invariant:** `NEAR23=0`; `head2` chooses only among the 17 macro goals (`MH, RA, RL, RG, LG, YA1, YA2, EN, H1..H8`). `self.intent`, `head2.plan`, and `intent_t` never change during a pickup bend.
2. **Strict corridor filter (perceived only):** At each `0.20 s` reading when `intent > 0`, `duel_env` gathers up to `4` local pickup candidates (`SLOTS = 4`: grouped shards/bubbles, 25/50 HP, green armor, lacked weapons, needed ammo) that are:
   - Perceived present and beneficial to his current stack/weapons/ammo (`nr_cok`),
   - Within **`<= 1.5 s` walk (`hi_ <= 1.5`)** and **`<= 0.75 s` net detour (`det_ <= 0.75`)** along his active route to `self.intent`,
   - Visible (`nr_seen > 0`) or already bound as his current `via_c` (until taken, seen empty, `hi_ > 2.2 s`, or `via_t > 1.5 s` timeout).
3. **Candidate-indexed held draw + free release (Rule 12):** `via24` (`MLP` reading detached `head2` [256] + `hands` [512] + goal urgency + candidate features [24], initialized at `0`, own Adam `VIA_OPT`, `H2_L2` decay + Rule 13 `>40` flag) scores `[0: straight]` vs `[1..4: bend through candidate c]` (`VIA_BASE = -1.0` when `VIA_G = 1`). Held Gumbel noise is indexed by **candidate ID `0..CMAX`** (never by slot rank!), so stepping closer never causes rank-swap oscillation, while an enemy appearing lets `via24`'s score drop below `straight` immediately (zero mode-lock).
4. **Pure waypoint prepending:** While `via_c >= 0`, `legs_prep()` steers through `nr_tg[via_c]` as intermediate waypoint $w_0$. On the exact frame he touches the item, `via_c` clears to `-1` and `legs_prep()` seamlessly resumes $w_1 \to w_2 \to g_t$ toward Red Armor.

## Schedule (~115 updates in ~13 hours)

| Stage | Updates | Active ramps / state |
|---|---|---|
| **u0** | `0` | Exact `0.0` logit identity to `2.2e` end (`VIA_G=0, W24_IN=0, LEGS_LOOK_FADE=0, LEGS_YAW=1, H2_CPAY=0, LEV_G=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0`) |
| **Stage 1a** | `0 -> 15` | `VIA_G: 0 -> 1`, `W24_IN: 0 -> 1` (`20` sightline/cooldown cols), `LEGS_LOOK_FADE: 0 -> 1` (zeroes `c2` wall-staring input to `legs`), `H2_CPAY: 0 -> 1` (`head2` full survival+combat pay + `h2vc`), `LEV_G: 1 -> 0` |
| **Stage 1b** | `15 -> 35` | Stage 1a held; `LEGS_YAW: 1 -> 0.67` begins its 60-update gentle handover (`u15 -> u75`). Checks at `u10`, `u20`; **bank `keep/policy_u35.pt` + `opt_u35.pt`** |
| **Stage 2** | `35 -> 75` | Clean-slate handover over 40 updates: `H2_HSCALE: 1 -> 0`, `SFADE: 0 -> 1`, `CLEAN_FADE: 0 -> 1`, while `LEGS_YAW` finishes `0.67 -> 0.0`. Checks at `u40`, `u60`; **bank `keep/policy_u75.pt` + `opt_u75.pt`** |
| **Stage 3** | `75 -> end` | Full clean-slate hold (`VIA_G=1, LEGS_YAW=0, LEGS_LOOK_FADE=1, H2_HSCALE=0, H2_CPAY=1, CLEAN_FADE=1, SFADE=1`) for ~40 updates + `readouts24` & `spaceread` calibration (`u80`, `u100`, `end` checks) |

## Equilibrium, red team, research check & plain odds (rules 8, 9, 13, 14)

- **Equilibrium & pathology check:** `PICK23=1` (`SMALL_W=1.5`) pays zero-sum for bubbles, shards, lacked weapons, and ammo above life-best `am_best`; `WAY23=0` (`--intent-seek 0`, as `2.2e`) removes the geodesic penalty on `0.3 s` sideways pickup bends; `DMG_TAKEN_W=0.9` and `k_items = k_fight = 1.15` (`win/(items+fight) = 3.46x`, Rule 14) hold unchanged. `via24` logits carry `H2_L2` weight decay and `>40` Rule 13 flags.
- **Red team:**
  1. *Detour cap `det <= 0.75 s`, `hi <= 1.5 s`:* Set from human corridor width (~200-400 u); prevents multi-room detours while covering every corridor shard/bubble row. Logged every update (`via.bends`, `via.taken_per_bend`, `via.aborted_per_bend`).
  2. *60-update `LEGS_YAW` ramp (`u15 -> 75`):* Directly addresses `2.4a`'s `14 ups` speed dip from a 15-update ramp; `LEGS_LOOK_FADE` (`u0 -> 15`) removes wall-staring immediately without touching strafe-jump air acceleration.
- **Research check:** Matches `2.4a`'s card (`MECHANICS.md`, `DUEL_STRATEGY.md` 1.1/1.3/1.5, strictly perceived `nr_cbel` & `brain_bel`, zero pro behavioral targets per Rule 10).
- **Plain odds:**
  - `u10` and `u20` checks stay level or better (`>= 48%` vs `2.2e` end) with `via.taken_per_bend >= 50%`: **80-85%**.
  - Easy in-view pickups rise from `39%` to `>= 65-75%` while holding `>= 315 ups` travel speed: **75%**.
  - Full clean-slate end (`u115`, `LEGS_YAW=0, H2_HSCALE=0, CLEAN_FADE=1, SFADE=1`) finishes level or stronger vs `2.2e` end with calibrated `readouts24` + `spaceread`: **75%**.
