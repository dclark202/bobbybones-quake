# 2.4a: look/walk decoupling, full combat+survival macro pay, route pickups, weapon plumbing, and clean slate for 2.5

**Goals set with the owner (2026-11-29):**
1. **Decouple look direction from walk direction:** Stop `self.legs` from hijacking Mouse Yaw (`Head 3`) and pulling his crosshair into walls toward `brain_bel`, and restore human-perceptible doorway-emergence & major-item sightline angles so `hands` owns 100% of camera orientation while `legs` translates camera-relative movement into `WASD + jump`.
2. **Restore survival & combat to the macro chooser (`head2`):** Fix the `2.2b` hangover that left `head2` blind to dying (`-1.0`), frags (`+1.0`), and damage trades (`+0.005 / -0.0045`, keeping `DMG_TAKEN_W = 0.9` so he does not turn timid).
3. **Improve the basics (zero hardcoded rules):** Fix the three `2.3c` bugs so he sweeps nearby health, armor, weapons, and ammo along his route on his own accord; uncouple weapon switching from the `D` strafe finger and lengthen weapon-key credit to a ~4 s horizon.
4. **Clean slate + calibrated strategic readouts for `2.5`:** Fade out `hands`'s `-0.50` target override (`H2_HSCALE -> 0`) and strip the 83 pro-demo heatmap / dead-fight columns + 29 macro clock columns out of `hands`, while training `readouts24` + `spaceread` silently across ~18 hours (~155 updates, finishing ~7:30 AM tomorrow). Matchmaking (`--pfsp`) stays `0`.

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`, update 88, with `opt_end_22e.pt`; 143 of 143 model tensors equal), on aim4. Nothing from 2.3a, 2.3b or 2.3c's trials. League: 2.2e's anchors, 2.2e's end as an anchor (the control), and 2.2e's last 8 snapshots (even draw, `--pfsp 0`). Control = 2.2e's end; long-term control = 2.1d's end |
| **The aim** | Decouple camera look from movement path (`LEGS_YAW -> 0` + perceived doorway/item sightlines); restore full survival & combat rewards to `head2` (`H2_CPAY -> 1`); fix `2.3c`'s route-pickup bugs and weapon-switch bottlenecks; fade out legacy motor-target conflict and pro-heatmap inputs (`H2_HSCALE -> 0`, `CLEAN_FADE -> 1`, `SFADE -> 1`); and calibrate silent strategic readouts (`readouts24`, `spaceread`) for `2.5` |
| **Training** | Full games (65%), fight starts (20%) and pro mid-game starts (15%) as 2.2e. `DMG_TAKEN_W = 0.9` preserved. No movement courses, no races, no rail drill (`RDRILL_P=0`) |
| **Pass mark** | Games won and lost at least level with 2.2e's end (both seats aim4, `AUTO_HOP=0`, `KEY_RATE=12`, `WKEY_FREE=1`, `WALK_NO_JUMP=0`). Look direction visibly decouples from walk heading (`LEGS_YAW=0`); easy in-view route pickups rise substantially from 2.2e's 39% toward 70%+; Stage 2 completes with 100% of macro destination choice in `head2` (`H2_HSCALE=0`) under full `items + combat + win` pay and legacy pro-heatmap / clock leak columns faded to 0 in `hands`. Any 200-game check under 40%: MAJOR, flagged at once |
| **Checks** | 200 games every 20 updates (20, 40, 60, 80, 100, 120, 140, ...) and at the end against 2.2e's end; updates 80, 160 and the end also against 2.1d's end; Stage-1 bank at update 40 (`policy_u40.pt` + `opt_u40.pt`) before Stage 2's macro handover opens, and Stage-2 bank at update 80 (`policy_u80.pt` + `opt_u80.pt`) |
| **Length** | ~18 hours (`--minutes 1080`, finishing ~07:30 AM on 2026-11-30; ~150-165 updates) |

## Structural diagnosis: the four knots untangled here

1. **Look direction coupled to walk direction & blind to doorways (`LEGS_YAW` + `w24` sightlines):**
   - `self.legs` (`move_v17_look`) already receives path waypoints rotated into the current camera frame (`rot(wp - pos)`), meaning his feet already know how to strafe and backpedal along a path at any camera yaw. Walk and look were coupled only because `self.legs` *also* added logits directly onto Mouse Yaw (`Head 3`) while `duel_env.py` hardcoded `legs`'s look target to `brain_bel` *through solid walls*, and `1.8` deleted `_emerge` doorway sightlines.
   - **Fix:** `LEGS_YAW` (`1 -> 0` over `u0 -> 15`) removes `self.legs`'s yaw push on `Head 3` and zeroes its wall-staring `c2` look input, leaving `legs` strictly on foot keys (`WASD`, `jump`, `walk`) and `hands` 100% in charge of `(yaw, pitch)`. Simultaneously, `w24` (`N_W24 = 20`, zero-init `w24_emb`, `W24_IN: 0 -> 1` over `u0 -> 15`) feeds perceived weapon cooldowns/range plus **doorway-emergence angles** (first visible node along the path from his own `brain_bel` via map BSP raycasts, zero hidden truth) and **`MH`/`RA` pad sightline angles**.
2. **Macro chooser (`head2`) blind to dying and fighting (`H2_CPAY`):**
   - Since `2.2b`, `--head2-pay items_win` stripped `frag (+1.0)`, `death (-1.0)`, and `damage (+0.005 / -0.0045)` out of `head2`, leaving it paid only `items + 0.33 * ΔP_judge` (`-0.105` on death — 1/10th of `-1.0`). Fading `hands_g -> 0` without fixing this would leave zero macro network seeing combat or death penalties.
   - **Fix:** Live dial `H2_CPAY` (`0 -> 1` over `u0 -> 15` as `LEV_G` fades `1 -> 0`) restores full `combat` reward into `head2` (`b_hr = items + H2_CPAY * combat + 1.15 * win_part`, keeping `DMG_TAKEN_W = 0.9`), paired with a zero-initialized decomposed combat critic `h2vc` alongside `head2.v` (items) and `h2vw` (win).
3. **Three `2.3c` route-pickup bugs & weapon-switch bottlenecks (`NEAR_FIX24`, `WKEY_FREE`, `--wpn-med-w`):**
   - Restores `legs_prep()` while bound to nearby items (`intent == 0, near_c >= 0`), stops nearby detours from wiping `head2.plan`, scales unlearned nearby rows (`NEAR_BASE = -3.5`) with 8 per-slot Gumbels, frees weapon keys from the `D` strafe finger (`100 ms` hold), and puts 50% of weapon-key (`Head 6`) PPO credit on a ~4 s (`lam = 0.995`) combat+win GAE horizon.
4. **Clean-slate macro handover (`H2_HSCALE`, `CLEAN_FADE`, `SFADE` in Stage 2):**
   - Over updates `40 -> 80` (after Stage 1 settles and is banked at `u40`), fades `hands`'s `-0.50` conflicting target logits to zero (`H2_HSCALE: 1 -> 0`, no copy lesson per Rule 11) and zeroes the 83 legacy pro-demo heatmap / dead-fight columns (`CLEAN_FADE: 0 -> 1`) and 29 macro clock/score columns (`SFADE: 0 -> 1`) in `hands`.

## The changes and three-stage schedule

| # | Part | Switch / dial | Schedule |
|---|---|---|---|
| 1 | **Physics, key budget & unstuck release** | `AUTO_HOP=0`, `KEY_RATE=12`, `WALK_NO_JUMP=0`, `NOWAY_MAX=1.0`, `DMG_TAKEN_W=0.9` | On from update 0 in training and both seats of checks |
| 2 | **Look/walk decoupling + doorway & item sightlines + weapon plumbing** | `LEGS_YAW` (`1 -> 0`, removes `legs` from `Head 3` yaw & `c2` wall-look); `WKEY_FREE=1`; `--w24 1` (`N_W24=20` -> `256` zero-init `w24_emb`: 4 weapon/range + 8 `brain_bel` doorway-emergence + 8 `MH`/`RA` sightline cols, `W24_IN: 0 -> 1`); `--wpn-med-w 0.5` (`lam=0.995` on `Head 6`) | `LEGS_YAW: 1 -> 0` and `W24_IN: 0 -> 1` over `u0 -> 15`, held `15 -> end` |
| 3 | **Full survival + combat + item objective on `head2` & decomposed critics** | `--value-parts 1` (`v, vpi, vpw` on `hands`; `head2.v, h2vw, h2vc` on `head2`), `H2_CPAY` (`0 -> 1` adds `combat` to `head2`), `--win-scale-items 1.15 --win-scale-fight 1.15`, `LEV_G` (`1 -> 0`, frozen when `0`) | `H2_CPAY: 0 -> 1` and `LEV_G: 1 -> 0` over `u0 -> 15`, held `15 -> end` |
| 4 | **Learned nearby route pickups (bug-fixed, zero rules)** | `NEAR23=1`, `NEAR_FIX24=1`, `PICK23=1`, `WAY23=1`, `SMALL_W=1`, `--near23 1 --near-rows 0 --near-base -3.5 --near-slot-gumbel 1 --intent-seek 0.5` | `NEAR_ROWS: 0 -> 1` over `u0 -> 15`, held `15 -> end` |
| 5 | **Stage 2 Clean-Slate Macro Handover (banked after `u40` save)** | Live `H2_HSCALE` (`hands_g` scale in `H2ADD`), live `SFADE` (29 macro clock/timer cols in `hands`), live `CLEAN_FADE` (83 pro-heatmap & dead `2.2b` fight cols in `hands`) | Held at `1, 0, 0` through `u40`; ramped `u40 -> u80` (`H2_HSCALE: 1 -> 0`, `SFADE: 0 -> 1`, `CLEAN_FADE: 0 -> 1`); held steady `u80 -> end` |
| 6 | **Silent Strategic Readout Suite (`readouts24` + `spaceread` + `tracker` splits)** | `SPACE_TRUTH=1 --space-read 1`; `--readouts24 1` (`fight_win_8s`, `fight_die_8s` + `unseen` split, `danger_2s`, `danger_5s`, `net_dmg_2s` + `in_view` split, `net_dmg_5s`, `race_mh_10s`, `race_ra_10s`, `win_it_8s`); `--aux-heads place,near,fight`; `tracker_pass` `in_view`/`out_view` splits (including 1/2/4s enemy approach forecast accuracy) | Silent from update 0 (own Adam optimizers, detached inputs, zero effect on play) |

### Schedule summary (~155 updates in 18 hours, `1080` min)
- **Update 0:** Start save = `2.2e` end (`143/143` model tensors equal; at `NEAR_ROWS=0`, `W24_IN=0`, `LEGS_YAW=1`, `H2_CPAY=0`, `H2_HSCALE=1`, `SFADE=0`, `CLEAN_FADE=0`, `LEV_G=1`, forward pass is bit-identical `0.0` diff to `2.2e` end).
- **Updates 0 to 15 (Stage 1a):** `LEGS_YAW` `1 -> 0`, `W24_IN` `0 -> 1`, `H2_CPAY` `0 -> 1`, `NEAR_ROWS` `0 -> 1`, `LEV_G` `1 -> 0`.
- **Updates 15 to 40 (Stage 1b):** Hold Stage 1 steady for 25 updates so decoupled look/walk, doorway sightlines, route pickups, weapon horizon, and `head2`'s combat critic (`h2vc`) settle. **Bank `keep/policy_u40.pt` + `opt_u40.pt`** + checks at `u20`, `u40`.
- **Updates 40 to 80 (Stage 2):** Clean-slate handover over 40 updates: `H2_HSCALE` `1 -> 0`, `SFADE` `0 -> 1`, `CLEAN_FADE` `0 -> 1`. **Bank `keep/policy_u80.pt` + `opt_u80.pt`** + checks at `u60`, `u80` (vs `2.2e` end and `2.1d` end).
- **Updates 80 to end (~u155, ~07:30 AM):** ~75 updates of pure clean-slate training (`LEGS_YAW=0`, `H2_HSCALE=0`, `H2_CPAY=1`, `CLEAN_FADE=1`, `SFADE=1`) so `head2` and `hands` deeply co-adapt and `readouts24` calibrates on the settled policy. Saves + optimizers banked every 10 updates and at the end (`keep/policy_end_24a.pt` + `opt_end_24a.pt`).

## Equilibrium in self-play & pathology check (rule 9)

- **Self-play equilibrium:** `DMG_TAKEN_W = 0.9` preserves the slight engagement incentive (`+0.005` dealt vs `-0.0045` taken) that prevents mutual passivity in symmetric play, while restoring `frag (+1.0)` and `death (-1.0)` + `1.15 * JUDGE_ITEMS` onto `head2` (`H2_CPAY = 1`) penalizes walking into low-HP / outstacked deaths at the macro decision level. Item pickups (`PICK23`, `JUDGE_ITEMS`) remain strictly zero-sum. Freeing camera look from walking heading allows pre-aiming doorways on approach without sacrificing route speed.
- **Pathology check:**
  - *Negative frags / passivity:* `DMG_TAKEN_W = 0.9` unchanged from `2.2e`; pickup pay never penalizes kills or rewards deaths; `frags_per_match_min < 1.5` flagged automatically.
  - *Sign flips / farming:* Weapon/ammo pickups pay only above life-best `am_best`; zero unconditional blind-fire bonus (`NEAR_PAY=0`), so empty-room rocket farming has zero reward.
  - *Rule 14 win-chance scaling:* At `k_items = 1.15, k_fight = 1.15`, `JUDGE_ITEMS` win-chance pay is `5.80x` flat item pay, `8.55x` flat fight pay, and **`3.46x` combined `flat_items + flat_fight` pay** on `head2` (`>= 1.0x` required).

## Red team: what is set by hand or assumed

| Part | Set by | Risk & guard / measured alternative |
|---|---|---|
| `LEGS_YAW: 1 -> 0` over `u0 -> 15` | Architecture decoupling | Strafe-jumping uses rhythmic yaw sweeps; `hands` already sees `legs_door(h2)` (256 dims) and has `2.2x` larger `Head 3` weights than `legs_motor`, so it can maintain strafe-jump yaw in open corridors while turning at chokes. Travel speed & stuck rate watched every update; banked at `u40` before Stage 2 |
| `w24` doorway-emergence & `MH`/`RA` sightlines (`20` cols) | Map BSP + `brain_bel` | Uses `brain_bel` (`_bel_src`), never truth; when belief is stale (`> 8 s`) or enemy is already visible, emergence columns cleanly zero out |
| `H2_CPAY: 0 -> 1` with `k_items = k_fight = 1.15` | Restoring combat/death to `head2` | Separate zero-init `h2vc` critic prevents shock to `head2.v`; `DMG_TAKEN_W = 0.9` kept so `head2` does not become passive |
| `NEAR_BASE = -3.5` and 8 per-slot Gumbels | Measured vs `PULL_G * log(p)` | Initial row share ~5-8%, logged every update (`rows_play.share_of_draws_a_row`), L2 + `>40` Rule 13 flags active |
| `--wpn-med-w 0.5` (`lam = 0.995` on `Head 6`) | ~4 s switch+peek+rail window | Weapon KL (`kl_heads[6]`) and gauntlet share watched every update |
| Stage 2 fade (`u40 -> u80`, no copy loss) | Rule 11 | Spans 40 updates after `u40` bank (`policy_u40.pt` + `opt_u40.pt`) |

**Volunteered weaknesses:**
1. Decoupling look from walk (`LEGS_YAW=0`) and restoring doorway-emergence sightlines removes the *geometric barrier* to blind rocket spam and pre-aiming Rail angles, **but** without `2.5`'s explicit standoff/focus-point tactical module (and against LG-rushing copies at `--pfsp 0`), doorway rocket spam and long-range Rail holding will likely appear first at opportune item approaches rather than full map-control zoning — which is `2.5`'s exact job.
2. Under `AUTO_HOP=0` + `LEGS_YAW: 1 -> 0`, movement speed may dip slightly over `u5-u20` while `hands` absorbs full strafe-jump yaw control; `u15 -> u40` gives 25 full updates to settle before Stage 2 touches macro choices.

## Research check (`docs/research/README.md`)

1. **The game (`MECHANICS.md`):** `pmove_BunnyHop 0` (`AUTO_HOP=0`), `320 ups` omnidirectional ground speed in any look orientation, weapon switch `0.425 s`, LG `768 u`, Rail `80` dmg / `1.5 s`.
2. **What wins (`DUEL_STRATEGY.md` 1.1, 1.5, 1.10, 2.2):** Moving along a route while pre-aiming doorways/angles decouples positioning from crosshair readiness; macro decisions (`head2`) now weigh survival (`-1.0` death) alongside stack timing.
3. **The player's view:** All 20 `w24` columns use strictly perceived state (`cool`, `fire_cd`, `known` dist when seen, `brain_bel` + static map visibility raycasts for doorway emergence, and static `MH`/`RA` pad coordinates + map LOS). Zero hidden truth in playing inputs.
4. **In and out of control:** Full combat+death+win objective on `head2` teaches protecting stack leads when ahead and avoiding `-1.0` deaths when outstacked; small-item sweeps rebuild weak-side stack.
5. **Self-play equilibrium:** Above; league = 2.2e anchors + last 8 snapshots at even draw (`--pfsp 0`).
6. **Bot precedent (`BOTS.md`):** Coordinate-frame separation of locomotion vs gaze/aim, pointer scoring over nearby entities (AlphaStar), per-stream value decomposition (JueWu / OpenAI Five), prequential belief readouts (Pluto / FTW).
7. **Rule 10:** Zero pro behavioral targets, lessons, or pass marks; Stage 2 removes the 63 pro-demo heatmap columns from `hands`.

## Principles (`docs/design/PRINCIPLES.md`) & plain odds (rule 8)

Follows Principles 1 (player looks at doorways/angles independently of walking direction), 2 (clean separation of slow macro choice in `head2` vs fast motor/aim in `hands`), 4 (readouts calibrated silently before `2.5` relies on them), 6 (every addition off = `0.0` bit-identical at `u0`, opened on live dials), and 8 (`win` scaled `3.46x` above combined flat pay). Breaks none.

**Plain odds:**
- Look direction visibly decouples from travel direction (`LEGS_YAW=0`) while easy route pickups rise from `39%` to `>=65-75%` and `u40` stays level or better (`>=48%` vs `2.2e` end): **75-80%**.
- Full Stage 2 + Stage 3 clean-slate policy (`u155`, `H2_HSCALE=0`, `LEGS_YAW=0`, `H2_CPAY=1`, `CLEAN_FADE=1`, `SFADE=1`) finishes level or stronger (`>=50%` vs `2.2e` end) ready to seed `2.5`: **70%** (with `u40` and `u80` banked with optimizers).
- Calibrated `readouts24` + `spaceread` + `tracker` approach forecasts achieve clear positive skill for `2.5`: **90%**.
- Spontaneous uptick in doorway pre-aim / Rail / rocket poke in `2.4a` prior to `2.5`'s tactical module: **35-45%**.
